"""
Tracklet association, temporal smoothing, track-level filtering,
and bidirectional frame padding (forward/backward blur extension).
"""

from typing import List, Dict, Optional, Tuple, Any, TYPE_CHECKING
import numpy as np
import cv2

from .detector import FaceDetection
from .filters.skin_color import SkinColorFilter
from .filters.animal_classifier import AnimalClassifier
from .filters.static_photo import StaticPhotoFilter
from .filters.illustration import IllustrationFilter
from .config import FiltersConfig

if TYPE_CHECKING:
    from .analysis_logger import AnalysisLogger

def compute_iou(box1: np.ndarray, box2: np.ndarray) -> float:
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area1 = max(0.0, box1[2] - box1[0]) * max(0.0, box1[3] - box1[1])
    area2 = max(0.0, box2[2] - box2[0]) * max(0.0, box2[3] - box2[1])
    union = area1 + area2 - inter

    return inter / union if union > 0 else 0.0

def compute_track_match_score(
    box_a: np.ndarray,
    box_b: np.ndarray,
    dt: int = 1,
    is_plate: bool = False
) -> float:
    """
    Compute matching affinity between a tracklet box (predicted or latest) and a detection box.
    Enforces strict spatial consistency to prevent tracking jumps between adjacent vehicles or people,
    completely preventing mosaic boxes from drifting/jumping across different faces or plates.
    """
    iou = compute_iou(box_a, box_b)
    if iou >= 0.20:
        return max(iou, 0.40 + 0.60 * iou)
    if iou >= 0.05:
        return max(iou, 0.25 + 0.50 * iou)

    # For zero or near-zero overlap (iou < 0.05):
    # License plates are rigid body markers on vehicles - never allow zero-overlap jumps between adjacent cars
    if is_plate:
        return 0.0

    # Human faces: check spatial consistency & scale continuity
    w1, h1 = box_a[2] - box_a[0], box_a[3] - box_a[1]
    w2, h2 = box_b[2] - box_b[0], box_b[3] - box_b[1]
    if w1 <= 0 or h1 <= 0 or w2 <= 0 or h2 <= 0:
        return 0.0

    scale_ratio = (w2 * h2) / (w1 * h1)
    if not (0.40 <= scale_ratio <= 2.50):
        return 0.0

    c1_x, c1_y = (box_a[0] + box_a[2]) / 2.0, (box_a[1] + box_a[3]) / 2.0
    c2_x, c2_y = (box_b[0] + box_b[2]) / 2.0, (box_b[1] + box_b[3]) / 2.0
    dist = np.hypot(c1_x - c2_x, c1_y - c2_y)

    diag = np.hypot(max(w1, w2), max(h1, h2))
    max_dist = diag * (0.75 + 0.50 * min(dt - 1, 4))
    if dist < max_dist:
        score = 0.30 + 0.35 * (1.0 - dist / max_dist)
        return score

    return 0.0

class Tracklet:
    def __init__(self, track_id: int, start_frame: int, detection: FaceDetection, crop: Optional[np.ndarray]):
        self.track_id = track_id
        self.start_frame = start_frame
        self.last_frame = start_frame
        self.label: str = getattr(detection, "label", "face")
        
        # Frame index -> Bounding Box [x1, y1, x2, y2]
        self.frames: Dict[int, np.ndarray] = {start_frame: detection.bbox}
        # Frame index -> Score
        self.scores: Dict[int, float] = {start_frame: detection.score}
        # Frame index -> Landmarks
        self.landmarks: Dict[int, Optional[np.ndarray]] = {start_frame: detection.landmarks}
        # Sequence of face crops for track-level evaluation (capped to avoid memory exhaustion)
        self.crops: List[np.ndarray] = [crop] if crop is not None else []
        
        self.is_valid: Optional[bool] = None  # Judged at track level

    def add_detection(self, frame_idx: int, detection: FaceDetection, crop: np.ndarray):
        self.last_frame = frame_idx
        self.frames[frame_idx] = detection.bbox
        self.scores[frame_idx] = detection.score
        self.landmarks[frame_idx] = detection.landmarks
        if crop is not None and len(self.crops) < 35:
            self.crops.append(crop)

    @property
    def latest_bbox(self) -> np.ndarray:
        return self.frames[self.last_frame]

    def get_velocity(self) -> np.ndarray:
        """
        Estimate recent per-frame velocity [vx1, vy1, vx2, vy2].
        Uses recent detections with recency weighting to track acceleration/deceleration.
        """
        frame_keys = sorted(self.frames.keys())
        if len(frame_keys) < 2:
            return np.zeros(4, dtype=np.float32)

        recent_keys = frame_keys[-min(4, len(frame_keys)):]
        dt = recent_keys[-1] - recent_keys[0]
        if dt <= 0:
            return np.zeros(4, dtype=np.float32)

        # Weighted velocity giving higher weight to the most recent step
        if len(recent_keys) >= 3:
            dt_last = recent_keys[-1] - recent_keys[-2]
            dt_prev = recent_keys[-2] - recent_keys[0]
            v_last = (self.frames[recent_keys[-1]] - self.frames[recent_keys[-2]]) / float(dt_last) if dt_last > 0 else np.zeros(4, dtype=np.float32)
            v_prev = (self.frames[recent_keys[-2]] - self.frames[recent_keys[0]]) / float(dt_prev) if dt_prev > 0 else np.zeros(4, dtype=np.float32)
            delta = 0.65 * v_last + 0.35 * v_prev
        else:
            delta = (self.frames[recent_keys[-1]] - self.frames[recent_keys[0]]) / float(dt)

        # Velocity cap:
        # Plates are rigid vehicular markers (cap at 0.6x size to prevent jumping)
        # Faces can move rapidly during camera pans, walking, or running (allow up to 1.2x size)
        w = max(1.0, self.latest_bbox[2] - self.latest_bbox[0])
        h = max(1.0, self.latest_bbox[3] - self.latest_bbox[1])
        if self.label == "plate":
            max_v = max(min(w, h) * 0.60, 20.0)
        else:
            max_v = max(max(w, h) * 1.20, 80.0)
        return np.clip(delta, -max_v, max_v)

    def predict_bbox(self, target_frame: int) -> np.ndarray:
        """
        Predict bounding box at target_frame based on recent trajectory.
        """
        if target_frame == self.last_frame:
            return self.latest_bbox.copy()
        dt = target_frame - self.last_frame
        if dt <= 0 or len(self.frames) < 2:
            return self.latest_bbox.copy()
        vel = self.get_velocity()
        pred = self.latest_bbox.copy() + vel * dt
        # Ensure box remains valid and retains positive area
        w = max(5.0, self.latest_bbox[2] - self.latest_bbox[0])
        h = max(5.0, self.latest_bbox[3] - self.latest_bbox[1])
        pred[2] = max(pred[2], pred[0] + w * 0.5)
        pred[3] = max(pred[3], pred[1] + h * 0.5)
        return pred

    def is_fully_out_of_frame(self, box: np.ndarray, img_w: int, img_h: int) -> bool:
        """Check if bbox is 100% outside of the visible canvas."""
        return (box[2] <= 0.0) or (box[0] >= float(img_w)) or (box[3] <= 0.0) or (box[1] >= float(img_h))

    def get_center_velocity(self) -> Tuple[float, float]:
        """
        Estimate velocity of the bounding box center (cx, cy) over recent detections.
        Using center coordinates avoids edge-clipping distortions when hitting screen boundaries.
        """
        frame_keys = sorted(self.frames.keys())
        if len(frame_keys) < 2:
            return 0.0, 0.0

        # Look back up to 8 frames to get a robust motion trend
        recent_keys = frame_keys[-min(8, len(frame_keys)):]
        dt = recent_keys[-1] - recent_keys[0]
        if dt <= 0:
            return 0.0, 0.0

        c_start_x = (self.frames[recent_keys[0]][0] + self.frames[recent_keys[0]][2]) / 2.0
        c_start_y = (self.frames[recent_keys[0]][1] + self.frames[recent_keys[0]][3]) / 2.0
        c_end_x = (self.frames[recent_keys[-1]][0] + self.frames[recent_keys[-1]][2]) / 2.0
        c_end_y = (self.frames[recent_keys[-1]][1] + self.frames[recent_keys[-1]][3]) / 2.0

        vcx = (c_end_x - c_start_x) / float(dt)
        vcy = (c_end_y - c_start_y) / float(dt)
        return float(vcx), float(vcy)

    def is_exiting_screen(self, img_w: int, img_h: int) -> Tuple[bool, np.ndarray]:
        """
        Check if object is at/near the screen borders moving outwards to exit the frame.
        Uses center motion trend and generous border margins so clipped AI detections
        (e.g. at screen borders) never cause premature mosaic termination.
        Returns (is_exiting, exit_velocity).
        """
        box = self.latest_bbox
        w = max(5.0, box[2] - box[0])
        h = max(5.0, box[3] - box[1])
        vcx, vcy = self.get_center_velocity()

        # Generous boundary margin: touching boundary or already partially cut off
        border_x = max(40.0, w * 0.40)
        border_y = max(40.0, h * 0.40)

        exiting = False
        exit_vel = np.array([vcx, vcy, vcx, vcy], dtype=np.float32)

        # Right border: box reaches near right edge and moving right
        if (box[2] >= img_w - border_x or box[0] >= img_w - w * 1.2) and vcx >= -0.10:
            exiting = True
            vx = max(vcx, max(3.0, w * 0.10))
            exit_vel = np.array([vx, vcy, vx, vcy], dtype=np.float32)
        # Left border: box reaches near left edge and moving left
        elif (box[0] <= border_x or box[2] <= w * 1.2) and vcx <= 0.10:
            exiting = True
            vx = min(vcx, -max(3.0, w * 0.10))
            exit_vel = np.array([vx, vcy, vx, vcy], dtype=np.float32)
        # Bottom border: box reaches near bottom edge and moving down
        elif (box[3] >= img_h - border_y or box[1] >= img_h - h * 1.2) and vcy >= -0.10:
            exiting = True
            vy = max(vcy, max(3.0, h * 0.10))
            exit_vel = np.array([vcx, vy, vcx, vy], dtype=np.float32)
        # Top border: box reaches near top edge and moving up
        elif (box[1] <= border_y or box[3] <= h * 1.2) and vcy <= 0.10:
            exiting = True
            vy = min(vcy, -max(3.0, h * 0.10))
            exit_vel = np.array([vcx, vy, vcx, vy], dtype=np.float32)
        elif box[0] < 0.0 or box[2] > img_w or box[1] < 0.0 or box[3] > img_h:
            # Partially outside visible canvas
            exiting = True

        return exiting, exit_vel

    def is_receding(self) -> Tuple[bool, float, float]:
        """
        Check if object (e.g. car driving away into the distance) is shrinking and moving away.
        Returns (is_receding, scale_change_per_frame, vcx, vcy).
        """
        frame_keys = sorted(self.frames.keys())
        if len(frame_keys) < 4:
            return False, 1.0, 0.0, 0.0

        recent_keys = frame_keys[-min(12, len(frame_keys)):]
        dt = recent_keys[-1] - recent_keys[0]
        if dt <= 2:
            return False, 1.0, 0.0, 0.0

        b_start = self.frames[recent_keys[0]]
        b_end = self.frames[recent_keys[-1]]
        w_start = b_start[2] - b_start[0]
        w_end = b_end[2] - b_end[0]

        # Shrinking over time (moving into distance)
        if w_start > 0 and w_end < w_start * 0.95:
            scale_rate = (w_end / w_start) ** (1.0 / dt)
            c_start_x, c_start_y = (b_start[0] + b_start[2]) / 2.0, (b_start[1] + b_start[3]) / 2.0
            c_end_x, c_end_y = (b_end[0] + b_end[2]) / 2.0, (b_end[1] + b_end[3]) / 2.0
            vcx = (c_end_x - c_start_x) / float(dt)
            vcy = (c_end_y - c_start_y) / float(dt)
            return True, scale_rate, float(vcx), float(vcy)

        return False, 1.0, 0.0, 0.0

    def is_out_of_frame(self, img_w: int, img_h: int) -> bool:
        """
        Check if object has left the visible canvas or reached screen borders moving outwards.
        """
        box = self.latest_bbox
        vel = self.get_velocity()
        margin = 15.0
        # Reached left border moving left, or fully outside
        if (box[0] <= margin and vel[0] < -0.3) or box[2] <= 0:
            return True
        # Reached right border moving right, or fully outside
        if (box[2] >= img_w - margin and vel[2] > 0.3) or box[0] >= img_w:
            return True
        # Reached top border moving up, or fully outside
        if (box[1] <= margin and vel[1] < -0.3) or box[3] <= 0:
            return True
        # Reached bottom border moving down, or fully outside
        if (box[3] >= img_h - margin and vel[3] > 0.3) or box[1] >= img_h:
            return True
        return False

class FaceTracker:
    """
    Online tracker with batch completion & track-level filtering.
    Associates frame detections across time, applies track-level filters,
    interpolates missing frames, and expands blur backward & forward.
    """
    def __init__(
        self,
        iou_threshold: float = 0.3,
        max_missing_frames: int = 16,
        padding_backward: int = 0,
        padding_forward: int = 0,
        min_detections: int = 1,
        max_interpolation_gap: int = 16,
        filters_config: Optional[FiltersConfig] = None,
        fps: Optional[float] = None,
        auto_scale_by_fps: bool = True,
        base_fps: float = 30.0,
        analysis_logger: Optional["AnalysisLogger"] = None
    ):
        self.iou_threshold = iou_threshold
        self.base_fps = base_fps
        self.video_fps = fps or base_fps
        self.auto_scale_by_fps = auto_scale_by_fps
        self.min_detections = max(1, int(min_detections))
        self.analysis_logger = analysis_logger

        # Automatically adapt padding & missing frames according to video FPS
        # (e.g. 60fps = 2x frames, 120fps = 4x frames, 240fps = 8x frames)
        if auto_scale_by_fps and fps and fps > 0:
            scale = max(0.5, fps / base_fps)
            self.max_missing_frames = max(1, int(round(max_missing_frames * scale)))
            self.padding_backward = max(0, int(round(padding_backward * scale)))
            self.padding_forward = max(0, int(round(padding_forward * scale)))
            self.max_interpolation_gap = max(1, int(round(max_interpolation_gap * scale)))
        else:
            self.max_missing_frames = max_missing_frames
            self.padding_backward = max(0, int(padding_backward))
            self.padding_forward = max(0, int(padding_forward))
            self.max_interpolation_gap = max(1, int(max_interpolation_gap))
        
        self.next_track_id = 0
        self.active_tracks: List[Tracklet] = []
        self.finished_tracks: List[Tracklet] = []

        # Filters
        self.filters_config = filters_config or FiltersConfig()
        self.skin_filter = SkinColorFilter(min_skin_ratio=self.filters_config.skin_color_filter.min_skin_ratio)
        self.animal_filter = AnimalClassifier(human_prob_threshold=self.filters_config.animal_filter.human_prob_threshold)
        self.static_filter = StaticPhotoFilter(
            min_static_frames=self.filters_config.static_photo_filter.min_static_frames,
            motion_similarity_threshold=self.filters_config.static_photo_filter.motion_similarity_threshold,
            texture_diff_threshold=self.filters_config.static_photo_filter.texture_diff_threshold
        )
        self.illustration_filter = IllustrationFilter(
            flatness_threshold=self.filters_config.illustration_filter.flatness_threshold,
            min_crop_size=self.filters_config.illustration_filter.min_crop_size
        )

    def extract_crop(
        self,
        frame: np.ndarray,
        bbox: np.ndarray,
        orig_shape: Optional[Tuple[int, int]] = None,
        max_dim: int = 128
    ) -> np.ndarray:
        h, w = frame.shape[:2]
        if orig_shape is not None and (orig_shape[0] != h or orig_shape[1] != w):
            scale_x = w / orig_shape[1]
            scale_y = h / orig_shape[0]
            bx1, by1, bx2, by2 = bbox[0] * scale_x, bbox[1] * scale_y, bbox[2] * scale_x, bbox[3] * scale_y
        else:
            bx1, by1, bx2, by2 = bbox[0], bbox[1], bbox[2], bbox[3]

        x1 = max(0, int(np.floor(bx1)))
        y1 = max(0, int(np.floor(by1)))
        x2 = min(w, int(np.ceil(bx2)))
        y2 = min(h, int(np.ceil(by2)))
        if x2 <= x1 or y2 <= y1:
            return np.zeros((1, 1, 3), dtype=np.uint8)
        crop = frame[y1:y2, x1:x2]
        ch, cw = crop.shape[:2]
        if max(ch, cw) > max_dim:
            scale = max_dim / max(ch, cw)
            nw = max(1, int(cw * scale))
            nh = max(1, int(ch * scale))
            return cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA).copy()
        return crop.copy()

    def update(
        self,
        frame_idx: int,
        frame: np.ndarray,
        detections: List[FaceDetection],
        orig_shape: Optional[Tuple[int, int]] = None
    ):
        """
        Process detections for frame_idx.
        """
        matched_tracks = set()
        matched_dets = set()
        logger = self.analysis_logger
        matched_log: List[Dict[str, Any]] = []
        created_log: List[Dict[str, Any]] = []
        retired_log: List[Dict[str, Any]] = []

        if self.active_tracks and detections:
            # Build match matrix using dual anchors:
            # Anchor 1: predicted bbox (with velocity extrapolation for moving subjects)
            # Anchor 2: latest observed bbox (classic legacy anchor, robust against turns, stops, and initial acceleration)
            ious = np.zeros((len(self.active_tracks), len(detections)), dtype=np.float32)
            score_pred_mat = np.zeros_like(ious) if logger is not None else None
            score_latest_mat = np.zeros_like(ious) if logger is not None else None
            pred_boxes: List[np.ndarray] = []
            dts: List[int] = []
            velocities: List[np.ndarray] = []

            for t_idx, track in enumerate(self.active_tracks):
                is_plate = (getattr(track, "label", "face") == "plate")
                pred_box = track.predict_bbox(frame_idx)
                latest_box = track.latest_bbox
                dt = max(1, frame_idx - track.last_frame)
                if logger is not None:
                    pred_boxes.append(pred_box)
                    dts.append(dt)
                    velocities.append(track.get_velocity())
                for d_idx, det in enumerate(detections):
                    det_label = getattr(det, "label", "face")
                    if det_label != track.label:
                        continue
                    score_pred = compute_track_match_score(pred_box, det.bbox, dt=dt, is_plate=is_plate)
                    score_latest = compute_track_match_score(latest_box, det.bbox, dt=dt, is_plate=is_plate)
                    best_score = max(score_pred, score_latest)

                    # Cross-track stealing prevention:
                    # If this match relies on distance with near-zero overlap (best_score < 0.35),
                    # ensure det.bbox does not directly belong to another active track that already has significant IoU overlap!
                    # This completely stops an active track (e.g. Woman A) from stealing Woman B's detection box.
                    if best_score > 0 and compute_iou(latest_box, det.bbox) < 0.05 and compute_iou(pred_box, det.bbox) < 0.05:
                        for o_idx, o_track in enumerate(self.active_tracks):
                            if o_idx != t_idx and o_track.label == track.label:
                                if compute_iou(o_track.latest_bbox, det.bbox) >= 0.15:
                                    best_score = 0.0
                                    break

                    ious[t_idx, d_idx] = best_score
                    if logger is not None:
                        score_pred_mat[t_idx, d_idx] = score_pred
                        score_latest_mat[t_idx, d_idx] = score_latest

            # Greedy matching
            while True:
                max_iou = np.max(ious)
                if max_iou < self.iou_threshold:
                    break
                t_idx, d_idx = np.unravel_index(np.argmax(ious), ious.shape)
                if t_idx in matched_tracks or d_idx in matched_dets:
                    ious[t_idx, d_idx] = 0.0
                    continue

                det = detections[d_idx]
                det_label = getattr(det, "label", "face")
                need_crop = (det_label != "plate") or self.filters_config.static_photo_filter.enabled
                crop = self.extract_crop(frame, det.bbox, orig_shape=orig_shape) if need_crop else None
                if logger is not None:
                    matched_log.append({
                        "track_id": self.active_tracks[t_idx].track_id,
                        "det_idx": int(d_idx),
                        "match_score": round(float(max_iou), 4),
                        "score_pred": round(float(score_pred_mat[t_idx, d_idx]), 4),
                        "score_latest": round(float(score_latest_mat[t_idx, d_idx]), 4),
                        "dt": int(dts[t_idx]),
                        "pred_bbox": [round(float(c), 1) for c in pred_boxes[t_idx]],
                        "det_bbox": [round(float(c), 1) for c in det.bbox],
                        "velocity": [round(float(v), 2) for v in velocities[t_idx]],
                    })
                self.active_tracks[t_idx].add_detection(frame_idx, det, crop)
                matched_tracks.add(t_idx)
                matched_dets.add(d_idx)
                ious[t_idx, :] = 0.0
                ious[:, d_idx] = 0.0

        # Create new tracks for unmatched detections
        for d_idx, det in enumerate(detections):
            if d_idx not in matched_dets:
                det_label = getattr(det, "label", "face")
                need_crop = (det_label != "plate") or self.filters_config.static_photo_filter.enabled
                crop = self.extract_crop(frame, det.bbox, orig_shape=orig_shape) if need_crop else None
                track = Tracklet(self.next_track_id, frame_idx, det, crop)
                if logger is not None:
                    created_log.append({
                        "track_id": track.track_id,
                        "det_idx": int(d_idx),
                        "label": det_label,
                        "bbox": [round(float(c), 1) for c in det.bbox],
                        "score": round(float(det.score), 4),
                    })
                self.next_track_id += 1
                self.active_tracks.append(track)

        # Retire stale tracks:
        # If subject reached boundary moving out -> retire normally.
        # If subject remains inside frame -> persist up to max_missing_frames * 2.5
        # so turning heads, looking down, or swaying body never causes mosaic dropout!
        frame_w = orig_shape[1] if orig_shape else frame.shape[1]
        frame_h = orig_shape[0] if orig_shape else frame.shape[0]
        still_active = []
        for t_idx, track in enumerate(self.active_tracks):
            missing = frame_idx - track.last_frame
            if track.is_out_of_frame(frame_w, frame_h):
                if missing > max(3, int(self.max_missing_frames * 0.3)):
                    self.finished_tracks.append(track)
                    if logger is not None:
                        retired_log.append({
                            "track_id": track.track_id,
                            "last_frame": track.last_frame,
                            "missing_frames": int(missing),
                            "reason": "out_of_frame",
                        })
                else:
                    still_active.append(track)
            else:
                # Retire track after max_missing_frames so it never lingers as a zombie
                if missing > self.max_missing_frames:
                    self.finished_tracks.append(track)
                    if logger is not None:
                        retired_log.append({
                            "track_id": track.track_id,
                            "last_frame": track.last_frame,
                            "missing_frames": int(missing),
                            "reason": "max_missing_frames",
                        })
                else:
                    still_active.append(track)
        self.active_tracks = still_active

        if logger is not None:
            logger.log_tracking_step(frame_idx, matched_log, created_log, retired_log)

    def finish(self):
        """Called when video ends to finalize remaining active tracks."""
        self.finished_tracks.extend(self.active_tracks)
        self.active_tracks.clear()

    def evaluate_track_validity(self, track: Tracklet, img_w: int = 1920, img_h: int = 1080) -> bool:
        """
        Evaluate if track is a genuine human face to be blurred.
        Track-level judgment ensures no flickering.
        """
        # Exclusion masks check
        if self.filters_config.exclusion_masks:
            # Check center of track
            all_bboxes = list(track.frames.values())
            avg_center_x = np.mean([(b[0] + b[2]) / 2.0 for b in all_bboxes]) / img_w
            avg_center_y = np.mean([(b[1] + b[3]) / 2.0 for b in all_bboxes]) / img_h
            for mask in self.filters_config.exclusion_masks:
                if len(mask) == 4:
                    mx1, my1, mx2, my2 = mask
                    if mx1 <= avg_center_x <= mx2 and my1 <= avg_center_y <= my2:
                        return False

        # License plate tracks bypass human face-specific filters (skin color, animal, illustration)
        if getattr(track, "label", "face") == "plate":
            track.crops.clear()
            return True

        # Skin color check on sample crops
        if self.filters_config.skin_color_filter.enabled and track.crops:
            # Check if crops have non-zero content
            valid_crops = [c for c in track.crops if c is not None and np.any(c > 0)]
            if valid_crops:
                skin_valid_votes = []
                for crop in valid_crops[::max(1, len(valid_crops) // 5)]:
                    is_skin, _ = self.skin_filter.is_skin_tone(crop)
                    skin_valid_votes.append(is_skin)
                # Safe side: if at least some crops show human skin, consider valid
                if skin_valid_votes and not any(skin_valid_votes):
                    return False  # Pure statue/bronze without human skin tone

        # Animal filter
        if self.filters_config.animal_filter.enabled and track.crops:
            human_votes = []
            num_samples = min(len(track.crops), 5)
            sample_indices = np.linspace(0, len(track.crops) - 1, num_samples, dtype=int)
            sample_frames = list(track.frames.keys())
            for idx in sample_indices:
                f = sample_frames[min(idx, len(sample_frames) - 1)]
                lm = track.landmarks.get(f)
                crop = track.crops[idx]
                is_h, _ = self.animal_filter.is_human(crop, lm)
                human_votes.append(is_h)
            if human_votes and not any(human_votes):
                return False

        # Illustration / drawing filter (Anime, cartoon, drawing faces)
        if self.filters_config.illustration_filter.enabled and track.crops:
            valid_crops = [c for c in track.crops if c is not None and np.any(c > 0)]
            if valid_crops:
                human_votes = []
                for crop in valid_crops[::max(1, len(valid_crops) // 5)]:
                    is_h, _ = self.illustration_filter.is_human_face(crop)
                    human_votes.append(is_h)
                if human_votes and not any(human_votes):
                    track.crops.clear()
                    return False

        # Static photo filter
        if self.filters_config.static_photo_filter.enabled and track.crops:
            if self.static_filter.is_static_advertisement(track.crops):
                track.crops.clear()
                return False

        track.crops.clear()
        return True

    def _evaluate_track_validity_detailed(
        self,
        track: Tracklet,
        img_w: int = 1920,
        img_h: int = 1080
    ) -> Tuple[bool, Optional[str], Dict[str, Any]]:
        """
        Evaluate track validity with full diagnostic metrics for every active filter.
        Matches evaluate_track_validity() decision order exactly while collecting raw scores.
        """
        details: Dict[str, Any] = {}
        reject_reason: Optional[str] = None

        # 1. Exclusion masks check
        if self.filters_config.exclusion_masks:
            all_bboxes = list(track.frames.values())
            avg_center_x = float(np.mean([(b[0] + b[2]) / 2.0 for b in all_bboxes]) / img_w) if img_w > 0 else 0.0
            avg_center_y = float(np.mean([(b[1] + b[3]) / 2.0 for b in all_bboxes]) / img_h) if img_h > 0 else 0.0
            matched_mask = None
            for mask in self.filters_config.exclusion_masks:
                if len(mask) == 4:
                    mx1, my1, mx2, my2 = mask
                    if mx1 <= avg_center_x <= mx2 and my1 <= avg_center_y <= my2:
                        matched_mask = list(mask)
                        break
            passed_mask = matched_mask is None
            details["exclusion_mask"] = {
                "enabled": True,
                "avg_center_norm": [round(avg_center_x, 4), round(avg_center_y, 4)],
                "matched_mask": matched_mask,
                "passed": passed_mask,
            }
            if not passed_mask and reject_reason is None:
                reject_reason = "exclusion_mask"
        else:
            details["exclusion_mask"] = {"enabled": False, "passed": True}

        # License plate tracks bypass human face-specific filters
        if getattr(track, "label", "face") == "plate":
            details["bypassed_face_filters"] = True
            track.crops.clear()
            return (reject_reason is None), reject_reason, details

        # 2. Skin color filter
        if self.filters_config.skin_color_filter.enabled and track.crops:
            valid_crops = [c for c in track.crops if c is not None and np.any(c > 0)]
            if valid_crops:
                skin_valid_votes = []
                skin_ratios = []
                for crop in valid_crops[::max(1, len(valid_crops) // 5)]:
                    is_skin, ratio = self.skin_filter.is_skin_tone(crop)
                    skin_valid_votes.append(bool(is_skin))
                    skin_ratios.append(round(float(ratio), 4))
                passed_skin = not (skin_valid_votes and not any(skin_valid_votes))
                details["skin_color"] = {
                    "enabled": True,
                    "min_skin_ratio": self.filters_config.skin_color_filter.min_skin_ratio,
                    "sample_ratios": skin_ratios,
                    "votes": skin_valid_votes,
                    "passed": passed_skin,
                }
                if not passed_skin and reject_reason is None:
                    reject_reason = "skin_color_filter"
            else:
                details["skin_color"] = {"enabled": True, "skipped_reason": "no_non_zero_crops", "passed": True}
        else:
            details["skin_color"] = {"enabled": bool(self.filters_config.skin_color_filter.enabled), "passed": True}

        # 3. Animal filter
        if self.filters_config.animal_filter.enabled and track.crops:
            human_votes = []
            animal_samples = []
            num_samples = min(len(track.crops), 5)
            sample_indices = np.linspace(0, len(track.crops) - 1, num_samples, dtype=int)
            sample_frames = list(track.frames.keys())
            for idx in sample_indices:
                f = sample_frames[min(idx, len(sample_frames) - 1)]
                lm = track.landmarks.get(f)
                crop = track.crops[idx]
                sample_info = self.animal_filter.evaluate_detailed(crop, lm)
                sample_info["frame"] = int(f)
                human_votes.append(bool(sample_info["is_human"]))
                animal_samples.append(sample_info)
            passed_animal = not (human_votes and not any(human_votes))
            details["animal"] = {
                "enabled": True,
                "human_prob_threshold": self.filters_config.animal_filter.human_prob_threshold,
                "samples": animal_samples,
                "votes": human_votes,
                "passed": passed_animal,
            }
            if not passed_animal and reject_reason is None:
                reject_reason = "animal_filter"
        else:
            details["animal"] = {"enabled": bool(self.filters_config.animal_filter.enabled), "passed": True}

        # 4. Illustration / drawing filter
        if self.filters_config.illustration_filter.enabled and track.crops:
            valid_crops = [c for c in track.crops if c is not None and np.any(c > 0)]
            if valid_crops:
                human_votes = []
                illus_samples = []
                for crop in valid_crops[::max(1, len(valid_crops) // 5)]:
                    sample_info = self.illustration_filter.evaluate_detailed(crop)
                    human_votes.append(bool(sample_info["is_human"]))
                    illus_samples.append(sample_info)
                passed_illus = not (human_votes and not any(human_votes))
                details["illustration"] = {
                    "enabled": True,
                    "flatness_threshold": self.filters_config.illustration_filter.flatness_threshold,
                    "min_crop_size": self.filters_config.illustration_filter.min_crop_size,
                    "samples": illus_samples,
                    "votes": human_votes,
                    "passed": passed_illus,
                }
                if not passed_illus and reject_reason is None:
                    reject_reason = "illustration_filter"
            else:
                details["illustration"] = {"enabled": True, "skipped_reason": "no_non_zero_crops", "passed": True}
        else:
            details["illustration"] = {"enabled": bool(self.filters_config.illustration_filter.enabled), "passed": True}

        # 5. Static photo filter
        if self.filters_config.static_photo_filter.enabled and track.crops:
            static_info = self.static_filter.evaluate_detailed(track.crops)
            passed_static = not bool(static_info["is_static"])
            details["static_photo"] = {
                "enabled": True,
                **static_info,
                "passed": passed_static,
            }
            if not passed_static and reject_reason is None:
                reject_reason = "static_photo_filter"
        else:
            details["static_photo"] = {"enabled": bool(self.filters_config.static_photo_filter.enabled), "passed": True}

        track.crops.clear()
        return (reject_reason is None), reject_reason, details

    def get_frame_bboxes_map(self, total_frames: int, img_w: int, img_h: int) -> Dict[int, List[np.ndarray]]:
        """
        Build frame_idx -> list of [x1, y1, x2, y2] bounding boxes across all frames,
        applying:
        1. Track-level validity filtering
        2. Linear interpolation for missing frames inside track
        3. Backward (N) and Forward (M) padding extension with velocity extrapolation and safety margin
        """
        self.finish()
        
        frame_map: Dict[int, List[np.ndarray]] = {i: [] for i in range(total_frames)}
        logger = self.analysis_logger

        for track in self.finished_tracks:
            detected_frames = sorted(track.frames.keys())
            is_offscreen = track.is_out_of_frame(img_w, img_h) if detected_frames else False

            # Check track-level validity
            if logger is not None:
                is_valid, reject_reason, filter_details = self._evaluate_track_validity_detailed(track, img_w, img_h)
            else:
                is_valid = self.evaluate_track_validity(track, img_w, img_h)
                reject_reason = None
                filter_details = {}

            if not is_valid:
                if logger is not None and detected_frames:
                    logger.log_track_evaluation(
                        track_id=track.track_id,
                        label=getattr(track, "label", "face"),
                        detected_frames=detected_frames,
                        scores=[track.scores[f] for f in detected_frames],
                        bboxes=[track.frames[f] for f in detected_frames],
                        is_out_of_frame=is_offscreen,
                        accepted=False,
                        reject_reason=reject_reason,
                        filter_details=filter_details,
                        applied_ranges=None,
                    )
                continue

            if not detected_frames:
                continue

            # Filter out short transient tracks (e.g. fewer than min_detections) to eliminate 1-2 frame false positives
            if len(detected_frames) < self.min_detections:
                if logger is not None:
                    logger.log_track_evaluation(
                        track_id=track.track_id,
                        label=getattr(track, "label", "face"),
                        detected_frames=detected_frames,
                        scores=[track.scores[f] for f in detected_frames],
                        bboxes=[track.frames[f] for f in detected_frames],
                        is_out_of_frame=is_offscreen,
                        accepted=False,
                        reject_reason="min_detections",
                        filter_details=filter_details,
                        applied_ranges=None,
                    )
                continue

            min_f = detected_frames[0]
            max_f = detected_frames[-1]
            num_detections = len(detected_frames)
            is_plate = getattr(track, "label", "face") == "plate"

            def _tag_bbox(b: np.ndarray) -> np.ndarray:
                if is_plate:
                    return np.array([b[0], b[1], b[2], b[3], 1.0], dtype=np.float32)
                return b

            # Interpolate inside the track duration between actual detections
            # Only interpolate gaps that do not exceed max_interpolation_gap
            interpolated_frames: List[int] = []
            for f in range(min_f, max_f + 1):
                if 0 <= f < total_frames:
                    if f in track.frames:
                        bbox = track.frames[f]
                        frame_map[f].append(_tag_bbox(bbox))
                    else:
                        # Linear interpolation between closest prior and subsequent detections
                        prev_f = max(k for k in detected_frames if k < f)
                        next_f = min(k for k in detected_frames if k > f)
                        gap = next_f - prev_f
                        if gap <= self.max_interpolation_gap:
                            b_prev = track.frames[prev_f]
                            b_next = track.frames[next_f]
                            c_prev_x, c_prev_y = (b_prev[0] + b_prev[2]) / 2.0, (b_prev[1] + b_prev[3]) / 2.0
                            c_next_x, c_next_y = (b_next[0] + b_next[2]) / 2.0, (b_next[1] + b_next[3]) / 2.0
                            dist = np.hypot(c_next_x - c_prev_x, c_next_y - c_prev_y)
                            w_avg = (b_prev[2] - b_prev[0] + b_next[2] - b_next[0]) / 2.0
                            
                            # Motion speed check: prevent sliding/drifting between two different nearby people
                            # Allows up to 1.0x width per frame (or 65px/frame at 60fps), comfortably accommodating
                            # fast walking/running/panning while strictly blocking jumps between distinct people.
                            max_jump_v = max(w_avg * 1.0, 65.0)
                            if (dist / float(gap)) <= max_jump_v:
                                alpha = (f - prev_f) / float(gap)
                                bbox = (1.0 - alpha) * b_prev + alpha * b_next
                                frame_map[f].append(_tag_bbox(bbox))
                            else:
                                # Do NOT slide across different people; hold stationary near the closer detection
                                if f - prev_f <= next_f - f:
                                    frame_map[f].append(_tag_bbox(b_prev))
                                else:
                                    frame_map[f].append(_tag_bbox(b_next))
                            if logger is not None:
                                interpolated_frames.append(f)

            # Exit continuation:
            # If the subject is exiting the screen (partially out or moving outwards near the border),
            # continue placing blur until the bounding box is FULLY outside the screen canvas.
            # This ensures faces and plates never lose mosaic while partially visible at frame borders.
            is_exiting, exit_vel = track.is_exiting_screen(img_w, img_h)
            exit_applied: List[int] = []
            if is_exiting:
                curr_box = track.frames[max_f].copy()
                for exit_step in range(1, 121):
                    target_f = max_f + exit_step
                    if target_f >= total_frames:
                        break
                    curr_box = curr_box + exit_vel
                    # Stop as soon as the bounding box has completely left the visible screen
                    if track.is_fully_out_of_frame(curr_box, img_w, img_h):
                        break
                    frame_map[target_f].append(_tag_bbox(curr_box))
                    if logger is not None:
                        exit_applied.append(target_f)

            # Receding vehicle continuation (e.g. cars driving away into distance):
            # Once recognized as a plate, if the vehicle drives into the distance and shrinks,
            # continue tracking smoothly until it becomes tiny (< 8px) or leaves the screen,
            # preventing mosaic drop-out as the vehicle moves away.
            is_receding, scale_rate, rec_vx, rec_vy = track.is_receding()
            receding_applied: List[int] = []
            if is_receding and not is_exiting:
                curr_box = track.frames[max_f].copy()
                for rec_step in range(1, 181):
                    target_f = max_f + rec_step
                    if target_f >= total_frames:
                        break
                    cx = (curr_box[0] + curr_box[2]) / 2.0 + rec_vx
                    cy = (curr_box[1] + curr_box[3]) / 2.0 + rec_vy
                    nw = max(4.0, (curr_box[2] - curr_box[0]) * scale_rate)
                    nh = max(4.0, (curr_box[3] - curr_box[1]) * scale_rate)
                    curr_box = np.array([cx - nw / 2.0, cy - nh / 2.0, cx + nw / 2.0, cy + nh / 2.0], dtype=np.float32)
                    if nw <= 8.0 or nh <= 6.0 or track.is_fully_out_of_frame(curr_box, img_w, img_h):
                        break
                    frame_map[target_f].append(_tag_bbox(curr_box))
                    if logger is not None:
                        receding_applied.append(target_f)

            # Backward/forward padding (extrapolation): Only if padding > 0
            pad_back_applied: List[int] = []
            pad_fwd_applied: List[int] = []
            if self.padding_backward > 0 or self.padding_forward > 0:
                if num_detections == 1:
                    active_pad_back = min(self.padding_backward, 3)
                    active_pad_fwd = min(self.padding_forward, 4)
                elif num_detections == 2:
                    active_pad_back = min(self.padding_backward, 6)
                    active_pad_fwd = min(self.padding_forward, 8)
                else:
                    active_pad_back = self.padding_backward
                    active_pad_fwd = self.padding_forward

                # Apply backward padding (before start): stationary hold with safety margin (no phantom velocity drift)
                if active_pad_back > 0:
                    start_bbox = track.frames[min_f]
                    w_start = max(1.0, start_bbox[2] - start_bbox[0])
                    h_start = max(1.0, start_bbox[3] - start_bbox[1])
                    pad_back_box = np.array([
                        max(0.0, start_bbox[0] - w_start * 0.05),
                        max(0.0, start_bbox[1] - h_start * 0.05),
                        min(float(img_w), start_bbox[2] + w_start * 0.05),
                        min(float(img_h), start_bbox[3] + h_start * 0.05)
                    ], dtype=np.float32)
                    for pad_i in range(1, active_pad_back + 1):
                        target_f = min_f - pad_i
                        if 0 <= target_f < total_frames:
                            frame_map[target_f].append(_tag_bbox(pad_back_box))
                            if logger is not None:
                                pad_back_applied.append(target_f)

                # Apply forward padding (after end): stationary hold with safety margin (no phantom velocity drift)
                if active_pad_fwd > 0:
                    end_bbox = track.frames[max_f]
                    w_end = max(1.0, end_bbox[2] - end_bbox[0])
                    h_end = max(1.0, end_bbox[3] - end_bbox[1])
                    pad_fwd_box = np.array([
                        max(0.0, end_bbox[0] - w_end * 0.05),
                        max(0.0, end_bbox[1] - h_end * 0.05),
                        min(float(img_w), end_bbox[2] + w_end * 0.05),
                        min(float(img_h), end_bbox[3] + h_end * 0.05)
                    ], dtype=np.float32)
                    for pad_i in range(1, active_pad_fwd + 1):
                        target_f = max_f + pad_i
                        if 0 <= target_f < total_frames:
                            frame_map[target_f].append(_tag_bbox(pad_fwd_box))
                            if logger is not None:
                                pad_fwd_applied.append(target_f)

            if logger is not None:
                # Compress contiguous interpolated frame indices into [start, end] gaps
                gaps: List[List[int]] = []
                for gf in interpolated_frames:
                    if gaps and gf == gaps[-1][1] + 1:
                        gaps[-1][1] = gf
                    else:
                        gaps.append([gf, gf])
                applied_ranges = {
                    "detected_frames_count": num_detections,
                    "interpolated_frames_count": len(interpolated_frames),
                    "interpolated_gaps": gaps,
                    "exit_continuation_frames": len(exit_applied),
                    "receding_continuation_frames": len(receding_applied),
                    "padding_backward_frames": len(pad_back_applied),
                    "padding_backward_range": [min(pad_back_applied), max(pad_back_applied)] if pad_back_applied else None,
                    "padding_forward_frames": len(pad_fwd_applied),
                    "padding_forward_range": [min(pad_fwd_applied), max(pad_fwd_applied)] if pad_fwd_applied else None,
                }
                logger.log_track_evaluation(
                    track_id=track.track_id,
                    label=getattr(track, "label", "face"),
                    detected_frames=detected_frames,
                    scores=[track.scores[f] for f in detected_frames],
                    bboxes=[track.frames[f] for f in detected_frames],
                    is_out_of_frame=is_offscreen,
                    accepted=True,
                    reject_reason=None,
                    filter_details=filter_details,
                    applied_ranges=applied_ranges,
                )

        return frame_map
