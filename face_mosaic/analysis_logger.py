"""
Structured analysis trace logger for auto-mosaic algorithm debugging and improvement.

Disabled by default (zero overhead when off). When enabled, records a per-video JSON
trace capturing:
  - Video metadata & active configuration parameters
  - Per-frame detections (accepted, near-miss below conf threshold, size/geometry/vehicle rejected)
  - Online tracker matching scores, velocity predictions, new track creations, and retirements
  - Track-level filter evaluation details & raw scores (exclusion mask, skin, animal, illustration, static photo)
  - Interpolation gaps & forward/backward padding ranges applied in Pass 2
  - Compact summary statistics for rapid diagnosis of false negatives, false positives, and tracking breaks
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional
import json
import numpy as np


SCHEMA_VERSION = "1.0"


def _to_builtin(obj: Any) -> Any:
    """Recursively convert numpy types and Path objects into JSON-serializable Python builtins."""
    if isinstance(obj, dict):
        return {str(k): _to_builtin(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_builtin(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [_to_builtin(v) for v in obj.tolist()]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        if np.isnan(val) or np.isinf(val):
            return None
        return round(val, 4)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj


def _round_bbox(bbox: Any) -> List[float]:
    arr = bbox.tolist() if hasattr(bbox, "tolist") else list(bbox)
    return [round(float(c), 1) for c in arr[:4]]


def format_timestamp(frame_idx: int, fps: float) -> str:
    """Format frame index into MM:SS.mmm string for easy comparison with video playback."""
    if fps <= 0:
        return "00:00.000"
    total_sec = max(0.0, frame_idx / fps)
    mins = int(total_sec // 60)
    secs = total_sec - (mins * 60)
    return f"{mins:02d}:{secs:06.3f}"


class AnalysisLogger:
    """Collects Pass 1 detection, tracking, and filtering decisions for a single video."""

    def __init__(
        self,
        input_path: Path,
        output_path: Path,
        width: int,
        height: int,
        fps: float,
        estimated_total_frames: int,
        config_snapshot: Dict[str, Any],
        active_provider: str = "",
        log_frames_without_events: bool = False,
        output_dir: str = "",
    ):
        self.input_path = Path(input_path).resolve()
        self.output_path = Path(output_path).resolve()
        self.width = int(width)
        self.height = int(height)
        self.fps = float(fps) if fps and fps > 0 else 30.0
        self.estimated_total_frames = int(estimated_total_frames or 0)
        self.log_frames_without_events = bool(log_frames_without_events)
        self.output_dir = output_dir

        self.created_at = datetime.now().isoformat(timespec="seconds")
        self.metadata: Dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "created_at": self.created_at,
            "input_file": self.input_path.name,
            "input_path": str(self.input_path),
            "output_file": self.output_path.name,
            "output_path": str(self.output_path),
            "video": {
                "width": self.width,
                "height": self.height,
                "fps": round(self.fps, 3),
                "estimated_total_frames": self.estimated_total_frames,
            },
            "active_provider": active_provider,
            "config": _to_builtin(config_snapshot),
        }

        self._frames: Dict[int, Dict[str, Any]] = {}
        self._track_retire_reasons: Dict[int, str] = {}
        self._tracks: List[Dict[str, Any]] = []

        # Running counters for summary
        self._counts: Dict[str, int] = {
            "accepted_face_detections": 0,
            "accepted_plate_detections": 0,
            "near_miss_detections": 0,
            "dropped_detections": 0,
            "vehicle_detections": 0,
            "tracks_total": 0,
            "tracks_accepted": 0,
            "tracks_rejected": 0,
            "interpolated_boxes_total": 0,
            "padded_backward_boxes_total": 0,
            "padded_forward_boxes_total": 0,
        }
        self._drop_reasons: Dict[str, int] = {}
        self._reject_reasons: Dict[str, int] = {}

    def _get_or_create_frame(self, frame_idx: int) -> Dict[str, Any]:
        entry = self._frames.get(frame_idx)
        if entry is None:
            entry = {
                "f": int(frame_idx),
                "t": round(frame_idx / self.fps, 3),
                "ts": format_timestamp(frame_idx, self.fps),
                "detections": [],
                "dropped": [],
                "vehicles": [],
                "tracking": {
                    "matched": [],
                    "created": [],
                    "retired": [],
                },
            }
            self._frames[frame_idx] = entry
        return entry

    def log_frame_detections(
        self,
        frame_idx: int,
        accepted_dets: List[Any],
        dropped_dets: Optional[List[Dict[str, Any]]] = None,
        vehicles: Optional[List[Any]] = None,
    ) -> None:
        """Record accepted detections, rejected/near-miss candidates, and vehicle detections for a frame."""
        dropped_dets = dropped_dets or []
        vehicles = vehicles or []

        has_event = bool(accepted_dets or dropped_dets or vehicles)
        if not has_event and not self.log_frames_without_events:
            return

        entry = self._get_or_create_frame(frame_idx)

        for idx, d in enumerate(accepted_dets):
            lbl = getattr(d, "label", "face")
            if lbl == "plate":
                self._counts["accepted_plate_detections"] += 1
            else:
                self._counts["accepted_face_detections"] += 1
            entry["detections"].append({
                "det_idx": idx,
                "label": lbl,
                "bbox": _round_bbox(d.bbox),
                "w": round(float(d.width), 1),
                "h": round(float(d.height), 1),
                "score": round(float(d.score), 4),
                "has_landmarks": d.landmarks is not None,
            })

        for drop in dropped_dets:
            reason = str(drop.get("reason", "unknown"))
            self._counts["dropped_detections"] += 1
            if reason == "below_conf_threshold":
                self._counts["near_miss_detections"] += 1
            self._drop_reasons[reason] = self._drop_reasons.get(reason, 0) + 1
            rec: Dict[str, Any] = {
                "label": drop.get("label", "face"),
                "reason": reason,
                "score": round(float(drop["score"]), 4) if "score" in drop and drop["score"] is not None else None,
            }
            if "bbox" in drop and drop["bbox"] is not None:
                b = _round_bbox(drop["bbox"])
                rec["bbox"] = b
                rec["w"] = round(b[2] - b[0], 1)
                rec["h"] = round(b[3] - b[1], 1)
            if "detail" in drop and drop["detail"] is not None:
                rec["detail"] = _to_builtin(drop["detail"])
            entry["dropped"].append(rec)

        for v in vehicles:
            self._counts["vehicle_detections"] += 1
            entry["vehicles"].append({
                "label": getattr(v, "label", "vehicle"),
                "bbox": _round_bbox(v.bbox),
                "score": round(float(v.score), 4),
            })

    def log_tracking_step(
        self,
        frame_idx: int,
        matched: List[Dict[str, Any]],
        created: List[Dict[str, Any]],
        retired: List[Dict[str, Any]],
    ) -> None:
        """Record tracklet association, creation, and retirement decisions for a frame."""
        for r in retired:
            tid = int(r["track_id"])
            self._track_retire_reasons[tid] = str(r.get("reason", "unknown"))

        if not (matched or created or retired):
            return

        entry = self._get_or_create_frame(frame_idx)
        entry["tracking"]["matched"].extend(_to_builtin(matched))
        entry["tracking"]["created"].extend(_to_builtin(created))
        entry["tracking"]["retired"].extend(_to_builtin(retired))

    def log_track_evaluation(
        self,
        track_id: int,
        label: str,
        detected_frames: List[int],
        scores: List[float],
        bboxes: List[np.ndarray],
        is_out_of_frame: bool,
        accepted: bool,
        reject_reason: Optional[str],
        filter_details: Dict[str, Any],
        applied_ranges: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Record track-level evaluation decision, raw filter metrics, and final applied ranges."""
        self._counts["tracks_total"] += 1
        if accepted:
            self._counts["tracks_accepted"] += 1
        else:
            self._counts["tracks_rejected"] += 1
            r_key = reject_reason or "unknown"
            self._reject_reasons[r_key] = self._reject_reasons.get(r_key, 0) + 1

        if applied_ranges:
            self._counts["interpolated_boxes_total"] += int(applied_ranges.get("interpolated_frames_count", 0))
            self._counts["padded_backward_boxes_total"] += int(applied_ranges.get("padding_backward_frames", 0))
            self._counts["padded_forward_boxes_total"] += int(applied_ranges.get("padding_forward_frames", 0))

        min_f = int(detected_frames[0]) if detected_frames else 0
        max_f = int(detected_frames[-1]) if detected_frames else 0

        if bboxes:
            arr = np.array(bboxes, dtype=np.float32)
            avg_box = np.mean(arr, axis=0)
            avg_w = float(np.mean(arr[:, 2] - arr[:, 0]))
            avg_h = float(np.mean(arr[:, 3] - arr[:, 1]))
            avg_cx = float(np.mean((arr[:, 0] + arr[:, 2]) * 0.5))
            avg_cy = float(np.mean((arr[:, 1] + arr[:, 3]) * 0.5))
        else:
            avg_box = np.zeros(4, dtype=np.float32)
            avg_w = avg_h = avg_cx = avg_cy = 0.0

        score_stats = {
            "min": round(float(min(scores)), 4) if scores else 0.0,
            "max": round(float(max(scores)), 4) if scores else 0.0,
            "mean": round(float(np.mean(scores)), 4) if scores else 0.0,
        }

        track_record: Dict[str, Any] = {
            "track_id": int(track_id),
            "label": str(label),
            "start_frame": min_f,
            "end_frame": max_f,
            "start_time_sec": round(min_f / self.fps, 3),
            "end_time_sec": round(max_f / self.fps, 3),
            "start_ts": format_timestamp(min_f, self.fps),
            "end_ts": format_timestamp(max_f, self.fps),
            "num_detections": len(detected_frames),
            "span_frames": (max_f - min_f + 1) if detected_frames else 0,
            "score_stats": score_stats,
            "avg_bbox": _round_bbox(avg_box),
            "avg_size": {"w": round(avg_w, 1), "h": round(avg_h, 1)},
            "avg_center_norm": [
                round(avg_cx / self.width, 4) if self.width > 0 else 0.0,
                round(avg_cy / self.height, 4) if self.height > 0 else 0.0,
            ],
            "is_out_of_frame": bool(is_out_of_frame),
            "retire_reason": self._track_retire_reasons.get(int(track_id), "video_end"),
            "validity": {
                "accepted": bool(accepted),
                "reject_reason": reject_reason,
                "filters": _to_builtin(filter_details),
            },
        }
        if applied_ranges is not None:
            track_record["applied_ranges"] = _to_builtin(applied_ranges)

        self._tracks.append(track_record)

    def resolve_log_path(self) -> Path:
        """Determine destination file path for this video's analysis trace JSON."""
        if self.output_dir:
            base_dir = Path(self.output_dir).resolve()
        else:
            base_dir = Path(__file__).resolve().parent.parent / "logs" / "analysis"
        base_dir.mkdir(parents=True, exist_ok=True)

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_stem = "".join(c if (c.isalnum() or c in "._- ") else "_" for c in self.input_path.stem).strip() or "video"
        candidate = base_dir / f"{safe_stem}_{stamp}_analysis.json"
        counter = 1
        while candidate.exists():
            candidate = base_dir / f"{safe_stem}_{stamp}_{counter}_analysis.json"
            counter += 1
        return candidate

    def build_payload(
        self,
        total_frames: int,
        status: str = "success",
        elapsed_seconds: Optional[float] = None,
        processing_fps: Optional[float] = None,
        active_encoder: Optional[str] = None,
        tracker_effective_params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Assemble the full JSON payload."""
        meta = dict(self.metadata)
        meta["video"] = dict(self.metadata["video"])
        meta["video"]["actual_total_frames"] = int(total_frames)
        meta["video"]["duration_sec"] = round(total_frames / self.fps, 3) if self.fps > 0 else 0.0
        meta["status"] = status
        if elapsed_seconds is not None:
            meta["elapsed_seconds"] = round(float(elapsed_seconds), 3)
        if processing_fps is not None:
            meta["processing_fps"] = round(float(processing_fps), 2)
        if active_encoder is not None:
            meta["active_encoder"] = active_encoder
        if tracker_effective_params is not None:
            meta["tracker_effective_params"] = _to_builtin(tracker_effective_params)

        # Compact per-frame entries (omit empty sub-lists to keep files small and readable)
        ordered_frames: List[Dict[str, Any]] = []
        for f_idx in sorted(self._frames.keys()):
            raw = self._frames[f_idx]
            compact: Dict[str, Any] = {
                "f": raw["f"],
                "t": raw["t"],
                "ts": raw["ts"],
            }
            if raw["detections"]:
                compact["detections"] = raw["detections"]
            if raw["dropped"]:
                compact["dropped"] = raw["dropped"]
            if raw["vehicles"]:
                compact["vehicles"] = raw["vehicles"]
            trk = {}
            if raw["tracking"]["matched"]:
                trk["matched"] = raw["tracking"]["matched"]
            if raw["tracking"]["created"]:
                trk["created"] = raw["tracking"]["created"]
            if raw["tracking"]["retired"]:
                trk["retired"] = raw["tracking"]["retired"]
            if trk:
                compact["tracking"] = trk
            ordered_frames.append(compact)

        summary = {
            **self._counts,
            "logged_frames_count": len(ordered_frames),
            "drop_reasons": dict(sorted(self._drop_reasons.items())),
            "reject_reasons": dict(sorted(self._reject_reasons.items())),
        }

        return {
            "metadata": _to_builtin(meta),
            "summary": _to_builtin(summary),
            "tracks": _to_builtin(self._tracks),
            "frames": _to_builtin(ordered_frames),
        }

    def save(
        self,
        total_frames: int,
        status: str = "success",
        elapsed_seconds: Optional[float] = None,
        processing_fps: Optional[float] = None,
        active_encoder: Optional[str] = None,
        tracker_effective_params: Optional[Dict[str, Any]] = None,
    ) -> Path:
        """Write analysis trace JSON to disk and return the saved file path."""
        payload = self.build_payload(
            total_frames=total_frames,
            status=status,
            elapsed_seconds=elapsed_seconds,
            processing_fps=processing_fps,
            active_encoder=active_encoder,
            tracker_effective_params=tracker_effective_params,
        )
        log_path = self.resolve_log_path()
        with open(log_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        return log_path
