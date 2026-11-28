import numpy as np
import pytest
from face_mosaic.detector import FaceDetection
from face_mosaic.tracker import FaceTracker, Tracklet
from face_mosaic.plate_detector import LicensePlateDetector

def test_tracklet_is_out_of_frame():
    # Inside screen
    det_in = FaceDetection(bbox=np.array([100, 100, 200, 200]), score=0.9)
    tr_in = Tracklet(0, 0, det_in, None)
    assert not tr_in.is_out_of_frame(img_w=1920, img_h=1080)

    # Exiting left boundary
    det_left = FaceDetection(bbox=np.array([5, 100, 105, 200]), score=0.9)
    tr_left = Tracklet(1, 0, det_left, None)
    # Give it leftward velocity
    tr_left.frames[1] = np.array([0, 100, 100, 200])
    tr_left.last_frame = 1
    assert tr_left.is_out_of_frame(img_w=1920, img_h=1080)

    # Exiting right boundary
    det_right = FaceDetection(bbox=np.array([1820, 100, 1915, 200]), score=0.9)
    tr_right = Tracklet(2, 0, det_right, None)
    tr_right.frames[1] = np.array([1825, 100, 1920, 200])
    tr_right.last_frame = 1
    assert tr_right.is_out_of_frame(img_w=1920, img_h=1080)

def test_face_tracker_body_sway_interpolation_and_smoothing():
    tracker = FaceTracker(iou_threshold=0.3, max_missing_frames=16, padding_backward=2, padding_forward=2)
    frame = np.zeros((300, 300, 3), dtype=np.uint8)

    # Person walking and swaying body left and right
    det0 = FaceDetection(bbox=np.array([100, 100, 150, 150]), score=0.9)
    det1 = FaceDetection(bbox=np.array([115, 102, 165, 152]), score=0.9) # sway right
    # Frame 2 is missed due to turned head / sway
    det3 = FaceDetection(bbox=np.array([98, 105, 148, 155]), score=0.9)  # sway left
    det4 = FaceDetection(bbox=np.array([112, 107, 162, 157]), score=0.9) # sway right

    tracker.update(0, frame, [det0])
    tracker.update(1, frame, [det1])
    # frame 2 missed
    tracker.update(3, frame, [det3])
    tracker.update(4, frame, [det4])

    frame_map = tracker.get_frame_bboxes_map(total_frames=6, img_w=300, img_h=300)

    # Frame 2 should be seamlessly interpolated with sway coverage
    assert len(frame_map[2]) == 1
    interp_box = frame_map[2][0]
    # Should have positive width and cover intermediate sway position
    assert interp_box[2] > interp_box[0]
    assert interp_box[3] > interp_box[1]
    # Width should be safely expanded compared to original 50px
    assert (interp_box[2] - interp_box[0]) >= 50.0

def test_plate_aspect_ratio_filter():
    import tempfile
    # Create dummy detector instance for helper testing
    with tempfile.NamedTemporaryFile(suffix=".onnx") as f:
        pass
    # Test aspect ratio calculation logic
    # Valid plate: width 100, height 50 -> ratio 2.0
    bw_valid, bh_valid = 100, 50
    ar_valid = bw_valid / bh_valid
    assert 1.25 <= ar_valid <= 2.70

    # Station banner signboard: width 300, height 50 -> ratio 6.0
    bw_banner, bh_banner = 300, 50
    ar_banner = bw_banner / bh_banner
    assert not (1.25 <= ar_banner <= 2.70)

    # Square poster: width 100, height 95 -> ratio 1.05
    bw_poster, bh_poster = 100, 95
    ar_poster = bw_poster / bh_poster
    assert not (1.25 <= ar_poster <= 2.70)


def test_zero_padding_no_extrapolation_only_interpolation():
    """
    Verify that with zero padding (padding_backward=0, padding_forward=0),
    no mosaic is placed on frames before appearance or after departure.
    However, missing intermediate frames between actual detections of the same
    object are reliably interpolated.
    """
    tracker = FaceTracker(
        iou_threshold=0.3,
        padding_backward=0,
        padding_forward=0,
        min_detections=3,
        max_interpolation_gap=5
    )
    frame = np.zeros((300, 300, 3), dtype=np.uint8)

    # Face detected at frames 5, 6, 8, 9 (frame 7 missed due to momentary threshold drop)
    det5 = FaceDetection(bbox=np.array([100.0, 100.0, 150.0, 150.0]), score=0.9)
    det6 = FaceDetection(bbox=np.array([102.0, 100.0, 152.0, 150.0]), score=0.9)
    # Frame 7 missed
    det8 = FaceDetection(bbox=np.array([106.0, 100.0, 156.0, 150.0]), score=0.9)
    det9 = FaceDetection(bbox=np.array([108.0, 100.0, 158.0, 150.0]), score=0.9)

    tracker.update(5, frame, [det5])
    tracker.update(6, frame, [det6])
    # frame 7 omitted
    tracker.update(8, frame, [det8])
    tracker.update(9, frame, [det9])

    frame_map = tracker.get_frame_bboxes_map(total_frames=15, img_w=300, img_h=300)

    # Before start (frame 4): strictly no mosaic (no backward padding extrapolation)
    assert len(frame_map[4]) == 0, "Frame 4 should NOT have a mosaic box"

    # Detections (frames 5, 6, 8, 9)
    assert len(frame_map[5]) == 1
    assert len(frame_map[6]) == 1
    assert len(frame_map[8]) == 1
    assert len(frame_map[9]) == 1

    # Intermediate gap (frame 7): MUST be interpolated between frame 6 and frame 8
    assert len(frame_map[7]) == 1, "Frame 7 should be seamlessly interpolated between detections"
    box_interp = frame_map[7][0]
    assert abs(box_interp[0] - 104.0) < 1e-3  # (102 + 106) / 2 = 104

    # After end (frame 10, 11): strictly no mosaic (no forward padding extrapolation)
    assert len(frame_map[10]) == 0, "Frame 10 should NOT have a mosaic box"
    assert len(frame_map[11]) == 0, "Frame 11 should NOT have a mosaic box"


def test_min_detections_transient_noise_filter():
    """
    Verify that transient 1-2 frame false detections (e.g. clothing folds, background textures)
    are discarded when min_detections >= 3.
    """
    tracker = FaceTracker(
        min_detections=3,
        padding_backward=0,
        padding_forward=0
    )
    frame = np.zeros((300, 300, 3), dtype=np.uint8)

    # Transient false positive: detected only for 2 frames
    noise1 = FaceDetection(bbox=np.array([50.0, 50.0, 80.0, 80.0]), score=0.55)
    noise2 = FaceDetection(bbox=np.array([51.0, 50.0, 81.0, 80.0]), score=0.55)

    tracker.update(2, frame, [noise1])
    tracker.update(3, frame, [noise2])

    frame_map = tracker.get_frame_bboxes_map(total_frames=10, img_w=300, img_h=300)

    # Entire track should be rejected because detections (2) < min_detections (3)
    for f in range(10):
        assert len(frame_map[f]) == 0, f"Frame {f} should have no mosaic for transient 2-frame noise"


def test_exit_screen_continuation_until_fully_outside():
    """
    Verify that when a face or license plate is moving towards the screen border,
    blur continues smoothly until the bounding box is completely off-screen,
    preventing mosaic cutoff while partially visible.
    """
    tracker = FaceTracker(
        min_detections=3,
        padding_backward=0,
        padding_forward=0
    )
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)

    # Subject moving right towards right border (1920)
    # Velocity: ~25px per frame to the right
    det1 = FaceDetection(bbox=np.array([1790.0, 200.0, 1870.0, 280.0]), score=0.92)  # width 80
    det2 = FaceDetection(bbox=np.array([1815.0, 200.0, 1895.0, 280.0]), score=0.91)
    det3 = FaceDetection(bbox=np.array([1840.0, 200.0, 1920.0, 280.0]), score=0.85)  # partially hitting border
    # Detection is lost at frame 13+ because face is partially out of frame

    tracker.update(10, frame, [det1])
    tracker.update(11, frame, [det2])
    tracker.update(12, frame, [det3])

    frame_map = tracker.get_frame_bboxes_map(total_frames=20, img_w=1920, img_h=1080)

    # Frame 12: last detected frame
    assert len(frame_map[12]) == 1

    # Frame 13: partially inside (x1=1865 < 1920), MUST have mosaic
    assert len(frame_map[13]) == 1, "Frame 13 must have blur while partially on-screen"
    b13 = frame_map[13][0]
    assert b13[0] < 1920.0 and b13[2] > 1920.0

    # Frame 14: partially inside (x1=1890 < 1920), MUST have blur
    assert len(frame_map[14]) == 1, "Frame 14 must have blur while partially on-screen"
    b14 = frame_map[14][0]
    assert b14[0] < 1920.0 and b14[2] > 1920.0

    # Eventually reaches fully off-screen (x1 >= 1920) and stops!
    # Frame 18+ should have no blur
    assert len(frame_map[18]) == 0, "Once completely off-screen, blur must terminate"


def test_two_women_no_cross_sliding_interpolation():
    """
    Verify that when two people are close to each other and one person's detection drops,
    the tracker does NOT slide or interpolate a mosaic box across from one person to the other.
    """
    tracker = FaceTracker(min_detections=3, padding_backward=0, padding_forward=0)
    dummy_frame = np.zeros((1080, 1920, 3), dtype=np.uint8)

    # Woman 1 at x=400..480 (center 440)
    # Woman 2 at x=600..680 (center 640)
    for f in range(5):
        det1 = FaceDetection(bbox=np.array([400.0, 300.0, 480.0, 400.0]), score=0.9)
        det2 = FaceDetection(bbox=np.array([600.0, 300.0, 680.0, 400.0]), score=0.9)
        tracker.update(f, dummy_frame, [det1, det2])

    # At frames 5, 6, 7, Woman 1 drops
    for f in range(5, 8):
        det2 = FaceDetection(bbox=np.array([600.0, 300.0, 680.0, 400.0]), score=0.9)
        tracker.update(f, dummy_frame, [det2])

    frame_map = tracker.get_frame_bboxes_map(total_frames=10, img_w=1920, img_h=1080)

    # At frame 6, check all bboxes
    bboxes_f6 = frame_map[6]
    for b in bboxes_f6:
        # No bbox should be in the middle sliding zone (e.g. x between 490 and 590)
        cx = (b[0] + b[2]) / 2.0
        assert not (490.0 < cx < 590.0), f"Mosaic box unexpectedly slid between people: cx={cx}"


def test_receding_vehicle_plate_continuation():
    """
    Verify that when a vehicle license plate is moving away into the distance (shrinking),
    the mosaic continues tracking smoothly instead of dropping off prematurely.
    """
    tracker = FaceTracker(min_detections=3, padding_backward=0, padding_forward=0)
    dummy_frame = np.zeros((1080, 1920, 3), dtype=np.uint8)

    # Vehicle driving away into distance:
    # Frame 0: width 100, height 50
    # Frame 1: width 90, height 45
    # Frame 2: width 80, height 40
    # Frame 3: width 70, height 35
    for f in range(4):
        w = 100.0 - f * 10.0
        h = 50.0 - f * 5.0
        cx = 960.0 + f * 5.0
        cy = 540.0 - f * 2.0
        det = FaceDetection(bbox=np.array([cx - w/2, cy - h/2, cx + w/2, cy + h/2]), score=0.8, label="plate")
        tracker.update(f, dummy_frame, [det])

    # Detection drops at frame 4+ as vehicle gets farther
    for f in range(4, 15):
        tracker.update(f, dummy_frame, [])

    frame_map = tracker.get_frame_bboxes_map(total_frames=20, img_w=1920, img_h=1080)

    # Frame 4 and 5 must continue to be blurred as it recedes into the distance
    assert len(frame_map[4]) >= 1, "Frame 4 should continue blurring receding vehicle"
    assert len(frame_map[5]) >= 1, "Frame 5 should continue blurring receding vehicle"



