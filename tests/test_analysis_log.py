import json
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest
import yaml

from face_mosaic.analysis_logger import AnalysisLogger, format_timestamp
from face_mosaic.config import AppConfig
from face_mosaic.detector import FaceDetection
from face_mosaic.pipeline import ProcessingPipeline
from face_mosaic.tracker import FaceTracker
from face_mosaic.vehicle_detector import VehicleDetection


@pytest.fixture
def short_video_path(tmp_path):
    """Create a 15-frame 30fps test video with a realistic textured skin-colored face patch."""
    video_path = tmp_path / "sample_trace.mp4"
    fps = 30
    width, height = 320, 240
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video_path), fourcc, fps, (width, height))

    rng = np.random.default_rng(42)
    for i in range(15):
        frame = np.full((height, width, 3), 90, dtype=np.uint8)
        # Draw textured skin-tone gradient region so skin & illustration filters pass
        x1, y1, x2, y2 = 100 + i * 2, 60, 180 + i * 2, 140
        patch_h, patch_w = y2 - y1, x2 - x1
        grad_x = np.linspace(-25, 25, patch_w, dtype=np.float32)[None, :]
        grad_y = np.linspace(-20, 20, patch_h, dtype=np.float32)[:, None]
        noise = rng.normal(0, 8, (patch_h, patch_w, 3)).astype(np.float32)
        base = np.zeros((patch_h, patch_w, 3), dtype=np.float32)
        base[:, :, 0] = 130 + grad_x * 0.4 + grad_y * 0.3
        base[:, :, 1] = 160 + grad_x * 0.5 + grad_y * 0.4
        base[:, :, 2] = 205 + grad_x * 0.6 + grad_y * 0.5
        patch = np.clip(base + noise, 0, 255).astype(np.uint8)
        frame[y1:y2, x1:x2] = patch
        writer.write(frame)

    writer.release()
    return video_path


def test_analysis_log_config_defaults_and_yaml(tmp_path):
    cfg = AppConfig()
    assert cfg.analysis_log.enabled is False
    assert cfg.analysis_log.output_dir == ""
    assert cfg.analysis_log.near_miss_min_conf == pytest.approx(0.25)
    assert cfg.analysis_log.log_frames_without_events is False

    # Default YAML must also keep analysis_log disabled
    default_cfg = AppConfig.load()
    assert default_cfg.analysis_log.enabled is False

    custom_yaml = tmp_path / "custom.yaml"
    custom_yaml.write_text(
        yaml.dump({
            "analysis_log": {
                "enabled": True,
                "output_dir": str(tmp_path / "traces"),
                "near_miss_min_conf": 0.20,
                "log_frames_without_events": True,
            }
        }),
        encoding="utf-8",
    )
    loaded = AppConfig.load(str(custom_yaml))
    assert loaded.analysis_log.enabled is True
    assert loaded.analysis_log.output_dir == str(tmp_path / "traces")
    assert loaded.analysis_log.near_miss_min_conf == pytest.approx(0.20)
    assert loaded.analysis_log.log_frames_without_events is True


def test_format_timestamp():
    assert format_timestamp(0, 30.0) == "00:00.000"
    assert format_timestamp(45, 30.0) == "00:01.500"
    assert format_timestamp(1830, 30.0) == "01:01.000"


def test_pipeline_default_off_creates_no_analysis_log(short_video_path, tmp_path):
    log_dir = tmp_path / "analysis_off"
    config = AppConfig()
    config.model.name = "scrfd_2.5g_bnkps.onnx"
    config.output.codec = "h264"
    config.output.preset = "ultrafast"
    config.analysis_log.enabled = False
    config.analysis_log.output_dir = str(log_dir)

    pipeline = ProcessingPipeline(config)
    mock_det = MagicMock()
    mock_det.active_provider = "CPU"
    mock_det.input_size = (640, 640)
    mock_det.detect.return_value = []
    pipeline.detector = mock_det

    out_file = tmp_path / "out_off.mp4"
    res = pipeline.process_video(str(short_video_path), output_path=str(out_file), resume=False)

    assert res["status"] == "success"
    assert "analysis_log" not in res
    assert not log_dir.exists()


def test_pipeline_analysis_log_enabled_full_trace(short_video_path, tmp_path):
    log_dir = tmp_path / "analysis_on"
    config = AppConfig()
    config.model.name = "scrfd_2.5g_bnkps.onnx"
    config.model.conf_threshold = 0.50
    config.model.min_face_size = 20
    config.tracking.padding_backward = 2
    config.tracking.padding_forward = 3
    config.output.codec = "h264"
    config.output.preset = "ultrafast"
    config.analysis_log.enabled = True
    config.analysis_log.output_dir = str(log_dir)
    config.analysis_log.near_miss_min_conf = 0.25

    pipeline = ProcessingPipeline(config)
    mock_det = MagicMock()
    mock_det.active_provider = "CPU"
    mock_det.input_size = (640, 640)

    call_idx = {"n": 0}

    def fake_detect(frame, orig_shape=None, min_conf_override=None):
        f = call_idx["n"]
        call_idx["n"] += 1
        # Frames 2, 3, 5, 6: valid face (frame 4 missing -> interpolated!)
        # Frame 3: also include a near-miss candidate and a too-small face
        dets = []
        if f in (2, 3, 5, 6):
            x1 = 100 + f * 2
            lm = np.array([
                [x1 + 25, 85],
                [x1 + 55, 85],
                [x1 + 40, 100],
                [x1 + 28, 120],
                [x1 + 52, 120],
            ], dtype=np.float32)
            dets.append(FaceDetection(bbox=np.array([x1, 60, x1 + 80, 140], dtype=np.float32), score=0.88, landmarks=lm))
        if f == 3:
            dets.append(FaceDetection(bbox=np.array([10, 10, 50, 50], dtype=np.float32), score=0.35))
            dets.append(FaceDetection(bbox=np.array([250, 10, 260, 20], dtype=np.float32), score=0.75))
        return dets

    mock_det.detect.side_effect = fake_detect
    pipeline.detector = mock_det

    out_file = tmp_path / "out_on.mp4"
    res = pipeline.process_video(str(short_video_path), output_path=str(out_file), resume=False)

    assert res["status"] == "success"
    assert "analysis_log" in res
    log_path = Path(res["analysis_log"])
    assert log_path.exists()
    assert log_path.parent == log_dir.resolve()

    data = json.loads(log_path.read_text(encoding="utf-8"))
    assert data["metadata"]["schema_version"] == "1.0"
    assert data["metadata"]["status"] == "success"
    assert data["metadata"]["video"]["actual_total_frames"] == 15
    assert data["metadata"]["config"]["analysis_log"]["enabled"] is True

    summary = data["summary"]
    assert summary["accepted_face_detections"] == 4
    assert summary["near_miss_detections"] == 1
    assert summary["drop_reasons"]["below_conf_threshold"] == 1
    assert summary["drop_reasons"]["min_face_size"] == 1
    assert summary["tracks_total"] == 1
    assert summary["tracks_accepted"] == 1
    assert summary["tracks_rejected"] == 0
    assert summary["interpolated_boxes_total"] == 1
    assert summary["padded_backward_boxes_total"] == 2
    assert summary["padded_forward_boxes_total"] == 3

    assert len(data["tracks"]) == 1
    trk = data["tracks"][0]
    assert trk["track_id"] == 0
    assert trk["start_frame"] == 2
    assert trk["end_frame"] == 6
    assert trk["validity"]["accepted"] is True
    assert trk["validity"]["reject_reason"] is None
    assert trk["validity"]["filters"]["skin_color"]["passed"] is True
    assert len(trk["validity"]["filters"]["skin_color"]["sample_ratios"]) >= 1
    assert trk["validity"]["filters"]["animal"]["passed"] is True
    assert trk["validity"]["filters"]["illustration"]["passed"] is True
    assert trk["applied_ranges"]["interpolated_gaps"] == [[4, 4]]
    assert trk["applied_ranges"]["padding_backward_range"] == [0, 1]
    assert trk["applied_ranges"]["padding_forward_range"] == [7, 9]

    # Verify per-frame tracking events and dropped detections
    frames_by_idx = {entry["f"]: entry for entry in data["frames"]}
    assert 2 in frames_by_idx
    assert len(frames_by_idx[2]["tracking"]["created"]) == 1
    assert 3 in frames_by_idx
    assert len(frames_by_idx[3]["tracking"]["matched"]) == 1
    dropped_reasons_f3 = {d["reason"] for d in frames_by_idx[3]["dropped"]}
    assert dropped_reasons_f3 == {"below_conf_threshold", "min_face_size"}


def test_tracker_analysis_log_records_filter_rejections(tmp_path):
    cfg = AppConfig()
    cfg.filters.exclusion_masks = [[0.0, 0.0, 0.25, 0.25]]

    logger = AnalysisLogger(
        input_path=tmp_path / "in.mp4",
        output_path=tmp_path / "out.mp4",
        width=400,
        height=300,
        fps=30.0,
        estimated_total_frames=5,
        config_snapshot={},
        output_dir=str(tmp_path),
    )

    tracker = FaceTracker(
        iou_threshold=0.25,
        max_missing_frames=5,
        padding_backward=0,
        padding_forward=0,
        filters_config=cfg.filters,
        fps=30.0,
        analysis_logger=logger,
    )

    frame = np.zeros((300, 400, 3), dtype=np.uint8)
    # 1. Track 0 inside exclusion mask [0..100, 0..75]
    frame[10:60, 10:60] = (140, 170, 210)
    # 2. Track 1 pure blue statue -> rejected by skin_color_filter
    frame[100:160, 100:160] = (230, 30, 20)
    # 3. Track 2 skin tone with textured noise, but extreme animal snout landmark aspect -> rejected by animal_filter
    rng = np.random.default_rng(7)
    skin_patch = np.clip(
        np.full((60, 60, 3), (140, 170, 210), dtype=np.float32) + rng.normal(0, 15, (60, 60, 3)),
        0, 255
    ).astype(np.uint8)
    frame[100:160, 200:260] = skin_patch
    # 4. Track 3 completely flat uniform skin fill -> rejected by illustration_filter
    frame[100:160, 300:360] = (140, 170, 210)

    animal_lm = np.array([
        [225, 110],
        [230, 110],  # eye_dist = 5
        [227, 130],
        [225, 150],
        [230, 150],  # face_height = 40 -> aspect = 8.0 > 2.8
    ], dtype=np.float32)

    dets = [
        FaceDetection(bbox=np.array([10, 10, 60, 60], dtype=np.float32), score=0.90),
        FaceDetection(bbox=np.array([100, 100, 160, 160], dtype=np.float32), score=0.85),
        FaceDetection(bbox=np.array([200, 100, 260, 160], dtype=np.float32), score=0.82, landmarks=animal_lm),
        FaceDetection(bbox=np.array([300, 100, 360, 160], dtype=np.float32), score=0.80),
    ]
    tracker.update(0, frame, dets, orig_shape=(300, 400))
    frame_map = tracker.get_frame_bboxes_map(total_frames=5, img_w=400, img_h=300)

    # All 4 tracks should be rejected
    assert all(len(boxes) == 0 for boxes in frame_map.values())

    payload = logger.build_payload(total_frames=5)
    assert payload["summary"]["tracks_total"] == 4
    assert payload["summary"]["tracks_accepted"] == 0
    assert payload["summary"]["tracks_rejected"] == 4

    by_id = {t["track_id"]: t for t in payload["tracks"]}
    assert by_id[0]["validity"]["reject_reason"] == "exclusion_mask"
    assert by_id[0]["validity"]["filters"]["exclusion_mask"]["matched_mask"] == [0.0, 0.0, 0.25, 0.25]

    assert by_id[1]["validity"]["reject_reason"] == "skin_color_filter"
    assert by_id[1]["validity"]["filters"]["skin_color"]["sample_ratios"][0] == pytest.approx(0.0)

    assert by_id[2]["validity"]["reject_reason"] == "animal_filter"
    assert by_id[2]["validity"]["filters"]["animal"]["samples"][0]["aspect"] > 2.8

    assert by_id[3]["validity"]["reject_reason"] == "illustration_filter"
    assert by_id[3]["validity"]["filters"]["illustration"]["samples"][0]["flat_ratio"] >= 0.65


def test_pipeline_plate_mode_analysis_log_vehicle_rejection(short_video_path, tmp_path):
    log_dir = tmp_path / "plate_logs"
    config = AppConfig()
    config.target = "plates"
    config.plate_model.require_vehicle = True
    config.plate_model.min_plate_size = 10
    config.output.codec = "h264"
    config.output.preset = "ultrafast"
    config.analysis_log.enabled = True
    config.analysis_log.output_dir = str(log_dir)

    with patch.object(ProcessingPipeline, "__init__", lambda self, cfg, model_dir=None: None):
        pipeline = ProcessingPipeline(config)
        pipeline.config = config
        pipeline.detector = None

        from face_mosaic.blur import FaceBlurrer
        pipeline.blurrer = FaceBlurrer()

        mock_vehicle = MagicMock()
        mock_vehicle.active_provider = "CPU"
        mock_vehicle.detect.return_value = [
            VehicleDetection(bbox=np.array([50, 100, 200, 230], dtype=np.float32), score=0.92, cls_id=2, label="car")
        ]
        # Accept plate inside vehicle [80, 180, 130, 205], reject plate outside [240, 180, 290, 205]
        mock_vehicle.is_plate_on_vehicle.side_effect = lambda p_bbox, v_boxes, orig_h=None: p_bbox[0] < 200
        pipeline.vehicle_detector = mock_vehicle

        mock_plate = MagicMock()
        mock_plate.active_provider = "CPU"
        mock_plate.input_size = (640, 640)

        def fake_plate_detect(frame, orig_shape=None, min_conf_override=None, rejected_out=None):
            if rejected_out is not None:
                rejected_out.append({
                    "label": "plate",
                    "reason": "plate_upper_half",
                    "bbox": np.array([100, 10, 150, 35], dtype=np.float32),
                    "score": 0.61,
                })
            return [
                FaceDetection(bbox=np.array([80, 180, 130, 205], dtype=np.float32), score=0.85, label="plate"),
                FaceDetection(bbox=np.array([240, 180, 290, 205], dtype=np.float32), score=0.72, label="plate"),
            ]

        mock_plate.detect.side_effect = fake_plate_detect
        pipeline.plate_detector = mock_plate

        out_file = tmp_path / "plate_out.mp4"
        res = pipeline.process_video(str(short_video_path), output_path=str(out_file), resume=False)

    assert res["status"] == "success"
    data = json.loads(Path(res["analysis_log"]).read_text(encoding="utf-8"))
    assert data["summary"]["accepted_plate_detections"] == 15
    assert data["summary"]["vehicle_detections"] == 15
    assert data["summary"]["drop_reasons"]["plate_not_on_vehicle"] == 15
    assert data["summary"]["drop_reasons"]["plate_upper_half"] == 15
    assert data["summary"]["tracks_accepted"] == 1
    assert data["tracks"][0]["label"] == "plate"


def test_gui_analysis_log_checkbox_defaults_off_and_passes_to_config(qapp, tmp_path, monkeypatch):
    from PySide6.QtCore import QSettings
    from face_mosaic.gui.app import MainWindow

    test_ini = str(tmp_path / "gui_analysis_test.ini")
    monkeypatch.setattr(
        "face_mosaic.gui.app.QSettings",
        lambda *args, **kwargs: QSettings(test_ini, QSettings.IniFormat),
    )
    monkeypatch.setattr(MainWindow, "_check_for_updates_ui", lambda self, manual=False: None)

    window = MainWindow()
    assert hasattr(window, "chk_analysis_log")
    assert window.chk_analysis_log.isChecked() is False

    # Enable analysis log and verify config passed to ProcessingWorker
    dummy_video = tmp_path / "v.mp4"
    dummy_video.touch()
    window._add_to_queue([dummy_video])
    window.chk_analysis_log.setChecked(True)

    captured_cfg = {}

    class DummyWorker:
        def __init__(self, cfg, items):
            captured_cfg["cfg"] = cfg
            self.item_updated_signal = MagicMock()
            self.preview_signal = MagicMock()
            self.log_signal = MagicMock()
            self.overall_progress_signal = MagicMock()
            self.finished_signal = MagicMock()

        def isRunning(self):
            return False

        def start(self):
            pass

    monkeypatch.setattr("face_mosaic.gui.app.ProcessingWorker", DummyWorker)
    window._toggle_processing()

    assert "cfg" in captured_cfg
    assert captured_cfg["cfg"].analysis_log.enabled is True
