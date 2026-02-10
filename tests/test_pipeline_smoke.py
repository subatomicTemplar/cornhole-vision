from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from cornhole_cv.calibration.types import BoardCalibration
from cornhole_cv.detection.types import Detection
from cornhole_cv.events.engine import EventEngine
from cornhole_cv.events.models import BagEvent, BagTerminalState
from cornhole_cv.geometry.board_model import BoardModel
from cornhole_cv.geometry.homography import Homography
from cornhole_cv.scoring.engine import ScoringEngine
from cornhole_cv.tracking.types import Track


def _make_identity_homography() -> Homography:
    """Create identity homography for testing."""
    H = np.eye(3, dtype=np.float32)
    H_inv = np.eye(3, dtype=np.float32)
    return Homography(H=H, H_inv=H_inv)


def _make_calibration() -> BoardCalibration:
    """Create test calibration."""
    corners = [(0.0, 0.0), (24.0, 0.0), (24.0, 48.0), (0.0, 48.0)]
    return BoardCalibration(
        corners_px=corners,
        homography=_make_identity_homography(),
        board_polygon_px=corners,
    )


def _make_track(track_id: int, x: float, y: float) -> Track:
    """Create a test track."""
    det = Detection(x=x - 2, y=y - 2, w=4, h=4, score=0.9)
    return Track(track_id=track_id, det=det)


def test_pipeline_smoke_no_exceptions() -> None:
    """Smoke test: pipeline runs without exceptions on synthetic data."""
    board = BoardModel()
    cfg_events = {
        "fps": 30.0,
        "history_frames": 30,
        "rest_speed_in_s": 6.0,
        "rest_frames": 15,
        "hole_disappear_frames": 8,
        "off_board_frames": 10,
        "min_hole_observations": 3,
        "max_gap_frames": 15,
    }
    cfg_scoring = {"ruleset": "cancellation"}

    calibration = _make_calibration()
    events_engine = EventEngine(board=board, cfg=cfg_events, fps=30.0)
    scoring_engine = ScoringEngine(cfg=cfg_scoring)

    # Simulate a simple scenario: two bags, one rests, one goes in hole
    all_events = []

    # Bag 1: lands and rests
    for frame in range(1, 25):
        tracks = [_make_track(1, 5.0, 20.0)]
        events = events_engine.update(frame, tracks, calibration)
        all_events.extend(events)
        for ev in events:
            scoring_engine.update([ev])

    # Bag 2: enters hole and disappears
    hx, hy = board.hole_center_xy_in
    for frame in range(25, 35):
        tracks = [_make_track(2, hx, hy)]
        events = events_engine.update(frame, tracks, calibration)
        all_events.extend(events)
        for ev in events:
            scoring_engine.update([ev])

    # Disappear
    for frame in range(35, 50):
        tracks = []
        events = events_engine.update(frame, tracks, calibration)
        all_events.extend(events)
        for ev in events:
            scoring_engine.update([ev])

    # Verify we got terminal events
    assert len(all_events) >= 2
    woody_events = [e for e in all_events if e.state == BagTerminalState.WOODY]
    holed_events = [e for e in all_events if e.state == BagTerminalState.HOLED]
    assert len(woody_events) >= 1
    assert len(holed_events) >= 1


def test_event_json_serialization() -> None:
    """Test that BagEvent can be serialized to JSON for events.jsonl."""
    board = BoardModel()
    cfg = {
        "fps": 30.0,
        "history_frames": 30,
        "rest_speed_in_s": 6.0,
        "rest_frames": 15,
        "hole_disappear_frames": 8,
        "off_board_frames": 10,
        "min_hole_observations": 3,
        "max_gap_frames": 15,
    }
    engine = EventEngine(board=board, cfg=cfg)
    calibration = _make_calibration()

    # Generate a WOODY event
    for frame in range(1, 20):
        tracks = [_make_track(1, 5.0, 20.0)]
        events = engine.update(frame, tracks, calibration)
        if events:
            event = events[0]
            # Test JSON serialization
            event_dict = event.model_dump()
            event_json = json.dumps(event_dict)
            parsed = json.loads(event_json)

            # Verify required fields
            assert "frame_idx" in parsed
            assert "track_id" in parsed
            assert "state" in parsed
            assert "confidence" in parsed
            assert "reason" in parsed
            assert "evidence" in parsed
            assert isinstance(parsed["evidence"], dict)
            break


def test_event_jsonl_file_write() -> None:
    """Test writing events to JSONL file (as done in run.py)."""
    board = BoardModel()
    cfg = {
        "fps": 30.0,
        "history_frames": 30,
        "rest_speed_in_s": 6.0,
        "rest_frames": 15,
        "hole_disappear_frames": 8,
        "off_board_frames": 10,
        "min_hole_observations": 3,
        "max_gap_frames": 15,
    }
    engine = EventEngine(board=board, cfg=cfg)
    calibration = _make_calibration()

    with TemporaryDirectory() as tmpdir:
        events_path = Path(tmpdir) / "events.jsonl"

        with events_path.open("w", encoding="utf-8") as f:
            # Generate and write events
            for frame in range(1, 20):
                tracks = [_make_track(1, 5.0, 20.0)]
                events = engine.update(frame, tracks, calibration)
                for ev in events:
                    f.write(json.dumps(ev.model_dump()) + "\n")

        # Read back and verify
        assert events_path.exists()
        with events_path.open("r", encoding="utf-8") as f:
            lines = f.readlines()
            assert len(lines) >= 1
            for line in lines:
                event_data = json.loads(line)
                assert "state" in event_data
                assert "reason" in event_data
                assert "evidence" in event_data
