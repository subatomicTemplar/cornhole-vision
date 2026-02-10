from __future__ import annotations

import numpy as np

from cornhole_cv.calibration.types import BoardCalibration
from cornhole_cv.detection.types import Detection
from cornhole_cv.events.engine import EventEngine
from cornhole_cv.events.models import BagTerminalState
from cornhole_cv.geometry.board_model import BoardModel
from cornhole_cv.geometry.homography import Homography
from cornhole_cv.tracking.types import Track


def _make_identity_homography() -> Homography:
    """Create identity homography for testing (image coords == board coords)."""
    H = np.eye(3, dtype=np.float32)
    H_inv = np.eye(3, dtype=np.float32)
    return Homography(H=H, H_inv=H_inv)


def _make_calibration() -> BoardCalibration:
    """Create test calibration with identity homography."""
    corners = [(0.0, 0.0), (24.0, 0.0), (24.0, 48.0), (0.0, 48.0)]
    return BoardCalibration(
        corners_px=corners,
        homography=_make_identity_homography(),
        board_polygon_px=corners,
    )


def _make_track(track_id: int, x: float, y: float) -> Track:
    """Create a test track at board position (x, y).

    With identity homography, board coords == image coords.
    """
    det = Detection(x=x - 2, y=y - 2, w=4, h=4, score=0.9)
    return Track(track_id=track_id, det=det)


def test_woody_rest_detection() -> None:
    """Test WOODY terminal state: bag at rest on board."""
    board = BoardModel()
    cfg = {
        "fps": 30.0,
        "history_frames": 30,
        "rest_speed_in_s": 6.0,
        "rest_frames": 15,
        "hole_disappear_frames": 8,
        "off_board_frames": 10,
        "min_hole_observations": 3,
        "max_gap_frames": 15,  # Must be >= hole_disappear_frames
    }
    engine = EventEngine(board=board, cfg=cfg)
    calibration = _make_calibration()

    # Place bag at rest on board (not in hole)
    # Hole is at (12, 9), so place at (5, 20) which is safely on board
    track_id = 1
    x, y = 5.0, 20.0

    # Simulate bag at rest for 20 frames (more than rest_frames=15)
    events_all = []
    for frame in range(1, 21):
        tracks = [_make_track(track_id, x, y)]
        events = engine.update(frame, tracks, calibration)
        events_all.extend(events)

    # Should emit exactly one WOODY event after rest_frames
    woody_events = [e for e in events_all if e.state == BagTerminalState.WOODY]
    assert len(woody_events) == 1

    event = woody_events[0]
    assert event.track_id == track_id
    assert event.state == BagTerminalState.WOODY
    assert event.score_hint == 1
    assert event.confidence > 0.7
    assert "rest" in event.reason.lower()
    assert "velocity_in_s" in event.evidence
    assert event.evidence["velocity_in_s"] < cfg["rest_speed_in_s"]


def test_holed_disappearance() -> None:
    """Test HOLED terminal state: bag enters hole then disappears."""
    board = BoardModel()
    cfg = {
        "fps": 30.0,
        "history_frames": 30,
        "rest_speed_in_s": 6.0,
        "rest_frames": 15,
        "hole_disappear_frames": 8,
        "off_board_frames": 10,
        "min_hole_observations": 3,
        "max_gap_frames": 15,  # Must be >= hole_disappear_frames
    }
    engine = EventEngine(board=board, cfg=cfg)
    calibration = _make_calibration()

    # Hole is at (12, 9) with radius 3
    # Move bag toward hole, then make it disappear
    track_id = 2
    hx, hy = board.hole_center_xy_in  # (12, 9)

    # Frames 1-5: bag moving toward hole
    for frame in range(1, 6):
        x = 10.0 + frame * 0.4
        y = 8.0 + frame * 0.2
        tracks = [_make_track(track_id, x, y)]
        events = engine.update(frame, tracks, calibration)
        assert len(events) == 0  # No terminal events yet

    # Frames 6-10: bag in hole region (at hole center)
    for frame in range(6, 11):
        tracks = [_make_track(track_id, hx, hy)]
        events = engine.update(frame, tracks, calibration)
        assert len(events) == 0  # No terminal events yet

    # Frames 11-20: bag disappeared (no tracks)
    events_all = []
    for frame in range(11, 21):
        tracks = []
        events = engine.update(frame, tracks, calibration)
        events_all.extend(events)

    # Should emit exactly one HOLED event after hole_disappear_frames
    holed_events = [e for e in events_all if e.state == BagTerminalState.HOLED]
    assert len(holed_events) == 1

    event = holed_events[0]
    assert event.track_id == track_id
    assert event.state == BagTerminalState.HOLED
    assert event.score_hint == 3
    assert event.confidence > 0.7
    assert "hole" in event.reason.lower()
    assert "hole_observations" in event.evidence
    assert event.evidence["hole_observations"] >= cfg["min_hole_observations"]


def test_off_board_exit() -> None:
    """Test OFF terminal state: bag leaves board."""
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

    # Board is 24x48, so place bag at (10, 10) and move it off board
    track_id = 3

    # Frames 1-5: bag on board
    for frame in range(1, 6):
        tracks = [_make_track(track_id, 10.0, 10.0)]
        events = engine.update(frame, tracks, calibration)
        assert len(events) == 0

    # Frames 6-20: bag off board (x=-5 is outside 0-24)
    events_all = []
    for frame in range(6, 21):
        tracks = [_make_track(track_id, -5.0, 10.0)]
        events = engine.update(frame, tracks, calibration)
        events_all.extend(events)

    # Should emit exactly one OFF event after off_board_frames
    off_events = [e for e in events_all if e.state == BagTerminalState.OFF]
    assert len(off_events) == 1

    event = off_events[0]
    assert event.track_id == track_id
    assert event.state == BagTerminalState.OFF
    assert event.score_hint == 0
    assert "frames_off_board" in event.evidence
    assert event.evidence["frames_off_board"] >= cfg["off_board_frames"]


def test_on_board_disappearance_unknown() -> None:
    """Test UNKNOWN terminal state: bag on board then disappears (not in hole) - ambiguous."""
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

    # Place bag on board away from hole
    track_id = 4

    # Frames 1-10: bag on board at (5, 30)
    for frame in range(1, 11):
        tracks = [_make_track(track_id, 5.0, 30.0)]
        events = engine.update(frame, tracks, calibration)
        assert len(events) == 0

    # Frames 11-20: bag disappeared
    events_all = []
    for frame in range(11, 21):
        tracks = []
        events = engine.update(frame, tracks, calibration)
        events_all.extend(events)

    # Should emit exactly one UNKNOWN event (conservative: ambiguous disappearance)
    unknown_events = [e for e in events_all if e.state == BagTerminalState.UNKNOWN]
    assert len(unknown_events) == 1

    event = unknown_events[0]
    assert event.track_id == track_id
    assert event.state == BagTerminalState.UNKNOWN
    assert event.score_hint == 0
    assert "ambiguous" in event.reason.lower() or "disappeared" in event.reason.lower()


def test_holed_with_long_gap() -> None:
    """Test HOLED terminal state: sufficient hole observations with long disappearance gap.

    With sufficient in-hole evidence (>= min_hole_observations), bag is classified as
    HOLED regardless of gap duration, prioritizing scoring accuracy over excessive caution.
    """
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

    # Bag appears in hole with sufficient observations, then disappears for long duration
    track_id = 5
    hx, hy = board.hole_center_xy_in

    # Frames 1-5: bag in hole (5 observations >= min_hole_observations=3)
    for frame in range(1, 6):
        tracks = [_make_track(track_id, hx, hy)]
        events = engine.update(frame, tracks, calibration)
        assert len(events) == 0

    # Frames 6-30: bag disappeared for 25 frames (exceeds max_gap_frames=15)
    events_all = []
    for frame in range(6, 31):
        tracks = []
        events = engine.update(frame, tracks, calibration)
        events_all.extend(events)

    # Should emit exactly one HOLED event (sufficient observations trumps long gap)
    holed_events = [e for e in events_all if e.state == BagTerminalState.HOLED]
    assert len(holed_events) == 1

    event = holed_events[0]
    assert event.track_id == track_id
    assert event.state == BagTerminalState.HOLED
    assert event.score_hint == 3
    assert event.confidence > 0.7
    assert "hole" in event.reason.lower() or "observations" in event.reason.lower()
    assert "hole_observations" in event.evidence
    assert event.evidence["hole_observations"] >= cfg["min_hole_observations"]


def test_unknown_insufficient_hole_observations() -> None:
    """Test UNKNOWN terminal state: insufficient hole observations before disappearance."""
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

    # Bag appears in hole briefly (< min_hole_observations), then disappears
    track_id = 6
    hx, hy = board.hole_center_xy_in

    # Frames 1-2: bag in hole (2 observations < min_hole_observations=3)
    for frame in range(1, 3):
        tracks = [_make_track(track_id, hx, hy)]
        events = engine.update(frame, tracks, calibration)
        assert len(events) == 0

    # Frames 3-15: bag disappeared for 13 frames
    events_all = []
    for frame in range(3, 16):
        tracks = []
        events = engine.update(frame, tracks, calibration)
        events_all.extend(events)

    # Should emit exactly one UNKNOWN event (insufficient observations)
    unknown_events = [e for e in events_all if e.state == BagTerminalState.UNKNOWN]
    assert len(unknown_events) == 1

    event = unknown_events[0]
    assert event.track_id == track_id
    assert event.state == BagTerminalState.UNKNOWN
    assert event.score_hint == 0
    assert event.confidence < 0.5
    assert "insufficient" in event.reason.lower() or "hole_observations" in event.evidence
    assert event.evidence["hole_observations"] < cfg["min_hole_observations"]


def test_no_duplicate_terminal_events() -> None:
    """Test that each track emits at most one terminal event."""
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

    track_id = 6

    # Frames 1-30: bag at rest (should emit WOODY once)
    events_all = []
    for frame in range(1, 31):
        tracks = [_make_track(track_id, 5.0, 20.0)]
        events = engine.update(frame, tracks, calibration)
        events_all.extend(events)

    # Should have exactly one event for this track
    track_events = [e for e in events_all if e.track_id == track_id]
    assert len(track_events) == 1
    assert track_events[0].state == BagTerminalState.WOODY


def test_moving_bag_no_premature_rest() -> None:
    """Test that moving bag does not trigger WOODY."""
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

    track_id = 7

    # Simulate bag sliding across board (moving faster than rest_speed_in_s)
    events_all = []
    for frame in range(1, 21):
        x = 5.0 + frame * 0.5  # Moving 0.5 inches/frame = 15 in/s at 30fps
        y = 20.0
        tracks = [_make_track(track_id, x, y)]
        events = engine.update(frame, tracks, calibration)
        events_all.extend(events)

    # Should not emit WOODY (bag is moving too fast)
    woody_events = [e for e in events_all if e.state == BagTerminalState.WOODY]
    assert len(woody_events) == 0


def test_holed_regression_gap_within_bounds() -> None:
    """Regression test: HOLED requires gap >= hole_disappear_frames AND <= max_gap_frames."""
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

    hx, hy = board.hole_center_xy_in
    track_id = 10

    # Frames 1-5: bag in hole
    for frame in range(1, 6):
        tracks = [_make_track(track_id, hx, hy)]
        events = engine.update(frame, tracks, calibration)
        assert len(events) == 0

    # Frames 6-20: disappeared for exactly 15 frames (at the boundary)
    events_all = []
    for frame in range(6, 21):
        tracks = []
        events = engine.update(frame, tracks, calibration)
        events_all.extend(events)

    # Should emit HOLED (gap = 15, which is >= 8 and <= 15)
    holed_events = [e for e in events_all if e.state == BagTerminalState.HOLED]
    assert len(holed_events) == 1
    assert holed_events[0].track_id == track_id


def test_fps_affects_velocity() -> None:
    """Test that changing FPS changes velocity computation and rest detection."""
    board = BoardModel()
    cfg_30fps = {
        "fps": 30.0,
        "history_frames": 30,
        "rest_speed_in_s": 6.0,
        "rest_frames": 15,
        "hole_disappear_frames": 8,
        "off_board_frames": 10,
        "min_hole_observations": 3,
        "max_gap_frames": 15,
    }
    cfg_60fps = cfg_30fps.copy()
    cfg_60fps["fps"] = 60.0

    calibration = _make_calibration()

    # Test at 30 FPS: bag moving 0.15 inches/frame = 4.5 in/s < 6.0 in/s (should rest)
    engine_30 = EventEngine(board=board, cfg=cfg_30fps)
    track_id = 20
    events_all_30 = []
    for frame in range(1, 25):
        x = 5.0 + frame * 0.15
        y = 20.0
        tracks = [_make_track(track_id, x, y)]
        events = engine_30.update(frame, tracks, calibration)
        events_all_30.extend(events)

    woody_30 = [e for e in events_all_30 if e.state == BagTerminalState.WOODY]
    assert len(woody_30) == 1  # Should emit WOODY

    # Test at 60 FPS: same 0.15 inches/frame = 9.0 in/s > 6.0 in/s (should NOT rest)
    engine_60 = EventEngine(board=board, cfg=cfg_60fps)
    track_id = 21
    events_all_60 = []
    for frame in range(1, 25):
        x = 5.0 + frame * 0.15
        y = 20.0
        tracks = [_make_track(track_id, x, y)]
        events = engine_60.update(frame, tracks, calibration)
        events_all_60.extend(events)

    woody_60 = [e for e in events_all_60 if e.state == BagTerminalState.WOODY]
    assert len(woody_60) == 0  # Should NOT emit WOODY (moving too fast for 60fps)


def test_config_validation_max_gap_frames() -> None:
    """Test that EventEngine validates max_gap_frames >= hole_disappear_frames."""
    board = BoardModel()
    cfg_invalid = {
        "fps": 30.0,
        "history_frames": 30,
        "rest_speed_in_s": 6.0,
        "rest_frames": 15,
        "hole_disappear_frames": 8,
        "off_board_frames": 10,
        "min_hole_observations": 3,
        "max_gap_frames": 5,  # Invalid: < hole_disappear_frames
    }

    try:
        EventEngine(board=board, cfg=cfg_invalid)
        assert False, "Expected ValueError"
    except ValueError as e:
        assert "max_gap_frames" in str(e)
        assert "hole_disappear_frames" in str(e)
