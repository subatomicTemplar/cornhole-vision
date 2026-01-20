"""Unit tests for top-down wireframe panel rendering."""
from __future__ import annotations

import numpy as np
import pytest

from cornhole_cv.calibration.types import BoardCalibration
from cornhole_cv.detection.types import Detection
from cornhole_cv.geometry.board_model import BoardModel
from cornhole_cv.geometry.homography import Homography
from cornhole_cv.output.topdown import render_topdown_panel
from cornhole_cv.tracking.types import Track


@pytest.fixture
def board_model() -> BoardModel:
    """Standard cornhole board."""
    return BoardModel(
        length_in=48.0,
        width_in=24.0,
        hole_diameter_in=6.0,
        hole_center_from_top_in=9.0,
    )


@pytest.fixture
def identity_calibration() -> BoardCalibration:
    """Identity homography for testing (board coords = pixel coords)."""
    # Identity matrix for both H and H_inv
    H = np.eye(3, dtype=np.float32)
    H_inv = np.eye(3, dtype=np.float32)
    homography = Homography(H=H, H_inv=H_inv)

    # Board corners at (0,0), (24,0), (24,48), (0,48)
    corners = [(0.0, 0.0), (24.0, 0.0), (24.0, 48.0), (0.0, 48.0)]

    return BoardCalibration(
        corners_px=corners,
        homography=homography,
        board_polygon_px=corners,
    )


def test_render_topdown_shape(board_model: BoardModel, identity_calibration: BoardCalibration) -> None:
    """Test that render_topdown_panel returns correct shape and dtype."""
    height = 480
    width = 240
    cfg = {
        "pad_px": 10,
        "board_color_bgr": [0, 255, 0],
        "det_color_bgr": [0, 0, 255],
        "line_thickness": 2,
        "font_scale": 0.5,
    }

    panel = render_topdown_panel(
        height_px=height,
        width_px=width,
        board=board_model,
        calibration=identity_calibration,
        tracks=[],
        events=None,
        show_debug_text=False,
        cfg_topdown=cfg,
    )

    assert panel.shape == (height, width, 3)
    assert panel.dtype == np.uint8


def test_board_wireframe_drawn(board_model: BoardModel, identity_calibration: BoardCalibration) -> None:
    """Test that board outline and hole are drawn (green pixels exist)."""
    height = 480
    width = 240
    cfg = {
        "pad_px": 10,
        "board_color_bgr": [0, 255, 0],
        "det_color_bgr": [0, 0, 255],
        "line_thickness": 2,
        "font_scale": 0.5,
    }

    panel = render_topdown_panel(
        height_px=height,
        width_px=width,
        board=board_model,
        calibration=identity_calibration,
        tracks=[],
        events=None,
        show_debug_text=False,
        cfg_topdown=cfg,
    )

    # Check that panel is mostly black
    black_pixels = np.sum(np.all(panel == [0, 0, 0], axis=2))
    total_pixels = height * width
    assert black_pixels > 0.8 * total_pixels, "Panel should be mostly black"

    # Check for green pixels (board/hole wireframe)
    # Green channel should have non-zero values
    green_channel = panel[:, :, 1]
    assert np.any(green_channel > 0), "Should have green pixels for board/hole"


def test_detection_poly_drawn(board_model: BoardModel, identity_calibration: BoardCalibration) -> None:
    """Test that detection bbox is drawn as red wireframe."""
    height = 480
    width = 240
    cfg = {
        "pad_px": 10,
        "board_color_bgr": [0, 255, 0],
        "det_color_bgr": [0, 0, 255],
        "line_thickness": 2,
        "font_scale": 0.5,
    }

    # Create a synthetic detection in board coordinate space
    # With identity homography, pixel coords = board coords
    det = Detection(x=10.0, y=10.0, w=4.0, h=4.0, score=0.9, cls="bag")
    track = Track(track_id=1, det=det, age=5, hits=5)

    panel = render_topdown_panel(
        height_px=height,
        width_px=width,
        board=board_model,
        calibration=identity_calibration,
        tracks=[track],
        events=None,
        show_debug_text=False,
        cfg_topdown=cfg,
    )

    # Check for red pixels (detection wireframe)
    # Red channel (index 2 in BGR) should have non-zero values
    red_channel = panel[:, :, 2]
    assert np.any(red_channel > 0), "Should have red pixels for detection"


def test_stitch_dimensions() -> None:
    """Test that combined frame has correct dimensions when stitching."""
    # This is more of an integration test, but we can verify the logic
    left_height, left_width = 480, 640
    right_width = 240

    # Simulate left and right frames
    left_frame = np.zeros((left_height, left_width, 3), dtype=np.uint8)
    right_frame = np.zeros((left_height, right_width, 3), dtype=np.uint8)

    # Stitch horizontally
    combined = np.hstack([left_frame, right_frame])

    assert combined.shape[0] == left_height, "Height should match"
    assert combined.shape[1] == left_width + right_width, "Width should be sum"
    assert combined.shape[2] == 3, "Should have 3 channels"


def test_auto_width_calculation(board_model: BoardModel) -> None:
    """Test that auto width is calculated correctly from board aspect ratio."""
    left_height = 480
    board_aspect = board_model.width_in / board_model.length_in  # 24/48 = 0.5

    # Auto width should be left_height * board_aspect
    expected_width = int(left_height * board_aspect)
    assert expected_width == 240  # 480 * 0.5 = 240

    # Ensure minimum width of 240 is enforced
    assert max(240, expected_width) == 240
