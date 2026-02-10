"""Unit tests for ROI-based detection filtering."""

from __future__ import annotations

import numpy as np
import pytest

from cornhole_cv.app.run import filter_detections_by_roi
from cornhole_cv.calibration.types import BoardCalibration
from cornhole_cv.detection.types import Detection
from cornhole_cv.geometry.homography import Homography


def test_filter_detections_by_roi_all_inside():
    """All detections inside board polygon should be kept."""
    # Square board polygon: 100x100 at origin
    board_polygon = [(0.0, 0.0), (100.0, 0.0), (100.0, 100.0), (0.0, 100.0)]

    # Create detections with centroids inside the polygon
    dets = [
        Detection(x=10.0, y=10.0, w=5.0, h=5.0, score=0.9, cls="bag"),  # centroid: (12.5, 12.5)
        Detection(x=50.0, y=50.0, w=10.0, h=10.0, score=0.8, cls="bag"),  # centroid: (55, 55)
        Detection(x=80.0, y=80.0, w=8.0, h=8.0, score=0.7, cls="bag"),  # centroid: (84, 84)
    ]

    filtered = filter_detections_by_roi(dets, board_polygon, margin_px=0.0)
    assert len(filtered) == 3


def test_filter_detections_by_roi_all_outside():
    """All detections outside board polygon should be filtered out."""
    # Square board polygon: 100x100 at origin
    board_polygon = [(0.0, 0.0), (100.0, 0.0), (100.0, 100.0), (0.0, 100.0)]

    # Create detections with centroids outside the polygon
    dets = [
        Detection(x=-20.0, y=50.0, w=5.0, h=5.0, score=0.9, cls="bag"),  # centroid: (-17.5, 52.5)
        Detection(x=110.0, y=50.0, w=10.0, h=10.0, score=0.8, cls="bag"),  # centroid: (115, 55)
        Detection(x=50.0, y=110.0, w=8.0, h=8.0, score=0.7, cls="bag"),  # centroid: (54, 114)
    ]

    filtered = filter_detections_by_roi(dets, board_polygon, margin_px=0.0)
    assert len(filtered) == 0


def test_filter_detections_by_roi_mixed():
    """Mixed detections: some inside, some outside."""
    # Square board polygon: 100x100 at origin
    board_polygon = [(0.0, 0.0), (100.0, 0.0), (100.0, 100.0), (0.0, 100.0)]

    dets = [
        Detection(x=10.0, y=10.0, w=5.0, h=5.0, score=0.9, cls="bag"),  # inside
        Detection(x=-20.0, y=50.0, w=5.0, h=5.0, score=0.8, cls="bag"),  # outside
        Detection(x=50.0, y=50.0, w=10.0, h=10.0, score=0.7, cls="bag"),  # inside
        Detection(x=110.0, y=50.0, w=10.0, h=10.0, score=0.6, cls="bag"),  # outside
    ]

    filtered = filter_detections_by_roi(dets, board_polygon, margin_px=0.0)
    assert len(filtered) == 2
    assert filtered[0].score == 0.9
    assert filtered[1].score == 0.7


def test_filter_detections_by_roi_with_margin():
    """Margin should expand the ROI to include near-edge detections."""
    # Square board polygon: 100x100 at origin
    board_polygon = [(0.0, 0.0), (100.0, 0.0), (100.0, 100.0), (0.0, 100.0)]

    # Detection just outside the polygon (centroid at -2, 50)
    dets = [
        Detection(x=-4.0, y=48.0, w=4.0, h=4.0, score=0.9, cls="bag"),  # centroid: (-2, 50)
    ]

    # Without margin: should be filtered out
    filtered_no_margin = filter_detections_by_roi(dets, board_polygon, margin_px=0.0)
    assert len(filtered_no_margin) == 0

    # With 5px margin: should be kept (distance is 2px, within 5px margin)
    filtered_with_margin = filter_detections_by_roi(dets, board_polygon, margin_px=5.0)
    assert len(filtered_with_margin) == 1


def test_filter_detections_by_roi_empty_input():
    """Empty detection list should return empty list."""
    board_polygon = [(0.0, 0.0), (100.0, 0.0), (100.0, 100.0), (0.0, 100.0)]
    filtered = filter_detections_by_roi([], board_polygon, margin_px=0.0)
    assert len(filtered) == 0


def test_filter_detections_by_roi_empty_polygon():
    """Empty polygon should return all detections unchanged."""
    dets = [
        Detection(x=10.0, y=10.0, w=5.0, h=5.0, score=0.9, cls="bag"),
        Detection(x=50.0, y=50.0, w=10.0, h=10.0, score=0.8, cls="bag"),
    ]
    filtered = filter_detections_by_roi(dets, [], margin_px=0.0)
    assert len(filtered) == 2


def test_board_calibration_polygon_is_list_attribute():
    """Verify BoardCalibration.board_polygon_px is a list attribute, not a method.

    This test ensures the runtime ROI filtering path correctly accesses board_polygon_px
    as an attribute rather than calling it as a method.
    """
    # Create a minimal BoardCalibration object
    corners_px = [(0.0, 0.0), (100.0, 0.0), (100.0, 100.0), (0.0, 100.0)]
    H = np.eye(3, dtype=np.float32)  # Identity homography for testing
    H_inv = np.eye(3, dtype=np.float32)
    homography = Homography(H=H, H_inv=H_inv)
    board_polygon_px = [(10.0, 10.0), (90.0, 10.0), (90.0, 90.0), (10.0, 90.0)]

    calibration = BoardCalibration(
        corners_px=corners_px,
        homography=homography,
        board_polygon_px=board_polygon_px,
    )

    # Verify board_polygon_px is an attribute (list), not callable
    assert isinstance(calibration.board_polygon_px, list)
    assert not callable(calibration.board_polygon_px)

    # Verify it can be used directly with filter_detections_by_roi
    dets = [
        Detection(x=20.0, y=20.0, w=5.0, h=5.0, score=0.9, cls="bag"),  # inside
        Detection(x=0.0, y=0.0, w=5.0, h=5.0, score=0.8, cls="bag"),  # outside
    ]

    # This should work without calling board_polygon_px()
    filtered = filter_detections_by_roi(dets, calibration.board_polygon_px, margin_px=0.0)
    assert len(filtered) == 1
    assert filtered[0].score == 0.9
