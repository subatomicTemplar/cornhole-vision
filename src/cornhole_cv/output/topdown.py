"""Top-down wireframe panel renderer for board visualization."""
from __future__ import annotations

from typing import Any, Optional

import cv2
import numpy as np

from cornhole_cv.calibration.types import BoardCalibration
from cornhole_cv.events.models import BagEvent
from cornhole_cv.geometry.board_model import BoardModel
from cornhole_cv.tracking.types import Track


def render_topdown_panel(
    height_px: int,
    width_px: int,
    board: BoardModel,
    calibration: BoardCalibration,
    tracks: list[Track],
    events: Optional[list[BagEvent]],
    show_debug_text: bool,
    cfg_topdown: dict[str, Any],
) -> np.ndarray:
    """Render a top-down wireframe view of the board and detections.

    Args:
        height_px: Height of the panel in pixels
        width_px: Width of the panel in pixels
        board: Board model with physical dimensions
        calibration: Calibration with homography for px->board transforms
        tracks: List of tracks to render
        events: Optional list of recent events for debug text
        show_debug_text: Whether to show debug text
        cfg_topdown: Config dict with colors, padding, line thickness, etc.

    Returns:
        Black background image (H, W, 3) with green board/hole and red detections
    """
    # Create black background
    panel = np.zeros((height_px, width_px, 3), dtype=np.uint8)

    # Extract config
    pad_px = cfg_topdown.get("pad_px", 10)
    board_color = tuple(cfg_topdown.get("board_color_bgr", [0, 255, 0]))
    det_color = tuple(cfg_topdown.get("det_color_bgr", [0, 0, 255]))
    thickness = cfg_topdown.get("line_thickness", 2)
    font_scale = cfg_topdown.get("font_scale", 0.5)

    # Compute scale to fit board in panel with padding
    # Board dimensions in inches
    board_w_in = board.width_in
    board_h_in = board.length_in

    # Available space after padding
    avail_w = width_px - 2 * pad_px
    avail_h = height_px - 2 * pad_px

    # Scale to fit board (uniform scaling)
    scale_x = avail_w / board_w_in if board_w_in > 0 else 1.0
    scale_y = avail_h / board_h_in if board_h_in > 0 else 1.0
    scale = min(scale_x, scale_y)

    # Center the board in the available space
    board_w_px = board_w_in * scale
    board_h_px = board_h_in * scale
    offset_x = pad_px + (avail_w - board_w_px) / 2.0
    offset_y = pad_px + (avail_h - board_h_px) / 2.0

    def board_to_panel(x_in: float, y_in: float) -> tuple[int, int]:
        """Convert board coordinates (inches) to panel pixel coordinates."""
        px = int(offset_x + x_in * scale)
        py = int(offset_y + y_in * scale)
        return px, py

    # Draw board rectangle (outline)
    board_corners = [
        board_to_panel(0, 0),  # Top-left
        board_to_panel(board_w_in, 0),  # Top-right
        board_to_panel(board_w_in, board_h_in),  # Bottom-right
        board_to_panel(0, board_h_in),  # Bottom-left
    ]
    pts = np.array(board_corners, dtype=np.int32).reshape((-1, 1, 2))
    cv2.polylines(panel, [pts], isClosed=True, color=board_color, thickness=thickness)

    # Draw hole circle
    hx, hy = board.hole_center_xy_in
    hole_center_px = board_to_panel(hx, hy)
    hole_radius_px = int(board.hole_radius_in * scale)
    cv2.circle(panel, hole_center_px, hole_radius_px, board_color, thickness)

    # Build event lookup for debug text
    event_map = {}
    if events:
        for ev in events:
            event_map[ev.track_id] = ev

    # Draw detections/tracks
    for track in tracks:
        # Get bbox corners in pixel space
        x1, y1, x2, y2 = track.xyxy
        bbox_corners_px = [
            (x1, y1),  # Top-left
            (x2, y1),  # Top-right
            (x2, y2),  # Bottom-right
            (x1, y2),  # Bottom-left
        ]

        # Project each corner to board coordinates (inches)
        bbox_corners_board = []
        for px, py in bbox_corners_px:
            try:
                bx, by = calibration.homography.image_to_board((px, py))
                bbox_corners_board.append((bx, by))
            except Exception:
                # If projection fails, skip this corner
                bbox_corners_board.append((0, 0))

        # Map board coordinates to panel pixels
        bbox_corners_panel = [board_to_panel(bx, by) for bx, by in bbox_corners_board]

        # Draw closed polyline for detection wireframe
        poly_pts = np.array(bbox_corners_panel, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(panel, [poly_pts], isClosed=True, color=det_color, thickness=thickness)

        # Debug text: track ID and terminal state (if available and enabled)
        if show_debug_text and track.track_id in event_map:
            ev = event_map[track.track_id]
            # Position text near the centroid of the bbox in panel space
            centroid_board_x = sum(bx for bx, _ in bbox_corners_board) / 4.0
            centroid_board_y = sum(by for _, by in bbox_corners_board) / 4.0
            text_pos = board_to_panel(centroid_board_x, centroid_board_y)

            # Draw track ID and state
            text = f"#{track.track_id} {ev.state.value[:3]}"  # e.g., "#1 LAN"
            cv2.putText(
                panel,
                text,
                (text_pos[0] + 5, text_pos[1] - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                det_color,
                1,
            )

            # Optional: show confidence
            conf_text = f"{ev.confidence:.2f}"
            cv2.putText(
                panel,
                conf_text,
                (text_pos[0] + 5, text_pos[1] + 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale * 0.8,
                det_color,
                1,
            )

    return panel
