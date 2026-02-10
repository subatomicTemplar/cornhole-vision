from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np
from numpy.typing import NDArray

from cornhole_cv.geometry.board_model import BoardModel
from cornhole_cv.sim3d.camera import PinholeCamera
from cornhole_cv.sim3d.types import SimResult


def render_frame(
    cam: PinholeCamera,
    board: BoardModel,
    result: SimResult,
    frame_idx: int,
    time_s: float,
    debug_text: bool = True,
) -> NDArray[np.uint8]:
    """Render a single wireframe frame. Returns BGR image."""
    h, w = cam.h, cam.w
    img = np.zeros((h, w, 3), dtype=np.uint8)

    # ---- Board rectangle ----
    corners = np.array(
        [
            [0.0, 0.0, 0.0],
            [board.width_in, 0.0, 0.0],
            [board.width_in, board.length_in, 0.0],
            [0.0, board.length_in, 0.0],
        ],
        dtype=np.float64,
    )
    _draw_polyline(img, cam, corners, color=(0, 255, 0), closed=True)

    # ---- Hole circle ----
    hx, hy = board.hole_center_xy_in
    n_pts = 32
    angles = np.linspace(0, 2 * np.pi, n_pts, endpoint=False)
    r = board.hole_radius_in
    hole_pts = np.column_stack(
        [hx + r * np.cos(angles), hy + r * np.sin(angles), np.zeros(n_pts)]
    )
    _draw_polyline(img, cam, hole_pts, color=(0, 255, 0), closed=True)

    # ---- Trajectory ----
    if result.positions_in.shape[0] > 1:
        # Show trajectory up to current time
        path = result.positions_in[:frame_idx + 1]
        if path.shape[0] >= 2:
            _draw_polyline(img, cam, path, color=(0, 0, 180), closed=False)

    # ---- Bag position ----
    if 0 <= frame_idx < result.positions_in.shape[0]:
        bag_pos = result.positions_in[frame_idx : frame_idx + 1]
        pixels, visible = cam.project(bag_pos)
        if visible[0]:
            pt = (int(round(pixels[0, 0])), int(round(pixels[0, 1])))
            cv2.circle(img, pt, 6, (0, 0, 255), -1)

    # ---- Debug text ----
    if debug_text:
        phase = ""
        if 0 <= frame_idx < len(result.phase):
            phase = result.phase[frame_idx]
        lines = [
            f"t={time_s:.3f}s  frame={frame_idx}",
            f"phase={phase}  terminal={result.terminal_state}",
        ]
        if 0 <= frame_idx < result.positions_in.shape[0]:
            p = result.positions_in[frame_idx]
            lines.append(f"pos=({p[0]:.1f}, {p[1]:.1f}, {p[2]:.1f})")
        for i, line in enumerate(lines):
            cv2.putText(
                img,
                line,
                (10, 20 + i * 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

    return img


def _draw_polyline(
    img: NDArray[np.uint8],
    cam: PinholeCamera,
    points: NDArray[np.float64],
    color: Tuple[int, int, int],
    closed: bool,
) -> None:
    """Project 3D points and draw as a polyline on the image."""
    if points.shape[0] < 2:
        return
    pixels, visible = cam.project(points)
    if not np.any(visible):
        return
    # Draw segments between consecutive visible pairs
    n = points.shape[0]
    pts_list = []
    for i in range(n):
        idx = i
        if closed:
            next_idx = (i + 1) % n
        else:
            next_idx = i + 1
            if next_idx >= n:
                break
        if visible[idx] and visible[next_idx]:
            if len(pts_list) == 0 or pts_list[-1] != (
                int(round(pixels[idx, 0])),
                int(round(pixels[idx, 1])),
            ):
                pts_list.append(
                    (int(round(pixels[idx, 0])), int(round(pixels[idx, 1])))
                )
            pts_list.append(
                (int(round(pixels[next_idx, 0])), int(round(pixels[next_idx, 1])))
            )
    if len(pts_list) >= 2:
        pts_arr = np.array(pts_list, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(img, [pts_arr], isClosed=closed, color=color, thickness=1)
