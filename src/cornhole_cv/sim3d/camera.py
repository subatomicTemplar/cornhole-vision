from __future__ import annotations

import math
from typing import Tuple

import numpy as np
from numpy.typing import NDArray

from cornhole_cv.sim3d.types import CameraParams


class PinholeCamera:
    """Virtual pinhole camera with look-at and perspective projection."""

    def __init__(self, params: CameraParams) -> None:
        self.w = params.image_w
        self.h = params.image_h
        self.focal_px = (self.w / 2.0) / math.tan(math.radians(params.fov_deg) / 2.0)
        self.view = _look_at(
            np.array(params.cam_pos_in, dtype=np.float64),
            np.array(params.look_at_in, dtype=np.float64),
            np.array(params.up_vec, dtype=np.float64),
        )

    def project(
        self, points: NDArray[np.float64]
    ) -> Tuple[NDArray[np.float64], NDArray[np.bool_]]:
        """Project Nx3 world points to Nx2 pixel coords.

        Returns (pixels_Nx2, visible_mask_N).
        """
        n = points.shape[0]
        # Convert to homogeneous
        ones = np.ones((n, 1), dtype=np.float64)
        pts_h = np.hstack([points, ones])  # Nx4
        cam = (self.view @ pts_h.T).T  # Nx4 → camera coords

        cx, cy, cz = cam[:, 0], cam[:, 1], cam[:, 2]

        # Visible = in front of camera (camera looks along -z in its frame)
        visible = cz < 0.0

        # Avoid division by zero for non-visible points
        safe_cz = np.where(visible, cz, -1.0)

        u = self.focal_px * cx / (-safe_cz) + self.w / 2.0
        v = -self.focal_px * cy / (-safe_cz) + self.h / 2.0

        pixels = np.column_stack([u, v])
        return pixels, visible


def _look_at(
    eye: NDArray[np.float64],
    target: NDArray[np.float64],
    up: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Build a 4x4 view matrix (world → camera)."""
    fwd = target - eye
    fwd = fwd / np.linalg.norm(fwd)

    right = np.cross(fwd, up)
    right = right / np.linalg.norm(right)

    cam_up = np.cross(right, fwd)

    R = np.eye(4, dtype=np.float64)
    R[0, :3] = right
    R[1, :3] = cam_up
    R[2, :3] = -fwd

    T = np.eye(4, dtype=np.float64)
    T[:3, 3] = -eye

    return R @ T
