from __future__ import annotations

import numpy as np

from cornhole_cv.sim_rt.geometry3d import (
    clip_edge_near,
    intrinsic_from_fov,
    look_at,
)
from cornhole_cv.sim_rt.types import CameraParams


class PinholeCamera:
    """Pinhole camera with precomputed view + intrinsic matrices."""

    def __init__(
        self,
        params: CameraParams,
        view_width: int,
        view_height: int,
    ) -> None:
        self.params = params
        self.view_width = view_width
        self.view_height = view_height

        eye = np.array([params.pos_x, params.pos_y, params.pos_z])
        target = np.array([params.look_x, params.look_y, params.look_z])
        self.V = look_at(eye, target)
        self.K = intrinsic_from_fov(params.fov_deg, view_width, view_height)

    def _to_cam(self, pts_world: np.ndarray) -> np.ndarray:
        """(N,3) world → (N,3) camera space."""
        N = pts_world.shape[0]
        ones = np.ones((N, 1), dtype=np.float64)
        pts_h = np.hstack([pts_world, ones])
        cam = (self.V @ pts_h.T).T
        return cam[:, :3]

    def project_wireframe(
        self,
        verts: np.ndarray,
        edges: list[tuple[int, int]],
        near: float = 1.0,
    ) -> list[tuple[tuple[int, int], tuple[int, int]]]:
        """Project wireframe edges into pixel-space line segments.

        Returns list of ((x1,y1), (x2,y2)) for visible, clipped edges.
        """
        cam_pts = self._to_cam(verts)
        segments: list[tuple[tuple[int, int], tuple[int, int]]] = []

        for i, j in edges:
            p1_cam, p2_cam = cam_pts[i], cam_pts[j]
            c1, c2, visible = clip_edge_near(p1_cam, p2_cam, near)
            if not visible:
                continue

            # Project clipped endpoints
            for pt_cam, result in [(c1, []), (c2, [])]:
                proj = self.K @ pt_cam
                if abs(proj[2]) < 1e-12:
                    visible = False
                    break
                px = proj[0] / proj[2]
                py = proj[1] / proj[2]
                result.append((int(round(px)), int(round(py))))

            if not visible:
                continue

            # Unpack from the loop — project both
            proj1 = self.K @ c1
            proj2 = self.K @ c2
            px1 = int(round(proj1[0] / proj1[2]))
            py1 = int(round(proj1[1] / proj1[2]))
            px2 = int(round(proj2[0] / proj2[2]))
            py2 = int(round(proj2[1] / proj2[2]))
            segments.append(((px1, py1), (px2, py2)))

        return segments


def make_corner_cameras(
    room_w: float,
    room_d: float,
    room_ceil: float,
    look_at_target: tuple[float, float, float],
    fov_deg: float,
    view_w: int,
    view_h: int,
) -> list[PinholeCamera]:
    """Create 4 cameras at room corners, all looking at the target."""
    h = 0.95 * room_ceil
    corners = [
        (0.0, 0.0, h),
        (room_w, 0.0, h),
        (room_w, room_d, h),
        (0.0, room_d, h),
    ]
    cameras = []
    lx, ly, lz = look_at_target
    for cx, cy, cz in corners:
        params = CameraParams(
            fov_deg=fov_deg,
            pos_x=cx, pos_y=cy, pos_z=cz,
            look_x=lx, look_y=ly, look_z=lz,
        )
        cameras.append(PinholeCamera(params, view_w, view_h))
    return cameras
