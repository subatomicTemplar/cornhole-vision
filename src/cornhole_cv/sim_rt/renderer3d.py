from __future__ import annotations

import math
from typing import TYPE_CHECKING

import cv2
import numpy as np

from cornhole_cv.geometry.board_model import BoardModel
from cornhole_cv.sim_rt.camera import PinholeCamera
from cornhole_cv.sim_rt.geometry3d import (
    euler_to_rotation,
    make_bag_mesh,
    make_bag_wireframe,
    make_board_wireframe,
    make_room_wireframe,
    transform_vertices,
)
from cornhole_cv.sim_rt.renderer import _draw_sidebar, content_bottom
from cornhole_cv.sim_rt.types import (
    BagEntity,
    BagParams,
    BagState,
    Render3DParams,
    RenderParams,
    RoomParams,
    SoftBagConfig,
    TeamConfig,
)

if TYPE_CHECKING:
    from cornhole_cv.sim_rt.interactive import ParamDef

# Colors (BGR)
COLOR_ROOM = (100, 100, 100)
COLOR_BOARD_3D = (130, 190, 220)
COLOR_HOLE_3D = (80, 180, 255)
COLOR_BAG_3D = (50, 50, 220)
COLOR_TRAIL_3D = (100, 100, 180)
COLOR_BG_3D = (30, 30, 30)
COLOR_LABEL = (200, 200, 200)
COLOR_GRID_BORDER = (80, 80, 80)
COLOR_FILL_PARTICLE = (60, 180, 255)  # orange-yellow in BGR
COLOR_SIDE_LABEL = (255, 255, 255)

CAMERA_LABELS = ["Cam 0 (NW)", "Cam 1 (NE)", "Cam 2 (SE)", "Cam 3 (SW)"]


class Scene3D:
    """Holds static 3D wireframes and coordinate mapping."""

    def __init__(
        self,
        board: BoardModel,
        bag: BagParams,
        room: RoomParams,
        soft_bag_cfg: SoftBagConfig | None = None,
    ) -> None:
        self.board = board
        self.bag = bag
        self.room = room
        self.soft_bag_cfg = soft_bag_cfg

        # Board offset: center board at (board_center_x, board_center_y)
        self._board_offset_x = room.board_center_x_in - board.width_in / 2
        self._board_offset_y = room.board_center_y_in - board.length_in / 2
        self._board_yaw_rad = math.radians(room.board_yaw_deg)

        # Build static wireframes in world coords
        # Room
        self.room_verts, self.room_edges = make_room_wireframe(
            room.width_in, room.depth_in, room.ceiling_in,
        )

        # Board (built in local, then transformed to world)
        hx, hy = board.hole_center_xy_in
        board_verts_local, self.board_edges = make_board_wireframe(
            board.width_in, board.length_in, room.board_thickness_in,
            hx, hy, board.hole_radius_in,
            front_height=board.front_height_in,
            back_height=board.back_height_in,
        )
        self.board_verts = self._board_to_world_verts(board_verts_local)

        # Bag template — subdivided mesh for soft-body, simple wireframe otherwise
        self.side1_center_local: np.ndarray | None = None
        self.side2_center_local: np.ndarray | None = None

        if soft_bag_cfg is not None:
            dims = soft_bag_cfg.dims
            mesh = soft_bag_cfg.mesh
            verts, edges, s1c, s2c = make_bag_mesh(
                dims.length_in, dims.width_in, dims.thickness_in,
                mesh.side1_polys, mesh.side2_polys, mesh.other_polys,
            )
            self.bag_template_verts = verts
            self.bag_template_edges = edges
            self.side1_center_local = s1c
            self.side2_center_local = s2c
        else:
            self.bag_template_verts, self.bag_template_edges = make_bag_wireframe(
                bag.width_in, bag.height_in, bag.thickness_in,
            )

    def _board_to_world_verts(self, verts_local: np.ndarray) -> np.ndarray:
        """Transform board-local vertices to world coordinates."""
        t = np.array([self._board_offset_x, self._board_offset_y, 0.0])
        result = verts_local + t
        if abs(self._board_yaw_rad) > 1e-9:
            cx = self.room.board_center_x_in
            cy = self.room.board_center_y_in
            c, s = math.cos(self._board_yaw_rad), math.sin(self._board_yaw_rad)
            x = result[:, 0] - cx
            y = result[:, 1] - cy
            result[:, 0] = c * x - s * y + cx
            result[:, 1] = s * x + c * y + cy
        return result

    def board_local_to_world_point(
        self, x: float, y: float, z: float,
    ) -> np.ndarray:
        """Convert a single board-local point to world coords."""
        wx = x + self._board_offset_x
        wy = y + self._board_offset_y
        wz = z
        if abs(self._board_yaw_rad) > 1e-9:
            cx = self.room.board_center_x_in
            cy = self.room.board_center_y_in
            c, s = math.cos(self._board_yaw_rad), math.sin(self._board_yaw_rad)
            dx, dy = wx - cx, wy - cy
            wx = c * dx - s * dy + cx
            wy = s * dx + c * dy + cy
        return np.array([wx, wy, wz])

    def get_bag_wireframe_world(
        self, state: BagState,
    ) -> tuple[np.ndarray, list[tuple[int, int]]]:
        """Bag template rotated by state orientation, translated to world pos."""
        R = euler_to_rotation(state.roll, state.pitch, state.yaw)
        world_pos = self.board_local_to_world_point(state.x, state.y, state.z)
        verts = transform_vertices(self.bag_template_verts, R, world_pos)
        return verts, self.bag_template_edges


def _draw_wireframe(
    img: np.ndarray,
    camera: PinholeCamera,
    verts: np.ndarray,
    edges: list[tuple[int, int]],
    color: tuple[int, int, int],
    thickness: int = 1,
) -> None:
    """Project and draw wireframe edges onto image."""
    segments = camera.project_wireframe(verts, edges)
    for (x1, y1), (x2, y2) in segments:
        cv2.line(img, (x1, y1), (x2, y2), color, thickness)


def _draw_bag_in_view(
    img: np.ndarray,
    camera: PinholeCamera,
    scene: Scene3D,
    state: BagState,
    color: tuple[int, int, int],
    render3d: Render3DParams,
) -> None:
    """Draw a single bag (wireframe + optional fill/labels) into a camera view."""
    w, h = camera.view_width, camera.view_height

    if not state.terminal or state.terminal in ("WOODY", "HOLED"):
        bag_verts, bag_edges = scene.get_bag_wireframe_world(state)
        _draw_wireframe(img, camera, bag_verts, bag_edges,
                        color, max(1, render3d.line_thickness))

    # Fill particles (batch-projected)
    if (render3d.show_fill
            and state.fill_positions is not None
            and scene.soft_bag_cfg is not None):
        R = euler_to_rotation(state.roll, state.pitch, state.yaw)
        world_pos = scene.board_local_to_world_point(state.x, state.y, state.z)
        world_pts = transform_vertices(state.fill_positions, R, world_pos)
        cam_pts = camera._to_cam(world_pts)
        cam_valid = cam_pts[cam_pts[:, 2] >= 1.0]
        if len(cam_valid) > 0:
            proj = (camera.K @ cam_valid.T).T
            px = np.round(proj[:, 0] / proj[:, 2]).astype(int)
            py = np.round(proj[:, 1] / proj[:, 2]).astype(int)
            in_bounds = (px >= 0) & (px < w) & (py >= 0) & (py < h)
            for x_px, y_px in zip(px[in_bounds], py[in_bounds]):
                cv2.circle(img, (int(x_px), int(y_px)), 2, COLOR_FILL_PARTICLE, -1)

    # Side labels ("1" and "2")
    if (scene.side1_center_local is not None
            and scene.side2_center_local is not None
            and (not state.terminal or state.terminal in ("WOODY", "HOLED"))):
        R = euler_to_rotation(state.roll, state.pitch, state.yaw)
        world_pos = scene.board_local_to_world_point(state.x, state.y, state.z)
        V = camera.V
        for label_text, center_local, face_normal_local in [
            ("1", scene.side1_center_local, np.array([0.0, 0.0, 1.0])),
            ("2", scene.side2_center_local, np.array([0.0, 0.0, -1.0])),
        ]:
            world_center = R @ center_local + world_pos
            world_normal = R @ face_normal_local
            cam_normal = V[:3, :3] @ world_normal
            if cam_normal[2] <= 0:
                continue
            cam_pt = camera._to_cam(world_center.reshape(1, 3))[0]
            if cam_pt[2] < 1.0:
                continue
            proj = camera.K @ cam_pt
            px = int(round(proj[0] / proj[2]))
            py = int(round(proj[1] / proj[2]))
            if 0 <= px < w and 0 <= py < h:
                cv2.putText(img, label_text, (px - 5, py + 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_SIDE_LABEL, 1)


def render_camera_view(
    camera: PinholeCamera,
    scene: Scene3D,
    state: BagState,
    trail_3d: list[np.ndarray],
    render3d: Render3DParams,
    settled_bags: list[BagEntity] | None = None,
    active_bag_color: tuple[int, int, int] = COLOR_BAG_3D,
) -> np.ndarray:
    """Render a single camera's view."""
    w, h = camera.view_width, camera.view_height
    img = np.full((h, w, 3), COLOR_BG_3D, dtype=np.uint8)

    # Room wireframe
    if render3d.show_room:
        _draw_wireframe(img, camera, scene.room_verts, scene.room_edges,
                        COLOR_ROOM, render3d.line_thickness)

    # Board wireframe
    _draw_wireframe(img, camera, scene.board_verts, scene.board_edges,
                    COLOR_BOARD_3D, render3d.line_thickness)

    # Draw settled bags
    if settled_bags:
        for entity in settled_bags:
            _draw_bag_in_view(img, camera, scene, entity.state, entity.color_bgr, render3d)

    # Draw active bag
    _draw_bag_in_view(img, camera, scene, state, active_bag_color, render3d)

    # Trail dots (batch-projected)
    if render3d.show_trajectory and trail_3d:
        trail_arr = np.array(trail_3d)
        cam_pts = camera._to_cam(trail_arr)
        visible = cam_pts[:, 2] >= 1.0
        if np.any(visible):
            cam_vis = cam_pts[visible]
            proj = (camera.K @ cam_vis.T).T
            px = np.round(proj[:, 0] / proj[:, 2]).astype(int)
            py = np.round(proj[:, 1] / proj[:, 2]).astype(int)
            in_bounds = (px >= 0) & (px < w) & (py >= 0) & (py < h)
            vis_indices = np.where(visible)[0]
            n_trail = max(len(trail_3d), 1)
            for local_k, (x_px, y_px) in enumerate(zip(px[in_bounds], py[in_bounds])):
                orig_k = vis_indices[np.where(in_bounds)[0][local_k]]
                alpha = max(0.3, orig_k / n_trail)
                color = tuple(int(c * alpha) for c in COLOR_TRAIL_3D)
                cv2.circle(img, (int(x_px), int(y_px)), 2, color, -1)

    return img


def _draw_team_legend(
    img: np.ndarray,
    teams: list[TeamConfig],
    active_team_idx: int,
    settled_bags: list[BagEntity],
    x: int,
    y: int,
    throws_in_round: list[int] | None = None,
    bags_per_team: int = 4,
) -> None:
    """Draw a small team legend on the frame."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    for i, team in enumerate(teams):
        ty = y + i * 18
        # Count settled bags for this team
        count = sum(1 for b in settled_bags if b.team_id == i and b.settled)
        marker = ">" if i == active_team_idx else " "
        cv2.rectangle(img, (x, ty - 1), (x + 10, ty + 9), team.color_bgr, -1)
        if throws_in_round is not None and i < len(throws_in_round):
            throws = throws_in_round[i]
            label = f"{marker} {team.name} ({count}) {throws}/{bags_per_team}"
        else:
            label = f"{marker} {team.name} ({count})"
        cv2.putText(img, label, (x + 14, ty + 9), font, 0.35, COLOR_LABEL, 1)

    # Show ROUND OVER if all throws used
    if throws_in_round is not None and all(t >= bags_per_team for t in throws_in_round):
        ry = y + len(teams) * 18 + 4
        cv2.putText(img, "ROUND OVER - C to clear", (x, ry + 9),
                    font, 0.35, (80, 80, 255), 1)


def render_frame_3d(
    state: BagState,
    trail_3d: list[np.ndarray],
    cameras: list[PinholeCamera],
    scene: Scene3D,
    render3d: Render3DParams,
    frame_idx: int,
    debug: bool,
    is_idle: bool = False,
    editable_params: list[ParamDef] | None = None,
    param_values: list[float] | None = None,
    param_idx: int = 0,
    editing: bool = False,
    edit_idx: int = -1,
    edit_buffer: str = "",
    sidebar_layout: list[dict] | None = None,
    settled_bags: list[BagEntity] | None = None,
    teams: list[TeamConfig] | None = None,
    active_team_idx: int = 0,
    active_bag_color: tuple[int, int, int] = COLOR_BAG_3D,
    throws_in_round: list[int] | None = None,
    # Per-team sidebar params (when set, uses two-sidebar layout)
    editable_params_a: list[ParamDef] | None = None,
    param_values_a: list[float] | None = None,
    sidebar_layout_a: list[dict] | None = None,
    param_idx_a: int = 0,
    scroll_offset_a: int = 0,
    editable_params_b: list[ParamDef] | None = None,
    param_values_b: list[float] | None = None,
    sidebar_layout_b: list[dict] | None = None,
    param_idx_b: int = 0,
    scroll_offset_b: int = 0,
    active_sidebar: int = 0,
) -> np.ndarray:
    """Render full frame: 2x2 camera grid + sidebar(s).

    When editable_params_a and editable_params_b are provided, uses two-sidebar
    layout: Team A on left, camera grid in middle, Team B on right.
    Otherwise falls back to single right-side sidebar.
    """
    grid_w = render3d.grid_width
    grid_h = render3d.grid_height
    sidebar_w = render3d.sidebar_width

    two_sidebars = (editable_params_a is not None and editable_params_b is not None)

    if two_sidebars:
        # Two sidebars: left (0..sidebar_w), grid (sidebar_w..grid_w-sidebar_w), right
        view_area_w = grid_w - 2 * sidebar_w
        grid_ox = sidebar_w  # camera grid x-offset
    else:
        view_area_w = grid_w - sidebar_w
        grid_ox = 0

    cell_w = view_area_w // 2
    cell_h = grid_h // 2

    img = np.full((grid_h, grid_w, 3), COLOR_BG_3D, dtype=np.uint8)

    # Render 4 camera views into the grid area
    positions = [
        (grid_ox, 0),
        (grid_ox + cell_w, 0),
        (grid_ox, cell_h),
        (grid_ox + cell_w, cell_h),
    ]
    for idx, (cam, (ox, oy)) in enumerate(zip(cameras, positions)):
        view = render_camera_view(
            cam, scene, state, trail_3d, render3d,
            settled_bags=settled_bags,
            active_bag_color=active_bag_color,
        )
        view_resized = cv2.resize(view, (cell_w, cell_h))
        img[oy:oy + cell_h, ox:ox + cell_w] = view_resized

        label = CAMERA_LABELS[idx] if idx < len(CAMERA_LABELS) else f"Cam {idx}"
        cv2.putText(img, label, (ox + 8, oy + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLOR_LABEL, 1)

    # Grid border lines
    cv2.line(img, (grid_ox + cell_w, 0), (grid_ox + cell_w, grid_h), COLOR_GRID_BORDER, 1)
    cv2.line(img, (grid_ox, cell_h), (grid_ox + view_area_w, cell_h), COLOR_GRID_BORDER, 1)
    # Vertical borders at grid edges
    cv2.line(img, (grid_ox, 0), (grid_ox, grid_h), COLOR_GRID_BORDER, 1)
    cv2.line(img, (grid_ox + view_area_w, 0), (grid_ox + view_area_w, grid_h), COLOR_GRID_BORDER, 1)

    # Team legend (bottom-left of viewport area)
    if teams:
        legend_h = len(teams) * 18
        if throws_in_round is not None and all(t >= 4 for t in throws_in_round):
            legend_h += 22  # extra line for ROUND OVER
        _draw_team_legend(
            img, teams, active_team_idx,
            settled_bags or [], grid_ox + 8, grid_h - 10 - legend_h,
            throws_in_round=throws_in_round,
        )

    if two_sidebars:
        compat_render = RenderParams(
            width=grid_w,
            height=grid_h,
            debug_text=debug,
            sidebar_width=sidebar_w,
        )
        # Draw Team A sidebar (LEFT, x=0)
        _draw_sidebar(
            img, state, compat_render, frame_idx, debug, is_idle,
            editable_params_a, param_values_a, param_idx_a,
            editing, edit_idx, edit_buffer, sidebar_layout_a,
            sidebar_x=0,
            scroll_offset=scroll_offset_a,
            is_active_sidebar=(active_sidebar == 0),
        )
        # Draw Team B sidebar (RIGHT, x=grid_w-sidebar_w)
        _draw_sidebar(
            img, state, compat_render, frame_idx, debug, is_idle,
            editable_params_b, param_values_b, param_idx_b,
            editing, edit_idx, edit_buffer, sidebar_layout_b,
            sidebar_x=grid_w - sidebar_w,
            scroll_offset=scroll_offset_b,
            is_active_sidebar=(active_sidebar == 1),
        )
    elif editable_params is not None and param_values is not None and sidebar_layout is not None:
        # Single sidebar fallback (right side)
        compat_render = RenderParams(
            width=grid_w,
            height=grid_h,
            debug_text=debug,
            sidebar_width=sidebar_w,
        )
        _draw_sidebar(
            img, state, compat_render, frame_idx, debug, is_idle,
            editable_params, param_values, param_idx,
            editing, edit_idx, edit_buffer, sidebar_layout,
        )

    return img
