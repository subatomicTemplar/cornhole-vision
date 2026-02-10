from __future__ import annotations

import logging
from dataclasses import replace
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from cornhole_cv.geometry.board_model import BoardModel
from cornhole_cv.sim_rt.camera import make_corner_cameras
from cornhole_cv.sim_rt.physics import simulate, simulate_board_phase, simulate_softbag
from cornhole_cv.sim_rt.renderer import (
    SIDEBAR_KEYS_H,
    SIDEBAR_ROW_H,
    SIDEBAR_SLIDER_H,
    SIDEBAR_STATUS_H,
    SCROLLBAR_W,
    compute_sidebar_layout,
    content_bottom,
    render_frame,
    scrollbar_geometry,
)
from cornhole_cv.sim_rt.renderer3d import Scene3D, render_frame_3d
from cornhole_cv.sim_rt.types import (
    BagEntity,
    BagParams,
    BagState,
    BoardPhysics,
    HOLED,
    OFF,
    Render3DParams,
    RenderParams,
    RoomParams,
    SimParams,
    SoftBagConfig,
    TeamConfig,
    ThrowParams,
    WOODY,
)

BAGS_PER_TEAM = 4

logger = logging.getLogger(__name__)

# Type alias for parameter definitions: (section, key, min, max, step)
ParamDef = tuple[str, str, float, float, float]

# Editable parameters for rigid-body mode
EDITABLE_PARAMS: list[ParamDef] = [
    ("throw", "release_x_in", 0, 48, 1.0),
    ("throw", "release_y_in", 0, 300, 5.0),
    ("throw", "release_z_in", 0, 72, 2.0),
    ("throw", "speed_in_s", 0, 400, 5.0),
    ("throw", "elevation_deg", 0, 90, 1.0),
    ("throw", "azimuth_deg", -45, 45, 1.0),
    ("bag", "restitution", 0, 1, 0.05),
    ("bag", "drag", 0, 1, 0.01),
    ("bag", "mass_oz", 1, 32, 1.0),
    ("board_physics", "friction", 0, 1, 0.05),
    ("board_physics", "restitution", 0, 1, 0.05),
    ("sim_rt", "substeps", 1, 50, 1.0),
]

# Editable parameters for soft-body mode (single-sidebar fallback)
SOFTBAG_EDITABLE_PARAMS: list[ParamDef] = [
    ("throw", "release_x_in", 0, 48, 1.0),
    ("throw", "release_y_in", 0, 300, 5.0),
    ("throw", "release_z_in", 0, 72, 2.0),
    ("throw", "speed_in_s", 0, 400, 5.0),
    ("throw", "elevation_deg", 0, 90, 1.0),
    ("throw", "azimuth_deg", -45, 45, 1.0),
    ("throw", "distance_in", 0, 400, 5.0),
    ("throw", "thrown_side", 1, 2, 1.0),
    ("bag", "restitution", 0, 1, 0.05),
    ("bag", "drag", 0, 1, 0.01),
    ("bag_dims", "length_in", 1, 12, 0.5),
    ("bag_dims", "width_in", 1, 12, 0.5),
    ("bag_dims", "thickness_in", 0.25, 3, 0.25),
    ("bag_fill", "particle_count", 1, 200, 10.0),
    ("bag_fill", "total_mass_oz", 1, 32, 1.0),
    ("bag_fill", "radius_in", 0.05, 1.0, 0.05),
    ("bag_fill", "restitution", 0, 1, 0.05),
    ("bag_fill", "damping", 0, 20, 0.5),
    ("bag_fill", "seed", 0, 9999, 1.0),
    ("bag_friction", "side1_mu", 0, 1, 0.05),
    ("bag_friction", "side2_mu", 0, 1, 0.05),
    ("bag_mesh", "side1_polys", 1, 16, 1.0),
    ("bag_mesh", "side2_polys", 1, 16, 1.0),
    ("bag_mesh", "other_polys", 1, 16, 1.0),
    ("board_physics", "friction", 0, 1, 0.05),
    ("board_physics", "restitution", 0, 1, 0.05),
    ("sim_rt", "substeps", 1, 50, 1.0),
]

# Per-team bag param keys (these get prefixed with team_a_ / team_b_)
_TEAM_BAG_PARAM_DEFS: list[tuple[str, str, float, float, float]] = [
    ("bag", "restitution", 0, 1, 0.05),
    ("bag", "drag", 0, 1, 0.01),
    ("bag_dims", "length_in", 1, 12, 0.5),
    ("bag_dims", "width_in", 1, 12, 0.5),
    ("bag_dims", "thickness_in", 0.25, 3, 0.25),
    ("bag_fill", "particle_count", 1, 200, 10.0),
    ("bag_fill", "total_mass_oz", 1, 32, 1.0),
    ("bag_fill", "radius_in", 0.05, 1.0, 0.05),
    ("bag_fill", "restitution", 0, 1, 0.05),
    ("bag_fill", "damping", 0, 20, 0.5),
    ("bag_fill", "seed", 0, 9999, 1.0),
    ("bag_friction", "side1_mu", 0, 1, 0.05),
    ("bag_friction", "side2_mu", 0, 1, 0.05),
    ("bag_mesh", "side1_polys", 1, 16, 1.0),
    ("bag_mesh", "side2_polys", 1, 16, 1.0),
    ("bag_mesh", "other_polys", 1, 16, 1.0),
]


def _build_team_editable_params(team_prefix: str) -> list[ParamDef]:
    """Build editable params for one team's sidebar.

    Shared sections (throw, board_physics, sim_rt) plus team-specific bag sections.
    """
    shared: list[ParamDef] = [
        ("throw", "release_x_in", 0, 48, 1.0),
        ("throw", "release_y_in", 0, 300, 5.0),
        ("throw", "release_z_in", 0, 72, 2.0),
        ("throw", "speed_in_s", 0, 400, 5.0),
        ("throw", "elevation_deg", 0, 90, 1.0),
        ("throw", "azimuth_deg", -45, 45, 1.0),
        ("throw", "distance_in", 0, 400, 5.0),
        ("throw", "thrown_side", 1, 2, 1.0),
    ]
    team: list[ParamDef] = [
        (f"{team_prefix}_{section}", key, mn, mx, step)
        for section, key, mn, mx, step in _TEAM_BAG_PARAM_DEFS
    ]
    tail: list[ParamDef] = [
        ("board_physics", "friction", 0, 1, 0.05),
        ("board_physics", "restitution", 0, 1, 0.05),
        ("sim_rt", "substeps", 1, 50, 1.0),
    ]
    return shared + team + tail


def _build_params(cfg: dict, soft_body: bool = False, teams: list[TeamConfig] | None = None) -> dict[str, dict]:
    """Build mutable param dicts from config."""
    result: dict[str, dict] = {
        "throw": dict(cfg.get("throw", {})),
        "board_physics": dict(cfg.get("board_physics", {})),
        "sim_rt": dict(cfg.get("sim_rt", {})),
    }
    if soft_body:
        bag_cfg = cfg.get("bag", {})
        # Top-level scalar bag keys only (restitution, drag)
        result["bag"] = {k: v for k, v in bag_cfg.items() if not isinstance(v, dict)}
        # Flattened sub-sections
        result["bag_dims"] = dict(bag_cfg.get("dims_in", {}))
        result["bag_fill"] = dict(bag_cfg.get("fill", {}))
        result["bag_friction"] = dict(bag_cfg.get("friction", {}))
        result["bag_mesh"] = dict(bag_cfg.get("mesh", {}))

        # Per-team copies: each team starts with the shared bag config
        if teams:
            for team in teams:
                prefix = f"team_{team.name.lower()}"
                result[f"{prefix}_bag"] = dict(result["bag"])
                result[f"{prefix}_bag_dims"] = dict(result["bag_dims"])
                result[f"{prefix}_bag_fill"] = dict(result["bag_fill"])
                result[f"{prefix}_bag_friction"] = dict(result["bag_friction"])
                result[f"{prefix}_bag_mesh"] = dict(result["bag_mesh"])
    else:
        result["bag"] = dict(cfg.get("bag", {}))
    return result


def _make_throw(p: dict) -> ThrowParams:
    return ThrowParams.from_config(p["throw"])


def _make_bag(p: dict) -> BagParams:
    return BagParams.from_config(p["bag"])


def _make_board_physics(p: dict) -> BoardPhysics:
    return BoardPhysics.from_config(p["board_physics"])


def _make_sim(p: dict) -> SimParams:
    return SimParams.from_config(p["sim_rt"])


def _make_softbag_cfg(params: dict, team_prefix: str | None = None) -> SoftBagConfig:
    """Rebuild SoftBagConfig from the flattened params sections.

    If team_prefix is given (e.g. "team_a"), use team-specific bag sections.
    """
    if team_prefix:
        bag_cfg_dict: dict = {
            "dims_in": dict(params[f"{team_prefix}_bag_dims"]),
            "fill": dict(params[f"{team_prefix}_bag_fill"]),
            "friction": dict(params[f"{team_prefix}_bag_friction"]),
            "mesh": dict(params[f"{team_prefix}_bag_mesh"]),
        }
        bag_cfg_dict.update(params[f"{team_prefix}_bag"])
    else:
        bag_cfg_dict = {
            "dims_in": dict(params["bag_dims"]),
            "fill": dict(params["bag_fill"]),
            "friction": dict(params["bag_friction"]),
            "mesh": dict(params["bag_mesh"]),
        }
        bag_cfg_dict.update(params["bag"])
    return SoftBagConfig.from_config(bag_cfg_dict)


def _make_bag_from_soft(params: dict, team_prefix: str | None = None) -> BagParams:
    """Build a BagParams from flattened soft-body params (for Scene3D)."""
    if team_prefix:
        dims = params[f"{team_prefix}_bag_dims"]
        fill = params[f"{team_prefix}_bag_fill"]
        bag = params[f"{team_prefix}_bag"]
    else:
        dims = params["bag_dims"]
        fill = params["bag_fill"]
        bag = params["bag"]
    return BagParams(
        width_in=float(dims.get("length_in", 6.0)),
        height_in=float(dims.get("width_in", 6.0)),
        thickness_in=float(dims.get("thickness_in", 1.0)),
        mass_oz=float(fill.get("total_mass_oz", 16.0)),
        restitution=float(bag.get("restitution", 0.1)),
        drag=float(bag.get("drag", 0.0)),
    )


def _get_param_values(params: dict, editable: list[ParamDef]) -> list[float]:
    """Extract current values for all editable params."""
    return [float(params[section].get(key, 0.0)) for section, key, *_ in editable]


def _snap_to_step(value: float, mn: float, mx: float, step: float) -> float:
    """Clamp value to [mn, mx] and snap to nearest step."""
    value = max(mn, min(mx, value))
    if step > 0:
        value = mn + round((value - mn) / step) * step
        value = max(mn, min(mx, value))
    return value


def run_interactive(cfg: dict, record: Optional[Path] = None) -> None:
    """Main interactive simulator loop."""
    board = BoardModel.from_config(cfg["board"])
    render_cfg = RenderParams.from_config(cfg.get("render", {}))

    # 3D mode detection
    room_cfg = cfg.get("room", None)
    render3d_cfg = cfg.get("render_3d", None)
    mode_3d = room_cfg is not None and render3d_cfg is not None

    # Soft-body detection
    is_soft_body = mode_3d and "fill" in cfg.get("bag", {})

    # Parse teams from config
    teams_cfg = cfg.get("teams", None)
    teams: list[TeamConfig] = []
    if teams_cfg and isinstance(teams_cfg, list):
        for tc in teams_cfg:
            teams.append(TeamConfig.from_config(tc))

    # Build params with flattened sub-sections for soft-body
    params = _build_params(cfg, soft_body=is_soft_body, teams=teams if is_soft_body else None)

    if not teams:
        # Default two teams
        teams = [
            TeamConfig(name="A", color_bgr=(50, 50, 220), spawn_x_in=-6.0,
                       spawn_y_in=float(params["throw"].get("distance_in", 80.0)) or 80.0),
            TeamConfig(name="B", color_bgr=(220, 120, 50), spawn_x_in=float(board.width_in + 6.0),
                       spawn_y_in=float(params["throw"].get("distance_in", 80.0)) or 80.0),
        ]
        # Re-build params if we need per-team sections for newly created teams
        if is_soft_body and "team_a_bag" not in params:
            params = _build_params(cfg, soft_body=True, teams=teams)

    # Determine if we use two-sidebar mode (soft-body + teams)
    use_two_sidebars = is_soft_body and len(teams) >= 2

    # Choose editable params list based on mode
    if use_two_sidebars:
        editable_params_a = _build_team_editable_params("team_a")
        editable_params_b = _build_team_editable_params("team_b")
        # Fallback single list not used in two-sidebar mode, but keep for compatibility
        editable_params = SOFTBAG_EDITABLE_PARAMS
    else:
        editable_params_a = None
        editable_params_b = None
        editable_params = SOFTBAG_EDITABLE_PARAMS if is_soft_body else EDITABLE_PARAMS

    active_team_idx = 0
    settled_bags: list[BagEntity] = []

    # 3D mode setup
    room: RoomParams | None = None
    scene: Scene3D | None = None
    cameras = []
    render3d = Render3DParams()
    trail_3d: list[np.ndarray] = []

    soft_bag_cfg: SoftBagConfig | None = None
    if is_soft_body:
        prefix = f"team_{teams[active_team_idx].name.lower()}" if use_two_sidebars else None
        soft_bag_cfg = _make_softbag_cfg(params, team_prefix=prefix)

    if mode_3d:
        room = RoomParams.from_config(room_cfg)
        render3d = Render3DParams.from_config(render3d_cfg)
        if soft_bag_cfg is not None:
            prefix = f"team_{teams[active_team_idx].name.lower()}" if use_two_sidebars else None
            bag_params = _make_bag_from_soft(params, team_prefix=prefix)
        else:
            bag_params = BagParams.from_config(cfg.get("bag", {}))
        scene = Scene3D(board, bag_params, room, soft_bag_cfg=soft_bag_cfg)
        cam_cfg = cfg.get("cameras", {})
        fov = float(cam_cfg.get("fov_deg", 60.0))
        if use_two_sidebars:
            view_area_w = render3d.grid_width - 2 * render3d.sidebar_width
        else:
            view_area_w = render3d.grid_width - render3d.sidebar_width
        cell_w = view_area_w // 2
        cell_h = render3d.grid_height // 2
        cameras = make_corner_cameras(
            room.width_in, room.depth_in, room.ceiling_in,
            (room.board_center_x_in, room.board_center_y_in, 0.0),
            fov, cell_w, cell_h,
        )
        logger.info("3D mode: room %.0fx%.0fx%.0f, 4 cameras",
                     room.width_in, room.depth_in, room.ceiling_in)

    # Editable param index (per-sidebar in two-sidebar mode)
    param_idx = 0
    param_idx_a = 0
    param_idx_b = 0
    active_sidebar = 0  # 0=left (Team A), 1=right (Team B)
    debug = render3d.debug_text if mode_3d else render_cfg.debug_text

    # Text-edit mode state
    editing = False
    edit_idx = -1
    edit_buffer = ""

    # Mouse drag state (param sliders)
    dragging = False
    drag_sidebar = -1  # which sidebar is being dragged

    # Scrollbar drag state
    dragging_scrollbar = False
    scrollbar_drag_sidebar = -1  # 0=left, 1=right
    scrollbar_drag_y_offset = 0  # offset from top of thumb where user grabbed

    # Scroll state (per-sidebar)
    scroll_offset_a = 0
    scroll_offset_b = 0

    # Simulation state
    frames: list[BagState] = []
    trail: list[tuple[float, float]] = []
    frame_i = 0
    playing = False
    paused = False
    bag_persisted = False

    # Board phase state
    board_phase_active = False
    board_phase_frames: list[list[BagState]] | None = None
    board_phase_i = 0
    board_phase_entities: list[BagEntity] = []
    board_phase_new_entity: BagEntity | None = None

    # Round tracking
    throws_in_round = [0, 0]

    # Idle state (shown before launch)
    idle_state = BagState()

    # Compute sidebar layouts
    if mode_3d:
        compat_render = RenderParams(
            width=render3d.grid_width,
            height=render3d.grid_height,
            debug_text=render3d.debug_text,
            sidebar_width=render3d.sidebar_width,
        )
        if use_two_sidebars:
            sidebar_layout_a = compute_sidebar_layout(
                editable_params_a, compat_render, sidebar_x=0, allow_scroll=True,
            )
            sidebar_layout_b = compute_sidebar_layout(
                editable_params_b, compat_render,
                sidebar_x=render3d.grid_width - render3d.sidebar_width,
                allow_scroll=True,
            )
            sidebar_layout = None
        else:
            sidebar_layout = compute_sidebar_layout(editable_params, compat_render)
            sidebar_layout_a = None
            sidebar_layout_b = None
    else:
        sidebar_layout = compute_sidebar_layout(editable_params, render_cfg)
        sidebar_layout_a = None
        sidebar_layout_b = None

    # Determine window size
    if mode_3d:
        win_w, win_h = render3d.grid_width, render3d.grid_height
    else:
        win_w, win_h = render_cfg.width, render_cfg.height

    # Video writer
    writer: cv2.VideoWriter | None = None
    if record is not None:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        fps = int(params["sim_rt"].get("fps", 60))
        writer = cv2.VideoWriter(str(record), fourcc, fps, (win_w, win_h))
        logger.info("Recording to %s", record)

    window_name = "Cornhole Sim RT"
    cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)
    logger.info("Interactive simulator started. Press Q or ESC to quit.")

    fps = int(params["sim_rt"].get("fps", 60))
    wait_ms = max(1, 1000 // fps)

    # Sidebar geometry for mouse handling
    sidebar_w = render3d.sidebar_width if mode_3d else render_cfg.sidebar_width
    if use_two_sidebars:
        # Left sidebar: [0, sidebar_w), right sidebar: [grid_w - sidebar_w, grid_w)
        left_sb_x0, left_sb_x1 = 0, sidebar_w
        right_sb_x0, right_sb_x1 = win_w - sidebar_w, win_w
    else:
        # Single sidebar on right
        left_sb_x0 = left_sb_x1 = -1  # disabled
        right_sb_x0 = win_w - sidebar_w
        right_sb_x1 = win_w

    def _max_scroll(layout: list[dict] | None, height: int) -> int:
        if not layout:
            return 0
        return max(0, content_bottom(layout) - (height - SIDEBAR_KEYS_H))

    def _handle_scrollbar_drag(my: int) -> None:
        """Map mouse y to scroll_offset for the actively-dragged scrollbar."""
        nonlocal scroll_offset_a, scroll_offset_b
        if scrollbar_drag_sidebar == 0:
            sb_layout_d = sidebar_layout_a
            sb_x0 = left_sb_x0
        else:
            sb_layout_d = sidebar_layout_b
            sb_x0 = right_sb_x0

        if sb_layout_d is None:
            return
        cur_scroll = scroll_offset_a if scrollbar_drag_sidebar == 0 else scroll_offset_b
        sb_geo = scrollbar_geometry(sb_layout_d, sb_x0, sidebar_w, win_h, cur_scroll)
        if sb_geo is None:
            return
        track_y = sb_geo["track_y"]
        track_h = sb_geo["track_h"]
        thumb_h = sb_geo["thumb_h"]
        max_scr = sb_geo["max_scroll"]

        new_thumb_y = my - scrollbar_drag_y_offset
        new_thumb_y = max(track_y, min(track_y + track_h - thumb_h, new_thumb_y))
        usable = track_h - thumb_h
        frac = (new_thumb_y - track_y) / usable if usable > 0 else 0.0
        new_scroll = max(0, min(max_scr, int(frac * max_scr)))

        if scrollbar_drag_sidebar == 0:
            scroll_offset_a = new_scroll
        else:
            scroll_offset_b = new_scroll

    def _mouse_callback(event: int, mx: int, my: int, flags: int, _: object) -> None:
        nonlocal param_idx, param_idx_a, param_idx_b, active_sidebar
        nonlocal editing, edit_idx, edit_buffer, dragging, drag_sidebar
        nonlocal scroll_offset_a, scroll_offset_b
        nonlocal dragging_scrollbar, scrollbar_drag_sidebar, scrollbar_drag_y_offset

        # Determine which sidebar (if any) the mouse is in
        in_left = use_two_sidebars and left_sb_x0 <= mx < left_sb_x1
        in_right = right_sb_x0 <= mx < right_sb_x1

        # Mouse wheel — scroll the sidebar under cursor
        if event == cv2.EVENT_MOUSEWHEEL:
            if in_left:
                delta = -30 if flags > 0 else 30
                scroll_offset_a = max(0, min(_max_scroll(sidebar_layout_a, win_h), scroll_offset_a + delta))
            elif in_right and use_two_sidebars:
                delta = -30 if flags > 0 else 30
                scroll_offset_b = max(0, min(_max_scroll(sidebar_layout_b, win_h), scroll_offset_b + delta))
            return

        if not in_left and not in_right:
            # Click outside sidebars
            if event == cv2.EVENT_LBUTTONDOWN:
                if editing:
                    editing = False
                    edit_idx = -1
                    edit_buffer = ""
                dragging = False
            if event == cv2.EVENT_LBUTTONUP:
                dragging = False
                drag_sidebar = -1
                dragging_scrollbar = False
                scrollbar_drag_sidebar = -1
            # Still handle scrollbar drag even outside sidebar bounds
            if event == cv2.EVENT_MOUSEMOVE and dragging_scrollbar:
                _handle_scrollbar_drag(my)
                return
            return

        if event == cv2.EVENT_LBUTTONUP:
            dragging = False
            drag_sidebar = -1
            dragging_scrollbar = False
            scrollbar_drag_sidebar = -1
            return

        # Determine which sidebar and its params/layout
        if in_left:
            sb_idx = 0
            sb_params = editable_params_a
            sb_layout = sidebar_layout_a
            sb_scroll = scroll_offset_a
        else:
            if use_two_sidebars:
                sb_idx = 1
                sb_params = editable_params_b
                sb_layout = sidebar_layout_b
                sb_scroll = scroll_offset_b
            else:
                sb_idx = 0
                sb_params = editable_params
                sb_layout = sidebar_layout
                sb_scroll = 0

        if sb_params is None or sb_layout is None:
            return

        if event == cv2.EVENT_LBUTTONDOWN:
            active_sidebar = sb_idx

            # --- Check scrollbar hit first ---
            sb_x0 = left_sb_x0 if in_left else right_sb_x0
            sb_geo = scrollbar_geometry(sb_layout, sb_x0, sidebar_w, win_h, sb_scroll)
            if sb_geo is not None:
                tx = sb_geo["track_x"]
                tw = sb_geo["track_w"]
                ty = sb_geo["track_y"]
                th = sb_geo["track_h"]
                thy = sb_geo["thumb_y"]
                thh = sb_geo["thumb_h"]

                if tx <= mx <= tx + tw and ty <= my <= ty + th:
                    # Click is on the scrollbar track
                    if thy <= my <= thy + thh:
                        # Grabbed the thumb — start drag
                        dragging_scrollbar = True
                        scrollbar_drag_sidebar = sb_idx
                        scrollbar_drag_y_offset = my - thy
                    else:
                        # Clicked on track above/below thumb — page scroll
                        max_scr = sb_geo["max_scroll"]
                        page = win_h - SIDEBAR_STATUS_H - SIDEBAR_KEYS_H
                        if my < thy:
                            new_scroll = max(0, sb_scroll - page)
                        else:
                            new_scroll = min(max_scr, sb_scroll + page)
                        if sb_idx == 0:
                            scroll_offset_a = new_scroll
                        else:
                            scroll_offset_b = new_scroll
                    if editing:
                        editing = False
                        edit_idx = -1
                        edit_buffer = ""
                    return

            # --- Check which row was clicked (account for scroll) ---
            for i, row in enumerate(sb_layout):
                row_y = row["row_y"] - sb_scroll
                rh = row.get("row_h", SIDEBAR_ROW_H)
                if row_y <= my < row_y + rh:
                    if sb_idx == 0:
                        param_idx_a = i
                    else:
                        param_idx_b = i
                    if not use_two_sidebars:
                        param_idx = i
                    section, key, mn, mx_val, step = sb_params[i]

                    sl_x = row["slider_x"]
                    sl_w = row["slider_w"]
                    sl_y = row["slider_y"] - sb_scroll
                    vx = row["value_x"]
                    vw = row["value_w"]

                    if sl_x <= mx <= sl_x + sl_w and sl_y - 4 <= my <= sl_y + SIDEBAR_SLIDER_H + 4:
                        frac = max(0.0, min(1.0, (mx - sl_x) / sl_w))
                        new_val = mn + frac * (mx_val - mn)
                        new_val = _snap_to_step(new_val, mn, mx_val, step)
                        params[section][key] = new_val
                        dragging = True
                        drag_sidebar = sb_idx
                        if editing:
                            editing = False
                            edit_idx = -1
                            edit_buffer = ""
                        break
                    elif vx - 4 <= mx <= vx + vw + 4:
                        editing = True
                        edit_idx = i
                        edit_buffer = ""
                        dragging = False
                        break
                    else:
                        if editing:
                            editing = False
                            edit_idx = -1
                            edit_buffer = ""
                        dragging = False
                        break
            return

        if event == cv2.EVENT_MOUSEMOVE and dragging_scrollbar:
            _handle_scrollbar_drag(my)
            return

        if event == cv2.EVENT_MOUSEMOVE and dragging:
            if use_two_sidebars:
                if drag_sidebar == 0:
                    sb_params_d = editable_params_a
                    sb_layout_d = sidebar_layout_a
                    pi = param_idx_a
                else:
                    sb_params_d = editable_params_b
                    sb_layout_d = sidebar_layout_b
                    pi = param_idx_b
            else:
                sb_params_d = editable_params
                sb_layout_d = sidebar_layout
                pi = param_idx

            if sb_params_d is None or sb_layout_d is None:
                return

            row = sb_layout_d[pi]
            sl_x = row["slider_x"]
            sl_w = row["slider_w"]
            section, key, mn, mx_val, step = sb_params_d[pi]
            frac = max(0.0, min(1.0, (mx - sl_x) / sl_w))
            new_val = mn + frac * (mx_val - mn)
            new_val = _snap_to_step(new_val, mn, mx_val, step)
            params[section][key] = new_val

    cv2.setMouseCallback(window_name, _mouse_callback)

    try:
        while True:
            # Determine which state to render
            if playing and board_phase_active:
                # During board phase, suppress the active bag (settled_bags handles rendering)
                state = BagState(terminal=OFF)
            elif playing and frames:
                state = frames[min(frame_i, len(frames) - 1)]
            else:
                state = idle_state

            # Render
            if mode_3d and scene is not None:
                active_color = teams[active_team_idx].color_bgr if teams else (50, 50, 220)
                if use_two_sidebars:
                    pv_a = _get_param_values(params, editable_params_a)
                    pv_b = _get_param_values(params, editable_params_b)
                    img = render_frame_3d(
                        state=state,
                        trail_3d=trail_3d,
                        cameras=cameras,
                        scene=scene,
                        render3d=render3d,
                        frame_idx=frame_i,
                        debug=debug,
                        is_idle=not playing,
                        settled_bags=settled_bags,
                        teams=teams,
                        active_team_idx=active_team_idx,
                        active_bag_color=active_color,
                        throws_in_round=throws_in_round,
                        editable_params_a=editable_params_a,
                        param_values_a=pv_a,
                        sidebar_layout_a=sidebar_layout_a,
                        param_idx_a=param_idx_a,
                        scroll_offset_a=scroll_offset_a,
                        editable_params_b=editable_params_b,
                        param_values_b=pv_b,
                        sidebar_layout_b=sidebar_layout_b,
                        param_idx_b=param_idx_b,
                        scroll_offset_b=scroll_offset_b,
                        active_sidebar=active_sidebar,
                        editing=editing,
                        edit_idx=edit_idx,
                        edit_buffer=edit_buffer,
                    )
                else:
                    param_values = _get_param_values(params, editable_params)
                    img = render_frame_3d(
                        state=state,
                        trail_3d=trail_3d,
                        cameras=cameras,
                        scene=scene,
                        render3d=render3d,
                        frame_idx=frame_i,
                        debug=debug,
                        is_idle=not playing,
                        editable_params=editable_params,
                        param_values=param_values,
                        param_idx=param_idx,
                        editing=editing,
                        edit_idx=edit_idx,
                        edit_buffer=edit_buffer,
                        sidebar_layout=sidebar_layout,
                        settled_bags=settled_bags,
                        teams=teams,
                        active_team_idx=active_team_idx,
                        active_bag_color=active_color,
                        throws_in_round=throws_in_round,
                    )
            else:
                param_values = _get_param_values(params, editable_params)
                img = render_frame(
                    state=state,
                    trail=trail,
                    board=board,
                    throw=_make_throw(params),
                    render=render_cfg,
                    frame_idx=frame_i,
                    debug=debug,
                    is_idle=not playing,
                    editable_params=editable_params,
                    param_values=param_values,
                    param_idx=param_idx,
                    editing=editing,
                    edit_idx=edit_idx,
                    edit_buffer=edit_buffer,
                    sidebar_layout=sidebar_layout,
                )

            cv2.imshow(window_name, img)

            if writer is not None and playing and frames:
                writer.write(img)

            # Advance playback
            if playing and not paused:
                if board_phase_active and board_phase_frames is not None:
                    # --- Board phase playback ---
                    # Add the new entity to settled_bags on first tick
                    if board_phase_new_entity is not None:
                        settled_bags.append(board_phase_new_entity)
                        board_phase_new_entity = None

                    if board_phase_i < len(board_phase_frames) - 1:
                        board_phase_i += 1
                    bp_frame = board_phase_frames[board_phase_i]
                    for j, ent in enumerate(board_phase_entities):
                        if j < len(bp_frame):
                            ent.state = bp_frame[j].copy()

                    # Check if board phase is done (last frame)
                    if board_phase_i >= len(board_phase_frames) - 1:
                        # Remove OFF/HOLED entities, mark rest as settled
                        remaining = []
                        for ent in settled_bags:
                            if ent.state.terminal in (OFF, HOLED):
                                continue
                            ent.settled = True
                            remaining.append(ent)
                        settled_bags.clear()
                        settled_bags.extend(remaining)

                        board_phase_active = False
                        board_phase_frames = None
                        board_phase_entities = []
                        bag_persisted = True
                        active_team_idx = (active_team_idx + 1) % len(teams)
                        active_sidebar = active_team_idx % 2 if use_two_sidebars else 0
                        playing = False
                elif frames:
                    # --- Flight phase playback ---
                    if frame_i < len(frames) - 1:
                        frame_i += 1
                        trail.append((state.x, state.y))
                        if len(trail) > 500:
                            trail = trail[-500:]
                        if mode_3d and scene is not None:
                            trail_3d.append(
                                scene.board_local_to_world_point(state.x, state.y, state.z)
                            )
                            if len(trail_3d) > 500:
                                trail_3d = trail_3d[-500:]
                    elif frame_i >= len(frames) - 1:
                        if board_phase_active:
                            # Flight ended, board phase starts next tick
                            pass
                        elif frames and frames[-1].terminal and not bag_persisted:
                            # No board phase — normal terminal handling
                            final = frames[-1]
                            if final.terminal == WOODY:
                                entity = BagEntity(
                                    team_id=active_team_idx,
                                    color_bgr=teams[active_team_idx].color_bgr,
                                    state=final.copy(),
                                    settled=True,
                                )
                                settled_bags.append(entity)
                            bag_persisted = True
                            active_team_idx = (active_team_idx + 1) % len(teams)
                            active_sidebar = active_team_idx % 2 if use_two_sidebars else 0
                            playing = False

            # Key handling
            raw_key = cv2.waitKey(wait_ms)
            key_code = raw_key & 0xFF

            if key_code == 255:
                continue

            # --- Text-edit mode key handling ---
            if editing:
                # Determine which sidebar's params are being edited
                if use_two_sidebars:
                    ep = editable_params_a if active_sidebar == 0 else editable_params_b
                else:
                    ep = editable_params

                if key_code == 13:  # Enter
                    try:
                        new_val = float(edit_buffer)
                        section, key, mn, mx, step = ep[edit_idx]
                        new_val = _snap_to_step(new_val, mn, mx, step)
                        params[section][key] = new_val
                    except ValueError:
                        pass
                    editing = False
                    edit_idx = -1
                    edit_buffer = ""
                elif key_code == 27:  # Escape
                    editing = False
                    edit_idx = -1
                    edit_buffer = ""
                elif key_code == 8:  # Backspace
                    edit_buffer = edit_buffer[:-1]
                elif chr(key_code) in "0123456789.":
                    edit_buffer += chr(key_code)
                elif chr(key_code) == "-" and not edit_buffer:
                    edit_buffer += "-"
                continue

            # --- Normal mode key handling ---
            if key_code == ord("q") or key_code == 27:
                break

            elif key_code == ord(" "):  # SPACE — launch
                # Block if round is over
                if throws_in_round[0] >= BAGS_PER_TEAM and throws_in_round[1] >= BAGS_PER_TEAM:
                    continue

                if frames and frames[-1].terminal and not bag_persisted:
                    final = frames[-1]
                    if final.terminal == WOODY:
                        entity = BagEntity(
                            team_id=active_team_idx,
                            color_bgr=teams[active_team_idx].color_bgr,
                            state=final.copy(),
                            settled=True,
                        )
                        settled_bags.append(entity)
                    active_team_idx = (active_team_idx + 1) % len(teams)

                bag_persisted = False
                board_phase_active = False
                board_phase_frames = None
                board_phase_i = 0
                board_phase_entities = []
                board_phase_new_entity = None
                team = teams[active_team_idx]
                params["throw"]["release_x_in"] = team.spawn_x_in
                if team.spawn_y_in > 0:
                    params["throw"]["release_y_in"] = team.spawn_y_in

                throw = _make_throw(params)
                bp = _make_board_physics(params)
                sim = _make_sim(params)
                if is_soft_body:
                    prefix = f"team_{team.name.lower()}" if use_two_sidebars else None
                    soft_bag_cfg = _make_softbag_cfg(params, team_prefix=prefix)
                    if room is not None:
                        bag_params = _make_bag_from_soft(params, team_prefix=prefix)
                        scene = Scene3D(board, bag_params, room, soft_bag_cfg=soft_bag_cfg)
                    frames = simulate_softbag(board, throw, soft_bag_cfg, bp, sim)
                else:
                    bag_p = _make_bag(params)
                    frames = simulate(board, throw, bag_p, bp, sim)

                # Compute bag radius for this team
                if is_soft_body and use_two_sidebars:
                    pfx = f"team_{team.name.lower()}"
                    dims_d = params.get(f"{pfx}_bag_dims", {})
                    thrown_radius = max(
                        float(dims_d.get("length_in", 6.0)),
                        float(dims_d.get("width_in", 6.0)),
                    ) / 2.0
                elif is_soft_body:
                    dims_d = params.get("bag_dims", {})
                    thrown_radius = max(
                        float(dims_d.get("length_in", 6.0)),
                        float(dims_d.get("width_in", 6.0)),
                    ) / 2.0
                else:
                    thrown_radius = 3.0

                # Find landing frame (first frame where on_board=True)
                landing_idx = None
                for fi, fs in enumerate(frames):
                    if fs.on_board:
                        landing_idx = fi
                        break

                # Set up board phase if bag lands on board and there are settled bags
                if landing_idx is not None and settled_bags:
                    landing_state = frames[landing_idx].copy()

                    # Collect all bag states and radii for board phase
                    bp_states: list[BagState] = []
                    bp_radii: list[float] = []
                    board_phase_entities = []

                    for ent in settled_bags:
                        # Clear WOODY so bags participate in collisions
                        s = ent.state.copy()
                        if s.terminal == WOODY:
                            s.terminal = ""
                        bp_states.append(s)
                        bp_radii.append(3.0)  # default radius
                        board_phase_entities.append(ent)

                    # Add the newly landed bag (held separately until board phase plays)
                    landing_state.terminal = ""
                    bp_states.append(landing_state)
                    bp_radii.append(thrown_radius)
                    board_phase_new_entity = BagEntity(
                        team_id=active_team_idx,
                        color_bgr=team.color_bgr,
                        state=landing_state.copy(),
                        settled=False,
                    )
                    board_phase_entities.append(board_phase_new_entity)

                    # Run board phase simulation
                    board_phase_frames = simulate_board_phase(
                        board, bp, bp_states, bp_radii, sim,
                    )

                    # Trim flight frames to only up to landing
                    frames = frames[:landing_idx]
                    board_phase_active = True
                    board_phase_i = 0
                elif landing_idx is not None:
                    # Bag lands but no settled bags — just persist normally
                    pass

                throws_in_round[active_team_idx] += 1
                frame_i = 0
                trail.clear()
                trail_3d.clear()
                playing = True
                paused = False
                logger.info("Team %s launched throw %d/%d: %s",
                            team.name, throws_in_round[active_team_idx],
                            BAGS_PER_TEAM, throw)

            elif key_code == ord("r"):  # R — reset
                frames.clear()
                trail.clear()
                trail_3d.clear()
                settled_bags.clear()
                frame_i = 0
                playing = False
                paused = False
                bag_persisted = False
                active_team_idx = 0
                throws_in_round = [0, 0]
                board_phase_active = False
                board_phase_frames = None
                board_phase_i = 0
                board_phase_entities = []
                board_phase_new_entity = None
                if use_two_sidebars:
                    active_sidebar = 0

            elif key_code == ord("c"):  # C — clear board & reset round
                settled_bags.clear()
                throws_in_round = [0, 0]
                active_team_idx = 0
                board_phase_active = False
                board_phase_frames = None
                board_phase_i = 0
                board_phase_entities = []
                board_phase_new_entity = None
                if use_two_sidebars:
                    active_sidebar = 0

            elif key_code == ord("n"):  # N — next team
                active_team_idx = (active_team_idx + 1) % len(teams)
                if use_two_sidebars:
                    active_sidebar = active_team_idx % 2

            elif key_code == ord("p"):
                paused = not paused

            elif key_code == ord("s"):  # S — step one frame
                if playing and frames and frame_i < len(frames) - 1:
                    paused = True
                    frame_i += 1
                    state = frames[frame_i]
                    trail.append((state.x, state.y))
                    if mode_3d and scene is not None:
                        trail_3d.append(
                            scene.board_local_to_world_point(state.x, state.y, state.z)
                        )

            elif key_code == ord("\t") or key_code == 9:  # TAB
                if use_two_sidebars:
                    if active_sidebar == 0:
                        param_idx_a = (param_idx_a + 1) % len(editable_params_a)
                    else:
                        param_idx_b = (param_idx_b + 1) % len(editable_params_b)
                else:
                    param_idx = (param_idx + 1) % len(editable_params)

            elif key_code == ord("=") or key_code == ord("+"):
                if use_two_sidebars:
                    ep = editable_params_a if active_sidebar == 0 else editable_params_b
                    pi = param_idx_a if active_sidebar == 0 else param_idx_b
                else:
                    ep = editable_params
                    pi = param_idx
                section, key, mn, mx, step = ep[pi]
                current_val = params[section].get(key, 0.0)
                params[section][key] = _snap_to_step(current_val + step, mn, mx, step)

            elif key_code == ord("-") or key_code == ord("_"):
                if use_two_sidebars:
                    ep = editable_params_a if active_sidebar == 0 else editable_params_b
                    pi = param_idx_a if active_sidebar == 0 else param_idx_b
                else:
                    ep = editable_params
                    pi = param_idx
                section, key, mn, mx, step = ep[pi]
                current_val = params[section].get(key, 0.0)
                params[section][key] = _snap_to_step(current_val - step, mn, mx, step)

            elif key_code == ord("["):  # Scroll up active sidebar
                if use_two_sidebars:
                    if active_sidebar == 0:
                        scroll_offset_a = max(0, scroll_offset_a - 30)
                    else:
                        scroll_offset_b = max(0, scroll_offset_b - 30)

            elif key_code == ord("]"):  # Scroll down active sidebar
                if use_two_sidebars:
                    if active_sidebar == 0:
                        scroll_offset_a = min(
                            _max_scroll(sidebar_layout_a, win_h), scroll_offset_a + 30)
                    else:
                        scroll_offset_b = min(
                            _max_scroll(sidebar_layout_b, win_h), scroll_offset_b + 30)

            elif key_code == ord("a") and use_two_sidebars:
                active_sidebar = 0

            elif key_code == ord("b") and use_two_sidebars:
                active_sidebar = 1

            elif key_code == ord("d"):
                debug = not debug

            elif key_code == ord("w") and mode_3d:
                render3d = replace(render3d, show_room=not render3d.show_room)

            elif key_code == ord("t") and mode_3d:
                render3d = replace(render3d, show_trajectory=not render3d.show_trajectory)

            elif key_code == ord("f") and mode_3d and is_soft_body:
                render3d = replace(render3d, show_fill=not render3d.show_fill)

    finally:
        if writer is not None:
            writer.release()
            logger.info("Video saved to %s", record)
        cv2.destroyAllWindows()
