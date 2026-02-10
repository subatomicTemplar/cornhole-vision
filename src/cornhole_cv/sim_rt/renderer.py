from __future__ import annotations

from typing import TYPE_CHECKING

import cv2
import numpy as np

from cornhole_cv.geometry.board_model import BoardModel
from cornhole_cv.sim_rt.types import BagState, RenderParams, ThrowParams

if TYPE_CHECKING:
    from cornhole_cv.sim_rt.interactive import ParamDef

# Colors (BGR)
COLOR_BG = (40, 40, 40)
COLOR_BOARD = (130, 190, 220)  # tan
COLOR_HOLE = (30, 30, 60)  # dark brown
COLOR_BAG = (50, 50, 220)  # red
COLOR_TRAIL = (100, 100, 180)
COLOR_TEXT = (220, 220, 220)
COLOR_HUD_BG = (0, 0, 0)
COLOR_SELECTED = (80, 255, 80)  # green highlight
COLOR_SIDE_BG = (30, 30, 30)
COLOR_SIDE_GROUND = (80, 80, 80)
COLOR_SIDE_BAG = (50, 50, 220)

# Sidebar colors
COLOR_SIDEBAR_BG = (25, 25, 25)
COLOR_SIDEBAR_SECTION = (180, 180, 100)  # yellow-ish for section headers
COLOR_SIDEBAR_LABEL = (160, 160, 160)
COLOR_SIDEBAR_SLIDER_BG = (60, 60, 60)
COLOR_SIDEBAR_SLIDER_FILL = (140, 100, 50)  # blue-ish fill
COLOR_SIDEBAR_SLIDER_HANDLE = (200, 200, 200)
COLOR_SIDEBAR_VALUE = (200, 200, 200)
COLOR_SIDEBAR_EDIT_BORDER = (80, 255, 80)  # green border when editing
COLOR_SIDEBAR_HIGHLIGHT = (45, 45, 45)  # selected row bg
COLOR_SIDEBAR_KEYS = (120, 120, 120)
COLOR_SIDEBAR_DIVIDER = (60, 60, 60)

# Sidebar layout constants
SIDEBAR_STATUS_H = 30
SIDEBAR_SECTION_H = 22
SIDEBAR_ROW_H = 26
SIDEBAR_KEYS_H = 44
SIDEBAR_PAD_X = 8
SIDEBAR_SLIDER_H = 10
SIDEBAR_VALUE_W = 56
SCROLLBAR_W = 10         # width of the scrollbar track
SCROLLBAR_MIN_THUMB = 20  # minimum thumb height in pixels
COLOR_SCROLLBAR_TRACK = (40, 40, 40)
COLOR_SCROLLBAR_THUMB = (100, 100, 100)
COLOR_SCROLLBAR_THUMB_ACTIVE = (140, 140, 140)


def _board_area_width(render: RenderParams) -> int:
    """Width available for the board drawing area (total minus sidebar)."""
    return render.width - render.sidebar_width


def _board_to_pixel(
    bx: float,
    by: float,
    board: BoardModel,
    render: RenderParams,
) -> tuple[int, int]:
    """Convert board inches to pixel coords. Board is centered in the left area."""
    pad = 40
    area_w = _board_area_width(render)
    draw_w = area_w - 2 * pad
    draw_h = render.height - 2 * pad
    scale_x = draw_w / board.width_in
    scale_y = draw_h / board.length_in
    scale = min(scale_x, scale_y)
    board_px_w = board.width_in * scale
    board_px_h = board.length_in * scale
    ox = pad + (draw_w - board_px_w) / 2
    oy = pad + (draw_h - board_px_h) / 2
    px = int(ox + bx * scale)
    py = int(oy + by * scale)
    return px, py


def _get_scale(board: BoardModel, render: RenderParams) -> float:
    pad = 40
    area_w = _board_area_width(render)
    draw_w = area_w - 2 * pad
    draw_h = render.height - 2 * pad
    return min(draw_w / board.width_in, draw_h / board.length_in)


def compute_sidebar_layout(
    editable_params: list[ParamDef],
    render: RenderParams,
    row_h: int = SIDEBAR_ROW_H,
    section_h: int = SIDEBAR_SECTION_H,
    sidebar_x: int | None = None,
    allow_scroll: bool = False,
) -> list[dict]:
    """Compute pixel positions for each sidebar row.

    Returns a list of dicts, one per param, with keys:
      row_y, row_h, label_x, slider_x, slider_w, value_x, value_w, slider_y
    Auto-shrinks row/section height if params overflow available space (unless
    allow_scroll=True, in which case rows use full size and extend past visible area).
    """
    sx = sidebar_x if sidebar_x is not None else _board_area_width(render)
    sw = render.sidebar_width

    if not allow_scroll:
        # Auto-shrink to fit
        n_params = len(editable_params)
        sections_seen: dict[str, None] = {}
        for s, *_ in editable_params:
            sections_seen[s] = None
        n_sections = len(sections_seen)
        available = render.height - SIDEBAR_STATUS_H - SIDEBAR_KEYS_H
        needed = n_sections * section_h + n_params * row_h
        if needed > available:
            section_h = 16
            remaining = available - n_sections * section_h
            row_h = max(14, remaining // max(1, n_params))

    rows: list[dict] = []
    y = SIDEBAR_STATUS_H  # start below status strip

    prev_section = None
    for i, (section, key, mn, mx, step) in enumerate(editable_params):
        if section != prev_section:
            y += section_h
            prev_section = section

        row_y = y
        label_x = sx + SIDEBAR_PAD_X
        slider_x = sx + SIDEBAR_PAD_X + 80
        slider_w = sw - SIDEBAR_PAD_X * 2 - 80 - SIDEBAR_VALUE_W - 8
        value_x = sx + sw - SIDEBAR_PAD_X - SIDEBAR_VALUE_W
        value_w = SIDEBAR_VALUE_W
        slider_y = row_y + (row_h - SIDEBAR_SLIDER_H) // 2

        rows.append({
            "idx": i,
            "row_y": row_y,
            "row_h": row_h,
            "section_h": section_h,
            "label_x": label_x,
            "slider_x": slider_x,
            "slider_w": slider_w,
            "slider_y": slider_y,
            "value_x": value_x,
            "value_w": value_w,
        })
        y += row_h

    return rows


def content_bottom(sidebar_layout: list[dict]) -> int:
    """Return the y pixel of the bottom of the last row in a layout."""
    if not sidebar_layout:
        return SIDEBAR_STATUS_H
    last = sidebar_layout[-1]
    return last["row_y"] + last.get("row_h", SIDEBAR_ROW_H)


def scrollbar_geometry(
    sidebar_layout: list[dict],
    sidebar_x: int,
    sidebar_w: int,
    height: int,
    scroll_offset: int,
) -> dict | None:
    """Compute scrollbar track and thumb geometry.

    Returns None if content fits without scrolling, otherwise a dict with:
      track_x, track_y, track_w, track_h, thumb_y, thumb_h, max_scroll
    """
    cb = content_bottom(sidebar_layout)
    vis_h = height - SIDEBAR_STATUS_H - SIDEBAR_KEYS_H
    if cb <= height - SIDEBAR_KEYS_H:
        return None  # no scroll needed

    max_scroll = max(1, cb - (height - SIDEBAR_KEYS_H))
    track_x = sidebar_x + sidebar_w - SCROLLBAR_W - 2
    track_y = SIDEBAR_STATUS_H
    track_h = vis_h

    thumb_ratio = vis_h / cb
    thumb_h = max(SCROLLBAR_MIN_THUMB, int(track_h * thumb_ratio))
    scroll_frac = scroll_offset / max_scroll
    thumb_y = track_y + int(scroll_frac * (track_h - thumb_h))

    return {
        "track_x": track_x,
        "track_y": track_y,
        "track_w": SCROLLBAR_W,
        "track_h": track_h,
        "thumb_y": thumb_y,
        "thumb_h": thumb_h,
        "max_scroll": max_scroll,
    }


def render_frame(
    state: BagState,
    trail: list[tuple[float, float]],
    board: BoardModel,
    throw: ThrowParams,
    render: RenderParams,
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
) -> np.ndarray:
    """Render a single frame of the simulator view."""
    img = np.full((render.height, render.width, 3), COLOR_BG, dtype=np.uint8)
    scale = _get_scale(board, render)

    # Draw board rectangle
    tl = _board_to_pixel(0, 0, board, render)
    br = _board_to_pixel(board.width_in, board.length_in, board, render)
    cv2.rectangle(img, tl, br, COLOR_BOARD, -1)
    cv2.rectangle(img, tl, br, (80, 130, 160), 2)

    # Draw hole
    hx, hy = board.hole_center_xy_in
    hpx, hpy = _board_to_pixel(hx, hy, board, render)
    hole_r = int(board.hole_radius_in * scale)
    cv2.circle(img, (hpx, hpy), hole_r, COLOR_HOLE, -1)
    cv2.circle(img, (hpx, hpy), hole_r, (20, 20, 40), 2)

    # Draw trajectory trail
    for i, (tx, ty) in enumerate(trail):
        alpha = max(0.3, i / max(len(trail), 1))
        color = tuple(int(c * alpha) for c in COLOR_TRAIL)
        tpx, tpy = _board_to_pixel(tx, ty, board, render)
        cv2.circle(img, (tpx, tpy), 2, color, -1)

    # Draw bag (square)
    if not state.terminal or state.terminal in ("WOODY", "HOLED"):
        bag_half = int(3.0 * scale)  # 6in bag / 2
        bpx, bpy = _board_to_pixel(state.x, state.y, board, render)
        if state.z > 0:
            z_scale = 1.0 + state.z / 100.0
            bag_half = int(bag_half * z_scale)
        p1 = (bpx - bag_half, bpy - bag_half)
        p2 = (bpx + bag_half, bpy + bag_half)
        cv2.rectangle(img, p1, p2, COLOR_BAG, -1)
        cv2.rectangle(img, p1, p2, (30, 30, 150), 1)

    # Side-view inset (top-left corner when sidebar present)
    if debug:
        _draw_side_view(img, state, trail, board, render)

    # Sidebar
    if editable_params is not None and param_values is not None and sidebar_layout is not None:
        _draw_sidebar(
            img, state, render, frame_idx, debug, is_idle,
            editable_params, param_values, param_idx,
            editing, edit_idx, edit_buffer, sidebar_layout,
        )

    return img


def _draw_side_view(
    img: np.ndarray,
    state: BagState,
    trail: list[tuple[float, float]],
    board: BoardModel,
    render: RenderParams,
) -> None:
    """Draw a small side-view inset showing z-height (top-left corner)."""
    iw, ih = 180, 100
    ix = 10
    iy = 10

    # Background
    cv2.rectangle(img, (ix, iy), (ix + iw, iy + ih), COLOR_SIDE_BG, -1)
    cv2.rectangle(img, (ix, iy), (ix + iw, iy + ih), (80, 80, 80), 1)

    # Ground line
    ground_y = iy + ih - 10
    cv2.line(img, (ix + 5, ground_y), (ix + iw - 5, ground_y), COLOR_SIDE_GROUND, 1)

    # Scale: 60 inches of height fits in the inset
    max_z = 60.0
    z_scale = (ih - 20) / max_z

    # Bag position (y-axis mapped to horizontal, z to vertical)
    y_range = board.length_in + 40
    y_scale = (iw - 10) / y_range
    bx = ix + 5 + int(state.y * y_scale)
    bz = ground_y - int(max(0, state.z) * z_scale)
    bx = max(ix + 5, min(ix + iw - 5, bx))
    bz = max(iy + 5, min(ground_y, bz))
    cv2.circle(img, (bx, bz), 4, COLOR_SIDE_BAG, -1)

    # Label
    cv2.putText(img, f"z={state.z:.1f}in", (ix + 5, iy + 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, COLOR_TEXT, 1)


def _section_label(section: str) -> str:
    """Map section key to display label."""
    if section == "board_physics":
        return "BOARD"
    if section == "sim_rt":
        return "SIM"
    # Per-team sections: "team_a_bag_dims" → "A: BAG DIMS"
    for prefix in ("team_a_", "team_b_"):
        if section.startswith(prefix):
            team_letter = prefix[5].upper()
            remainder = section[len(prefix):].upper().replace("_", " ")
            return f"{team_letter}: {remainder}"
    return section.upper().replace("_", " ")


def _section_color(section: str) -> tuple[int, int, int]:
    """Color for section headers — team sections get team color hints."""
    if section.startswith("team_a_"):
        return (120, 120, 200)  # reddish (Team A default is red-ish BGR)
    if section.startswith("team_b_"):
        return (200, 140, 80)   # blue-ish (Team B default)
    return COLOR_SIDEBAR_SECTION


def _draw_sidebar(
    img: np.ndarray,
    state: BagState,
    render: RenderParams,
    frame_idx: int,
    debug: bool,
    is_idle: bool,
    editable_params: list[ParamDef],
    param_values: list[float],
    param_idx: int,
    editing: bool,
    edit_idx: int,
    edit_buffer: str,
    sidebar_layout: list[dict],
    sidebar_x: int | None = None,
    scroll_offset: int = 0,
    is_active_sidebar: bool = True,
) -> None:
    """Draw a parameter sidebar.

    sidebar_x: explicit left-edge x. If None, uses _board_area_width(render).
    scroll_offset: vertical scroll offset in pixels for the content area.
    is_active_sidebar: if True, show selection highlight; if False, dim the sidebar.
    """
    sx = sidebar_x if sidebar_x is not None else _board_area_width(render)
    sw = render.sidebar_width
    height = render.height
    font = cv2.FONT_HERSHEY_SIMPLEX

    # Sidebar background
    cv2.rectangle(img, (sx, 0), (sx + sw, height), COLOR_SIDEBAR_BG, -1)
    # Left border line
    cv2.line(img, (sx, 0), (sx, height), COLOR_SIDEBAR_DIVIDER, 1)

    # --- Status strip (fixed at top, not scrolled) ---
    status = state.terminal if state.terminal else ("IDLE" if is_idle else "FLIGHT")
    status_text = f"t={state.time:.3f}s  f={frame_idx}  [{status}]"
    cv2.putText(img, status_text, (sx + SIDEBAR_PAD_X, 20),
                font, 0.38, COLOR_TEXT, 1)
    cv2.line(img, (sx, SIDEBAR_STATUS_H), (sx + sw, SIDEBAR_STATUS_H),
             COLOR_SIDEBAR_DIVIDER, 1)

    # Visible content area bounds
    vis_top = SIDEBAR_STATUS_H
    vis_bottom = height - SIDEBAR_KEYS_H

    # --- Section headers and param rows (scrolled) ---
    prev_section = None

    for i, (section, key, mn, mx, step) in enumerate(editable_params):
        row = sidebar_layout[i]
        row_y = row["row_y"] - scroll_offset
        rh = row.get("row_h", SIDEBAR_ROW_H)
        sh = row.get("section_h", SIDEBAR_SECTION_H)
        text_y = row_y + (rh + 10) // 2

        # Section header (scrolled)
        if section != prev_section:
            if prev_section is not None:
                header_y = row_y - sh + (sh + 10) // 2
            else:
                header_y = SIDEBAR_STATUS_H - scroll_offset + (sh + 10) // 2

            if vis_top - 10 < header_y < vis_bottom:
                label = _section_label(section)
                color = _section_color(section)
                cv2.putText(img, label, (sx + SIDEBAR_PAD_X, header_y),
                            font, 0.4, color, 1)
            prev_section = section

        # Skip rows outside visible area
        if row_y + rh < vis_top or row_y > vis_bottom:
            continue

        val = param_values[i]

        # Selected row highlight
        if i == param_idx and is_active_sidebar:
            cv2.rectangle(
                img,
                (sx + 1, max(vis_top, row_y)),
                (sx + sw - 1, min(vis_bottom, row_y + rh)),
                COLOR_SIDEBAR_HIGHLIGHT, -1,
            )

        # Label
        display_key = key.replace("_in_s", "").replace("_in", "").replace("_deg", "").replace("_oz", "")
        lx = row["label_x"]
        cv2.putText(img, display_key, (lx, text_y),
                    font, 0.35, COLOR_SIDEBAR_LABEL, 1)

        # Slider track
        sl_x = row["slider_x"]
        sl_y = row["slider_y"] - scroll_offset
        sl_w = row["slider_w"]
        cv2.rectangle(img, (sl_x, sl_y), (sl_x + sl_w, sl_y + SIDEBAR_SLIDER_H),
                      COLOR_SIDEBAR_SLIDER_BG, -1)

        # Slider fill
        if mx > mn:
            frac = max(0.0, min(1.0, (val - mn) / (mx - mn)))
        else:
            frac = 0.0
        fill_w = int(frac * sl_w)
        if fill_w > 0:
            cv2.rectangle(img, (sl_x, sl_y), (sl_x + fill_w, sl_y + SIDEBAR_SLIDER_H),
                          COLOR_SIDEBAR_SLIDER_FILL, -1)

        # Slider handle
        handle_x = sl_x + fill_w
        handle_cy = sl_y + SIDEBAR_SLIDER_H // 2
        cv2.circle(img, (handle_x, handle_cy), 5, COLOR_SIDEBAR_SLIDER_HANDLE, -1)

        # Value text
        vx = row["value_x"]
        vw = row["value_w"]

        if editing and i == edit_idx and is_active_sidebar:
            cv2.rectangle(img, (vx - 2, row_y + 2), (vx + vw + 2, row_y + rh - 2),
                          COLOR_SIDEBAR_EDIT_BORDER, 1)
            display_text = edit_buffer + "|"
            cv2.putText(img, display_text, (vx, text_y),
                        font, 0.35, COLOR_SIDEBAR_EDIT_BORDER, 1)
        else:
            if step >= 1.0 and val == int(val):
                val_text = str(int(val))
            elif step >= 0.1:
                val_text = f"{val:.1f}"
            else:
                val_text = f"{val:.2f}"
            cv2.putText(img, val_text, (vx, text_y),
                        font, 0.35, COLOR_SIDEBAR_VALUE, 1)

    # --- Overdraw fixed elements to clip scrolled content ---
    # Status strip overdraw
    cv2.rectangle(img, (sx, 0), (sx + sw, SIDEBAR_STATUS_H), COLOR_SIDEBAR_BG, -1)
    cv2.putText(img, status_text, (sx + SIDEBAR_PAD_X, 20),
                font, 0.38, COLOR_TEXT, 1)
    cv2.line(img, (sx, SIDEBAR_STATUS_H), (sx + sw, SIDEBAR_STATUS_H),
             COLOR_SIDEBAR_DIVIDER, 1)

    # --- Keybinding hints at bottom (fixed) ---
    keys_y = height - SIDEBAR_KEYS_H
    cv2.rectangle(img, (sx, keys_y), (sx + sw, height), COLOR_SIDEBAR_BG, -1)
    cv2.line(img, (sx, keys_y), (sx + sw, keys_y), COLOR_SIDEBAR_DIVIDER, 1)
    cv2.putText(img, "SPACE=throw R=reset C=clear", (sx + SIDEBAR_PAD_X, keys_y + 16),
                font, 0.33, COLOR_SIDEBAR_KEYS, 1)
    cv2.putText(img, "P=pause  D=debug  Q=quit", (sx + SIDEBAR_PAD_X, keys_y + 32),
                font, 0.33, COLOR_SIDEBAR_KEYS, 1)

    # Scrollbar
    sb_geo = scrollbar_geometry(sidebar_layout, sx, sw, height, scroll_offset)
    if sb_geo is not None:
        tx, ty = sb_geo["track_x"], sb_geo["track_y"]
        tw, th = sb_geo["track_w"], sb_geo["track_h"]
        thy, thh = sb_geo["thumb_y"], sb_geo["thumb_h"]
        # Track
        cv2.rectangle(img, (tx, ty), (tx + tw, ty + th), COLOR_SCROLLBAR_TRACK, -1)
        # Thumb
        thumb_color = COLOR_SCROLLBAR_THUMB_ACTIVE if is_active_sidebar else COLOR_SCROLLBAR_THUMB
        cv2.rectangle(img, (tx + 1, thy), (tx + tw - 1, thy + thh), thumb_color, -1)

    # Active sidebar indicator (thin colored line at top)
    if is_active_sidebar:
        cv2.line(img, (sx, 0), (sx + sw, 0), (80, 255, 80), 2)

    # Debug info in sidebar if enabled
    if debug:
        debug_y = keys_y - 30
        cv2.line(img, (sx, debug_y - 4), (sx + sw, debug_y - 4), COLOR_SIDEBAR_DIVIDER, 1)
        pos = f"({state.x:.1f}, {state.y:.1f}, {state.z:.1f})"
        vel = f"v({state.vx:.1f}, {state.vy:.1f}, {state.vz:.1f})"
        cv2.putText(img, pos, (sx + SIDEBAR_PAD_X, debug_y + 12),
                    font, 0.3, (100, 100, 100), 1)
        cv2.putText(img, vel, (sx + SIDEBAR_PAD_X + 130, debug_y + 12),
                    font, 0.3, (100, 100, 100), 1)
