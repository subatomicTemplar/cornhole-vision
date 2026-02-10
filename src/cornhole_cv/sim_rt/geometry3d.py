from __future__ import annotations

import math

import numpy as np


# ---------------------------------------------------------------------------
# Rotation matrices
# ---------------------------------------------------------------------------

def rot_x(angle_rad: float) -> np.ndarray:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.array([
        [1, 0, 0],
        [0, c, -s],
        [0, s, c],
    ], dtype=np.float64)


def rot_y(angle_rad: float) -> np.ndarray:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.array([
        [c, 0, s],
        [0, 1, 0],
        [-s, 0, c],
    ], dtype=np.float64)


def rot_z(angle_rad: float) -> np.ndarray:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.array([
        [c, -s, 0],
        [s, c, 0],
        [0, 0, 1],
    ], dtype=np.float64)


def euler_to_rotation(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
    return rot_z(yaw) @ rot_y(pitch) @ rot_x(roll)


# ---------------------------------------------------------------------------
# Camera math
# ---------------------------------------------------------------------------

def look_at(
    eye: np.ndarray,
    target: np.ndarray,
    up: np.ndarray | None = None,
) -> np.ndarray:
    """Compute a 4x4 view matrix (world → camera).

    Camera convention: +x right, +y down, +z forward.
    """
    if up is None:
        up = np.array([0.0, 0.0, 1.0])
    eye = np.asarray(eye, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    up = np.asarray(up, dtype=np.float64)

    forward = target - eye
    fwd_len = np.linalg.norm(forward)
    if fwd_len < 1e-12:
        forward = np.array([0.0, 0.0, -1.0])
    else:
        forward = forward / fwd_len

    # Degenerate case: looking straight up/down
    right = np.cross(forward, up)
    if np.linalg.norm(right) < 1e-9:
        up = np.array([0.0, 1.0, 0.0])
        right = np.cross(forward, up)
    right = right / np.linalg.norm(right)

    down = np.cross(forward, right)

    R = np.stack([right, down, forward], axis=0)  # 3x3
    t = -R @ eye

    V = np.eye(4, dtype=np.float64)
    V[:3, :3] = R
    V[:3, 3] = t
    return V


def intrinsic_from_fov(fov_deg: float, width: int, height: int) -> np.ndarray:
    """Build a 3x3 intrinsic matrix K from field-of-view."""
    f = (width / 2.0) / math.tan(math.radians(fov_deg) / 2.0)
    return np.array([
        [f, 0, width / 2.0],
        [0, f, height / 2.0],
        [0, 0, 1],
    ], dtype=np.float64)


# ---------------------------------------------------------------------------
# Projection
# ---------------------------------------------------------------------------

def project_points(
    points_world: np.ndarray,
    V: np.ndarray,
    K: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Project (N,3) world points → (N,2) pixels and (N,) depths."""
    N = points_world.shape[0]
    ones = np.ones((N, 1), dtype=np.float64)
    pts_h = np.hstack([points_world, ones])  # (N,4)
    cam = (V @ pts_h.T).T  # (N,4) → keep xyz
    cam3 = cam[:, :3]  # (N,3)

    depths = cam3[:, 2].copy()
    # Project: pixel = K @ cam3 / z
    proj = (K @ cam3.T).T  # (N,3)
    z = proj[:, 2:3]
    z_safe = np.where(np.abs(z) < 1e-12, 1e-12, z)
    pixels = proj[:, :2] / z_safe

    return pixels, depths


def clip_edge_near(
    p1_cam: np.ndarray,
    p2_cam: np.ndarray,
    near: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Clip a line segment against the near plane (z=near).

    Returns (clipped_p1, clipped_p2, visible).
    """
    z1, z2 = p1_cam[2], p2_cam[2]
    if z1 < near and z2 < near:
        return p1_cam, p2_cam, False
    if z1 >= near and z2 >= near:
        return p1_cam, p2_cam, True

    # One behind, one in front — interpolate
    t = (near - z1) / (z2 - z1)
    clipped = p1_cam + t * (p2_cam - p1_cam)
    if z1 < near:
        return clipped, p2_cam, True
    else:
        return p1_cam, clipped, True


# ---------------------------------------------------------------------------
# Wireframe builders
# ---------------------------------------------------------------------------

def make_box(w: float, d: float, h: float) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Axis-aligned box from origin: x=[0,w], y=[0,d], z=[0,h].

    Returns (verts (8,3), edges list of (i,j)).
    """
    verts = np.array([
        [0, 0, 0], [w, 0, 0], [w, d, 0], [0, d, 0],  # bottom
        [0, 0, h], [w, 0, h], [w, d, h], [0, d, h],    # top
    ], dtype=np.float64)
    edges = [
        # bottom face
        (0, 1), (1, 2), (2, 3), (3, 0),
        # top face
        (4, 5), (5, 6), (6, 7), (7, 4),
        # vertical edges
        (0, 4), (1, 5), (2, 6), (3, 7),
    ]
    return verts, edges


def make_circle_3d(
    center: np.ndarray,
    radius: float,
    normal: np.ndarray,
    n_segments: int = 24,
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Polygon ring approximating a circle in 3D.

    Returns (verts (n_segments,3), edges list).
    """
    normal = np.asarray(normal, dtype=np.float64)
    normal = normal / np.linalg.norm(normal)
    center = np.asarray(center, dtype=np.float64)

    # Find two perpendicular vectors in the circle plane
    if abs(normal[0]) < 0.9:
        ref = np.array([1.0, 0.0, 0.0])
    else:
        ref = np.array([0.0, 1.0, 0.0])
    u = np.cross(normal, ref)
    u = u / np.linalg.norm(u)
    v = np.cross(normal, u)

    verts = np.empty((n_segments, 3), dtype=np.float64)
    for i in range(n_segments):
        angle = 2.0 * math.pi * i / n_segments
        verts[i] = center + radius * (math.cos(angle) * u + math.sin(angle) * v)

    edges = [(i, (i + 1) % n_segments) for i in range(n_segments)]
    return verts, edges


def make_board_wireframe(
    board_w: float,
    board_l: float,
    thickness: float,
    hole_cx: float,
    hole_cy: float,
    hole_r: float,
    front_height: float = 0.0,
    back_height: float = 0.0,
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Board box + hole circle, in board-local coords.

    When front_height and back_height are both 0, board sits on z=0
    with top surface at z=thickness (flat). Otherwise, vertices get z
    from a height gradient: back (y=0) at back_height, front (y=length)
    at front_height.
    """
    tilted = (front_height > 0.0 or back_height > 0.0)

    if tilted:
        # Build 8 box vertices with height gradient
        # z_base(y) = back_height + (front_height - back_height) * y / board_l
        def _z_base(y: float) -> float:
            return back_height + (front_height - back_height) * y / board_l

        box_verts = np.array([
            # bottom face (underside of board)
            [0,       0,       _z_base(0) - thickness],
            [board_w, 0,       _z_base(0) - thickness],
            [board_w, board_l, _z_base(board_l) - thickness],
            [0,       board_l, _z_base(board_l) - thickness],
            # top face (playing surface)
            [0,       0,       _z_base(0)],
            [board_w, 0,       _z_base(0)],
            [board_w, board_l, _z_base(board_l)],
            [0,       board_l, _z_base(board_l)],
        ], dtype=np.float64)
        box_edges = [
            (0, 1), (1, 2), (2, 3), (3, 0),
            (4, 5), (5, 6), (6, 7), (7, 4),
            (0, 4), (1, 5), (2, 6), (3, 7),
        ]

        # Hole on tilted surface
        hole_y = hole_cy
        hole_z = _z_base(hole_y)
        hole_center = np.array([hole_cx, hole_y, hole_z])
        # Tilted surface normal: perpendicular to the slope
        tilt_angle = math.atan2(back_height - front_height, board_l)
        hole_normal = np.array([0.0, -math.sin(tilt_angle), math.cos(tilt_angle)])
    else:
        box_verts, box_edges = make_box(board_w, board_l, thickness)
        hole_center = np.array([hole_cx, hole_cy, thickness])
        hole_normal = np.array([0.0, 0.0, 1.0])

    circle_verts, circle_edges = make_circle_3d(
        hole_center, hole_r, hole_normal,
    )
    # Offset circle edge indices
    offset = len(box_verts)
    circle_edges_offset = [(i + offset, j + offset) for i, j in circle_edges]
    verts = np.vstack([box_verts, circle_verts])
    edges = box_edges + circle_edges_offset
    return verts, edges


def make_bag_wireframe(
    w: float, h: float, thickness: float,
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Bag as a box centered at origin."""
    verts, edges = make_box(w, h, thickness)
    # Center at origin
    verts -= np.array([w / 2, h / 2, thickness / 2])
    return verts, edges


def _make_face_grid(
    origin: np.ndarray,
    u_axis: np.ndarray,
    v_axis: np.ndarray,
    u_len: float,
    v_len: float,
    n_polys: int,
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Build a subdivided quad face as a vertex grid + edges.

    origin: corner of the face
    u_axis, v_axis: unit directions along the face
    u_len, v_len: extent in each direction
    n_polys: target number of quads (grid = floor(sqrt(n)))
    """
    g = max(1, int(math.floor(math.sqrt(n_polys))))
    nu, nv = g, g

    verts = np.empty(((nu + 1) * (nv + 1), 3), dtype=np.float64)
    idx = 0
    for iv in range(nv + 1):
        for iu in range(nu + 1):
            verts[idx] = origin + u_axis * (iu * u_len / nu) + v_axis * (iv * v_len / nv)
            idx += 1

    edges: list[tuple[int, int]] = []
    cols = nu + 1
    # Horizontal edges
    for iv in range(nv + 1):
        for iu in range(nu):
            edges.append((iv * cols + iu, iv * cols + iu + 1))
    # Vertical edges
    for iv in range(nv):
        for iu in range(nu + 1):
            edges.append((iv * cols + iu, (iv + 1) * cols + iu))

    return verts, edges


def make_bag_mesh(
    dims_l: float,
    dims_w: float,
    dims_t: float,
    side1_polys: int = 4,
    side2_polys: int = 4,
    other_polys: int = 2,
) -> tuple[np.ndarray, list[tuple[int, int]], np.ndarray, np.ndarray]:
    """Subdivided bag mesh centered at origin.

    Returns (verts, edges, side1_center, side2_center).
    """
    hl, hw, ht = dims_l / 2.0, dims_w / 2.0, dims_t / 2.0

    all_verts: list[np.ndarray] = []
    all_edges: list[tuple[int, int]] = []
    offset = 0

    def _add_face(origin: np.ndarray, u: np.ndarray, v: np.ndarray,
                  u_len: float, v_len: float, n_polys: int) -> None:
        nonlocal offset
        v_arr, e_arr = _make_face_grid(origin, u, v, u_len, v_len, n_polys)
        all_verts.append(v_arr)
        all_edges.extend([(i + offset, j + offset) for i, j in e_arr])
        offset += len(v_arr)

    ux = np.array([1.0, 0.0, 0.0])
    uy = np.array([0.0, 1.0, 0.0])
    uz = np.array([0.0, 0.0, 1.0])

    # Side 1: +z face (z = +ht)
    _add_face(np.array([-hl, -hw, ht]), ux, uy, dims_l, dims_w, side1_polys)

    # Side 2: -z face (z = -ht)
    _add_face(np.array([-hl, -hw, -ht]), ux, uy, dims_l, dims_w, side2_polys)

    # Front face: y = -hw
    _add_face(np.array([-hl, -hw, -ht]), ux, uz, dims_l, dims_t, other_polys)

    # Back face: y = +hw
    _add_face(np.array([-hl, hw, -ht]), ux, uz, dims_l, dims_t, other_polys)

    # Left face: x = -hl
    _add_face(np.array([-hl, -hw, -ht]), uy, uz, dims_w, dims_t, other_polys)

    # Right face: x = +hl
    _add_face(np.array([hl, -hw, -ht]), uy, uz, dims_w, dims_t, other_polys)

    verts = np.vstack(all_verts)
    side1_center = np.array([0.0, 0.0, ht])
    side2_center = np.array([0.0, 0.0, -ht])

    return verts, all_edges, side1_center, side2_center


def make_room_wireframe(
    w: float, d: float, ceiling: float,
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Room wireframe from origin."""
    return make_box(w, d, ceiling)


# ---------------------------------------------------------------------------
# Transform
# ---------------------------------------------------------------------------

def transform_vertices(
    verts: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
) -> np.ndarray:
    """Apply rotation R (3x3) and translation t (3,) to (N,3) vertices."""
    return (R @ verts.T).T + np.asarray(t, dtype=np.float64)
