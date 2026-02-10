from __future__ import annotations

import math

import numpy as np
import pytest

from cornhole_cv.sim_rt.geometry3d import (
    clip_edge_near,
    euler_to_rotation,
    intrinsic_from_fov,
    look_at,
    make_board_wireframe,
    make_box,
    make_circle_3d,
    make_room_wireframe,
    project_points,
    rot_x,
    rot_y,
    rot_z,
    transform_vertices,
)


# ---------------------------------------------------------------------------
# Rotation tests
# ---------------------------------------------------------------------------

def test_rot_identity():
    for fn in (rot_x, rot_y, rot_z):
        R = fn(0.0)
        np.testing.assert_allclose(R, np.eye(3), atol=1e-12)


def test_rot_z_90():
    R = rot_z(math.pi / 2)
    v = R @ np.array([1.0, 0.0, 0.0])
    np.testing.assert_allclose(v, [0.0, 1.0, 0.0], atol=1e-12)


def test_euler_to_rotation_identity():
    R = euler_to_rotation(0, 0, 0)
    np.testing.assert_allclose(R, np.eye(3), atol=1e-12)


# ---------------------------------------------------------------------------
# Camera math tests
# ---------------------------------------------------------------------------

def test_look_at_forward():
    """Camera at (0,0,10) looking at origin — point at origin → near image center."""
    eye = np.array([0.0, 0.0, 10.0])
    target = np.array([0.0, 0.0, 0.0])
    V = look_at(eye, target)
    K = intrinsic_from_fov(90.0, 200, 200)
    pts = np.array([[0.0, 0.0, 0.0]])
    pixels, depths = project_points(pts, V, K)
    assert depths[0] > 0
    np.testing.assert_allclose(pixels[0], [100.0, 100.0], atol=2.0)


def test_intrinsic_from_fov():
    K = intrinsic_from_fov(90.0, 200, 200)
    assert abs(K[0, 0] - 100.0) < 1e-9  # fx = 200/2 / tan(45°) = 100
    assert abs(K[1, 1] - 100.0) < 1e-9
    assert abs(K[0, 2] - 100.0) < 1e-9  # cx
    assert abs(K[1, 2] - 100.0) < 1e-9  # cy


def test_project_point_at_look_at():
    """Project the look-at target — should be near image center."""
    eye = np.array([10.0, 10.0, 80.0])
    target = np.array([60.0, 48.0, 0.0])
    V = look_at(eye, target)
    K = intrinsic_from_fov(60.0, 640, 360)
    pts = np.array([[60.0, 48.0, 0.0]])
    pixels, depths = project_points(pts, V, K)
    assert depths[0] > 0
    np.testing.assert_allclose(pixels[0], [320.0, 180.0], atol=5.0)


def test_project_behind_camera():
    """Point behind camera should have negative depth."""
    eye = np.array([0.0, 0.0, 10.0])
    target = np.array([0.0, 0.0, 0.0])
    V = look_at(eye, target)
    K = intrinsic_from_fov(90.0, 200, 200)
    pts = np.array([[0.0, 0.0, 20.0]])  # behind
    _, depths = project_points(pts, V, K)
    assert depths[0] < 0


# ---------------------------------------------------------------------------
# Clipping tests
# ---------------------------------------------------------------------------

def test_clip_edge_both_behind():
    p1 = np.array([0.0, 0.0, -5.0])
    p2 = np.array([1.0, 0.0, -2.0])
    _, _, visible = clip_edge_near(p1, p2, near=1.0)
    assert not visible


def test_clip_edge_one_behind():
    p1 = np.array([0.0, 0.0, -1.0])
    p2 = np.array([0.0, 0.0, 5.0])
    c1, c2, visible = clip_edge_near(p1, p2, near=1.0)
    assert visible
    assert abs(c1[2] - 1.0) < 1e-9
    np.testing.assert_allclose(c2, p2)


def test_clip_edge_both_in_front():
    p1 = np.array([0.0, 0.0, 2.0])
    p2 = np.array([1.0, 0.0, 5.0])
    c1, c2, visible = clip_edge_near(p1, p2, near=1.0)
    assert visible
    np.testing.assert_allclose(c1, p1)
    np.testing.assert_allclose(c2, p2)


# ---------------------------------------------------------------------------
# Wireframe builder tests
# ---------------------------------------------------------------------------

def test_make_box():
    verts, edges = make_box(2.0, 3.0, 4.0)
    assert verts.shape == (8, 3)
    assert len(edges) == 12


def test_make_board_wireframe():
    verts, edges = make_board_wireframe(24.0, 48.0, 0.5, 12.0, 9.0, 3.0)
    # 8 box verts + 24 hole verts = 32
    assert verts.shape[0] == 32
    assert len(edges) == 12 + 24


def test_make_room_wireframe():
    verts, edges = make_room_wireframe(120.0, 360.0, 96.0)
    assert verts.shape == (8, 3)
    assert len(edges) == 12


def test_make_circle_3d():
    center = np.array([0.0, 0.0, 0.0])
    verts, edges = make_circle_3d(center, 5.0, np.array([0, 0, 1]), n_segments=16)
    assert verts.shape == (16, 3)
    assert len(edges) == 16
    # All verts should be at radius 5 from center
    dists = np.linalg.norm(verts - center, axis=1)
    np.testing.assert_allclose(dists, 5.0, atol=1e-10)


# ---------------------------------------------------------------------------
# Transform test
# ---------------------------------------------------------------------------

def test_transform_vertices():
    verts = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    R = np.eye(3)
    t = np.array([10.0, 20.0, 30.0])
    result = transform_vertices(verts, R, t)
    expected = np.array([[11.0, 20.0, 30.0], [10.0, 21.0, 30.0]])
    np.testing.assert_allclose(result, expected, atol=1e-12)


# ---------------------------------------------------------------------------
# Integration: 4 corner cameras all see board center
# ---------------------------------------------------------------------------

def test_four_cameras_see_board_center():
    """Board center projects within image bounds for all 4 corner cameras."""
    room_w, room_d, room_ceil = 120.0, 360.0, 96.0
    board_center = np.array([60.0, 48.0, 0.0])
    h = 0.95 * room_ceil
    corners = [
        np.array([0, 0, h]),
        np.array([room_w, 0, h]),
        np.array([room_w, room_d, h]),
        np.array([0, room_d, h]),
    ]
    view_w, view_h = 500, 360
    K = intrinsic_from_fov(60.0, view_w, view_h)

    for eye in corners:
        V = look_at(eye, board_center)
        pts = np.array([board_center])
        pixels, depths = project_points(pts, V, K)
        assert depths[0] > 0, f"Board center behind camera at {eye}"
        px, py = pixels[0]
        assert 0 <= px <= view_w, f"px={px} out of bounds for camera at {eye}"
        assert 0 <= py <= view_h, f"py={py} out of bounds for camera at {eye}"


# ---------------------------------------------------------------------------
# Board-local to world mapping test
# ---------------------------------------------------------------------------

def test_grid_output_dimensions():
    """render_frame_3d returns correct image dimensions."""
    from cornhole_cv.geometry.board_model import BoardModel
    from cornhole_cv.sim_rt.camera import make_corner_cameras
    from cornhole_cv.sim_rt.renderer3d import Scene3D, render_frame_3d
    from cornhole_cv.sim_rt.types import BagParams, BagState, Render3DParams, RoomParams

    board = BoardModel()
    bag = BagParams()
    room = RoomParams()
    render3d = Render3DParams(grid_width=1280, grid_height=720, sidebar_width=280)
    scene = Scene3D(board, bag, room)
    view_area_w = render3d.grid_width - render3d.sidebar_width
    cell_w = view_area_w // 2
    cell_h = render3d.grid_height // 2
    cameras = make_corner_cameras(
        room.width_in, room.depth_in, room.ceiling_in,
        (room.board_center_x_in, room.board_center_y_in, 0.0),
        60.0, cell_w, cell_h,
    )
    state = BagState()
    img = render_frame_3d(state, [], cameras, scene, render3d, 0, True)
    assert img.shape == (720, 1280, 3)


def test_board_local_to_world():
    """Board center in local coords maps to room.board_center_{x,y}."""
    board_w, board_l = 24.0, 48.0
    center_x, center_y = 60.0, 48.0
    offset_x = center_x - board_w / 2
    offset_y = center_y - board_l / 2

    # Board center in local coords
    local_cx, local_cy = board_w / 2, board_l / 2
    world_x = local_cx + offset_x
    world_y = local_cy + offset_y
    assert abs(world_x - center_x) < 1e-9
    assert abs(world_y - center_y) < 1e-9
