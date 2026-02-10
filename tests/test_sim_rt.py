from __future__ import annotations

import math

from cornhole_cv.geometry.board_model import BoardModel
from cornhole_cv.sim_rt.physics import GRAVITY, _board_surface_z, simulate, step
from cornhole_cv.sim_rt.types import (
    HOLED,
    OFF,
    WOODY,
    BagParams,
    BagState,
    BoardPhysics,
    SimParams,
    ThrowParams,
)


def _default_board() -> BoardModel:
    return BoardModel()


def _default_bag() -> BagParams:
    return BagParams()


def _default_board_physics() -> BoardPhysics:
    return BoardPhysics()


def _default_sim() -> SimParams:
    return SimParams(dt=0.001, fps=60, substeps=10, max_time=5.0)


def test_holed_drop() -> None:
    """Drop bag from z=12 directly over hole center. Expect HOLED."""
    board = _default_board()
    hx, hy = board.hole_center_xy_in  # (12.0, 9.0)
    throw = ThrowParams(
        release_x_in=hx,
        release_y_in=hy,
        release_z_in=12.0,
        speed_in_s=0.0,
        elevation_deg=90.0,
        azimuth_deg=0.0,
    )
    frames = simulate(board, throw, _default_bag(), _default_board_physics(), _default_sim())
    assert frames[-1].terminal == HOLED


def test_off_board() -> None:
    """Throw aimed far off the board. Expect OFF."""
    board = _default_board()
    throw = ThrowParams(
        release_x_in=-50.0,
        release_y_in=80.0,
        release_z_in=36.0,
        speed_in_s=100.0,
        elevation_deg=40.0,
        azimuth_deg=45.0,
    )
    frames = simulate(board, throw, _default_bag(), _default_board_physics(), _default_sim())
    assert frames[-1].terminal == OFF


def test_woody() -> None:
    """Gentle short toss onto mid-board. Expect WOODY."""
    board = _default_board()
    throw = ThrowParams(
        release_x_in=15.0,
        release_y_in=80.0,
        release_z_in=36.0,
        speed_in_s=100.0,
        elevation_deg=40.0,
        azimuth_deg=0.0,
    )
    bag = BagParams(restitution=0.1, drag=0.0)
    bp = BoardPhysics(friction=0.5, restitution=0.15)
    frames = simulate(board, throw, bag, bp, _default_sim())
    assert frames[-1].terminal == WOODY


def test_no_nans() -> None:
    """Run simulation and assert no NaN in any position/velocity across all frames."""
    board = _default_board()
    throw = ThrowParams(
        release_x_in=12.0,
        release_y_in=80.0,
        release_z_in=36.0,
        speed_in_s=100.0,
        elevation_deg=40.0,
        azimuth_deg=0.0,
    )
    frames = simulate(board, throw, _default_bag(), _default_board_physics(), _default_sim())
    for f in frames:
        for attr in ("x", "y", "z", "vx", "vy", "vz"):
            val = getattr(f, attr)
            assert not math.isnan(val), f"NaN in {attr} at t={f.time:.4f}"


def test_orientation_integration() -> None:
    """Bag with wz=1.0 rad/s: final yaw ≈ wz × flight_time."""
    board = _default_board()
    throw = ThrowParams(
        release_x_in=12.0,
        release_y_in=80.0,
        release_z_in=36.0,
        speed_in_s=100.0,
        elevation_deg=40.0,
        azimuth_deg=0.0,
        wz=1.0,
    )
    frames = simulate(board, throw, _default_bag(), _default_board_physics(), _default_sim())
    # Find approximate flight time (first frame on board or terminal)
    terminal = frames[-1]
    flight_time = terminal.time
    expected_yaw = 1.0 * flight_time  # wz * t
    assert abs(terminal.yaw - expected_yaw) < 0.1, (
        f"yaw={terminal.yaw:.3f}, expected≈{expected_yaw:.3f}"
    )


def test_gravity_freefall() -> None:
    """Drop from z=36 at y=24. Tilted board surface z ≈ 7.75. Fall height ≈ 28.25."""
    board = _default_board()
    drop_z = 36.0
    # Board surface at y=24: back_height + (front-back)*24/48 = 12 + (3.5-12)*0.5 = 7.75
    surface_z = board.back_height_in + (board.front_height_in - board.back_height_in) * 24.0 / board.length_in
    fall_h = drop_z - surface_z
    expected_t = math.sqrt(2.0 * fall_h / GRAVITY)

    throw = ThrowParams(
        release_x_in=12.0,
        release_y_in=24.0,
        release_z_in=drop_z,
        speed_in_s=0.0,
        elevation_deg=90.0,
        azimuth_deg=0.0,
    )
    # Zero restitution so bag sticks on first impact (WOODY immediately)
    bp = BoardPhysics(friction=0.5, restitution=0.0)
    sim = SimParams(dt=0.0001, fps=1000, substeps=10, max_time=3.0)
    frames = simulate(board, throw, _default_bag(), bp, sim)

    # Find the terminal frame — bag lands and stops immediately with restitution=0
    terminal_frame = frames[-1]
    assert terminal_frame.terminal == WOODY
    assert abs(terminal_frame.time - expected_t) < 0.02, (
        f"Landing time {terminal_frame.time:.4f} != expected {expected_t:.4f}"
    )


def test_friction_override() -> None:
    """step() with friction_override uses the overridden value."""
    board = _default_board()
    bag = _default_bag()
    bp = BoardPhysics(friction=0.3, restitution=0.0)

    # Create a state sliding on the tilted board surface at y=24
    surf_z = _board_surface_z(24.0, board)
    state = BagState(
        x=12.0, y=24.0, z=surf_z,
        vx=50.0, vy=0.0, vz=0.0,
        on_board=True,
    )
    dt = 0.001

    # Step with default friction (0.3)
    s_default = step(state, dt, bag, bp, board)
    # Step with high friction override (0.9)
    s_override = step(state, dt, bag, bp, board, friction_override=0.9)

    # Higher friction → more deceleration → lower vx
    assert s_override.vx < s_default.vx


def test_distance_in() -> None:
    """ThrowParams with distance_in > 0: from_config parses it."""
    cfg = {
        "release_x_in": 12.0,
        "release_y_in": 80.0,
        "release_z_in": 36.0,
        "speed_in_s": 100.0,
        "elevation_deg": 40.0,
        "azimuth_deg": 0.0,
        "distance_in": 200.0,
        "thrown_side": 2,
    }
    throw = ThrowParams.from_config(cfg)
    assert throw.distance_in == 200.0
    assert throw.thrown_side == 2
