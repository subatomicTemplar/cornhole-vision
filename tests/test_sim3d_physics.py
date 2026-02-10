from __future__ import annotations

import math

import numpy as np

from cornhole_cv.geometry.board_model import BoardModel
from cornhole_cv.sim3d.physics import compute_initial_velocity_in_s, simulate_throw
from cornhole_cv.sim3d.types import BagParams, PhysicsParams, ThrowParams


def _board() -> BoardModel:
    return BoardModel()


def test_initial_velocity_straight_ahead() -> None:
    """Azimuth=0, elevation=0 → pure -vy."""
    throw = ThrowParams(speed_in_s=100.0, elevation_deg=0.0, azimuth_deg=0.0)
    vel = compute_initial_velocity_in_s(throw)
    assert abs(vel[0]) < 1e-10  # vx ~ 0
    assert vel[1] < 0  # -y direction
    assert abs(vel[1] + 100.0) < 1e-10  # vy = -100
    assert abs(vel[2]) < 1e-10  # vz ~ 0


def test_initial_velocity_with_elevation() -> None:
    """Elevation=45 → vy and vz split."""
    throw = ThrowParams(speed_in_s=100.0, elevation_deg=45.0, azimuth_deg=0.0)
    vel = compute_initial_velocity_in_s(throw)
    expected_horiz = 100.0 * math.cos(math.radians(45))
    expected_vert = 100.0 * math.sin(math.radians(45))
    assert abs(vel[0]) < 1e-10
    assert abs(vel[1] + expected_horiz) < 0.01
    assert abs(vel[2] - expected_vert) < 0.01


def test_throw_off_board() -> None:
    """Large azimuth → misses the board entirely → OFF."""
    throw = ThrowParams(
        release_x_in=12.0,
        release_y_in=300.0,
        release_z_in=60.0,
        speed_in_s=300.0,
        elevation_deg=28.0,
        azimuth_deg=45.0,
    )
    result = simulate_throw(_board(), throw, PhysicsParams())
    assert result.terminal_state == "OFF"


def test_throw_woody() -> None:
    """Short-range throw off-center → lands on board, slides, stops → WOODY."""
    throw = ThrowParams(
        release_x_in=3.0,
        release_y_in=80.0,
        release_z_in=60.0,
        speed_in_s=100.0,
        elevation_deg=40.0,
        azimuth_deg=0.0,
    )
    phys = PhysicsParams(slide_mu=0.5, stop_speed_in_s=10.0)
    result = simulate_throw(_board(), throw, phys)
    assert result.terminal_state == "WOODY"
    # Final pos should be on the board
    tx, ty, tz = result.terminal_pos_in
    assert 0.0 <= tx <= 24.0
    assert 0.0 <= ty <= 48.0


def test_throw_holed_drop() -> None:
    """Drop nearly vertically right above hole → HOLED."""
    throw = ThrowParams(
        release_x_in=12.0,
        release_y_in=9.5,
        release_z_in=24.0,
        speed_in_s=5.0,
        elevation_deg=85.0,
        azimuth_deg=0.0,
    )
    phys = PhysicsParams()
    result = simulate_throw(_board(), throw, phys)
    assert result.terminal_state == "HOLED"


def test_sliding_deceleration() -> None:
    """During the slide phase, later steps cover less distance than earlier ones."""
    throw = ThrowParams(
        release_x_in=3.0,
        release_y_in=80.0,
        release_z_in=60.0,
        speed_in_s=100.0,
        elevation_deg=40.0,
        azimuth_deg=0.0,
    )
    phys = PhysicsParams(slide_mu=0.3, stop_speed_in_s=2.0)
    result = simulate_throw(_board(), throw, phys)

    # Gather slide positions
    slide_positions = [
        result.positions_in[i]
        for i in range(len(result.phase))
        if result.phase[i] == "slide"
    ]
    if len(slide_positions) >= 10:
        dists = [
            float(np.linalg.norm(slide_positions[i + 1][:2] - slide_positions[i][:2]))
            for i in range(len(slide_positions) - 1)
        ]
        # First few steps should cover more distance than last few
        early = sum(dists[:5])
        late = sum(dists[-5:])
        assert early > late


def test_velocity_override_direct_vector() -> None:
    """When velocity_in_s is set, speed/elevation/azimuth are ignored."""
    throw = ThrowParams(
        speed_in_s=999.0,
        elevation_deg=99.0,
        azimuth_deg=99.0,
        velocity_in_s=(0.0, -200.0, 50.0),
    )
    vel = compute_initial_velocity_in_s(throw)
    assert abs(vel[0] - 0.0) < 1e-10
    assert abs(vel[1] - (-200.0)) < 1e-10
    assert abs(vel[2] - 50.0) < 1e-10


def test_velocity_override_none_falls_through() -> None:
    """When velocity_in_s is None, the speed+angles path is used."""
    throw = ThrowParams(speed_in_s=100.0, elevation_deg=0.0, azimuth_deg=0.0)
    assert throw.velocity_in_s is None
    vel = compute_initial_velocity_in_s(throw)
    assert abs(vel[1] + 100.0) < 1e-10


def test_bag_params_defaults_preserve_behavior() -> None:
    """Passing BagParams() (all defaults) gives same result as bag=None."""
    throw = ThrowParams(
        release_x_in=3.0,
        release_y_in=80.0,
        release_z_in=60.0,
        speed_in_s=100.0,
        elevation_deg=40.0,
        azimuth_deg=0.0,
    )
    phys = PhysicsParams(slide_mu=0.5, stop_speed_in_s=10.0)
    board = _board()

    result_none = simulate_throw(board, throw, phys, bag=None)
    result_default = simulate_throw(board, throw, phys, bag=BagParams())

    assert result_none.terminal_state == result_default.terminal_state
    np.testing.assert_allclose(
        result_none.terminal_pos_in, result_default.terminal_pos_in, atol=1e-6
    )


def test_simulate_with_velocity_override() -> None:
    """Simulation works end-to-end with a direct velocity vector."""
    throw = ThrowParams(
        release_x_in=12.0,
        release_y_in=80.0,
        release_z_in=40.0,
        velocity_in_s=(0.0, -100.0, 50.0),
    )
    phys = PhysicsParams(slide_mu=0.5, stop_speed_in_s=10.0)
    result = simulate_throw(_board(), throw, phys)
    assert result.terminal_state in ("WOODY", "HOLED", "OFF")
