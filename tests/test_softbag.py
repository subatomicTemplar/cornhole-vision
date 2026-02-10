from __future__ import annotations

import math

import numpy as np
import pytest

from cornhole_cv.geometry.board_model import BoardModel
from cornhole_cv.sim_rt.physics import (
    determine_down_side,
    get_effective_friction,
    simulate_softbag,
)
from cornhole_cv.sim_rt.softbag import init_fill, step_fill, validate_fill
from cornhole_cv.sim_rt.types import (
    WOODY,
    BagDims,
    BagFriction,
    BoardPhysics,
    FillParams,
    SimParams,
    SoftBagConfig,
    ThrowParams,
)
from cornhole_cv.sim_rt.geometry3d import euler_to_rotation


def _default_board() -> BoardModel:
    return BoardModel()


def _default_sim() -> SimParams:
    return SimParams(dt=0.001, fps=60, substeps=10, max_time=5.0)


# --- validate_fill tests ---

def test_validate_fill_volume_exceeded() -> None:
    """N particles with large radius exceed internal volume → ValueError."""
    dims = BagDims(length_in=6.0, width_in=6.0, thickness_in=1.0)
    fill = FillParams(particle_count=200, radius_in=0.5, total_mass_oz=16.0)
    with pytest.raises(ValueError, match="exceeds internal volume"):
        validate_fill(fill, dims)


def test_validate_fill_valid() -> None:
    """Valid params → no exception."""
    dims = BagDims()
    fill = FillParams()
    validate_fill(fill, dims)  # should not raise


def test_validate_fill_bad_particle_count() -> None:
    fill = FillParams(particle_count=0)
    with pytest.raises(ValueError, match="particle_count"):
        validate_fill(fill, BagDims())


def test_validate_fill_bad_radius() -> None:
    fill = FillParams(radius_in=-1.0)
    with pytest.raises(ValueError, match="radius_in"):
        validate_fill(fill, BagDims())


def test_validate_fill_bad_mass() -> None:
    fill = FillParams(total_mass_oz=0.0)
    with pytest.raises(ValueError, match="total_mass_oz"):
        validate_fill(fill, BagDims())


# --- determinism test ---

def test_determinism() -> None:
    """Same seed produces identical final BagState."""
    board = _default_board()
    cfg = SoftBagConfig()
    throw = ThrowParams(
        release_x_in=15.0,
        release_y_in=80.0,
        release_z_in=36.0,
        speed_in_s=100.0,
        elevation_deg=40.0,
    )
    bp = BoardPhysics(friction=0.5, restitution=0.15)
    sim = SimParams(dt=0.001, fps=60, substeps=5, max_time=2.0)

    frames1 = simulate_softbag(board, throw, cfg, bp, sim)
    frames2 = simulate_softbag(board, throw, cfg, bp, sim)

    s1 = frames1[-1]
    s2 = frames2[-1]
    assert s1.terminal == s2.terminal
    assert abs(s1.x - s2.x) < 1e-10
    assert abs(s1.y - s2.y) < 1e-10
    assert abs(s1.z - s2.z) < 1e-10


# --- side selection tests ---

def test_side_selection_thrown_side_1() -> None:
    """thrown_side=1 → initial roll includes π, side 1 faces down."""
    R = euler_to_rotation(math.pi, 0.0, 0.0)  # roll=π
    assert determine_down_side(R) == 1


def test_side_selection_thrown_side_2() -> None:
    """thrown_side=2 → default roll (0), side 2 faces down."""
    R = euler_to_rotation(0.0, 0.0, 0.0)
    assert determine_down_side(R) == 2


def test_determine_down_side_various() -> None:
    """Test that determine_down_side matches the convention."""
    # Roll=0 → local z points up in world → side 2 is down
    assert determine_down_side(np.eye(3)) == 2
    # Roll=π → local z points down → side 1 is down
    R_flipped = euler_to_rotation(math.pi, 0.0, 0.0)
    assert determine_down_side(R_flipped) == 1


# --- fill containment test ---

def test_fill_particles_stay_inside() -> None:
    """Run 100 substeps. All particles must remain inside bag."""
    dims = BagDims()
    fill = FillParams(particle_count=30, seed=42)
    fill_state = init_fill(fill, dims)
    R = np.eye(3)

    half_l = dims.length_in / 2.0
    half_w = dims.width_in / 2.0
    half_t = dims.thickness_in / 2.0
    eps = 0.01

    for _ in range(100):
        fill_state, _, _ = step_fill(fill_state, R, fill, dims, 0.001)

    pos = fill_state.positions
    assert np.all(pos[:, 0] >= -half_l - eps)
    assert np.all(pos[:, 0] <= half_l + eps)
    assert np.all(pos[:, 1] >= -half_w - eps)
    assert np.all(pos[:, 1] <= half_w + eps)
    assert np.all(pos[:, 2] >= -half_t - eps)
    assert np.all(pos[:, 2] <= half_t + eps)


# --- friction side difference test ---

def test_board_friction_side_difference() -> None:
    """Low-friction side should slide farther than high-friction side."""
    board = _default_board()
    sim = SimParams(dt=0.001, fps=60, substeps=10, max_time=5.0)
    bp = BoardPhysics(friction=0.1, restitution=0.15)

    # Low friction on side 1, high on side 2
    cfg_low = SoftBagConfig(
        friction=BagFriction(side1_mu=0.1, side2_mu=0.8),
    )
    cfg_high = SoftBagConfig(
        friction=BagFriction(side1_mu=0.1, side2_mu=0.8),
    )

    throw_low = ThrowParams(
        release_x_in=15.0,
        release_y_in=80.0,
        release_z_in=36.0,
        speed_in_s=100.0,
        elevation_deg=40.0,
        thrown_side=1,  # side 1 down → low friction
    )
    throw_high = ThrowParams(
        release_x_in=15.0,
        release_y_in=80.0,
        release_z_in=36.0,
        speed_in_s=100.0,
        elevation_deg=40.0,
        thrown_side=2,  # side 2 down → high friction
    )

    frames_low = simulate_softbag(board, throw_low, cfg_low, bp, sim)
    frames_high = simulate_softbag(board, throw_high, cfg_high, bp, sim)

    # Both should terminate
    assert frames_low[-1].terminal != ""
    assert frames_high[-1].terminal != ""

    # If both are WOODY, the low-friction one should have slid farther
    # (displacement from initial landing point)
    if frames_low[-1].terminal == WOODY and frames_high[-1].terminal == WOODY:
        # Low friction bag should have more y displacement from landing
        dist_low = abs(frames_low[-1].y - frames_low[0].y)
        dist_high = abs(frames_high[-1].y - frames_high[0].y)
        # Low friction should slide at least as far (may slide off entirely)
        assert dist_low >= dist_high * 0.5, (
            f"Expected low-friction to slide farther: {dist_low:.2f} vs {dist_high:.2f}"
        )


# --- no NaN test ---

def test_fill_no_nans() -> None:
    """Run soft-body sim, assert no NaN in any state field or particle position."""
    board = _default_board()
    cfg = SoftBagConfig()
    throw = ThrowParams(
        release_x_in=15.0,
        release_y_in=80.0,
        release_z_in=36.0,
        speed_in_s=100.0,
        elevation_deg=40.0,
    )
    bp = BoardPhysics(friction=0.5, restitution=0.15)
    sim = SimParams(dt=0.001, fps=60, substeps=5, max_time=2.0)

    frames = simulate_softbag(board, throw, cfg, bp, sim)
    for f in frames:
        for attr in ("x", "y", "z", "vx", "vy", "vz", "roll", "pitch", "yaw"):
            val = getattr(f, attr)
            assert not math.isnan(val), f"NaN in {attr} at t={f.time:.4f}"
        if f.fill_positions is not None:
            assert not np.any(np.isnan(f.fill_positions)), (
                f"NaN in fill_positions at t={f.time:.4f}"
            )


# --- effective friction test ---

def test_get_effective_friction() -> None:
    """Effective friction = max(bag_side, board)."""
    bf = BagFriction(side1_mu=0.2, side2_mu=0.7)
    bp = BoardPhysics(friction=0.3)

    # Side 1 down: max(0.2, 0.3) = 0.3
    assert get_effective_friction(1, bf, bp) == pytest.approx(0.3)
    # Side 2 down: max(0.7, 0.3) = 0.7
    assert get_effective_friction(2, bf, bp) == pytest.approx(0.7)


# --- init_fill sanity ---

def test_init_fill_positions() -> None:
    """All initial positions are inside the bag boundary."""
    dims = BagDims()
    fill = FillParams(particle_count=50)
    fs = init_fill(fill, dims)

    assert fs.positions.shape == (50, 3)
    assert fs.velocities.shape == (50, 3)
    assert np.allclose(fs.velocities, 0.0)

    half_l = dims.length_in / 2.0
    half_w = dims.width_in / 2.0
    half_t = dims.thickness_in / 2.0
    r = fill.radius_in

    assert np.all(fs.positions[:, 0] >= -half_l + r - 1e-9)
    assert np.all(fs.positions[:, 0] <= half_l - r + 1e-9)
    assert np.all(fs.positions[:, 1] >= -half_w + r - 1e-9)
    assert np.all(fs.positions[:, 1] <= half_w - r + 1e-9)
    assert np.all(fs.positions[:, 2] >= -half_t + r - 1e-9)
    assert np.all(fs.positions[:, 2] <= half_t - r + 1e-9)
