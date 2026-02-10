from __future__ import annotations

import math

import numpy as np
import pytest

from cornhole_cv.geometry.board_model import BoardModel, validate_board_regulation
from cornhole_cv.sim_rt.physics import (
    GRAVITY,
    OFF,
    WOODY,
    _board_surface_z,
    simulate,
    simulate_board_phase,
    simulate_softbag,
    step,
)
from cornhole_cv.sim_rt.geometry3d import make_board_wireframe
from cornhole_cv.sim_rt.interactive import (
    _build_params,
    _build_team_editable_params,
    _make_softbag_cfg,
)
from cornhole_cv.sim_rt.types import (
    HOLED,
    WOODY,
    BagDims,
    BagEntity,
    BagFriction,
    BagParams,
    BagState,
    BoardPhysics,
    FillParams,
    SimParams,
    SoftBagConfig,
    TeamConfig,
    ThrowParams,
    validate_bag_regulation,
)


# --- Regulation validation tests ---


def test_board_regulation_default_passes() -> None:
    """Default BoardModel is regulation-compliant."""
    validate_board_regulation(BoardModel())


def test_board_regulation_length_too_short() -> None:
    board = BoardModel(length_in=47.0)
    with pytest.raises(ValueError, match="length_in"):
        validate_board_regulation(board)


def test_board_regulation_width_too_wide() -> None:
    board = BoardModel(width_in=25.0)
    with pytest.raises(ValueError, match="width_in"):
        validate_board_regulation(board)


def test_board_regulation_hole_too_small() -> None:
    board = BoardModel(hole_diameter_in=5.0)
    with pytest.raises(ValueError, match="hole_diameter_in"):
        validate_board_regulation(board)


def test_board_regulation_hole_center_off() -> None:
    board = BoardModel(hole_center_from_top_in=8.0)
    with pytest.raises(ValueError, match="hole_center_from_top_in"):
        validate_board_regulation(board)


def test_board_regulation_front_height() -> None:
    board = BoardModel(front_height_in=2.0)
    with pytest.raises(ValueError, match="front_height_in"):
        validate_board_regulation(board)


def test_board_regulation_back_height() -> None:
    board = BoardModel(back_height_in=13.0)
    with pytest.raises(ValueError, match="back_height_in"):
        validate_board_regulation(board)


def test_board_regulation_multiple_errors() -> None:
    """Multiple violations reported in one error."""
    board = BoardModel(length_in=40.0, width_in=20.0)
    with pytest.raises(ValueError, match="length_in.*width_in"):
        validate_board_regulation(board)


def test_bag_regulation_default_passes() -> None:
    """Default BagDims + FillParams are regulation-compliant."""
    validate_bag_regulation(BagDims(), FillParams(total_mass_oz=15.0))


def test_bag_regulation_too_heavy() -> None:
    dims = BagDims()
    fill = FillParams(total_mass_oz=17.0)
    with pytest.raises(ValueError, match="total_mass_oz"):
        validate_bag_regulation(dims, fill)


def test_bag_regulation_too_light() -> None:
    dims = BagDims()
    fill = FillParams(total_mass_oz=13.0)
    with pytest.raises(ValueError, match="total_mass_oz"):
        validate_bag_regulation(dims, fill)


def test_bag_regulation_too_large() -> None:
    dims = BagDims(length_in=7.0)
    with pytest.raises(ValueError, match="length_in"):
        validate_bag_regulation(dims)


def test_bag_regulation_too_thick() -> None:
    dims = BagDims(thickness_in=2.0)
    with pytest.raises(ValueError, match="thickness_in"):
        validate_bag_regulation(dims)


# --- BagEntity tests ---


def test_bag_entity_creation() -> None:
    """BagEntity holds team_id, color, state, settled flag."""
    state = BagState(x=12.0, y=24.0, z=0.0, terminal=WOODY)
    entity = BagEntity(
        team_id=0,
        color_bgr=(50, 50, 220),
        state=state,
        settled=True,
    )
    assert entity.team_id == 0
    assert entity.settled
    assert entity.state.terminal == WOODY


# --- TeamConfig tests ---


def test_team_config_from_config() -> None:
    cfg = {
        "name": "B",
        "color_bgr": [220, 120, 50],
        "spawn_x_in": 30.0,
        "spawn_y_in": 80.0,
    }
    team = TeamConfig.from_config(cfg)
    assert team.name == "B"
    assert team.color_bgr == (220, 120, 50)
    assert team.spawn_x_in == 30.0


def test_team_config_defaults() -> None:
    team = TeamConfig()
    assert team.name == "A"
    assert team.spawn_x_in == -6.0


# --- Multi-bag persistence tests ---


def test_settled_bags_accumulate() -> None:
    """Simulate WOODY throws → bags persist as settled entities."""
    board = BoardModel()
    throw = ThrowParams(
        release_x_in=15.0,
        release_y_in=80.0,
        release_z_in=36.0,
        speed_in_s=100.0,
        elevation_deg=40.0,
    )
    bag = BagParams(restitution=0.1, drag=0.0)
    bp = BoardPhysics(friction=0.5, restitution=0.15)
    sim = SimParams(dt=0.001, fps=60, substeps=10, max_time=5.0)

    settled: list[BagEntity] = []
    for team_id in range(2):
        frames = simulate(board, throw, bag, bp, sim)
        if frames[-1].terminal == WOODY:
            settled.append(BagEntity(
                team_id=team_id,
                color_bgr=(50, 50, 220) if team_id == 0 else (220, 120, 50),
                state=frames[-1].copy(),
                settled=True,
            ))

    assert len(settled) >= 1  # at least one WOODY
    for entity in settled:
        assert entity.settled
        assert entity.state.terminal == WOODY


def test_team_spawn_sides() -> None:
    """Team A spawns left (x < 0), Team B spawns right (x > board width)."""
    board = BoardModel()
    team_a = TeamConfig(name="A", spawn_x_in=-6.0, spawn_y_in=80.0)
    team_b = TeamConfig(name="B", spawn_x_in=30.0, spawn_y_in=80.0)

    assert team_a.spawn_x_in < 0, "Team A should spawn left of board"
    assert team_b.spawn_x_in > board.width_in, "Team B should spawn right of board"


# --- Board model with front/back height ---


def test_board_model_heights() -> None:
    """BoardModel stores front and back heights."""
    board = BoardModel(front_height_in=3.5, back_height_in=12.0)
    assert board.front_height_in == 3.5
    assert board.back_height_in == 12.0


def test_board_from_config_with_heights() -> None:
    cfg = {
        "length_in": 48.0,
        "width_in": 24.0,
        "hole_diameter_in": 6.0,
        "hole_center_from_top_in": 9.0,
        "front_height_in": 3.5,
        "back_height_in": 12.0,
    }
    board = BoardModel.from_config(cfg)
    assert board.front_height_in == 3.5
    assert board.back_height_in == 12.0


def test_board_from_config_defaults_heights() -> None:
    """from_config uses default heights if not specified."""
    cfg = {
        "length_in": 48.0,
        "width_in": 24.0,
        "hole_diameter_in": 6.0,
        "hole_center_from_top_in": 9.0,
    }
    board = BoardModel.from_config(cfg)
    assert board.front_height_in == 3.5
    assert board.back_height_in == 12.0


# --- Board tilt tests ---


def test_board_surface_z() -> None:
    """Surface z at y=0 is 12.0, at y=48 is 3.5, at y=24 is 7.75."""
    board = BoardModel()
    assert _board_surface_z(0.0, board) == pytest.approx(12.0)
    assert _board_surface_z(48.0, board) == pytest.approx(3.5)
    assert _board_surface_z(24.0, board) == pytest.approx(7.75)


def test_board_tilt_rad() -> None:
    """Default tilt ≈ 0.176 rad (10.1°)."""
    board = BoardModel()
    expected = math.atan2(12.0 - 3.5, 48.0)
    assert board.tilt_rad == pytest.approx(expected, rel=1e-6)
    assert 0.17 < board.tilt_rad < 0.18


def test_slide_downhill_low_friction() -> None:
    """Bag on tilted surface with low friction and initial velocity slides to OFF."""
    board = BoardModel()
    bp = BoardPhysics(friction=0.05, restitution=0.0)
    bag = BagParams(restitution=0.0, drag=0.0)
    # Start sliding on mid-board with velocity above WOODY threshold
    surf_z = _board_surface_z(24.0, board)
    state = BagState(
        x=12.0, y=24.0, z=surf_z,
        vx=0.0, vy=5.0, vz=0.0,  # sliding downhill (+y toward front)
        on_board=True,
    )
    for _ in range(50000):
        state = step(state, 0.001, bag, bp, board)
        if state.terminal:
            break
    assert state.terminal == "OFF", f"Expected OFF, got {state.terminal}"


def test_slide_stays_high_friction() -> None:
    """Bag with mu > tan(tilt) stays put as WOODY."""
    board = BoardModel()
    # tan(tilt) ≈ 0.177, so friction=0.5 should hold
    bp = BoardPhysics(friction=0.5, restitution=0.0)
    bag = BagParams(restitution=0.0, drag=0.0)
    surf_z = _board_surface_z(24.0, board)
    state = BagState(
        x=12.0, y=24.0, z=surf_z,
        vx=0.0, vy=0.0, vz=0.0,
        on_board=True,
    )
    for _ in range(1000):
        state = step(state, 0.001, bag, bp, board)
        if state.terminal:
            break
    assert state.terminal == "WOODY"


def test_tilted_wireframe_vertices() -> None:
    """Board wireframe z values match heights when tilted."""
    verts, edges = make_board_wireframe(
        24.0, 48.0, 0.5, 12.0, 9.0, 3.0,
        front_height=3.5, back_height=12.0,
    )
    # Top face vertices (indices 4-7)
    # y=0 (back) should be at z=12.0
    back_top = [v for v in verts[:8] if v[1] == 0.0 and v[2] == pytest.approx(12.0)]
    assert len(back_top) >= 1, "No back vertices at z=12.0"
    # y=48 (front) should be at z=3.5
    front_top = [v for v in verts[:8] if v[1] == 48.0 and v[2] == pytest.approx(3.5)]
    assert len(front_top) >= 1, "No front vertices at z=3.5"


# --- Per-team params tests ---


def test_per_team_params_structure() -> None:
    """_build_params with teams creates team_a_* and team_b_* sections."""
    cfg = {
        "throw": {"speed_in_s": 100},
        "board_physics": {"friction": 0.3},
        "sim_rt": {"substeps": 10},
        "bag": {
            "restitution": 0.1,
            "drag": 0.0,
            "dims_in": {"length_in": 6.0, "width_in": 6.0, "thickness_in": 1.0},
            "fill": {"particle_count": 80, "total_mass_oz": 15.0, "radius_in": 0.25,
                      "restitution": 0.1, "damping": 5.0, "seed": 123},
            "friction": {"side1_mu": 0.4, "side2_mu": 0.5},
            "mesh": {"side1_polys": 4, "side2_polys": 4, "other_polys": 2},
        },
    }
    teams = [
        TeamConfig(name="A", color_bgr=(50, 50, 220)),
        TeamConfig(name="B", color_bgr=(220, 120, 50)),
    ]
    params = _build_params(cfg, soft_body=True, teams=teams)

    assert "team_a_bag" in params
    assert "team_a_bag_dims" in params
    assert "team_a_bag_fill" in params
    assert "team_a_bag_friction" in params
    assert "team_a_bag_mesh" in params
    assert "team_b_bag" in params
    assert "team_b_bag_dims" in params

    # Team A and B should have independent copies
    params["team_a_bag"]["restitution"] = 0.9
    assert params["team_b_bag"]["restitution"] == 0.1


def test_make_softbag_cfg_per_team() -> None:
    """Rebuilding SoftBagConfig from per-team params works."""
    cfg = {
        "throw": {"speed_in_s": 100},
        "board_physics": {"friction": 0.3},
        "sim_rt": {"substeps": 10},
        "bag": {
            "restitution": 0.1,
            "drag": 0.0,
            "dims_in": {"length_in": 6.0, "width_in": 6.0, "thickness_in": 1.0},
            "fill": {"particle_count": 80, "total_mass_oz": 15.0, "radius_in": 0.25,
                      "restitution": 0.1, "damping": 5.0, "seed": 123},
            "friction": {"side1_mu": 0.4, "side2_mu": 0.5},
            "mesh": {"side1_polys": 4, "side2_polys": 4, "other_polys": 2},
        },
    }
    teams = [
        TeamConfig(name="A", color_bgr=(50, 50, 220)),
        TeamConfig(name="B", color_bgr=(220, 120, 50)),
    ]
    params = _build_params(cfg, soft_body=True, teams=teams)

    # Modify team A's restitution
    params["team_a_bag"]["restitution"] = 0.5

    cfg_a = _make_softbag_cfg(params, team_prefix="team_a")
    cfg_b = _make_softbag_cfg(params, team_prefix="team_b")

    assert cfg_a.restitution == 0.5
    assert cfg_b.restitution == 0.1
    assert cfg_a.dims.length_in == 6.0
    assert cfg_a.fill.particle_count == 80


def test_build_team_editable_params() -> None:
    """Team editable params contain shared + team-specific sections."""
    ep = _build_team_editable_params("team_a")
    sections = set(s for s, *_ in ep)
    assert "throw" in sections
    assert "board_physics" in sections
    assert "sim_rt" in sections
    assert "team_a_bag" in sections
    assert "team_a_bag_dims" in sections
    assert "team_a_bag_fill" in sections
    assert "team_a_bag_friction" in sections
    assert "team_a_bag_mesh" in sections
    # Should NOT contain team_b sections
    assert "team_b_bag" not in sections


# --- Board phase tests ---


def _make_board_and_physics():
    """Helper: flat board (no tilt) for simpler collision tests."""
    board = BoardModel(front_height_in=3.5, back_height_in=3.5)
    bp = BoardPhysics(friction=0.3, restitution=0.15)
    sim = SimParams(dt=0.001, fps=60, substeps=10, max_time=5.0)
    return board, bp, sim


def test_board_phase_single_bag() -> None:
    """One bag with no velocity settles to WOODY unchanged."""
    board, bp, sim = _make_board_and_physics()
    state = BagState(x=12.0, y=24.0, z=3.5, vx=0.0, vy=0.0, on_board=True)
    frames = simulate_board_phase(board, bp, [state], [3.0], sim)
    assert len(frames) >= 1
    final = frames[-1][0]
    assert final.terminal == WOODY
    assert abs(final.x - 12.0) < 1.0
    assert abs(final.y - 24.0) < 1.0


def test_board_phase_head_on_collision() -> None:
    """Two bags approaching each other bounce apart (elastic)."""
    board, bp, sim = _make_board_and_physics()
    # Use low friction so they don't stop before colliding
    bp = BoardPhysics(friction=0.05, restitution=0.15)
    bag_a = BagState(x=8.0, y=24.0, z=3.5, vx=50.0, vy=0.0, on_board=True)
    bag_b = BagState(x=16.0, y=24.0, z=3.5, vx=-50.0, vy=0.0, on_board=True)
    frames = simulate_board_phase(board, bp, [bag_a, bag_b], [3.0, 3.0], sim)
    # After collision, bag A should have moved left (negative vx) and bag B right
    # Check any frame after the first few where collision happened
    found_bounce = False
    for frame in frames[1:]:
        a, b = frame[0], frame[1]
        if a.vx < -1.0 and b.vx > 1.0:
            found_bounce = True
            break
    assert found_bounce, "Bags should bounce apart after head-on collision"


def test_board_phase_push_off_edge() -> None:
    """Fast bag pushes stationary bag off the board edge."""
    board, bp, sim = _make_board_and_physics()
    bp = BoardPhysics(friction=0.05, restitution=0.15)
    # Stationary bag near right edge, fast bag approaching
    bag_still = BagState(x=21.0, y=24.0, z=3.5, vx=0.0, vy=0.0, on_board=True)
    bag_fast = BagState(x=10.0, y=24.0, z=3.5, vx=120.0, vy=0.0, on_board=True)
    frames = simulate_board_phase(
        board, bp, [bag_still, bag_fast], [3.0, 3.0], sim,
    )
    final = frames[-1]
    assert final[0].terminal == OFF, "Stationary bag near edge should be pushed OFF"


def test_board_phase_push_into_hole() -> None:
    """Bag pushed toward hole center falls in."""
    board = BoardModel()  # hole at (12, 9), radius 3
    bp = BoardPhysics(friction=0.05, restitution=0.15)
    sim = SimParams(dt=0.001, fps=60, substeps=10, max_time=5.0)
    # Stationary bag near hole, fast bag pushing it toward hole
    bag_still = BagState(
        x=12.0, y=15.0, z=_board_surface_z(15.0, board),
        vx=0.0, vy=0.0, on_board=True,
    )
    bag_fast = BagState(
        x=12.0, y=30.0, z=_board_surface_z(30.0, board),
        vx=0.0, vy=-120.0, on_board=True,
    )
    frames = simulate_board_phase(
        board, bp, [bag_still, bag_fast], [3.0, 3.0], sim,
    )
    final = frames[-1]
    assert final[0].terminal == HOLED, "Bag near hole should be pushed into HOLED"


def test_board_phase_chain_reaction() -> None:
    """Three bags in line: first pushed into second into third."""
    board, bp, sim = _make_board_and_physics()
    bp = BoardPhysics(friction=0.05, restitution=0.15)
    bag_a = BagState(x=4.0, y=24.0, z=3.5, vx=100.0, vy=0.0, on_board=True)
    bag_b = BagState(x=12.0, y=24.0, z=3.5, vx=0.0, vy=0.0, on_board=True)
    bag_c = BagState(x=20.0, y=24.0, z=3.5, vx=0.0, vy=0.0, on_board=True)
    frames = simulate_board_phase(
        board, bp, [bag_a, bag_b, bag_c], [3.0, 3.0, 3.0], sim,
    )
    # After chain reaction, bag C should have gained positive vx
    found_c_moving = False
    for frame in frames[1:]:
        if frame[2].vx > 5.0:
            found_c_moving = True
            break
    assert found_c_moving, "Third bag should be pushed by chain reaction"


def test_board_phase_reactivation() -> None:
    """Stationary bag at rest gets hit, moves to new position."""
    board, bp, sim = _make_board_and_physics()
    bp = BoardPhysics(friction=0.3, restitution=0.15)
    bag_still = BagState(x=12.0, y=24.0, z=3.5, vx=0.0, vy=0.0, on_board=True)
    bag_fast = BagState(x=4.0, y=24.0, z=3.5, vx=80.0, vy=0.0, on_board=True)
    frames = simulate_board_phase(
        board, bp, [bag_still, bag_fast], [3.0, 3.0], sim,
    )
    final = frames[-1]
    # The previously-stationary bag should have moved right
    assert final[0].x > 14.0, f"Hit bag should have moved right, got x={final[0].x}"
