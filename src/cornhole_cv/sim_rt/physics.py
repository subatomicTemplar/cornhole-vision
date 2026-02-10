from __future__ import annotations

import math
from dataclasses import replace

from cornhole_cv.geometry.board_model import BoardModel
import numpy as np

from cornhole_cv.sim_rt.geometry3d import euler_to_rotation
from cornhole_cv.sim_rt.softbag import FillState, init_fill, step_fill, validate_fill
from cornhole_cv.sim_rt.types import (
    HOLED,
    OFF,
    TIMEOUT,
    WOODY,
    BagFriction,
    BagParams,
    BagState,
    BoardPhysics,
    SimParams,
    SoftBagConfig,
    ThrowParams,
)

GRAVITY = 386.088  # in/s^2
WOODY_SPEED_THRESHOLD = 2.0  # in/s — bag considered at rest


def _board_surface_z(y: float, board: BoardModel) -> float:
    """Board surface z at position y. y=0 is back (high), y=length is front (low)."""
    return board.back_height_in + (board.front_height_in - board.back_height_in) * y / board.length_in


def compute_initial_velocity(throw: ThrowParams) -> tuple[float, float, float]:
    """Convert speed + elevation + azimuth into (vx, vy, vz).

    Convention: azimuth 0 = straight at board (-y direction).
    Elevation is angle above horizontal.
    """
    elev = math.radians(throw.elevation_deg)
    azim = math.radians(throw.azimuth_deg)
    horiz = throw.speed_in_s * math.cos(elev)
    vz = throw.speed_in_s * math.sin(elev)
    # azimuth=0 means -y direction (toward board)
    vx = horiz * math.sin(azim)
    vy = -horiz * math.cos(azim)
    return (vx, vy, vz)


def _on_board(x: float, y: float, board: BoardModel) -> bool:
    return 0.0 <= x <= board.width_in and 0.0 <= y <= board.length_in


def _in_hole(x: float, y: float, board: BoardModel) -> bool:
    hx, hy = board.hole_center_xy_in
    dist2 = (x - hx) ** 2 + (y - hy) ** 2
    return dist2 <= board.hole_radius_in ** 2


def step(
    state: BagState,
    dt: float,
    bag: BagParams,
    board_physics: BoardPhysics,
    board: BoardModel,
    friction_override: float | None = None,
) -> BagState:
    """Advance one physics timestep. Returns a new BagState."""
    if state.terminal:
        return state
    mu = friction_override if friction_override is not None else board_physics.friction

    s = state.copy()
    s.time += dt

    # Integrate orientation
    s.roll += s.wx * dt
    s.pitch += s.wy * dt
    s.yaw += s.wz * dt

    # Board tilt parameters
    tilt = board.tilt_rad
    cos_tilt = math.cos(tilt)
    sin_tilt = math.sin(tilt)

    # Compute surface z at current y position (for on-board checks)
    surface_z = _board_surface_z(s.y, board) if _on_board(s.x, s.y, board) else 0.0

    if s.z > surface_z or (s.z == surface_z and s.vz > 0.0):
        # Flight phase: gravity + optional drag
        ax, ay, az = 0.0, 0.0, -GRAVITY

        if bag.drag > 0.0:
            speed = math.sqrt(s.vx**2 + s.vy**2 + s.vz**2)
            if speed > 0.0:
                drag_factor = bag.drag * speed
                ax -= drag_factor * s.vx / speed
                ay -= drag_factor * s.vy / speed
                az -= drag_factor * s.vz / speed

        s.vx += ax * dt
        s.vy += ay * dt
        s.vz += az * dt
        s.x += s.vx * dt
        s.y += s.vy * dt
        s.z += s.vz * dt

        # Recompute surface z at new position
        if _on_board(s.x, s.y, board):
            surface_z = _board_surface_z(s.y, board)
        else:
            surface_z = 0.0

        # Check if we crossed the board surface (impact)
        if s.z <= surface_z:
            # Interpolate to find contact time
            z_old = s.z - s.vz * dt  # approximate pre-step z
            surf_old = _board_surface_z(state.y, board) if _on_board(state.x, state.y, board) else 0.0
            dz_bag = s.z - z_old
            dz_surf = surface_z - surf_old
            denom = dz_bag - dz_surf
            if abs(denom) > 1e-12:
                frac = max(0.0, min(1.0, (surf_old - z_old) / -denom))
            else:
                frac = 1.0
            # Interpolated contact position
            s.x = state.x + s.vx * dt * frac
            s.y = state.y + s.vy * dt * frac
            s.z = _board_surface_z(s.y, board) if _on_board(s.x, s.y, board) else 0.0

            # Check what we hit
            if _in_hole(s.x, s.y, board):
                s.terminal = HOLED
                return s

            if _on_board(s.x, s.y, board):
                # Bounce: restitution on vz, friction on horizontal
                vz_impact = abs(s.vz)
                s.vz = board_physics.restitution * vz_impact  # bounce up

                # Coulomb friction impulse on horizontal velocity
                friction_impulse = mu * vz_impact
                horiz_speed = math.sqrt(s.vx**2 + s.vy**2)
                if horiz_speed > 0.0:
                    reduction = min(friction_impulse, horiz_speed)
                    s.vx -= reduction * s.vx / horiz_speed
                    s.vy -= reduction * s.vy / horiz_speed

                s.on_board = True

                # If bounce is tiny, go straight to sliding
                if s.vz < 1.0:
                    s.vz = 0.0
            else:
                s.terminal = OFF
                return s

    else:
        # Sliding phase (on tilted board surface)
        s.z = _board_surface_z(s.y, board) if _on_board(s.x, s.y, board) else 0.0
        s.vz = 0.0

        # Slope gravity: bags slide downhill in +y direction (toward front/low end)
        s.vy += GRAVITY * sin_tilt * dt

        # Friction deceleration (normal force reduced by cos(tilt))
        horiz_speed = math.sqrt(s.vx**2 + s.vy**2)
        if horiz_speed > 0.0:
            decel = mu * GRAVITY * cos_tilt * dt
            if decel >= horiz_speed:
                s.vx = 0.0
                s.vy = 0.0
            else:
                factor = (horiz_speed - decel) / horiz_speed
                s.vx *= factor
                s.vy *= factor

        s.x += s.vx * dt
        s.y += s.vy * dt
        s.z = _board_surface_z(s.y, board) if _on_board(s.x, s.y, board) else 0.0

        # Check terminal conditions after sliding
        if _in_hole(s.x, s.y, board):
            s.terminal = HOLED
            return s

        if not _on_board(s.x, s.y, board):
            s.on_board = False
            s.terminal = OFF
            return s

        horiz_speed = math.sqrt(s.vx**2 + s.vy**2)
        if horiz_speed < WOODY_SPEED_THRESHOLD:
            s.vx = 0.0
            s.vy = 0.0
            s.terminal = WOODY
            return s

    return s


def simulate(
    board: BoardModel,
    throw: ThrowParams,
    bag: BagParams,
    board_physics: BoardPhysics,
    sim_params: SimParams,
) -> list[BagState]:
    """Run a full simulation, returning one BagState per rendered frame."""
    vx, vy, vz = compute_initial_velocity(throw)
    state = BagState(
        x=throw.release_x_in,
        y=throw.release_y_in,
        z=throw.release_z_in,
        vx=vx, vy=vy, vz=vz,
        roll=math.radians(throw.roll_deg),
        pitch=math.radians(throw.pitch_deg),
        yaw=math.radians(throw.yaw_deg),
        wx=throw.wx, wy=throw.wy, wz=throw.wz,
    )

    frame_dt = 1.0 / sim_params.fps
    sub_dt = frame_dt / sim_params.substeps
    max_frames = int(sim_params.max_time * sim_params.fps)

    frames: list[BagState] = [state.copy()]

    for _ in range(max_frames):
        for _ in range(sim_params.substeps):
            state = step(state, sub_dt, bag, board_physics, board)
            if state.terminal:
                break
        frames.append(state.copy())
        if state.terminal:
            break

    # If we hit max frames with no terminal, mark TIMEOUT
    if not state.terminal:
        state.terminal = TIMEOUT
        frames[-1] = state.copy()

    return frames


BOARD_BAG_RESTITUTION = 0.5


def simulate_board_phase(
    board: BoardModel,
    board_physics: BoardPhysics,
    bag_states: list[BagState],
    bag_radii: list[float],
    sim_params: SimParams,
    bag_restitution: float = BOARD_BAG_RESTITUTION,
) -> list[list[BagState]]:
    """Simulate multiple bags sliding on the board with bag-bag collisions.

    Starts with all bags on the board surface. Each frame, applies slope
    gravity, friction, position updates, and circle-circle elastic collisions.
    Bags can be pushed OFF the edge or into the HOLE. Ends when all remaining
    (non-terminal) bags have settled (speed < WOODY_SPEED_THRESHOLD).

    Returns a list of frames, where each frame is a list of BagState (one per
    input bag, in the same order).
    """
    n = len(bag_states)
    if n == 0:
        return []

    # Working copies
    states = [s.copy() for s in bag_states]

    frame_dt = 1.0 / sim_params.fps
    sub_dt = frame_dt / sim_params.substeps
    max_frames = int(sim_params.max_time * sim_params.fps)

    tilt = board.tilt_rad
    cos_tilt = math.cos(tilt)
    sin_tilt = math.sin(tilt)
    mu = board_physics.friction

    frames: list[list[BagState]] = [[s.copy() for s in states]]

    for _ in range(max_frames):
        for _ in range(sim_params.substeps):
            # --- Per-bag physics: slope gravity, friction, position update ---
            for i in range(n):
                s = states[i]
                if s.terminal:
                    continue

                # Slope gravity: slide downhill in +y direction
                s.vy += GRAVITY * sin_tilt * sub_dt

                # Friction deceleration
                horiz_speed = math.sqrt(s.vx**2 + s.vy**2)
                if horiz_speed > 0.0:
                    decel = mu * GRAVITY * cos_tilt * sub_dt
                    if decel >= horiz_speed:
                        s.vx = 0.0
                        s.vy = 0.0
                    else:
                        factor = (horiz_speed - decel) / horiz_speed
                        s.vx *= factor
                        s.vy *= factor

                # Position update
                s.x += s.vx * sub_dt
                s.y += s.vy * sub_dt
                if _on_board(s.x, s.y, board):
                    s.z = _board_surface_z(s.y, board)
                s.time += sub_dt

            # --- Bag-bag collisions (all active pairs) ---
            for i in range(n):
                if states[i].terminal:
                    continue
                for j in range(i + 1, n):
                    if states[j].terminal:
                        continue
                    dx = states[j].x - states[i].x
                    dy = states[j].y - states[i].y
                    dist = math.sqrt(dx * dx + dy * dy)
                    min_dist = bag_radii[i] + bag_radii[j]
                    if dist < min_dist and dist > 1e-9:
                        # Contact normal from i to j
                        nx = dx / dist
                        ny = dy / dist

                        # Separate overlapping bags equally
                        overlap = min_dist - dist
                        states[i].x -= nx * overlap * 0.5
                        states[i].y -= ny * overlap * 0.5
                        states[j].x += nx * overlap * 0.5
                        states[j].y += ny * overlap * 0.5

                        # Relative velocity along normal (equal mass)
                        dvx = states[i].vx - states[j].vx
                        dvy = states[i].vy - states[j].vy
                        vrel_n = dvx * nx + dvy * ny

                        if vrel_n > 0:
                            # Equal-mass elastic impulse
                            impulse = (1 + bag_restitution) * vrel_n * 0.5
                            states[i].vx -= impulse * nx
                            states[i].vy -= impulse * ny
                            states[j].vx += impulse * nx
                            states[j].vy += impulse * ny

            # --- Terminal checks ---
            for i in range(n):
                s = states[i]
                if s.terminal:
                    continue
                if _in_hole(s.x, s.y, board):
                    s.terminal = HOLED
                elif not _on_board(s.x, s.y, board):
                    s.on_board = False
                    s.terminal = OFF

        # Snapshot frame
        frames.append([s.copy() for s in states])

        # Check if all active bags have settled
        all_settled = True
        for i in range(n):
            s = states[i]
            if s.terminal:
                continue
            speed = math.sqrt(s.vx**2 + s.vy**2)
            if speed >= WOODY_SPEED_THRESHOLD:
                all_settled = False
                break

        if all_settled:
            # Assign WOODY to remaining on-board bags
            for i in range(n):
                s = states[i]
                if not s.terminal:
                    s.vx = 0.0
                    s.vy = 0.0
                    s.terminal = WOODY
            frames[-1] = [s.copy() for s in states]
            break

    return frames


def determine_down_side(R: np.ndarray) -> int:
    """Return which bag side faces down: 1 (+z face down) or 2 (-z face down)."""
    local_z_in_world = R @ np.array([0.0, 0.0, 1.0])
    return 1 if local_z_in_world[2] < 0 else 2


def get_effective_friction(
    down_side: int,
    bag_friction: BagFriction,
    board_physics: BoardPhysics,
) -> float:
    """Effective friction = max(bag-side mu, board friction)."""
    bag_mu = bag_friction.side1_mu if down_side == 1 else bag_friction.side2_mu
    return max(bag_mu, board_physics.friction)


def simulate_softbag(
    board: BoardModel,
    throw: ThrowParams,
    softbag_cfg: SoftBagConfig,
    board_physics: BoardPhysics,
    sim_params: SimParams,
) -> list[BagState]:
    """Run a soft-body simulation with fill particles."""
    validate_fill(softbag_cfg.fill, softbag_cfg.dims)

    # Build a BagParams for the rigid-body step() function
    dims = softbag_cfg.dims
    bag = BagParams(
        width_in=dims.length_in,
        height_in=dims.width_in,
        thickness_in=dims.thickness_in,
        mass_oz=softbag_cfg.fill.total_mass_oz,
        restitution=softbag_cfg.restitution,
        drag=softbag_cfg.drag,
    )

    # Handle distance_in override
    release_y = throw.release_y_in
    if throw.distance_in > 0:
        release_y = throw.distance_in

    # Handle thrown_side: side 1 down → add π to roll
    initial_roll = math.radians(throw.roll_deg)
    if throw.thrown_side == 1:
        initial_roll += math.pi

    vx, vy, vz = compute_initial_velocity(throw)
    state = BagState(
        x=throw.release_x_in,
        y=release_y,
        z=throw.release_z_in,
        vx=vx, vy=vy, vz=vz,
        roll=initial_roll,
        pitch=math.radians(throw.pitch_deg),
        yaw=math.radians(throw.yaw_deg),
        wx=throw.wx, wy=throw.wy, wz=throw.wz,
    )

    # Init fill particles
    fill_state = init_fill(softbag_cfg.fill, softbag_cfg.dims)
    state.fill_positions = fill_state.positions.copy()

    frame_dt = 1.0 / sim_params.fps
    sub_dt = frame_dt / sim_params.substeps
    max_frames = int(sim_params.max_time * sim_params.fps)

    # Approximate moment of inertia for coupling
    total_mass = softbag_cfg.fill.total_mass_oz
    I_approx = total_mass * (dims.length_in ** 2 + dims.width_in ** 2) / 12.0

    frames: list[BagState] = [state.copy()]

    for _ in range(max_frames):
        for _ in range(sim_params.substeps):
            # Compute current orientation
            R = euler_to_rotation(state.roll, state.pitch, state.yaw)

            # Determine friction override based on down side
            down_side = determine_down_side(R)
            friction_val = get_effective_friction(
                down_side, softbag_cfg.friction, board_physics,
            )

            # Rigid-body step with friction override
            state = step(state, sub_dt, bag, board_physics, board, friction_override=friction_val)

            if state.terminal:
                state.fill_positions = fill_state.positions.copy()
                break

            # Step fill particles
            fill_state, net_force, net_torque = step_fill(
                fill_state, R, softbag_cfg.fill, softbag_cfg.dims, sub_dt,
            )

            # Apply coupling: force → velocity, torque → angular velocity
            if total_mass > 0:
                state.vx += net_force[0] / total_mass * sub_dt
                state.vy += net_force[1] / total_mass * sub_dt
                state.vz += net_force[2] / total_mass * sub_dt

            if I_approx > 0:
                state.wx += net_torque[0] / I_approx * sub_dt
                state.wy += net_torque[1] / I_approx * sub_dt
                state.wz += net_torque[2] / I_approx * sub_dt

        # Snapshot fill positions into state for rendering
        state.fill_positions = fill_state.positions.copy()
        frames.append(state.copy())
        if state.terminal:
            break

    if not state.terminal:
        state.terminal = TIMEOUT
        frames[-1] = state.copy()

    return frames
