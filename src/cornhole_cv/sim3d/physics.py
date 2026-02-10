from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from cornhole_cv.geometry.board_model import BoardModel
from cornhole_cv.sim3d.types import BagParams, PhysicsParams, SimResult, ThrowParams


def compute_initial_velocity_in_s(throw: ThrowParams) -> NDArray[np.float64]:
    """Convert speed + angles to 3D velocity vector (inches/sec).

    If ``throw.velocity_in_s`` is set, it is returned directly, bypassing
    the speed + elevation + azimuth decomposition.

    Azimuth 0 = straight ahead (-y direction).
    Positive azimuth rotates the throw to the +x side.
    """
    if throw.velocity_in_s is not None:
        return np.array(throw.velocity_in_s, dtype=np.float64)

    elev = math.radians(throw.elevation_deg)
    azim = math.radians(throw.azimuth_deg)
    speed = throw.speed_in_s

    vx = speed * math.cos(elev) * math.sin(azim)
    vy = -speed * math.cos(elev) * math.cos(azim)
    vz = speed * math.sin(elev)
    return np.array([vx, vy, vz], dtype=np.float64)


def _point_in_board(x: float, y: float, board: BoardModel) -> bool:
    return 0.0 <= x <= board.width_in and 0.0 <= y <= board.length_in


def _point_in_hole(x: float, y: float, board: BoardModel) -> bool:
    hx, hy = board.hole_center_xy_in
    dist = math.sqrt((x - hx) ** 2 + (y - hy) ** 2)
    return dist <= board.hole_radius_in


def simulate_throw(
    board: BoardModel,
    throw: ThrowParams,
    phys: PhysicsParams,
    bag: BagParams | None = None,
) -> SimResult:
    """Run a full throw simulation: flight → impact → slide/terminal."""
    dt = phys.dt_s
    g = phys.g_in_s2
    max_steps = int(phys.max_time_s / dt)

    pos = np.array(
        [throw.release_x_in, throw.release_y_in, throw.release_z_in],
        dtype=np.float64,
    )
    vel = compute_initial_velocity_in_s(throw)

    times: list[float] = []
    positions: list[NDArray[np.float64]] = []
    phases: list[str] = []
    t = 0.0

    # ---- Phase 1: Flight ----
    for _ in range(max_steps):
        times.append(t)
        positions.append(pos.copy())
        phases.append("flight")

        # Optional linear air drag
        if phys.air_drag_k > 0.0:
            vel = vel - phys.air_drag_k * vel * dt

        vel_prev = vel.copy()
        vel[2] -= g * dt
        pos = pos + vel * dt
        t += dt

        if pos[2] <= phys.board_z_in:
            # Linear interpolation to find exact impact point
            # Use positions before and after crossing z=board_z_in
            prev_pos = positions[-1]
            dz = pos[2] - prev_pos[2]
            if abs(dz) > 1e-12:
                frac = (phys.board_z_in - prev_pos[2]) / dz
            else:
                frac = 0.0
            frac = max(0.0, min(1.0, frac))
            impact_pos = prev_pos + frac * (pos - prev_pos)
            impact_pos[2] = phys.board_z_in
            pos = impact_pos.copy()
            break
    else:
        # Ran out of time during flight
        times.append(t)
        positions.append(pos.copy())
        phases.append("flight")
        return SimResult(
            times_s=np.array(times),
            positions_in=np.array(positions),
            phase=phases,
            terminal_state="TIMEOUT",
            terminal_pos_in=tuple(pos),
        )

    # Record the impact point
    times.append(t)
    positions.append(pos.copy())
    phases.append("impact")

    ix, iy = pos[0], pos[1]

    # ---- Impact check ----
    if not _point_in_board(ix, iy, board):
        return SimResult(
            times_s=np.array(times),
            positions_in=np.array(positions),
            phase=phases,
            terminal_state="OFF",
            terminal_pos_in=tuple(pos),
        )

    if _point_in_hole(ix, iy, board):
        return SimResult(
            times_s=np.array(times),
            positions_in=np.array(positions),
            phase=phases,
            terminal_state="HOLED",
            terminal_pos_in=tuple(pos),
        )

    # ---- Phase 2: Slide ----
    restitution = bag.restitution if bag is not None else 0.0
    vel[2] = -restitution * vel[2]  # Bounce: invert and scale vz
    pos[2] = phys.board_z_in
    friction_decel = phys.slide_mu * g

    for _ in range(max_steps):
        speed = float(np.linalg.norm(vel[:2]))
        if speed < phys.stop_speed_in_s:
            times.append(t)
            positions.append(pos.copy())
            phases.append("slide")
            return SimResult(
                times_s=np.array(times),
                positions_in=np.array(positions),
                phase=phases,
                terminal_state="WOODY",
                terminal_pos_in=tuple(pos),
            )

        # Apply friction opposing velocity direction
        direction = vel[:2] / speed
        vel_before = vel[:2].copy()
        vel[:2] = vel[:2] - friction_decel * direction * dt

        # Dot-product check: if friction reversed the velocity, clamp to zero
        if float(np.dot(vel[:2], vel_before)) <= 0.0:
            vel[:2] = 0.0

        pos[:2] = pos[:2] + vel[:2] * dt
        pos[2] = phys.board_z_in
        t += dt

        times.append(t)
        positions.append(pos.copy())
        phases.append("slide")

        # Check hole entry
        if _point_in_hole(pos[0], pos[1], board):
            return SimResult(
                times_s=np.array(times),
                positions_in=np.array(positions),
                phase=phases,
                terminal_state="HOLED",
                terminal_pos_in=tuple(pos),
            )

        # Check board exit
        if not _point_in_board(pos[0], pos[1], board):
            return SimResult(
                times_s=np.array(times),
                positions_in=np.array(positions),
                phase=phases,
                terminal_state="OFF",
                terminal_pos_in=tuple(pos),
            )

    # Slide timeout
    return SimResult(
        times_s=np.array(times),
        positions_in=np.array(positions),
        phase=phases,
        terminal_state="WOODY",
        terminal_pos_in=tuple(pos),
    )
