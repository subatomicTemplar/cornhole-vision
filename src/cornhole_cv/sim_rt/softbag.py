from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from cornhole_cv.sim_rt.types import BagDims, FillParams


@dataclass
class FillState:
    positions: np.ndarray   # (N, 3) bag-local
    velocities: np.ndarray  # (N, 3) bag-local
    radius: float
    mass_per: float         # total_mass / N

    def copy(self) -> FillState:
        return FillState(
            positions=self.positions.copy(),
            velocities=self.velocities.copy(),
            radius=self.radius,
            mass_per=self.mass_per,
        )


def _internal_volume(dims: BagDims) -> float:
    if dims.internal_volume_in3 > 0:
        return dims.internal_volume_in3
    return dims.length_in * dims.width_in * dims.thickness_in


def validate_fill(fill: FillParams, dims: BagDims) -> None:
    """Raise ValueError if fill parameters are invalid."""
    if fill.particle_count < 1:
        raise ValueError(f"particle_count must be >= 1, got {fill.particle_count}")
    if fill.radius_in <= 0:
        raise ValueError(f"radius_in must be > 0, got {fill.radius_in}")
    if fill.total_mass_oz <= 0:
        raise ValueError(f"total_mass_oz must be > 0, got {fill.total_mass_oz}")

    vol = _internal_volume(dims)
    if vol <= 0:
        raise ValueError(f"internal_volume must be > 0, got {vol}")

    particle_vol = fill.particle_count * (4.0 / 3.0) * math.pi * fill.radius_in ** 3
    if particle_vol > vol:
        raise ValueError(
            f"Total particle volume ({particle_vol:.3f} in³) exceeds "
            f"internal volume ({vol:.3f} in³)"
        )


def init_fill(fill: FillParams, dims: BagDims) -> FillState:
    """Initialize fill particles inside the bag interior."""
    rng = np.random.default_rng(fill.seed)
    N = fill.particle_count
    r = fill.radius_in

    half_l = dims.length_in / 2.0
    half_w = dims.width_in / 2.0
    half_t = dims.thickness_in / 2.0

    lo = np.array([-half_l + r, -half_w + r, -half_t + r])
    hi = np.array([half_l - r, half_w - r, half_t - r])

    # Try random placement with overlap rejection
    positions = np.empty((N, 3), dtype=np.float64)
    placed = 0
    max_attempts = N * 50

    for _ in range(max_attempts):
        if placed >= N:
            break
        candidate = rng.uniform(lo, hi)
        if placed > 0:
            dists = np.linalg.norm(positions[:placed] - candidate, axis=1)
            if np.any(dists < 2 * r):
                continue
        positions[placed] = candidate
        placed += 1

    # Fallback: grid placement with jitter if random didn't fill
    if placed < N:
        remaining = N - placed
        # Compute grid dimensions
        spacing = 2.0 * r * 1.05
        extent = hi - lo
        nx = max(1, int(extent[0] / spacing))
        ny = max(1, int(extent[1] / spacing))
        nz = max(1, int(extent[2] / spacing))

        grid_pts = []
        for ix in range(nx):
            for iy in range(ny):
                for iz in range(nz):
                    pt = lo + np.array([
                        (ix + 0.5) * extent[0] / nx,
                        (iy + 0.5) * extent[1] / ny,
                        (iz + 0.5) * extent[2] / nz,
                    ])
                    grid_pts.append(pt)
                    if len(grid_pts) >= remaining:
                        break
                if len(grid_pts) >= remaining:
                    break
            if len(grid_pts) >= remaining:
                break

        for pt in grid_pts[:remaining]:
            jitter = rng.uniform(-r * 0.1, r * 0.1, size=3)
            positions[placed] = np.clip(pt + jitter, lo, hi)
            placed += 1

    velocities = np.zeros((N, 3), dtype=np.float64)
    mass_per = fill.total_mass_oz / N

    return FillState(
        positions=positions,
        velocities=velocities,
        radius=r,
        mass_per=mass_per,
    )


def step_fill(
    fill_state: FillState,
    bag_R: np.ndarray,
    fill_params: FillParams,
    dims: BagDims,
    dt: float,
) -> tuple[FillState, np.ndarray, np.ndarray]:
    """Advance fill particles one substep.

    Returns (updated FillState, net_force_world (3,), net_torque_world (3,)).
    """
    pos = fill_state.positions.copy()
    vel = fill_state.velocities.copy()
    r = fill_state.radius
    mass = fill_state.mass_per
    N = len(pos)

    half_l = dims.length_in / 2.0
    half_w = dims.width_in / 2.0
    half_t = dims.thickness_in / 2.0

    # Gravity in local frame
    g_world = np.array([0.0, 0.0, -386.088])
    g_local = bag_R.T @ g_world

    # Integrate velocities
    vel += g_local * dt

    # Damping
    damp = max(0.0, 1.0 - fill_params.damping * dt)
    vel *= damp

    # Integrate positions
    pos += vel * dt

    # Particle-boundary collisions
    boundary_impulse_local = np.zeros(3, dtype=np.float64)
    boundary_torque_local = np.zeros(3, dtype=np.float64)

    bounds_lo = np.array([-half_l + r, -half_w + r, -half_t + r])
    bounds_hi = np.array([half_l - r, half_w - r, half_t - r])

    for axis in range(3):
        # Lower bound violations
        mask_lo = pos[:, axis] < bounds_lo[axis]
        if np.any(mask_lo):
            pos[mask_lo, axis] = bounds_lo[axis]
            delta_v = -vel[mask_lo, axis] * (1.0 + fill_params.restitution)
            vel[mask_lo, axis] += delta_v
            impulse_contrib = mass * delta_v
            boundary_impulse_local[axis] += np.sum(impulse_contrib)
            # Torque: cross(pos, impulse_direction) — batch
            imp_vecs = np.zeros((np.sum(mask_lo), 3))
            imp_vecs[:, axis] = mass * delta_v
            boundary_torque_local += np.sum(np.cross(pos[mask_lo], imp_vecs), axis=0)

        # Upper bound violations
        mask_hi = pos[:, axis] > bounds_hi[axis]
        if np.any(mask_hi):
            pos[mask_hi, axis] = bounds_hi[axis]
            delta_v = -vel[mask_hi, axis] * (1.0 + fill_params.restitution)
            vel[mask_hi, axis] += delta_v
            impulse_contrib = mass * delta_v
            boundary_impulse_local[axis] += np.sum(impulse_contrib)
            imp_vecs = np.zeros((np.sum(mask_hi), 3))
            imp_vecs[:, axis] = mass * delta_v
            boundary_torque_local += np.sum(np.cross(pos[mask_hi], imp_vecs), axis=0)

    # Particle-particle collisions (O(N^2) vectorized)
    if N > 1:
        diff = pos[:, np.newaxis, :] - pos[np.newaxis, :, :]  # (N, N, 3)
        dists = np.sqrt(np.sum(diff ** 2, axis=2))  # (N, N)
        min_dist = 2.0 * r
        # Upper triangle only
        i_idx, j_idx = np.where(np.triu(dists < min_dist, k=1))

        if len(i_idx) > 0:
            d_vals = dists[i_idx, j_idx]
            diff_vecs = pos[j_idx] - pos[i_idx]
            normals = np.zeros_like(diff_vecs)
            valid = d_vals >= 1e-12
            normals[valid] = diff_vecs[valid] / d_vals[valid, np.newaxis]
            normals[~valid, 0] = 1.0

            half_overlap = 0.5 * (min_dist - d_vals)[:, np.newaxis] * normals
            np.add.at(pos, i_idx, -half_overlap)
            np.add.at(pos, j_idx, half_overlap)

            rel_v = vel[i_idx] - vel[j_idx]
            vn = np.sum(rel_v * normals, axis=1)
            approaching = vn > 0
            if np.any(approaching):
                j_imp = -(1.0 + fill_params.restitution) * vn[approaching] * 0.5
                impulse = j_imp[:, np.newaxis] * normals[approaching]
                np.add.at(vel, i_idx[approaching], impulse)
                np.add.at(vel, j_idx[approaching], -impulse)

    # Transform reaction forces to world frame
    net_force_world = bag_R @ (boundary_impulse_local / dt) if dt > 0 else np.zeros(3)
    net_torque_world = bag_R @ (boundary_torque_local / dt) if dt > 0 else np.zeros(3)

    updated = FillState(
        positions=pos,
        velocities=vel,
        radius=r,
        mass_per=mass,
    )
    return updated, net_force_world, net_torque_world
