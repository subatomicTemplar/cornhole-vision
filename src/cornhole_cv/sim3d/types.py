from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class BagParams:
    """Physical parameters for a cornhole bag."""

    mass_oz: float = 16.0
    width_in: float = 6.0
    height_in: float = 6.0
    thickness_in: float = 1.0
    restitution: float = 0.0


@dataclass(frozen=True)
class ThrowParams:
    """Release conditions for a single throw."""

    release_x_in: float = 12.0
    release_y_in: float = 300.0
    release_z_in: float = 60.0
    speed_in_s: float = 180.0
    elevation_deg: float = 25.0
    azimuth_deg: float = 0.0

    # Direct velocity override — when set, speed/elevation/azimuth are ignored.
    velocity_in_s: Tuple[float, float, float] | None = None

    # Spin parameters (no-op until rotational dynamics are implemented).
    spin_axis: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    spin_rate_rpm: float = 0.0


@dataclass(frozen=True)
class PhysicsParams:
    """Simulation physics constants."""

    dt_s: float = 0.001
    max_time_s: float = 5.0
    g_in_s2: float = 386.088
    air_drag_k: float = 0.0
    board_z_in: float = 0.0
    slide_mu: float = 0.35
    stop_speed_in_s: float = 5.0


@dataclass(frozen=True)
class CameraParams:
    """Virtual pinhole camera parameters."""

    image_w: int = 960
    image_h: int = 540
    fov_deg: float = 60.0
    cam_pos_in: Tuple[float, float, float] = (12.0, 120.0, 80.0)
    look_at_in: Tuple[float, float, float] = (12.0, 24.0, 0.0)
    up_vec: Tuple[float, float, float] = (0.0, 0.0, 1.0)


@dataclass
class SimResult:
    """Output of a simulation run."""

    times_s: NDArray[np.float64] = field(default_factory=lambda: np.empty(0))
    positions_in: NDArray[np.float64] = field(default_factory=lambda: np.empty((0, 3)))
    phase: list[str] = field(default_factory=list)
    terminal_state: str = "UNKNOWN"
    terminal_pos_in: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    # Orientation time series (Nx4 quaternion); empty when spin is inactive.
    orientations: NDArray[np.float64] = field(
        default_factory=lambda: np.empty((0, 4))
    )
