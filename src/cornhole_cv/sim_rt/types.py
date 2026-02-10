from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class ThrowParams:
    release_x_in: float = 12.0
    release_y_in: float = 80.0
    release_z_in: float = 36.0
    speed_in_s: float = 100.0
    elevation_deg: float = 40.0
    azimuth_deg: float = 0.0
    roll_deg: float = 0.0
    pitch_deg: float = 0.0
    yaw_deg: float = 0.0
    wx: float = 0.0
    wy: float = 0.0
    wz: float = 0.0
    distance_in: float = 0.0
    thrown_side: int = 2

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> ThrowParams:
        known_int_keys = {"thrown_side"}
        kwargs: dict[str, Any] = {}
        for k, v in cfg.items():
            if k in known_int_keys:
                kwargs[k] = int(v)
            else:
                kwargs[k] = float(v)
        return cls(**kwargs)


@dataclass(frozen=True)
class BagParams:
    width_in: float = 6.0
    height_in: float = 6.0
    thickness_in: float = 1.0
    mass_oz: float = 16.0
    restitution: float = 0.1
    drag: float = 0.0
    face_friction_top: float = 0.4
    face_friction_bottom: float = 0.5

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> BagParams:
        return cls(**{k: float(v) for k, v in cfg.items()})


@dataclass(frozen=True)
class BagDims:
    length_in: float = 6.0
    width_in: float = 6.0
    thickness_in: float = 1.0
    internal_volume_in3: float = 0.0  # 0 = auto-compute as l*w*t

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> BagDims:
        return cls(**{k: float(v) for k, v in cfg.items()})


@dataclass(frozen=True)
class BagMesh:
    side1_polys: int = 4
    side2_polys: int = 4
    other_polys: int = 2

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> BagMesh:
        return cls(
            side1_polys=int(cfg.get("side1_polys", 4)),
            side2_polys=int(cfg.get("side2_polys", 4)),
            other_polys=int(cfg.get("other_polys", 2)),
        )


@dataclass(frozen=True)
class FillParams:
    particle_count: int = 80
    total_mass_oz: float = 16.0
    radius_in: float = 0.25
    restitution: float = 0.1
    damping: float = 5.0
    seed: int = 123

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> FillParams:
        return cls(
            particle_count=int(cfg.get("particle_count", 80)),
            total_mass_oz=float(cfg.get("total_mass_oz", 16.0)),
            radius_in=float(cfg.get("radius_in", 0.25)),
            restitution=float(cfg.get("restitution", 0.1)),
            damping=float(cfg.get("damping", 5.0)),
            seed=int(cfg.get("seed", 123)),
        )


@dataclass(frozen=True)
class BagFriction:
    side1_mu: float = 0.4
    side2_mu: float = 0.5

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> BagFriction:
        return cls(
            side1_mu=float(cfg.get("side1_mu", 0.4)),
            side2_mu=float(cfg.get("side2_mu", 0.5)),
        )


@dataclass(frozen=True)
class SoftBagConfig:
    """Full soft-body bag configuration — parsed when bag.fill is present."""
    dims: BagDims = field(default_factory=BagDims)
    mesh: BagMesh = field(default_factory=BagMesh)
    fill: FillParams = field(default_factory=FillParams)
    friction: BagFriction = field(default_factory=BagFriction)
    restitution: float = 0.1
    drag: float = 0.0

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> SoftBagConfig:
        dims = BagDims.from_config(cfg.get("dims_in", {})) if "dims_in" in cfg else BagDims()
        mesh = BagMesh.from_config(cfg.get("mesh", {})) if "mesh" in cfg else BagMesh()
        fill = FillParams.from_config(cfg.get("fill", {})) if "fill" in cfg else FillParams()
        friction = BagFriction.from_config(cfg.get("friction", {})) if "friction" in cfg else BagFriction()
        return cls(
            dims=dims,
            mesh=mesh,
            fill=fill,
            friction=friction,
            restitution=float(cfg.get("restitution", 0.1)),
            drag=float(cfg.get("drag", 0.0)),
        )


@dataclass(frozen=True)
class BoardPhysics:
    friction: float = 0.3
    restitution: float = 0.15
    tilt_deg: float = 0.0

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> BoardPhysics:
        return cls(**{k: float(v) for k, v in cfg.items()})


@dataclass(frozen=True)
class SimParams:
    dt: float = 0.001
    fps: int = 60
    substeps: int = 10
    max_time: float = 5.0
    solver_iterations: int = 1

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> SimParams:
        return cls(
            dt=float(cfg.get("dt", 0.001)),
            fps=int(cfg.get("fps", 60)),
            substeps=int(cfg.get("substeps", 10)),
            max_time=float(cfg.get("max_time", 5.0)),
            solver_iterations=int(cfg.get("solver_iterations", 1)),
        )


@dataclass(frozen=True)
class RenderParams:
    width: int = 800
    height: int = 600
    debug_text: bool = True
    sidebar_width: int = 280

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> RenderParams:
        return cls(
            width=int(cfg.get("width", 800)),
            height=int(cfg.get("height", 600)),
            debug_text=bool(cfg.get("debug_text", True)),
            sidebar_width=int(cfg.get("sidebar_width", 280)),
        )


@dataclass
class BagState:
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    vz: float = 0.0
    roll: float = 0.0
    pitch: float = 0.0
    yaw: float = 0.0
    wx: float = 0.0
    wy: float = 0.0
    wz: float = 0.0
    on_board: bool = False
    terminal: str = ""
    time: float = 0.0
    fill_positions: np.ndarray | None = None

    def copy(self) -> BagState:
        return BagState(
            x=self.x, y=self.y, z=self.z,
            vx=self.vx, vy=self.vy, vz=self.vz,
            roll=self.roll, pitch=self.pitch, yaw=self.yaw,
            wx=self.wx, wy=self.wy, wz=self.wz,
            on_board=self.on_board, terminal=self.terminal,
            time=self.time,
            fill_positions=self.fill_positions.copy() if self.fill_positions is not None else None,
        )


@dataclass(frozen=True)
class RoomParams:
    width_in: float = 120.0
    depth_in: float = 360.0
    ceiling_in: float = 96.0
    board_center_x_in: float = 60.0
    board_center_y_in: float = 48.0
    board_yaw_deg: float = 0.0
    board_thickness_in: float = 0.5

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> RoomParams:
        return cls(**{k: float(v) for k, v in cfg.items()})


@dataclass(frozen=True)
class CameraParams:
    fov_deg: float = 60.0
    pos_x: float = 0.0
    pos_y: float = 0.0
    pos_z: float = 0.0
    look_x: float = 60.0
    look_y: float = 48.0
    look_z: float = 0.0

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> CameraParams:
        return cls(**{k: float(v) for k, v in cfg.items()})


@dataclass(frozen=True)
class Render3DParams:
    grid_width: int = 1280
    grid_height: int = 720
    sidebar_width: int = 280
    show_room: bool = True
    show_trajectory: bool = True
    debug_text: bool = True
    line_thickness: int = 1
    show_fill: bool = True

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> Render3DParams:
        return cls(
            grid_width=int(cfg.get("grid_width", 1280)),
            grid_height=int(cfg.get("grid_height", 720)),
            sidebar_width=int(cfg.get("sidebar_width", 280)),
            show_room=bool(cfg.get("show_room", True)),
            show_trajectory=bool(cfg.get("show_trajectory", True)),
            debug_text=bool(cfg.get("debug_text", True)),
            line_thickness=int(cfg.get("line_thickness", 1)),
            show_fill=bool(cfg.get("show_fill", True)),
        )


# Terminal state constants
HOLED = "HOLED"
WOODY = "WOODY"
OFF = "OFF"
TIMEOUT = "TIMEOUT"


@dataclass(frozen=True)
class TeamConfig:
    name: str = "A"
    color_bgr: tuple[int, int, int] = (50, 50, 220)  # red in BGR
    spawn_x_in: float = -6.0
    spawn_y_in: float = 80.0

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> TeamConfig:
        color = cfg.get("color_bgr", [50, 50, 220])
        if isinstance(color, list):
            color = tuple(int(c) for c in color)
        return cls(
            name=str(cfg.get("name", "A")),
            color_bgr=color,
            spawn_x_in=float(cfg.get("spawn_x_in", -6.0)),
            spawn_y_in=float(cfg.get("spawn_y_in", 80.0)),
        )


@dataclass
class BagEntity:
    """A single bag on the field — active (in-flight/sliding) or settled."""
    team_id: int = 0  # index into teams list
    color_bgr: tuple[int, int, int] = (50, 50, 220)
    state: BagState = field(default_factory=BagState)
    settled: bool = False
    frames: list[BagState] = field(default_factory=list)


def validate_bag_regulation(dims: BagDims, fill: FillParams | None = None) -> None:
    """Raise ValueError if bag dimensions/weight violate regulation specs."""
    errors: list[str] = []
    if not (5.875 <= dims.length_in <= 6.125):
        errors.append(f"length_in={dims.length_in} not in [5.875, 6.125]")
    if not (5.875 <= dims.width_in <= 6.125):
        errors.append(f"width_in={dims.width_in} not in [5.875, 6.125]")
    if not (0.875 <= dims.thickness_in <= 1.125):
        errors.append(f"thickness_in={dims.thickness_in} not in [0.875, 1.125]")
    if fill is not None:
        if not (14.0 <= fill.total_mass_oz <= 16.25):
            errors.append(f"total_mass_oz={fill.total_mass_oz} not in [14.0, 16.25]")
    if errors:
        raise ValueError("Bag regulation violations: " + "; ".join(errors))
