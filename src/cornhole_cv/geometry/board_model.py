from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Tuple


@dataclass(frozen=True)
class BoardModel:
    """Physical board definition in inches in a board coordinate frame.

    Coordinate frame:
    - Origin at top-left corner of board
    - +x to the right (width)
    - +y down the board (length)
    """

    length_in: float = 48.0
    width_in: float = 24.0
    hole_diameter_in: float = 6.0
    hole_center_from_top_in: float = 9.0
    front_height_in: float = 3.5
    back_height_in: float = 12.0

    @property
    def hole_radius_in(self) -> float:
        return self.hole_diameter_in / 2.0

    @property
    def hole_center_xy_in(self) -> Tuple[float, float]:
        return (self.width_in / 2.0, self.hole_center_from_top_in)

    @property
    def tilt_rad(self) -> float:
        """arctan((back_height - front_height) / length). Default ≈ 0.176 rad (10.1°)."""
        return math.atan2(self.back_height_in - self.front_height_in, self.length_in)

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> "BoardModel":
        return cls(
            length_in=float(cfg["length_in"]),
            width_in=float(cfg["width_in"]),
            hole_diameter_in=float(cfg["hole_diameter_in"]),
            hole_center_from_top_in=float(cfg["hole_center_from_top_in"]),
            front_height_in=float(cfg.get("front_height_in", 3.5)),
            back_height_in=float(cfg.get("back_height_in", 12.0)),
        )


def validate_board_regulation(board: BoardModel) -> None:
    """Raise ValueError if board dimensions violate regulation specs."""
    errors: list[str] = []
    if not (47.5 <= board.length_in <= 48.0):
        errors.append(f"length_in={board.length_in} not in [47.5, 48.0]")
    if not (23.5 <= board.width_in <= 24.0):
        errors.append(f"width_in={board.width_in} not in [23.5, 24.0]")
    if not (5.75 <= board.hole_diameter_in <= 6.25):
        errors.append(f"hole_diameter_in={board.hole_diameter_in} not in [5.75, 6.25]")
    if not (8.75 <= board.hole_center_from_top_in <= 9.25):
        errors.append(
            f"hole_center_from_top_in={board.hole_center_from_top_in} not in [8.75, 9.25]"
        )
    hole_center_x = board.width_in / 2.0
    if abs(hole_center_x - 12.0) > 0.25:
        errors.append(f"hole center_x={hole_center_x} not within 0.25 of 12.0")
    if not (3.0 <= board.front_height_in <= 4.0):
        errors.append(f"front_height_in={board.front_height_in} not in [3.0, 4.0]")
    if not (11.75 <= board.back_height_in <= 12.25):
        errors.append(f"back_height_in={board.back_height_in} not in [11.75, 12.25]")
    if errors:
        raise ValueError("Board regulation violations: " + "; ".join(errors))
