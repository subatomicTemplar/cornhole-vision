from __future__ import annotations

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

    @property
    def hole_radius_in(self) -> float:
        return self.hole_diameter_in / 2.0

    @property
    def hole_center_xy_in(self) -> Tuple[float, float]:
        return (self.width_in / 2.0, self.hole_center_from_top_in)

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> "BoardModel":
        return cls(
            length_in=float(cfg["length_in"]),
            width_in=float(cfg["width_in"]),
            hole_diameter_in=float(cfg["hole_diameter_in"]),
            hole_center_from_top_in=float(cfg["hole_center_from_top_in"]),
        )
