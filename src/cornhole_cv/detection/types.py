from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Detection:
    """A single detection in image pixel coordinates."""

    x: float
    y: float
    w: float
    h: float
    score: float
    cls: str = "bag"

    @property
    def xyxy(self) -> tuple[float, float, float, float]:
        return (self.x, self.y, self.x + self.w, self.y + self.h)

    @property
    def cxcy(self) -> tuple[float, float]:
        return (self.x + self.w / 2.0, self.y + self.h / 2.0)
