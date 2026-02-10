from __future__ import annotations

from dataclasses import dataclass

from cornhole_cv.detection.types import Detection


@dataclass
class Track:
    track_id: int
    det: Detection
    age: int = 0
    hits: int = 0

    @property
    def cxcy(self) -> tuple[float, float]:
        return self.det.cxcy

    @property
    def xyxy(self) -> tuple[float, float, float, float]:
        return self.det.xyxy
