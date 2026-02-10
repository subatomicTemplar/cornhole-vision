from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List

from cornhole_cv.detection.types import Detection
from cornhole_cv.tracking.types import Track


class Tracker(ABC):
    @abstractmethod
    def update(self, detections: List[Detection]) -> List[Track]:
        raise NotImplementedError
