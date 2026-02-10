from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List

import numpy as np

from cornhole_cv.detection.types import Detection


class Detector(ABC):
    @abstractmethod
    def detect(self, frame_bgr: np.ndarray) -> List[Detection]:
        raise NotImplementedError
