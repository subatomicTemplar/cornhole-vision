from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

from cornhole_cv.geometry.homography import Homography


@dataclass(frozen=True)
class BoardCalibration:
    """Calibration results needed for projection."""

    # Board corners in image pixels: TL, TR, BR, BL
    corners_px: List[Tuple[float, float]]
    homography: Homography
    # Pixel coordinates of the board polygon (same order as corners)
    board_polygon_px: List[Tuple[float, float]]

    @property
    def H(self) -> np.ndarray:
        return self.homography.H
