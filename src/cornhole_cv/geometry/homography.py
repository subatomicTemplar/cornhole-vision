from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import cv2
import numpy as np


@dataclass(frozen=True)
class Homography:
    H: np.ndarray  # image -> board
    H_inv: np.ndarray  # board -> image

    def image_to_board(self, xy_px: Tuple[float, float]) -> Tuple[float, float]:
        pts = np.array([[xy_px]], dtype=np.float32)  # shape (1,1,2)
        dst = cv2.perspectiveTransform(pts, self.H)[0, 0]
        return float(dst[0]), float(dst[1])

    def board_to_image(self, xy_in: Tuple[float, float]) -> Tuple[float, float]:
        pts = np.array([[xy_in]], dtype=np.float32)
        dst = cv2.perspectiveTransform(pts, self.H_inv)[0, 0]
        return float(dst[0]), float(dst[1])
