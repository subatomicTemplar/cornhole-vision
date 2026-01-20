from __future__ import annotations

from typing import Any, List

import cv2
import numpy as np

from cornhole_cv.detection.base import Detector
from cornhole_cv.detection.types import Detection


class BaselineDetector(Detector):
    """Very naive detector for pipeline smoke testing.

    It finds large-ish foreground blobs via background subtraction / thresholding.
    This will not work reliably in real matches, but it helps validate the pipeline
    before training a YOLO model.
    """

    def __init__(self, min_area_px: int = 400, blur_ksize: int = 5) -> None:
        self.min_area_px = int(min_area_px)
        self.blur_ksize = int(blur_ksize)

    def detect(self, frame_bgr: np.ndarray) -> List[Detection]:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        if self.blur_ksize > 0:
            k = self.blur_ksize if self.blur_ksize % 2 == 1 else self.blur_ksize + 1
            gray = cv2.GaussianBlur(gray, (k, k), 0)

        # Adaptive threshold works okay for static camera demos.
        thr = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 5
        )

        contours, _ = cv2.findContours(thr, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        dets: List[Detection] = []
        for c in contours:
            area = cv2.contourArea(c)
            if area < self.min_area_px:
                continue
            x, y, w, h = cv2.boundingRect(c)
            dets.append(Detection(x=float(x), y=float(y), w=float(w), h=float(h), score=0.1, cls="bag"))
        return dets
