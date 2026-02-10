from __future__ import annotations

from typing import Any

from cornhole_cv.detection.base import Detector
from cornhole_cv.detection.baseline import BaselineDetector
from cornhole_cv.detection.ultralytics_yolo import UltralyticsYoloDetector


def build_detector(cfg: dict[str, Any]) -> Detector:
    backend = cfg.get("backend", "baseline")
    if backend == "baseline":
        b = cfg.get("baseline", {})
        return BaselineDetector(
            min_area_px=b.get("min_area_px", 3000),
            max_area_px=b.get("max_area_px", 50000),
            blur_ksize=b.get("blur_ksize", 5),
            aspect_ratio_range=tuple(b.get("aspect_ratio_range", [0.6, 1.8])),
            min_solidity=b.get("min_solidity", 0.7),
        )
    if backend == "ultralytics":
        u = cfg.get("ultralytics", {})
        return UltralyticsYoloDetector(
            model_path=u["model_path"],
            conf=u.get("conf", 0.25),
            iou=u.get("iou", 0.5),
            imgsz=u.get("imgsz", 640),
            device=u.get("device", "cpu"),
            classes=u.get("classes"),
        )
    raise ValueError(f"Unknown detection backend: {backend}")
