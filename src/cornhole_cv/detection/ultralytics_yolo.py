from __future__ import annotations

from typing import Any, List, Optional

import numpy as np

from cornhole_cv.detection.base import Detector
from cornhole_cv.detection.types import Detection


class UltralyticsYoloDetector(Detector):
    """Ultralytics YOLO detector backend.

    Requires: pip install -e ".[yolo-ultralytics]"
    Note: Ultralytics package is AGPL-3.0. Consider licensing implications.
    """

    def __init__(
        self,
        model_path: str,
        conf: float = 0.25,
        iou: float = 0.5,
        imgsz: int = 640,
        device: str = "cpu",
        classes: Optional[list[str]] = None,
    ) -> None:
        try:
            from ultralytics import YOLO  # type: ignore
        except Exception as e:  # pragma: no cover
            raise RuntimeError(
                "Ultralytics not installed. Install with: pip install -e '.[yolo-ultralytics]'"
            ) from e

        self.model = YOLO(model_path)
        self.conf = float(conf)
        self.iou = float(iou)
        self.imgsz = int(imgsz)
        self.device = device
        self.classes = classes

    def detect(self, frame_bgr: np.ndarray) -> List[Detection]:
        results = self.model.predict(
            source=frame_bgr,
            conf=self.conf,
            iou=self.iou,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )
        dets: List[Detection] = []
        for r in results:
            if r.boxes is None:
                continue
            boxes = r.boxes
            for b in boxes:
                xyxy = b.xyxy[0].tolist()
                x1, y1, x2, y2 = [float(v) for v in xyxy]
                score = float(b.conf[0].item()) if hasattr(b.conf[0], "item") else float(b.conf[0])
                dets.append(Detection(x=x1, y=y1, w=x2 - x1, h=y2 - y1, score=score, cls="bag"))
        return dets
