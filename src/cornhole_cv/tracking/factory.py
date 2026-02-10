from __future__ import annotations

from typing import Any

from cornhole_cv.tracking.base import Tracker
from cornhole_cv.tracking.simple_iou import SimpleIouTracker


def build_tracker(cfg: dict[str, Any]) -> Tracker:
    backend = cfg.get("backend", "simple_iou")
    if backend == "simple_iou":
        s = cfg.get("simple_iou", {})
        return SimpleIouTracker(max_age=s.get("max_age", 30), min_iou=s.get("min_iou", 0.3))
    if backend == "bytetrack":
        # intentionally not wired by default
        raise NotImplementedError("ByteTrack backend is a roadmap item. See docs/ROADMAP.md")
    raise ValueError(f"Unknown tracking backend: {backend}")
