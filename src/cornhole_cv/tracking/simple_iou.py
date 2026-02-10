from __future__ import annotations

from dataclasses import dataclass
from typing import List

from cornhole_cv.detection.types import Detection
from cornhole_cv.tracking.base import Tracker
from cornhole_cv.tracking.types import Track


def _iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


@dataclass
class _TrackState:
    track: Track
    missed: int = 0


class SimpleIouTracker(Tracker):
    """Very simple IOU association tracker.

    Enough to get Phase 1 running; replace with ByteTrack later for robustness.
    """

    def __init__(self, max_age: int = 30, min_iou: float = 0.3) -> None:
        self.max_age = int(max_age)
        self.min_iou = float(min_iou)
        self._next_id = 1
        self._tracks: List[_TrackState] = []

    def update(self, detections: List[Detection]) -> List[Track]:
        # Age existing tracks
        for ts in self._tracks:
            ts.track.age += 1
            ts.missed += 1

        assigned_det = set()

        # Greedy matching by IOU
        for ts in self._tracks:
            best_iou = 0.0
            best_j = None
            for j, d in enumerate(detections):
                if j in assigned_det:
                    continue
                i = _iou(ts.track.xyxy, d.xyxy)
                if i > best_iou:
                    best_iou = i
                    best_j = j
            if best_j is not None and best_iou >= self.min_iou:
                d = detections[best_j]
                assigned_det.add(best_j)
                ts.track.det = d
                ts.track.hits += 1
                ts.missed = 0

        # New tracks
        for j, d in enumerate(detections):
            if j in assigned_det:
                continue
            t = Track(track_id=self._next_id, det=d, age=0, hits=1)
            self._next_id += 1
            self._tracks.append(_TrackState(track=t, missed=0))

        # Prune dead tracks
        self._tracks = [ts for ts in self._tracks if ts.missed <= self.max_age]

        return [ts.track for ts in self._tracks]
