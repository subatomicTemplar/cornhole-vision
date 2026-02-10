from __future__ import annotations

from typing import List

from cornhole_cv.detection.types import Detection
from cornhole_cv.tracking.base import Tracker
from cornhole_cv.tracking.types import Track


class ByteTrackTracker(Tracker):
    """Placeholder for a ByteTrack integration.

    Recommended Phase 2+.

    Options:
    - Use an existing Python ByteTrack implementation
    - Or use a tracking helper library (e.g., supervision) that wraps ByteTrack

    Keep this as an adapter so you can swap implementations without touching the rest of the pipeline.
    """

    def __init__(self, *args: object, **kwargs: object) -> None:
        raise NotImplementedError("ByteTrack integration not implemented yet.")

    def update(self, detections: List[Detection]) -> List[Track]:
        raise NotImplementedError
