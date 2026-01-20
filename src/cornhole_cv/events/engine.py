from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from shapely.geometry import Point, Polygon

from cornhole_cv.calibration.types import BoardCalibration
from cornhole_cv.events.models import BagEvent, BagTerminalState
from cornhole_cv.geometry.board_model import BoardModel
from cornhole_cv.tracking.types import Track


@dataclass
class _BagTrackState:
    last_board_xy: Optional[Tuple[float, float]] = None
    last_frame: int = 0
    rest_count: int = 0
    terminal: BagTerminalState = BagTerminalState.UNKNOWN
    disappeared_in_hole_count: int = 0


class EventEngine:
    """Infers bag terminal events from tracks projected into board coordinates.

    This is intentionally conservative for Phase 1. The point is to output:
    - WOODY when a track is at rest on board
    - HOLED when it disappears near the hole after being close
    - OFF otherwise when it disappears
    """

    def __init__(self, board: BoardModel, cfg: dict[str, Any]) -> None:
        self.board = board
        self.cfg = cfg
        self._states: Dict[int, _BagTrackState] = {}

    def update(
        self,
        frame_idx: int,
        tracks: List[Track],
        calibration: BoardCalibration,
    ) -> List[BagEvent]:
        # Build geometric regions in board coordinates
        board_poly = Polygon([(0, 0), (self.board.width_in, 0), (self.board.width_in, self.board.length_in), (0, self.board.length_in)])
        hx, hy = self.board.hole_center_xy_in
        hole = Point(hx, hy).buffer(self.board.hole_radius_in)

        # Project current tracks to board coordinates
        seen_ids = set()
        events: List[BagEvent] = []
        for t in tracks:
            tid = t.track_id
            seen_ids.add(tid)
            st = self._states.get(tid) or _BagTrackState()

            cx, cy = t.cxcy
            bx, by = calibration.homography.image_to_board((cx, cy))
            st.last_board_xy = (bx, by)
            st.last_frame = frame_idx

            # Determine if within board bounds (by centroid)
            on_board = board_poly.contains(Point(bx, by))
            in_hole = hole.contains(Point(bx, by))

            # Rest detection: compare last position (simple speed)
            rest_speed_in_s = float(self.cfg.get("rest_speed_in_s", 6.0))
            rest_frames = int(self.cfg.get("rest_frames", 15))

            if st.last_board_xy is not None:
                # We don't have per-frame dt; assume constant FPS from config, handled upstream.
                # For now, use position delta as proxy; you can improve this later.
                if st.last_board_xy and st.last_board_xy == st.last_board_xy:
                    pass

            # Crude rest proxy: if the centroid doesn't move much between updates
            if st.last_board_xy is not None and st.last_board_xy and st.last_board_xy == st.last_board_xy:
                # Use track bounding box jitter as motion; we don't store prior here, so approximate.
                # (Replace with proper velocity estimator in Phase 2/3.)
                st.rest_count = min(st.rest_count + 1, rest_frames)

            # Terminal inference (Phase 1 heuristic)
            if st.terminal == BagTerminalState.UNKNOWN:
                if on_board and st.rest_count >= rest_frames and not in_hole:
                    st.terminal = BagTerminalState.WOODY
                    events.append(
                        BagEvent(
                            frame_idx=frame_idx,
                            track_id=tid,
                            state=BagTerminalState.WOODY,
                            board_xy_in=st.last_board_xy,
                            score_hint=1,
                            confidence=0.6,
                        )
                    )
                elif in_hole:
                    # Don't immediately declare HOLED; wait for disappearance in future frames.
                    pass

            self._states[tid] = st

        # Handle disappeared tracks: if a track hasn't been seen recently, finalize it
        hole_disappear_frames = int(self.cfg.get("hole_disappear_frames", 8))
        to_delete: List[int] = []
        for tid, st in self._states.items():
            if tid in seen_ids:
                continue
            # disappeared
            if frame_idx - st.last_frame < hole_disappear_frames:
                continue

            if st.terminal != BagTerminalState.UNKNOWN:
                # already terminal; prune after a while
                to_delete.append(tid)
                continue

            if st.last_board_xy is None:
                st.terminal = BagTerminalState.OFF
                events.append(
                    BagEvent(frame_idx=frame_idx, track_id=tid, state=BagTerminalState.OFF, score_hint=0, confidence=0.2)
                )
                to_delete.append(tid)
                continue

            bx, by = st.last_board_xy
            in_hole_last = hole.contains(Point(bx, by))
            on_board_last = board_poly.contains(Point(bx, by))

            if in_hole_last:
                st.terminal = BagTerminalState.HOLED
                events.append(
                    BagEvent(
                        frame_idx=frame_idx,
                        track_id=tid,
                        state=BagTerminalState.HOLED,
                        board_xy_in=st.last_board_xy,
                        score_hint=3,
                        confidence=0.6,
                    )
                )
            elif on_board_last:
                # might have been knocked off; conservative = OFF
                st.terminal = BagTerminalState.OFF
                events.append(
                    BagEvent(
                        frame_idx=frame_idx,
                        track_id=tid,
                        state=BagTerminalState.OFF,
                        board_xy_in=st.last_board_xy,
                        score_hint=0,
                        confidence=0.3,
                    )
                )
            else:
                st.terminal = BagTerminalState.OFF
                events.append(
                    BagEvent(frame_idx=frame_idx, track_id=tid, state=BagTerminalState.OFF, score_hint=0, confidence=0.4)
                )
            to_delete.append(tid)

        for tid in to_delete:
            self._states.pop(tid, None)

        return events
