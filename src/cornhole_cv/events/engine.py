from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from shapely.geometry import Point, Polygon

from cornhole_cv.calibration.types import BoardCalibration
from cornhole_cv.events.models import BagEvent, BagTerminalState
from cornhole_cv.geometry.board_model import BoardModel
from cornhole_cv.tracking.types import Track


@dataclass
class _PositionRecord:
    """Single position observation in board coordinates."""
    frame_idx: int
    board_xy: Tuple[float, float]


@dataclass
class _BagTrackState:
    """Per-track state for event inference."""
    track_id: int
    history: deque[_PositionRecord] = field(default_factory=deque)
    terminal: BagTerminalState = BagTerminalState.UNKNOWN
    terminal_frame: Optional[int] = None
    last_seen_frame: int = 0

    # Tracking state for hole detection
    entered_hole_frame: Optional[int] = None
    frames_disappeared: int = 0

    # Tracking state for off-board detection
    frames_off_board: int = 0

    # Tracking state for rest detection
    consecutive_rest_frames: int = 0


class EventEngine:
    """Infers bag terminal events from tracks projected into board coordinates.

    Phase 1 implementation:
    - WOODY: bag at rest on board (low velocity for REST_FRAMES)
    - HOLED: bag enters hole region then disappears for DISAPPEAR_FRAMES
    - OFF: bag leaves board polygon for OFF_FRAMES
    - UNKNOWN: uncertain cases (prefer conservative classification)

    Each terminal event includes:
    - reason: human-readable explanation
    - evidence: numeric data supporting the decision
    - confidence: heuristic confidence in the classification
    """

    def __init__(self, board: BoardModel, cfg: dict[str, Any], fps: Optional[float] = None) -> None:
        self.board = board
        self.cfg = cfg
        self._states: Dict[int, _BagTrackState] = {}

        # Load thresholds from config
        self.history_frames = int(self.cfg.get("history_frames", 30))
        self.rest_speed_in_s = float(self.cfg.get("rest_speed_in_s", 6.0))
        self.rest_frames = int(self.cfg.get("rest_frames", 15))
        self.hole_disappear_frames = int(self.cfg.get("hole_disappear_frames", 8))
        self.off_board_frames = int(self.cfg.get("off_board_frames", 10))

        # FPS: prefer actual source FPS, fall back to config
        self.fps = fps if fps is not None else float(self.cfg.get("fps", 30.0))

        # Safeguards for detection loss
        self.min_hole_observations = int(self.cfg.get("min_hole_observations", 3))
        self.max_gap_frames = int(self.cfg.get("max_gap_frames", 15))

        # Validation: max_gap_frames must be >= hole_disappear_frames for HOLED to be possible
        if self.max_gap_frames < self.hole_disappear_frames:
            raise ValueError(
                f"max_gap_frames ({self.max_gap_frames}) must be >= hole_disappear_frames "
                f"({self.hole_disappear_frames}) for HOLED terminal state to be reachable"
            )

    def update(
        self,
        frame_idx: int,
        tracks: List[Track],
        calibration: BoardCalibration,
    ) -> List[BagEvent]:
        """Process current frame tracks and emit terminal events."""
        # Build geometric regions in board coordinates
        board_poly = Polygon([
            (0, 0),
            (self.board.width_in, 0),
            (self.board.width_in, self.board.length_in),
            (0, self.board.length_in)
        ])
        hx, hy = self.board.hole_center_xy_in
        hole_region = Point(hx, hy).buffer(self.board.hole_radius_in)

        seen_ids = set()
        events: List[BagEvent] = []

        # Process current tracks
        for track in tracks:
            tid = track.track_id
            seen_ids.add(tid)

            # Get or create state
            if tid not in self._states:
                self._states[tid] = _BagTrackState(track_id=tid)
            st = self._states[tid]

            # Skip if already terminal
            if st.terminal != BagTerminalState.UNKNOWN:
                continue

            # Project to board coordinates
            cx, cy = track.cxcy
            bx, by = calibration.homography.image_to_board((cx, cy))

            # Update history
            st.history.append(_PositionRecord(frame_idx=frame_idx, board_xy=(bx, by)))
            if len(st.history) > self.history_frames:
                st.history.popleft()
            st.last_seen_frame = frame_idx
            st.frames_disappeared = 0  # Reset disappearance counter

            # Check geometric containment
            bag_point = Point(bx, by)
            on_board = board_poly.contains(bag_point)
            in_hole = hole_region.contains(bag_point)

            # Track hole entry
            if in_hole and st.entered_hole_frame is None:
                st.entered_hole_frame = frame_idx
            elif not in_hole:
                st.entered_hole_frame = None  # Reset if bag leaves hole region

            # Track off-board state
            if not on_board:
                st.frames_off_board += 1
            else:
                st.frames_off_board = 0

            # Compute velocity if we have history
            velocity = self._compute_velocity(st)

            # Rest detection: on board, low velocity, not in hole
            if on_board and not in_hole and velocity is not None:
                if velocity < self.rest_speed_in_s:
                    st.consecutive_rest_frames += 1
                else:
                    st.consecutive_rest_frames = 0

                # Emit WOODY event if at rest for sufficient frames
                if st.consecutive_rest_frames >= self.rest_frames:
                    event = self._create_woody_event(frame_idx, tid, (bx, by), velocity, st)
                    events.append(event)
                    st.terminal = BagTerminalState.WOODY
                    st.terminal_frame = frame_idx
            else:
                st.consecutive_rest_frames = 0

            # Off-board detection: track is consistently off board
            if st.frames_off_board >= self.off_board_frames:
                event = self._create_off_event(frame_idx, tid, (bx, by), st)
                events.append(event)
                st.terminal = BagTerminalState.OFF
                st.terminal_frame = frame_idx

        # Handle disappeared tracks (not seen in current frame)
        to_delete: List[int] = []
        for tid, st in list(self._states.items()):
            if tid in seen_ids:
                continue

            # Skip if already terminal and emitted
            if st.terminal != BagTerminalState.UNKNOWN:
                # Clean up old terminal states
                if st.terminal_frame and frame_idx - st.terminal_frame > 60:
                    to_delete.append(tid)
                continue

            # Track disappeared
            st.frames_disappeared += 1
            gap_frames = frame_idx - st.last_seen_frame

            # Not disappeared long enough yet
            if gap_frames < self.hole_disappear_frames:
                continue

            # Get last known position
            if not st.history:
                # No position history - uncertain
                event = self._create_unknown_event(
                    frame_idx, tid, None,
                    reason="No position history before disappearance",
                    evidence={"gap_frames": gap_frames}
                )
                events.append(event)
                st.terminal = BagTerminalState.UNKNOWN
                st.terminal_frame = frame_idx
                to_delete.append(tid)
                continue

            last_pos = st.history[-1].board_xy
            last_point = Point(last_pos[0], last_pos[1])
            was_on_board = board_poly.contains(last_point)
            was_in_hole = hole_region.contains(last_point)

            # Count how many observations were in hole region
            hole_observations = sum(
                1 for rec in st.history
                if hole_region.contains(Point(rec.board_xy[0], rec.board_xy[1]))
            )

            # HOLED: bag was in hole and disappeared with sufficient observations
            if was_in_hole and hole_observations >= self.min_hole_observations:
                # Strong evidence bag went in hole - emit HOLED when gap confirms disappearance
                if gap_frames >= self.hole_disappear_frames:
                    # Sufficient in-hole observations + disappearance = HOLED
                    event = self._create_holed_event(frame_idx, tid, last_pos, st, hole_observations, gap_frames)
                    events.append(event)
                    st.terminal = BagTerminalState.HOLED
                    st.terminal_frame = frame_idx
                # else: gap < hole_disappear_frames, keep monitoring

            # UNKNOWN: bag was in hole but insufficient observations (possible brief detection in hole region)
            elif was_in_hole and hole_observations < self.min_hole_observations:
                # Insufficient evidence - treat as uncertain
                if gap_frames >= self.hole_disappear_frames:
                    event = self._create_unknown_event(
                        frame_idx, tid, last_pos,
                        reason=f"Insufficient hole observations ({hole_observations} < {self.min_hole_observations})",
                        evidence={
                            "gap_frames": gap_frames,
                            "hole_observations": hole_observations,
                            "min_hole_observations": self.min_hole_observations
                        }
                    )
                    events.append(event)
                    st.terminal = BagTerminalState.UNKNOWN
                    st.terminal_frame = frame_idx
                # else: gap < hole_disappear_frames, keep monitoring

            # OFF: bag was last observed clearly off-board
            elif not was_on_board:
                event = self._create_off_event(frame_idx, tid, last_pos, st)
                events.append(event)
                st.terminal = BagTerminalState.OFF
                st.terminal_frame = frame_idx

            # UNKNOWN: bag was on board (but not in hole) and disappeared
            # Conservative: we don't know if it went off-board, was knocked off, or detection failed
            elif was_on_board and not was_in_hole:
                event = self._create_unknown_event(
                    frame_idx, tid, last_pos,
                    reason=f"On board but disappeared outside hole region (ambiguous outcome)",
                    evidence={
                        "gap_frames": gap_frames,
                        "was_on_board": was_on_board,
                        "hole_observations": hole_observations
                    }
                )
                events.append(event)
                st.terminal = BagTerminalState.UNKNOWN
                st.terminal_frame = frame_idx

            # UNKNOWN: catch-all for any other uncertain case
            else:
                event = self._create_unknown_event(
                    frame_idx, tid, last_pos,
                    reason="Insufficient evidence for terminal classification",
                    evidence={
                        "gap_frames": gap_frames,
                        "hole_observations": hole_observations,
                        "was_in_hole": was_in_hole,
                        "was_on_board": was_on_board
                    }
                )
                events.append(event)
                st.terminal = BagTerminalState.UNKNOWN
                st.terminal_frame = frame_idx

            # Only delete if we've finalized this track (set terminal_frame)
            if st.terminal_frame is not None:
                to_delete.append(tid)

        # Clean up deleted tracks
        for tid in to_delete:
            self._states.pop(tid, None)

        return events

    def _compute_velocity(self, st: _BagTrackState) -> Optional[float]:
        """Compute velocity in inches/second from position history.

        Returns average speed over the last few observations, or None if insufficient data.
        """
        if len(st.history) < 2:
            return None

        # Use last 5 observations or all available
        n = min(5, len(st.history))
        recent = list(st.history)[-n:]

        total_distance = 0.0
        for i in range(1, len(recent)):
            x1, y1 = recent[i - 1].board_xy
            x2, y2 = recent[i].board_xy
            dist = math.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)
            total_distance += dist

        frame_span = recent[-1].frame_idx - recent[0].frame_idx
        if frame_span == 0:
            return 0.0

        time_span_sec = frame_span / self.fps
        velocity = total_distance / time_span_sec
        return velocity

    def _create_woody_event(
        self,
        frame_idx: int,
        track_id: int,
        board_xy: Tuple[float, float],
        velocity: Optional[float],
        st: _BagTrackState
    ) -> BagEvent:
        """Create WOODY terminal event with evidence."""
        velocity_val = velocity if velocity is not None else 0.0

        return BagEvent(
            frame_idx=frame_idx,
            track_id=track_id,
            state=BagTerminalState.WOODY,
            board_xy_in=board_xy,
            score_hint=1,
            confidence=0.85,
            reason=f"At rest on board for {st.consecutive_rest_frames} frames",
            evidence={
                "velocity_in_s": velocity_val,
                "rest_frames": st.consecutive_rest_frames,
                "rest_threshold_in_s": self.rest_speed_in_s,
                "required_rest_frames": self.rest_frames
            }
        )

    def _create_holed_event(
        self,
        frame_idx: int,
        track_id: int,
        board_xy: Tuple[float, float],
        st: _BagTrackState,
        hole_observations: int,
        gap_frames: int
    ) -> BagEvent:
        """Create HOLED terminal event with evidence."""
        return BagEvent(
            frame_idx=frame_idx,
            track_id=track_id,
            state=BagTerminalState.HOLED,
            board_xy_in=board_xy,
            score_hint=3,
            confidence=0.8,
            reason=f"In hole for {hole_observations} observations, disappeared for {gap_frames} frames",
            evidence={
                "hole_observations": hole_observations,
                "gap_frames": gap_frames,
                "required_disappear_frames": self.hole_disappear_frames,
                "min_hole_observations": self.min_hole_observations
            }
        )

    def _create_off_event(
        self,
        frame_idx: int,
        track_id: int,
        board_xy: Optional[Tuple[float, float]],
        st: _BagTrackState
    ) -> BagEvent:
        """Create OFF terminal event with evidence."""
        return BagEvent(
            frame_idx=frame_idx,
            track_id=track_id,
            state=BagTerminalState.OFF,
            board_xy_in=board_xy,
            score_hint=0,
            confidence=0.7,
            reason=f"Off board or disappeared outside hole region",
            evidence={
                "frames_off_board": st.frames_off_board,
                "frames_disappeared": st.frames_disappeared,
                "last_seen_frame": st.last_seen_frame
            }
        )

    def _create_unknown_event(
        self,
        frame_idx: int,
        track_id: int,
        board_xy: Optional[Tuple[float, float]],
        reason: str,
        evidence: Dict[str, Any]
    ) -> BagEvent:
        """Create UNKNOWN terminal event with evidence."""
        return BagEvent(
            frame_idx=frame_idx,
            track_id=track_id,
            state=BagTerminalState.UNKNOWN,
            board_xy_in=board_xy,
            score_hint=0,
            confidence=0.3,
            reason=reason,
            evidence=evidence
        )
