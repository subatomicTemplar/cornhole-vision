from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, Optional

import cv2
import numpy as np

from cornhole_cv.calibration.types import BoardCalibration
from cornhole_cv.events.models import BagEvent
from cornhole_cv.geometry.board_model import BoardModel
from cornhole_cv.output.topdown import render_topdown_panel
from cornhole_cv.scoring.models import ScoreState
from cornhole_cv.tracking.types import Track


class OverlayWriter:
    def __init__(self, out_path: Path, fps: float = 30.0) -> None:
        self.out_path = out_path
        self.fps = fps
        self._writer: Optional[cv2.VideoWriter] = None
        # Track terminal events for debug display
        self._terminal_events: Dict[int, BagEvent] = {}
        # Store the frame to be written (for potential stitching with topdown panel)
        self._current_frame: Optional[np.ndarray] = None

    def _ensure(self, frame: np.ndarray, topdown_width: int = 0) -> None:
        if self._writer is not None:
            return
        h, w = frame.shape[:2]
        # If topdown is enabled, account for combined width
        total_width = w + topdown_width
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self._writer = cv2.VideoWriter(str(self.out_path), fourcc, self.fps, (total_width, h))

    def draw(
        self,
        frame: np.ndarray,
        board: BoardModel,
        calibration: BoardCalibration,
        tracks: list[Track],
        score: ScoreState,
        cfg: dict[str, Any],
        events: Optional[list[BagEvent]] = None,
    ) -> None:
        o = cfg["output"]["overlay"]

        # Update terminal events cache
        if events:
            for ev in events:
                self._terminal_events[ev.track_id] = ev

        if o.get("draw_board", True):
            pts = np.array(calibration.board_polygon_px, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(frame, [pts], isClosed=True, color=(255, 0, 0), thickness=2)

        if o.get("draw_hole", True):
            hx, hy = board.hole_center_xy_in
            cx, cy = calibration.homography.board_to_image((hx, hy))
            # Approximate radius in px by projecting a point offset in x
            rx, ry = calibration.homography.board_to_image((hx + board.hole_radius_in, hy))
            r_px = int(max(5.0, math.hypot(rx - cx, ry - cy)))
            cv2.circle(frame, (int(cx), int(cy)), r_px, (0, 0, 255), 2)

        if o.get("draw_tracks", True):
            for t in tracks:
                x1, y1, x2, y2 = [int(v) for v in t.xyxy]
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                # Basic track ID
                cv2.putText(
                    frame,
                    f"ID {t.track_id}",
                    (x1, max(0, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2,
                )

                # Debug text: show terminal state and evidence
                if o.get("show_debug_text", False) and t.track_id in self._terminal_events:
                    ev = self._terminal_events[t.track_id]
                    debug_lines = [
                        f"State: {ev.state.value}",
                        f"Conf: {ev.confidence:.2f}",
                    ]

                    # Add 1-2 key evidence values
                    if "velocity_in_s" in ev.evidence:
                        debug_lines.append(f"Vel: {ev.evidence['velocity_in_s']:.1f} in/s")
                    if "rest_frames" in ev.evidence:
                        debug_lines.append(f"Rest: {ev.evidence['rest_frames']}f")
                    if "gap_frames" in ev.evidence:
                        debug_lines.append(f"Gap: {ev.evidence['gap_frames']}f")
                    if "hole_observations" in ev.evidence:
                        debug_lines.append(f"Hole: {ev.evidence['hole_observations']}obs")

                    # Draw debug text below bbox
                    y_offset = y2 + 20
                    for line in debug_lines[:3]:  # Limit to 3 lines
                        cv2.putText(
                            frame,
                            line,
                            (x1, y_offset),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.4,
                            (255, 255, 0),
                            1,
                        )
                        y_offset += 15

        cv2.putText(
            frame,
            f"Score A:{score.team_a} B:{score.team_b}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (255, 255, 255),
            2,
        )

        # Handle topdown panel if enabled
        topdown_cfg = o.get("topdown", {})
        if topdown_cfg.get("enabled", False):
            h, w = frame.shape[:2]

            # Determine topdown panel width
            topdown_width = topdown_cfg.get("width_px", 0)
            if topdown_width == 0:
                # Auto: compute from board aspect ratio
                board_aspect = board.width_in / board.length_in
                topdown_width = int(h * board_aspect)
                # Enforce minimum width
                topdown_width = max(240, topdown_width)

            # Determine whether to show debug text in topdown panel
            show_topdown_debug = topdown_cfg.get("draw_debug_text")
            if show_topdown_debug is None:
                show_topdown_debug = o.get("show_debug_text", False)

            # Render topdown panel
            topdown_panel = render_topdown_panel(
                height_px=h,
                width_px=topdown_width,
                board=board,
                calibration=calibration,
                tracks=tracks,
                events=events,
                show_debug_text=show_topdown_debug,
                cfg_topdown=topdown_cfg,
            )

            # Stitch left (main overlay) + right (topdown panel)
            combined = np.hstack([frame, topdown_panel])
            self._current_frame = combined

            # Initialize writer with combined size
            self._ensure(frame, topdown_width=topdown_width)
        else:
            # No topdown, just use the main overlay frame
            self._current_frame = frame
            self._ensure(frame)

    def write(self, frame: np.ndarray) -> None:
        # Write the current frame (which may be combined with topdown panel)
        # The frame parameter is ignored here because draw() already set _current_frame
        if self._current_frame is None:
            # Fallback: if draw() wasn't called, use the provided frame
            self._ensure(frame)
            self._current_frame = frame

        assert self._writer is not None
        self._writer.write(self._current_frame)

    def close(self) -> None:
        if self._writer is not None:
            self._writer.release()
            self._writer = None
