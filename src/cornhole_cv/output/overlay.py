from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

from cornhole_cv.calibration.types import BoardCalibration
from cornhole_cv.geometry.board_model import BoardModel
from cornhole_cv.scoring.models import ScoreState
from cornhole_cv.tracking.types import Track


class OverlayWriter:
    def __init__(self, out_path: Path, fps: float = 30.0) -> None:
        self.out_path = out_path
        self.fps = fps
        self._writer: Optional[cv2.VideoWriter] = None

    def _ensure(self, frame: np.ndarray) -> None:
        if self._writer is not None:
            return
        h, w = frame.shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self._writer = cv2.VideoWriter(str(self.out_path), fourcc, self.fps, (w, h))

    def draw(
        self,
        frame: np.ndarray,
        board: BoardModel,
        calibration: BoardCalibration,
        tracks: list[Track],
        score: ScoreState,
        cfg: dict[str, Any],
    ) -> None:
        o = cfg["output"]["overlay"]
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
                cv2.putText(
                    frame,
                    f"ID {t.track_id}",
                    (x1, max(0, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2,
                )

        cv2.putText(
            frame,
            f"Score A:{score.team_a} B:{score.team_b}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (255, 255, 255),
            2,
        )

    def write(self, frame: np.ndarray) -> None:
        self._ensure(frame)
        assert self._writer is not None
        self._writer.write(frame)

    def close(self) -> None:
        if self._writer is not None:
            self._writer.release()
            self._writer = None
