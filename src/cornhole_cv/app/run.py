from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Optional

import cv2

from cornhole_cv.calibration.loader import load_calibration
from cornhole_cv.detection.factory import build_detector
from cornhole_cv.events.engine import EventEngine
from cornhole_cv.geometry.board_model import BoardModel
from cornhole_cv.io.video import open_video_source
from cornhole_cv.output.overlay import OverlayWriter
from cornhole_cv.scoring.engine import ScoringEngine
from cornhole_cv.tracking.factory import build_tracker


log = logging.getLogger(__name__)


def run_pipeline(source: str, cfg: dict[str, Any], overlay_out: Optional[Path]) -> None:
    cap = open_video_source(source)
    if cap is None:
        raise RuntimeError(f"Unable to open video source: {source}")

    board = BoardModel.from_config(cfg["board"])
    calibration = load_calibration(cfg["calibration"], board=board)

    detector = build_detector(cfg["detection"])
    tracker = build_tracker(cfg["tracking"])
    events = EventEngine(board=board, cfg=cfg["events"])
    scoring = ScoringEngine(cfg=cfg["scoring"])

    events_out_path = Path(cfg["output"]["events_jsonl"])
    events_out_path.parent.mkdir(parents=True, exist_ok=True)
    events_out = events_out_path.open("w", encoding="utf-8")

    overlay = None
    if cfg["output"]["overlay"]["enabled"] and overlay_out is not None:
        overlay_out.parent.mkdir(parents=True, exist_ok=True)
        overlay = OverlayWriter(overlay_out)

    frame_idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break

            frame_idx += 1
            # Optional ROI crop
            roi = cfg["video"].get("roi")
            if roi:
                x, y, w, h = roi
                frame_roi = frame[y : y + h, x : x + w].copy()
            else:
                x, y = 0, 0
                frame_roi = frame

            dets = detector.detect(frame_roi)
            # Convert ROI dets back to full-frame coordinates
            for d in dets:
                d.x += x
                d.y += y

            tracks = tracker.update(dets)

            # Project to board coordinates and infer events
            events_frame = events.update(frame_idx=frame_idx, tracks=tracks, calibration=calibration)
            score_state = scoring.update(events_frame)

            for ev in events_frame:
                events_out.write(json.dumps(ev.model_dump()) + "\n")

            if overlay is not None:
                vis = frame.copy()
                overlay.draw(vis, board=board, calibration=calibration, tracks=tracks, score=score_state, cfg=cfg)
                overlay.write(vis)

            # Simple live view (optional)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        events_out.close()
        if overlay is not None:
            overlay.close()
        cap.release()
        cv2.destroyAllWindows()

    log.info("Done. Wrote events to %s", events_out_path)
    if overlay_out is not None:
        log.info("Overlay saved to %s", overlay_out)
