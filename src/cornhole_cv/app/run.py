from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, List, Optional

import cv2
import numpy as np

from cornhole_cv.calibration.loader import load_calibration
from cornhole_cv.detection.factory import build_detector
from cornhole_cv.detection.types import Detection
from cornhole_cv.events.engine import EventEngine
from cornhole_cv.geometry.board_model import BoardModel
from cornhole_cv.io.video import open_video_source
from cornhole_cv.output.overlay import OverlayWriter
from cornhole_cv.scoring.engine import ScoringEngine
from cornhole_cv.tracking.factory import build_tracker


log = logging.getLogger(__name__)


def filter_detections_by_roi(
    dets: List[Detection],
    board_polygon_px: List[tuple[float, float]],
    margin_px: float = 5.0,
) -> List[Detection]:
    """Filter detections by board ROI polygon.

    Args:
        dets: List of detections to filter
        board_polygon_px: Board polygon in pixel coordinates (TL, TR, BR, BL)
        margin_px: Margin in pixels (positive = expand ROI, negative = shrink)

    Returns:
        Filtered list of detections whose centroids are inside the ROI
    """
    if not dets or not board_polygon_px:
        return dets

    # Convert polygon to numpy array for cv2.pointPolygonTest
    poly_np = np.array(board_polygon_px, dtype=np.float32)

    filtered = []
    for det in dets:
        cx, cy = det.cxcy
        # pointPolygonTest returns positive if inside, negative if outside, 0 if on edge
        dist = cv2.pointPolygonTest(poly_np, (cx, cy), True)
        if dist >= -margin_px:  # Inside or within margin
            filtered.append(det)

    return filtered


def run_pipeline(
    source: str, cfg: dict[str, Any], overlay_out: Optional[Path], events_out: Optional[Path] = None
) -> None:
    cap = open_video_source(source)
    if cap is None:
        raise RuntimeError(f"Unable to open video source: {source}")

    # Get FPS from video source (fall back to config if unavailable)
    source_fps = cap.get(cv2.CAP_PROP_FPS)
    if source_fps is None or source_fps <= 0:
        source_fps = None  # EventEngine will use config default
        log.info("Video source FPS unavailable, using config fps")
    else:
        log.info(f"Video source FPS: {source_fps:.1f}")

    board = BoardModel.from_config(cfg["board"])
    calibration = load_calibration(cfg["calibration"], board=board)

    detector = build_detector(cfg["detection"])
    tracker = build_tracker(cfg["tracking"])
    events = EventEngine(board=board, cfg=cfg["events"], fps=source_fps)
    scoring = ScoringEngine(cfg=cfg["scoring"])

    # Use CLI-provided events path if given, otherwise fall back to config
    events_out_path = events_out if events_out is not None else Path(cfg["output"]["events_jsonl"])
    events_out_path.parent.mkdir(parents=True, exist_ok=True)
    events_out_file = events_out_path.open("w", encoding="utf-8")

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

            detected_total = len(dets)

            # Filter by board ROI if enabled
            if cfg["detection"].get("filter_outside_board", False):
                # Handle both attribute and method (for compatibility)
                poly = calibration.board_polygon_px() if callable(getattr(calibration, "board_polygon_px", None)) else calibration.board_polygon_px
                dets = filter_detections_by_roi(dets, poly, margin_px=5.0)
            detected_in_board = len(dets)

            # Cap detections per frame (keep largest by area)
            max_dets = cfg["detection"].get("max_detections_per_frame", 0)
            if max_dets > 0 and len(dets) > max_dets:
                dets = sorted(dets, key=lambda d: d.w * d.h, reverse=True)[:max_dets]
            detected_final = len(dets)

            if detected_total != detected_final:
                log.debug(
                    f"Frame {frame_idx}: detections total={detected_total}, "
                    f"in_board={detected_in_board}, final={detected_final}"
                )

            tracks = tracker.update(dets)

            # Project to board coordinates and infer events
            events_frame = events.update(frame_idx=frame_idx, tracks=tracks, calibration=calibration)
            score_state = scoring.update(events_frame)

            for ev in events_frame:
                events_out_file.write(json.dumps(ev.model_dump()) + "\n")

            if overlay is not None:
                vis = frame.copy()
                overlay.draw(
                    vis,
                    board=board,
                    calibration=calibration,
                    tracks=tracks,
                    score=score_state,
                    cfg=cfg,
                    events=events_frame,
                )
                overlay.write(vis)

            # Simple live view (optional)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        events_out_file.close()
        if overlay is not None:
            overlay.close()
        cap.release()
        cv2.destroyAllWindows()

    log.info("Done. Wrote events to %s", events_out_path)
    if overlay_out is not None:
        log.info("Overlay saved to %s", overlay_out)
