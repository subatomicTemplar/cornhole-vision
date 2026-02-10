from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import cv2

from cornhole_cv.io.video import open_video_source


@dataclass
class _ClickState:
    points: List[Tuple[int, int]]


def run_manual_calibration(source: str, out_json: Path) -> None:
    cap = open_video_source(source)
    if cap is None:
        raise RuntimeError(f"Unable to open source: {source}")

    state = _ClickState(points=[])

    def on_mouse(event: int, x: int, y: int, flags: int, param: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            state.points.append((x, y))

    window = "cornhole calibrate (click TL, TR, BR, BL) - press r to reset, q to quit"
    cv2.namedWindow(window)
    cv2.setMouseCallback(window, on_mouse)

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break

            vis = frame.copy()
            # Draw points
            for i, (px, py) in enumerate(state.points):
                cv2.circle(vis, (px, py), 6, (0, 255, 0), -1)
                cv2.putText(vis, str(i), (px + 8, py - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            if len(state.points) == 4:
                # draw polygon
                pts = state.points
                for a, b in zip(pts, pts[1:] + pts[:1]):
                    cv2.line(vis, a, b, (255, 0, 0), 2)

            cv2.imshow(window, vis)
            key = cv2.waitKey(10) & 0xFF
            if key == ord("q"):
                break
            if key == ord("r"):
                state.points.clear()
            if key == ord("s") and len(state.points) == 4:
                break

        if len(state.points) != 4:
            raise RuntimeError("Calibration aborted or incomplete. Need 4 corner clicks.")

        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(
            json.dumps({"corners_px": state.points}, indent=2),
            encoding="utf-8",
        )
    finally:
        cap.release()
        cv2.destroyAllWindows()
