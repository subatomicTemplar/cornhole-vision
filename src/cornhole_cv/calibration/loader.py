from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from cornhole_cv.calibration.aruco import try_aruco_calibration
from cornhole_cv.calibration.types import BoardCalibration
from cornhole_cv.geometry.board_model import BoardModel
from cornhole_cv.geometry.homography import Homography


def _compute_homography(corners_px: list[tuple[float, float]], board: BoardModel) -> Homography:
    # Map image corners to board plane (inches)
    src = np.array(corners_px, dtype=np.float32)
    dst = np.array(
        [
            [0.0, 0.0],
            [board.width_in, 0.0],
            [board.width_in, board.length_in],
            [0.0, board.length_in],
        ],
        dtype=np.float32,
    )
    H, _ = cv2.findHomography(src, dst, method=0)
    if H is None:
        raise RuntimeError("Failed to compute homography.")
    H_inv = np.linalg.inv(H)
    return Homography(H=H, H_inv=H_inv)


def load_calibration(cfg: dict[str, Any], board: BoardModel) -> BoardCalibration:
    method = cfg.get("method", "manual")
    if method == "aruco":
        calib = try_aruco_calibration(cfg["aruco"], board=board)
        if calib is not None:
            return calib
        # fall back to manual file

    cal_file = Path(cfg["calibration_file"])
    data = json.loads(cal_file.read_text(encoding="utf-8"))
    corners_px = [(float(x), float(y)) for x, y in data["corners_px"]]
    hom = _compute_homography(corners_px=corners_px, board=board)
    return BoardCalibration(corners_px=corners_px, homography=hom, board_polygon_px=corners_px)
