from __future__ import annotations

import logging
from typing import Any, Optional

import cv2
import numpy as np

from cornhole_cv.calibration.types import BoardCalibration
from cornhole_cv.geometry.board_model import BoardModel
from cornhole_cv.geometry.homography import Homography


log = logging.getLogger(__name__)


def try_aruco_calibration(cfg: dict[str, Any], board: BoardModel) -> Optional[BoardCalibration]:
    """Attempt ArUco-based calibration from a single frame.

    This function is designed to be called by a future "auto-calibrate" command that captures frames.
    For now, it is a safe stub that returns None unless you wire in capture + detection.

    Why keep it here?
    - It defines the adapter boundary for ArUco calibration.
    - It prevents you from hard-coding calibration hacks into the pipeline later.

    Notes:
    - Requires `opencv-contrib-python` for `cv2.aruco`.
    - Once implemented, it should:
        1) capture a frame from the active video source
        2) detect 4 markers
        3) map markers to board corners (TL, TR, BR, BL) using cfg['corner_ids']
        4) compute homography from image corners → board inches
    """
    if not hasattr(cv2, "aruco"):
        log.warning("cv2.aruco not available. Install opencv-contrib-python.")
        return None

    # Placeholder: actual implementation is Phase 1.5 / Phase 2 convenience work.
    return None
