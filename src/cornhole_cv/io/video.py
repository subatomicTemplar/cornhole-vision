from __future__ import annotations

from typing import Optional, Union

import cv2


def open_video_source(source: str) -> Optional[cv2.VideoCapture]:
    """Open a webcam index or a file path."""
    # Webcam index if source is an int-like string
    try:
        idx = int(source)
        cap = cv2.VideoCapture(idx)
    except ValueError:
        cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        return None
    return cap
