# Hardware & setup

## Phase 1 recommended setup (single board camera)

- Mount camera so the entire board is visible with some margin.
- Avoid extreme angles; higher is better (less perspective distortion).
- Use consistent lighting; reduce glare on glossy boards.
- Prefer 60fps if available (helps reduce motion blur), but 30fps is workable for final-state scoring.

## Calibration options

### Option A — Manual corner selection
- Run `cornhole calibrate --source 0`
- Click corners in order: **top-left, top-right, bottom-right, bottom-left**
- Saves `data/calibration/board_calibration.json`

### Option B — ArUco markers (recommended for repeatability)
- Print 4 ArUco markers (OpenCV dictionary `DICT_4X4_50`)
- Place them near the board corners (or on a thin border frame)
- Configure marker IDs in `configs/default.yaml`

Benefits:
- No clicking every session
- More stable homography

## Multi-camera (Phase 4)

- Board camera remains fixed and authoritative for scoring.
- Throw camera should capture:
  - full body
  - throwing arm
  - release zone

Use synchronized timestamps if possible. If not, event-based sync is usually sufficient.

## Kinect note

A Kinect depth stream can help with hole detection (bag passing below board plane), but integration cost is high.
Treat as optional later work, not a requirement for Phase 1–3.


## Software note

- ArUco marker detection uses `cv2.aruco`, which is provided by `opencv-contrib-python`.
