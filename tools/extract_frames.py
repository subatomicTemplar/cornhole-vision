"""Extract frames from a video at a fixed stride.

Usage:
  python tools/extract_frames.py --video data/raw/match.mp4 --out data/interim/frames --stride 5
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stride", type=int, default=5)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video: {args.video}")

    i = 0
    saved = 0
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        if i % args.stride == 0:
            p = out / f"frame_{i:06d}.jpg"
            cv2.imwrite(str(p), frame)
            saved += 1
        i += 1

    cap.release()
    print(f"Saved {saved} frames to {out}")


if __name__ == "__main__":
    main()
