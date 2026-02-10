# Phase 1 guide: single camera scoring MVP

## Goal

Correct end-of-inning scoring from a single camera looking at one board.

## Recommended order

1) **Record your own footage** (fixed camera, stable lighting).
2) **Manual calibration** once per venue/camera position.
3) Run pipeline with **baseline detector** just to validate:
   - homography looks correct
   - board overlay matches physical board
   - events are emitted and logged
4) Switch to **YOLO detector** once you have labeled data.
5) Replace `SimpleIouTracker` with ByteTrack once detection is decent.
6) Iterate on event inference until scoring is reliable.

## Practical setup checklist

- Camera high enough to reduce perspective distortion.
- Keep the board fully in frame.
- Avoid harsh glare (rotate board or adjust lighting).
- Prefer 60fps if available; 30fps is okay for final-state scoring.

## What “done” looks like

You can process 10+ of your own full games and:
- Inning scores are correct >95% without manual edits.
- When wrong, you have:
  - overlay video showing detections/tracks
  - event log explaining what the engine decided
