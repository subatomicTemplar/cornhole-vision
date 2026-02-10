# Architecture

This project is organized so that **scoring** is insulated from **model choices**.

The core idea:

1. **VideoSource** produces frames
2. **Calibration** produces a mapping between image pixels and board coordinates (inches)
3. **Detector** finds bags in each frame
4. **Tracker** assigns consistent IDs to detections across frames
5. **EventEngine** turns tracks into *events* (woody / holed / off) with confidence
6. **ScoringEngine** applies a ruleset and outputs the match score
7. **Stats** aggregates events/tracks over time
8. **API** emits events to your webapp

## Key interfaces

- `cornhole_cv.detection.base.Detector`
- `cornhole_cv.tracking.base.Tracker`

These interfaces are intentionally small so you can swap implementations:
- Baseline detector → YOLO detector
- Simple IoU tracker → ByteTrack
- Later: segmentation/pose backends

## Data flow

```text
frame -> detect -> track -> project-to-board -> infer-events -> score -> emit
```

## What to implement when

- Phase 1: make the above data flow correct on your venue footage.
- Phase 2: add inning segmentation + bag/team ownership.
- Phase 3: upgrade detection to segmentation to get better hole + contact stats.
- Phase 4: add a second camera and a pose pipeline.
- Phase 5: build EV models and recommendations from your own matches.
