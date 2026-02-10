# Phase 4 guide: throwing motion + shot types

This is where you add a second camera.

## Camera roles

- **Board camera**: authoritative scoring truth
- **Throw camera**: body pose + release features

## Pose estimation options

- MediaPipe Pose (fast, decent)
- OpenPose (heavier)
- YOLO pose models (convenient if you're already in that ecosystem)

Keep pose behind an interface similar to Detector/Tracker so you can swap later.

## Synchronization

If you cannot hardware-sync cameras:
- use timestamps
- align on event timing:
  - release moment (throw cam) ↔ first bag appearance near board ROI (board cam)

## Shot type taxonomy

Start with a taxonomy your pipeline can actually observe:
- slide vs airmail-ish (based on whether it contacts board near front or arrives “direct”)
- left/right cut (approach angle)

Only add finer labels (roll, flop, etc.) if you can measure them reliably.
