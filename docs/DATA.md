# Data, labeling, and datasets

## Suggested data layout

```text
data/
├── raw/              # Original recordings (not committed)
├── interim/          # Extracted frames, partial labels
├── processed/        # Train/val splits ready for training
├── calibration/      # Board calibration JSONs
└── models/           # Trained models + metadata
```

## Labeling strategy (minimal viable)

Phase 1 needs **bag detection**.

- Label bounding boxes for `bag`.
- If your bags differ in appearance and you want team ownership later, consider:
  - `bag_team_a`, `bag_team_b` classes, or
  - a separate “bag identity” classifier built from crops.

## Tools
- CVAT / Label Studio: good open-source labeling tools.
- Roboflow: convenient but be mindful of licensing/terms and dataset privacy.

## Using YouTube footage
You can use YouTube footage to bootstrap model performance, but:
- camera angles vary (domain shift)
- overlays/graphics confuse detectors
- licensing/terms-of-use may limit redistribution of derived datasets

Recommended: train primarily on your own venue footage for maximum reliability.
