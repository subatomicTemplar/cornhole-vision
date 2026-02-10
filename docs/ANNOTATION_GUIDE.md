# Annotation guide

This is a practical guide for labeling bags for Phase 1–3.

## Phase 1 (detection)

Label **tight bounding boxes** around each visible bag.

Edge cases:
- partially occluded bags: label only the visible part, but keep consistent with your tool's guidelines
- motion blur: label the blurred bag region (don't try to guess the true outline)

## Phase 3 (segmentation)

If you switch to masks:
- include only the fabric region
- exclude shadows
- be consistent about wrinkles and the "tail"

## Sampling strategy

Don't label random frames uniformly.

Prefer:
- frames around bag landing
- frames with multiple bags clustered
- frames with occlusions (hands, legs, scoreboard overlays)
