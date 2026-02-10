# Phase 3 guide: segmentation + interaction stats

Goals:
- improve hole classification
- track pushes/knocks more reliably
- compute richer stats from mask overlap

## Detector changes

Switch from detection boxes to instance segmentation masks.

Use cases:
- hole overlap: mask covers hole region
- contact: mask-mask overlap + correlated motion
- “dead” bag: mask overlaps board boundary + ground cues (hard in 2D)

## Stats to add

- landing heatmap (board coords)
- slide distance (distance from first on-board point to final rest point)
- push distance (bag B displacement when bag A contacts)
- block rate (bags positioned in front of hole)
