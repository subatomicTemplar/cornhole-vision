# Phase 2 guide: hands-free games (ownership + innings)

Phase 2 adds two missing concepts:

1) **Bag ownership** (which team / player threw which bag)
2) **Inning segmentation** (grouping throws into a scoring unit)

## Ownership approaches

### Option A: label separate classes
- `bag_team_a`, `bag_team_b`
- Works if your bags are visually distinct and consistent.

### Option B: appearance-based ownership (recommended)
- Train bag detector with a single `bag` class.
- Calibrate ownership at match start:
  - show 8 bag crops
  - user assigns them to team A/B
- Then classify future crops by embedding similarity.

Advantages:
- no re-training when bag designs change
- works even if both teams use same brand

## Inning segmentation approaches

Start simple:
- A "throw" is detected when:
  - a new track appears and later becomes terminal (woody/holed/off)
- An inning ends when 8 terminal outcomes exist OR after a timeout + manual finalize.

Once this is stable, implement:
- detection of “new inning” by board cleared / reset
- per-player throw order (optional)

## Scoring implementation

In Phase 2, update `ScoringEngine` so it:
- groups terminal events by inning and team
- applies cancellation scoring per inning
- updates the match score
