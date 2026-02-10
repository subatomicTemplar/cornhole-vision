# Roadmap

This project is structured in phases. Do not skip phases unless you already have strong CV/MLOps experience.

## Phase 1 — Single camera, single board, reliable scoring from final bag state

**Goal:** Correct inning score with confidence + manual override.

### Deliverables
- Board calibration (manual corners; optional ArUco).
- Bag detection (baseline first; YOLO next).
- Bag tracking IDs across frames.
- Event inference:
  - bag at-rest on board
  - bag in-hole (disappear in hole region)
  - bag off-board
- Scoring engine (cancellation scoring by default).
- Overlay video output + JSONL event log for debugging.

### Start here
1. Record **your own** stable camera footage of the board (fixed mount).
2. Run `cornhole calibrate` to create calibration JSON.
3. Run `cornhole run` on video and verify overlays + event logs.

### Phase 1 exit criteria
- >95% inning scoring accuracy on your venue footage.
- When wrong, the overlay + logs make the cause obvious.

## Phase 2 — Hands-free innings: team assignment + inning segmentation

**Goal:** Full game tracking with minimal manual input.

### Tasks
- Team/bag ownership:
  - Option A: separate bag classes (teamA_bag, teamB_bag) if consistent colors
  - Option B: appearance embedding classifier calibrated per match (recommended)
- Automatic throw counting:
  - New track enters board ROI, transitions to rest/holed/off-board.
  - Inning completes after 8 terminal bag outcomes, or timeout + manual finalize.

### Exit criteria
- Full game runs with only occasional corrections.

## Phase 3 — Segmentation + richer board interaction stats

**Goal:** Improve hole detection and push/knock stats.

### Tasks
- Switch detector to instance segmentation.
- Hole interaction:
  - mask overlap with hole region
  - disappearance consistency checks
- Push/knock inference:
  - contact between masks + correlated displacement

### Exit criteria
- Push/knock stats match human review reasonably well.

## Phase 4 — Second camera for throwing motion + shot type classification

**Goal:** Correlate release features with outcomes.

### Tasks
- Add throw-side camera pipeline.
- Pose estimation (skeleton) on thrower.
- Sync throw camera ↔ board camera:
  - timestamp alignment
  - event-based alignment (bag release vs first board appearance)
- Define/learn shot types:
  - slide
  - “airmail-ish”
  - cut / roll / flop (depends on what your footage supports)

## Phase 5 — Expected values + recommendations

**Goal:** Live “best shot” suggestions based on your players, your venue, and current board state.

### Tasks
- Build training data from your tracked matches.
- Learn probability models conditioned on:
  - player
  - current board occupancy
  - target zones (board grid)
  - shot type
- Compute expected net points under cancellation scoring.
- Recommendation UI and explanation:
  - "Aim zone X yields +0.42 expected net points given your historical success rates."

## Data and MLOps milestones (parallel)
- Labeling workflow (CVAT/Label Studio/Roboflow)
- Dataset versioning (optional DVC)
- Model registry (simple folder + metadata is enough early)
