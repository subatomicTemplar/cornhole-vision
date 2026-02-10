# Cornhole Vision

End-to-end computer-vision pipeline for cornhole:

- **Live bag detection + tracking**
- **Board calibration (ArUco or manual) → board coordinates**
- **Event inference (landed / slid / holed / knocked)**
- **Scoring (cancellation scoring, configurable rules)**
- **Stats + exports**
- **(Later) throwing-motion analysis + shot recommendations**

This repository is intentionally **phased** so you can ship a reliable scoring MVP first and add complexity safely.

## What this repo is (and is not)

**Is:**
- A well-structured Python project with a clear architecture, CLI, configs, tests, and a roadmap.
- A working foundation for **Phase 1 (single board camera, score from final bag state)**.

**Not:**
- A finished “pro-grade” analytics system out of the box. You will iterate on models, lighting, camera placement,
  and heuristics with your own footage.

## Installation

**Requirements:** Python 3.10, 3.11, or 3.12

**Quick start (core + dev tools):**
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -U pip setuptools wheel
pip install -e ".[dev]"
```

**For detailed installation options** (YOLO backend, training, export, visualization, etc.), see **[INSTALL.md](INSTALL.md)**.

## Quickstart

### 1) Run on a video file (best first step)

```bash
cornhole run --source data/raw/example.mp4 --config configs/default.yaml --overlay out/overlay.mp4
```

### 2) Run live from a webcam

```bash
cornhole run --source 0 --config configs/default.yaml
```

### 3) Calibrate the board (manual corners)

```bash
cornhole calibrate --source 0 --out data/calibration/board_calibration.json
```

If you use ArUco markers at the board corners, see `docs/HARDWARE.md`.

### 4) Interactive throw simulator

Launch the 2D rigid-body throw simulator:

```bash
cornhole sim-rt --config configs/sim_rt_default.yaml
```

Launch the 3D soft-body simulator with two teams:

```bash
cornhole sim-rt --config configs/sim_rt_3d_default.yaml
```

Record to video:

```bash
cornhole sim-rt --config configs/sim_rt_default.yaml --record out/sim.mp4
```

**Keybindings:**

| Key | Action |
|-----|--------|
| SPACE | Launch throw (persists WOODY bags, advances team) |
| R | Reset (clears bags + params) |
| C | Clear settled bags only |
| N | Next team |
| P | Pause / unpause |
| S | Step one frame |
| TAB | Cycle selected parameter |
| +/- | Adjust selected parameter |
| D | Toggle debug overlay |
| W | Toggle room wireframe (3D) |
| T | Toggle trajectory (3D) |
| F | Toggle fill particles (3D soft-body) |
| Q / ESC | Quit |

**Teams:** Two teams (A and B) throw from opposite sides. Bags that land on the board (WOODY) persist until cleared. The HUD legend shows team colors and settled bag counts.

**Regulation validation:** Board and bag dimensions are validated against official regulation specs. Out-of-spec values raise `ValueError` (no silent clamping).

## Project layout

```text
.
├── src/cornhole_cv/                # Library code
│   ├── app/                        # Orchestration / pipeline
│   ├── calibration/                # ArUco + manual calibration → homography
│   ├── detection/                  # Detector interface + implementations
│   ├── tracking/                   # Tracker interface + implementations
│   ├── geometry/                   # Board model + transforms
│   ├── events/                     # Bag state machines + event inference
│   ├── scoring/                    # Rules + cancellation scoring
│   ├── stats/                      # Aggregations + exports
│   ├── api/                        # (Optional) Websocket/JSON event output
│   └── cli.py                      # CLI entry point
├── configs/                        # YAML configs
├── docs/                           # Roadmap + how-tos
├── tests/                          # Unit tests
├── tools/                          # Dataset + labeling helpers
└── .github/workflows/ci.yml        # CI
```

## Roadmap

See `docs/ROADMAP.md` for a detailed multi-step plan that matches:
- Single board camera → robust scoring
- Multi-camera (throw + board) → motion + shot types
- EV models + recommendations

## Model / license notes

This repo supports pluggable detectors. If you choose **Ultralytics YOLO**, be aware that Ultralytics'
pip package is **AGPL-3.0** licensed. That may matter for distribution and hosted services.

Recommended approach:
- Use Ultralytics YOLO locally for development and internal use.
- If you plan to distribute commercially or host as a service, consider an alternative detector stack with a permissive license
  (or obtain a commercial license where applicable).

## Contributing

- Format/lint: `ruff`
- Type-check: `mypy`
- Test: `pytest`

```bash
ruff format .
ruff check .
mypy src
pytest -q
```

## Disclaimer

This project provides tooling and guidance, not officiating. Always keep a manual override path in your UI.
