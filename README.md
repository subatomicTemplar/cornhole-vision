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

## Scripts

The repository includes two convenience scripts for running the pipeline without manually specifying all CLI arguments:

### `scripts/calibrate_then_run.py`
**Purpose:** Interactive calibration followed by pipeline run on the same video.

**Required arguments:**
- `--video`: Input video path

**Common flags:**
- `--debug-text`: Enable detailed debug text overlay (per-track state, evidence)
- `--topdown`: Enable side-by-side topdown wireframe panel
- `--detector baseline|ultralytics`: Override detector backend (requires YOLO extras installed for ultralytics)
- `--log-level DEBUG|INFO|WARNING|ERROR|CRITICAL`: Set CLI log level

**Output naming convention:**
Filenames are derived from the input video stem (e.g., `clip.mp4` → `clip_overlay.mp4`, `clip.events.jsonl`):
- Calibration: `data/calibration/{stem}_calibration.json`
- Overlay video: `data/test_footage/processed/{stem}_overlay.mp4` (or `{stem}_topdown_overlay.mp4` if `--topdown` is used)
- Events: `data/test_footage/processed/{stem}.events.jsonl`
- Temp config: `.tmp_calibrated_config.yaml` (safe to delete after run)

**Examples:**

Baseline run:
```bash
python scripts/calibrate_then_run.py --video data/test_footage/raw/clip.mp4
```

With debug text:
```bash
python scripts/calibrate_then_run.py --video data/test_footage/raw/clip.mp4 --debug-text
```

With topdown panel:
```bash
python scripts/calibrate_then_run.py --video data/test_footage/raw/clip.mp4 --topdown
```

Using ultralytics backend (requires `pip install -e ".[yolo-ultralytics]"` and PyTorch):
```bash
python scripts/calibrate_then_run.py --video data/test_footage/raw/clip.mp4 --detector ultralytics
```

### `scripts/run_only.py`
**Purpose:** Run the pipeline on a video using existing calibration (no interactive calibration step).

**Calibration file selection:**
- Automatically uses `data/calibration/{stem}_calibration.json` if it exists (matches the video filename)
- Otherwise falls back to the calibration file specified in your config

**Required arguments:**
- `--video`: Input video path

**Common flags:**
- `--config`: Base YAML config to use (default: `configs/default.yaml`)
- `--debug-text`: Enable detailed debug text overlay
- `--topdown`: Enable side-by-side topdown wireframe panel
- `--detector baseline|ultralytics`: Override detector backend
- `--log-level DEBUG|INFO|WARNING|ERROR|CRITICAL`: Set CLI log level

**Output naming convention:**
Filenames are derived from the input video stem:
- Overlay video: `data/test_footage/processed/{stem}_overlay.mp4` (or `{stem}_topdown_overlay.mp4` if `--topdown` is used)
- Events: `data/test_footage/processed/{stem}.events.jsonl`
- Temp config: `.tmp_run_only_config.yaml` (safe to delete after run)

**Examples:**

Baseline run (using calibration from `configs/default.yaml`):
```bash
python scripts/run_only.py --video data/test_footage/raw/clip.mp4
```

With debug text and topdown panel:
```bash
python scripts/run_only.py --video data/test_footage/raw/clip.mp4 --debug-text --topdown
```

Using ultralytics backend:
```bash
python scripts/run_only.py --video data/test_footage/raw/clip.mp4 --detector ultralytics
```

**Note:** Both scripts write a temporary config file that merges your base config with CLI flag overrides. Your original config files remain unchanged.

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
├── scripts/                        # Automation scripts (calibrate+run, run-only)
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
