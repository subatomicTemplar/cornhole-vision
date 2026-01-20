# Installation Guide

This guide provides complete installation instructions for **Cornhole Vision**.

## Requirements

- **Python**: 3.10, 3.11, or 3.12
- **Operating System**: Linux, macOS, or Windows (WSL recommended)
- **PyTorch**: Platform-specific (CPU or GPU). See below.

---

## 1. Core Installation (Minimal)

Install the base package with essential dependencies only:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -U pip setuptools wheel
pip install -e .
```

**Includes:**
- Core CV pipeline (detection, tracking, calibration, scoring)
- CLI (`cornhole` command)
- NumPy, OpenCV, Pydantic, PyYAML, Rich, Typer, Shapely

---

## 2. Development Installation

For contributors and local development:

```bash
pip install -e ".[dev]"
```

**Adds:**
- pytest, pytest-cov
- mypy, ruff
- pre-commit
- Type stubs (types-PyYAML)

After installing, set up pre-commit hooks:

```bash
pre-commit install
```

---

## 3. YOLO (Ultralytics) Backend

To use YOLO for bag detection:

```bash
pip install -e ".[yolo-ultralytics]"
```

**⚠️ Important - PyTorch Installation:**

Ultralytics requires PyTorch, but **torch is NOT auto-installed** due to platform/GPU differences.

Install PyTorch **separately** based on your platform:

**CPU-only (any platform):**
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

**CUDA 11.8 (Linux/Windows with NVIDIA GPU):**
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

**CUDA 12.1 (Linux/Windows with NVIDIA GPU):**
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

**macOS (Apple Silicon M1/M2):**
```bash
pip install torch torchvision
```

For other configurations, see: https://pytorch.org/get-started/locally/

**License Note:**
Ultralytics is licensed under **AGPL-3.0**. Consider implications for commercial/hosted services.

**Using with scripts:**
The automation scripts (`scripts/calibrate_then_run.py` and `scripts/run_only.py`) support the `--detector ultralytics` flag to use the YOLO backend. Make sure you've installed the `yolo-ultralytics` extra and PyTorch before using this flag.

---

## 4. Stage-Based Installations

### Training
For model training and evaluation:

```bash
pip install -e ".[train]"
```

**Adds:** Ultralytics YOLO training utilities
**Requires:** PyTorch (install separately as shown above)

### Export
For ONNX model conversion and optimization:

```bash
pip install -e ".[export]"
```

**Adds:** onnx, onnxruntime

### Data Processing
For dataset preparation and augmentation:

```bash
pip install -e ".[data]"
```

**Adds:** Pillow, pandas

### Visualization
For advanced plotting and analysis:

```bash
pip install -e ".[viz]"
```

**Adds:** matplotlib

### WebSocket Streaming
For real-time event streaming:

```bash
pip install -e ".[ws]"
```

**Adds:** websockets

---

## 5. Install Everything

To install all optional extras (except dev tools):

```bash
pip install -e ".[all]"
```

**Note:**
- The `all` extra includes the union of all packages from yolo-ultralytics, ws, train, export, data, and viz.
- You'll still need to install PyTorch separately (see section 3).

---

## 6. Full Development + All Features

For complete local development with all features:

```bash
pip install -e ".[dev,all]"
# Then install PyTorch for your platform (see section 3)
```

---

## Verification

After installation, verify the CLI works:

```bash
cornhole --help
```

Run tests (requires `dev` extra):

```bash
pytest -q
```

---

## Troubleshooting

### Import errors for `ultralytics` or `torch`
- Make sure you installed the `yolo-ultralytics` extra
- Install PyTorch separately for your platform

### Tests fail with missing modules
- Install dev dependencies: `pip install -e ".[dev]"`

### Pre-commit hooks not running
- Run: `pre-commit install`

---

## Quick Reference

| Use Case                          | Install Command                           |
|-----------------------------------|-------------------------------------------|
| Minimal (no YOLO)                 | `pip install -e .`                        |
| Development                       | `pip install -e ".[dev]"`                 |
| YOLO backend                      | `pip install -e ".[yolo-ultralytics]"`    |
| Training                          | `pip install -e ".[train]"`               |
| Export to ONNX                    | `pip install -e ".[export]"`              |
| Data processing                   | `pip install -e ".[data]"`                |
| Visualization                     | `pip install -e ".[viz]"`                 |
| WebSocket streaming               | `pip install -e ".[ws]"`                  |
| Everything (except dev)           | `pip install -e ".[all]"`                 |
| Dev + All features                | `pip install -e ".[dev,all]"`             |

**Remember:** Always install PyTorch separately if using YOLO/training features.
