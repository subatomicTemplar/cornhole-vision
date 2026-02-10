# Training

This repo is detector-backend agnostic. The default training path assumes Ultralytics YOLO (optional).

## 1) Install optional dependencies

```bash
pip install -e ".[yolo-ultralytics]"
```

Install PyTorch separately (CPU or CUDA) from the official wheels for your platform.

## 2) Prepare dataset

Export your labeled dataset into a YOLO-compatible format:

```text
data/processed/yolo/
├── images/train
├── images/val
├── labels/train
├── labels/val
└── data.yaml
```

## 3) Train (example)

```bash
yolo task=detect mode=train model=yolov8n.pt data=data/processed/yolo/data.yaml imgsz=640 epochs=100
```

Copy the resulting model into:

```text
data/models/yolo/bag-detector.pt
```

## 4) Evaluate

Use `cornhole run --source <video>` and inspect overlays + event logs.
Your target is Phase 1 scoring reliability, not just mAP.
