#!/usr/bin/env python3
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import yaml


def run(cmd: list[str]) -> None:
    print("\n$ " + " ".join(cmd))
    subprocess.run(cmd, check=True)


def main() -> int:
    p = argparse.ArgumentParser(
        description="Run interactive calibration, then run pipeline on the same video."
    )
    p.add_argument("--video", required=True, help="Input video path")

    p.add_argument(
        "--base-config",
        default="configs/default.yaml",
        help="Base YAML config to start from",
    )

    # Output roots (filenames are derived from --video stem)
    p.add_argument(
        "--calibration-dir",
        default="data/calibration",
        help="Directory to write calibration JSON",
    )
    p.add_argument(
        "--processed-dir",
        default="data/test_footage/processed",
        help="Directory to write overlay + events",
    )

    # Optional overrides if you want explicit paths instead of derived ones
    p.add_argument("--cal-out", default=None, help="Explicit calibration JSON path")
    p.add_argument("--overlay-out", default=None, help="Explicit overlay MP4 path")
    p.add_argument("--events-out", default=None, help="Explicit events JSONL path")

    p.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="CLI log level",
    )

    # QoL toggles
    p.add_argument("--debug-text", action="store_true")
    p.add_argument("--detector", choices=["baseline", "ultralytics"], default=None)
    p.add_argument("--topdown", action="store_true")

    args = p.parse_args()

    video = Path(args.video)
    base_config = Path(args.base_config)

    if not video.exists():
        print(f"ERROR: video not found: {video}", file=sys.stderr)
        return 2
    if not base_config.exists():
        print(f"ERROR: base config not found: {base_config}", file=sys.stderr)
        return 2

    stem = video.stem  # e.g. proboards, clip, etc.

    calibration_dir = Path(args.calibration_dir)
    processed_dir = Path(args.processed_dir)
    calibration_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    cal_out = Path(args.cal_out) if args.cal_out else (calibration_dir / f"{stem}_calibration.json")

    # Include "topdown" in overlay filename if flag is set
    if args.topdown:
        overlay_suffix = f"{stem}_topdown_overlay.mp4"
    else:
        overlay_suffix = f"{stem}_overlay.mp4"

    overlay_out = Path(args.overlay_out) if args.overlay_out else (processed_dir / overlay_suffix)
    events_out = Path(args.events_out) if args.events_out else (processed_dir / f"{stem}.events.jsonl")

    cal_out.parent.mkdir(parents=True, exist_ok=True)
    overlay_out.parent.mkdir(parents=True, exist_ok=True)
    events_out.parent.mkdir(parents=True, exist_ok=True)

    # 1) Interactive calibration
    run(
        [
            "cornhole",
            "calibrate",
            "--source",
            str(video),
            "--out",
            str(cal_out),
        ]
    )

    if not cal_out.exists() or cal_out.stat().st_size == 0:
        print(f"ERROR: calibration file not created: {cal_out}", file=sys.stderr)
        return 2

    # 2) Write a temp config that points to the new calibration file
    cfg = yaml.safe_load(base_config.read_text(encoding="utf-8"))

    cfg.setdefault("calibration", {})
    cfg["calibration"]["calibration_file"] = str(cal_out)

    if args.detector is not None:
        cfg.setdefault("detection", {})
        cfg["detection"]["backend"] = args.detector

    if args.debug_text:
        cfg.setdefault("output", {})
        cfg["output"].setdefault("overlay", {})
        cfg["output"]["overlay"]["show_debug_text"] = True

    if args.topdown:
        cfg.setdefault("output", {})
        cfg["output"].setdefault("overlay", {})
        cfg["output"]["overlay"].setdefault("topdown", {})
        cfg["output"]["overlay"]["topdown"]["enabled"] = True

    tmp_cfg = Path(".tmp_calibrated_config.yaml")
    tmp_cfg.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    print(f"\nWrote temp config: {tmp_cfg} (calibration_file -> {cal_out})")

    # 3) Run pipeline
    run(
        [
            "cornhole",
            "run",
            "--source",
            str(video),
            "--config",
            str(tmp_cfg),
            "--overlay",
            str(overlay_out),
            "--events",
            str(events_out),
            "--log-level",
            args.log_level,
        ]
    )

    print("\nDone.")
    print(f"  Input:        {video}")
    print(f"  Calibration:  {cal_out}")
    print(f"  Overlay:      {overlay_out}")
    print(f"  Events:       {events_out}")
    print(f"  Temp config:  {tmp_cfg} (safe to delete)")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except subprocess.CalledProcessError as e:
        print(f"\nERROR: command failed with exit code {e.returncode}", file=sys.stderr)
        raise
