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
    p = argparse.ArgumentParser(description="Run cornhole pipeline on a video without calibrating.")
    p.add_argument("--video", required=True, help="Input video path")

    p.add_argument(
        "--config",
        default="configs/default.yaml",
        help="Base YAML config to use",
    )

    # Output roots (filenames derived from --video stem)
    p.add_argument(
        "--processed-dir",
        default="data/test_footage/processed",
        help="Directory to write overlay + events",
    )

    # Optional explicit outputs (override derived paths)
    p.add_argument("--overlay-out", default=None, help="Explicit overlay MP4 path")
    p.add_argument("--events-out", default=None, help="Explicit events JSONL path")

    p.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="CLI log level",
    )

    # QoL toggles (edit temp config; original config unchanged)
    p.add_argument("--debug-text", action="store_true")
    p.add_argument("--detector", choices=["baseline", "ultralytics"], default=None)
    p.add_argument("--topdown", action="store_true")

    args = p.parse_args()

    video = Path(args.video)
    base_config = Path(args.config)

    if not video.exists():
        print(f"ERROR: video not found: {video}", file=sys.stderr)
        return 2
    if not base_config.exists():
        print(f"ERROR: config not found: {base_config}", file=sys.stderr)
        return 2

    stem = video.stem

    processed_dir = Path(args.processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)

    # Include "topdown" in overlay filename if flag is set
    if args.topdown:
        overlay_suffix = f"{stem}_topdown_overlay.mp4"
    else:
        overlay_suffix = f"{stem}_overlay.mp4"

    overlay_out = Path(args.overlay_out) if args.overlay_out else (processed_dir / overlay_suffix)
    events_out = Path(args.events_out) if args.events_out else (processed_dir / f"{stem}.events.jsonl")

    overlay_out.parent.mkdir(parents=True, exist_ok=True)
    events_out.parent.mkdir(parents=True, exist_ok=True)

    # Build a temp config so we can apply toggles without touching your real config
    cfg = yaml.safe_load(base_config.read_text(encoding="utf-8"))

    # If a calibration file matching the video stem exists, use it
    video_specific_cal = Path("data/calibration") / f"{stem}_calibration.json"
    if video_specific_cal.exists():
        cfg.setdefault("calibration", {})
        cfg["calibration"]["calibration_file"] = str(video_specific_cal)
        print(f"Using video-specific calibration: {video_specific_cal}")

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

    tmp_cfg = Path(".tmp_run_only_config.yaml")
    tmp_cfg.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    print(f"\nWrote temp config: {tmp_cfg}")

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
    print(f"  Input:   {video}")
    print(f"  Overlay: {overlay_out}")
    print(f"  Events:  {events_out}")
    print(f"  Temp config: {tmp_cfg} (safe to delete)")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except subprocess.CalledProcessError as e:
        print(f"\nERROR: command failed with exit code {e.returncode}", file=sys.stderr)
        raise
