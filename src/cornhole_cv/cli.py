from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer
from rich import print

from cornhole_cv.app.run import run_pipeline
from cornhole_cv.calibration.manual import run_manual_calibration
from cornhole_cv.config import load_config
from cornhole_cv.logging import configure_logging


app = typer.Typer(add_completion=False, help="Cornhole Vision CLI")


@app.command()
def run(
    source: str = typer.Option("0", help="Video source: webcam index (e.g. 0) or a file path"),
    config: list[Path] = typer.Option(
        [Path("configs/default.yaml")], "--config", "-c", exists=True, help="Config YAML(s)"
    ),
    overlay: Optional[Path] = typer.Option(None, help="Optional output overlay video path (mp4)"),
    events: Optional[Path] = typer.Option(None, help="Optional output events JSONL path (overrides config)"),
    log_level: str = typer.Option("INFO", help="Logging level"),
) -> None:
    """Run the pipeline on a live camera or a video file."""
    configure_logging(log_level)
    cfg = load_config(config)
    run_pipeline(source=source, cfg=cfg, overlay_out=overlay, events_out=events)


@app.command()
def calibrate(
    source: str = typer.Option("0", help="Video source: webcam index or file path"),
    out: Path = typer.Option(Path("data/calibration/board_calibration.json"), help="Output JSON file"),
    log_level: str = typer.Option("INFO", help="Logging level"),
) -> None:
    """Manual calibration: click the board corners in order (TL, TR, BR, BL)."""
    configure_logging(log_level)
    out.parent.mkdir(parents=True, exist_ok=True)
    run_manual_calibration(source=source, out_json=out)
    print(f"[green]Saved calibration to[/green] {out}")


if __name__ == "__main__":
    app()
