from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np

from cornhole_cv.config import load_yaml
from cornhole_cv.geometry.board_model import BoardModel
from cornhole_cv.sim3d.camera import PinholeCamera
from cornhole_cv.sim3d.physics import simulate_throw
from cornhole_cv.sim3d.render import render_frame
from cornhole_cv.sim3d.io import load_initial_state
from cornhole_cv.sim3d.types import (
    BagParams,
    CameraParams,
    PhysicsParams,
    SimResult,
    ThrowParams,
)

logger = logging.getLogger(__name__)


def run_sim_from_config(
    config_path: Path,
    out_path: Path,
    show: bool = False,
) -> SimResult:
    """Load config, run simulation, render to MP4."""
    cfg = load_yaml(config_path)

    board = BoardModel.from_config(cfg["board"])
    sim_cfg = cfg["sim3d"]

    initial_state = sim_cfg.get("initial_state")
    if initial_state is not None:
        source = initial_state.get("source", "inline")
        if source == "file":
            throw = load_initial_state(Path(initial_state["path"]))
        else:
            throw = ThrowParams(
                release_x_in=initial_state["pos_in"][0],
                release_y_in=initial_state["pos_in"][1],
                release_z_in=initial_state["pos_in"][2],
                velocity_in_s=tuple(initial_state["vel_in_s"]),
                spin_axis=tuple(initial_state.get("spin_axis", (0, 0, 0))),
                spin_rate_rpm=initial_state.get("spin_rate_rpm", 0.0),
            )
    else:
        throw = ThrowParams(**sim_cfg["throw"])

    phys = PhysicsParams(**sim_cfg["physics"])

    bag_cfg = sim_cfg.get("bag")
    bag = BagParams(**bag_cfg) if bag_cfg is not None else None

    cam_cfg = sim_cfg["camera"]
    cam_params = CameraParams(
        image_w=cam_cfg["image_w"],
        image_h=cam_cfg["image_h"],
        fov_deg=cam_cfg["fov_deg"],
        cam_pos_in=tuple(cam_cfg["cam_pos_in"]),
        look_at_in=tuple(cam_cfg["look_at_in"]),
        up_vec=tuple(cam_cfg["up_vec"]),
    )

    render_fps = int(sim_cfg.get("render_fps", 60))
    debug_text = bool(sim_cfg.get("debug_text", True))

    logger.info("Running simulation...")
    result = simulate_throw(board, throw, phys, bag=bag)
    logger.info(
        "Simulation complete: terminal_state=%s, steps=%d",
        result.terminal_state,
        len(result.times_s),
    )

    cam = PinholeCamera(cam_params)

    total_time = result.times_s[-1] if len(result.times_s) > 0 else 0.0
    frame_times = np.arange(0, total_time, 1.0 / render_fps)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(
        str(out_path), fourcc, render_fps, (cam_params.image_w, cam_params.image_h)
    )

    logger.info("Rendering %d frames to %s ...", len(frame_times), out_path)
    for ft in frame_times:
        frame_idx = int(np.searchsorted(result.times_s, ft, side="right")) - 1
        frame_idx = max(0, min(frame_idx, len(result.times_s) - 1))
        img = render_frame(cam, board, result, frame_idx, ft, debug_text=debug_text)
        writer.write(img)
        if show:
            cv2.imshow("sim3d", img)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    writer.release()
    if show:
        cv2.destroyAllWindows()

    logger.info("Done. Output: %s", out_path)
    return result
