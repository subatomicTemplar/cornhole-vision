from __future__ import annotations

import json
from pathlib import Path

from cornhole_cv.sim3d.types import ThrowParams


def load_initial_state(path: Path) -> ThrowParams:
    """Load camera-estimated initial state from a JSON file.

    Expected JSON schema::

        {
            "pos_in": [x, y, z],
            "vel_in_s": [vx, vy, vz],
            "orientation_deg": [roll, pitch, yaw],   // optional
            "spin_rate_rpm": 0.0,                     // optional
            "spin_axis": [ax, ay, az]                 // optional
        }

    Returns a :class:`ThrowParams` with ``velocity_in_s`` populated from the
    file so that the speed/elevation/azimuth decomposition is bypassed.
    """
    data = json.loads(Path(path).read_text())

    pos = data["pos_in"]
    vel = data["vel_in_s"]

    return ThrowParams(
        release_x_in=pos[0],
        release_y_in=pos[1],
        release_z_in=pos[2],
        velocity_in_s=tuple(vel),
        spin_axis=tuple(data.get("spin_axis", (0, 0, 0))),
        spin_rate_rpm=data.get("spin_rate_rpm", 0.0),
    )
