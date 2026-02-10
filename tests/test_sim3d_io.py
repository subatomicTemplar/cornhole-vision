from __future__ import annotations

import json
from pathlib import Path

from cornhole_cv.sim3d.io import load_initial_state


def test_load_initial_state_minimal(tmp_path: Path) -> None:
    """Load a minimal JSON with only required fields."""
    data = {
        "pos_in": [12.0, 100.0, 40.0],
        "vel_in_s": [-5.0, -200.0, 80.0],
    }
    p = tmp_path / "state.json"
    p.write_text(json.dumps(data))

    throw = load_initial_state(p)
    assert throw.release_x_in == 12.0
    assert throw.release_y_in == 100.0
    assert throw.release_z_in == 40.0
    assert throw.velocity_in_s == (-5.0, -200.0, 80.0)
    assert throw.spin_rate_rpm == 0.0


def test_load_initial_state_with_spin(tmp_path: Path) -> None:
    """Load JSON that includes optional spin fields."""
    data = {
        "pos_in": [6.0, 150.0, 55.0],
        "vel_in_s": [2.0, -180.0, 60.0],
        "spin_rate_rpm": 120.0,
        "spin_axis": [0.0, 0.0, 1.0],
    }
    p = tmp_path / "state.json"
    p.write_text(json.dumps(data))

    throw = load_initial_state(p)
    assert throw.spin_rate_rpm == 120.0
    assert throw.spin_axis == (0.0, 0.0, 1.0)
    assert throw.velocity_in_s == (2.0, -180.0, 60.0)
