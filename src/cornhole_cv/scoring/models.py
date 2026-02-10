from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict


@dataclass
class ScoreState:
    """Minimal score state.

    Expand later to include innings, team ownership, confidence, etc.
    """

    team_a: int = 0
    team_b: int = 0
    last_frame: int = 0
    # track_id -> points (raw, before cancellation)
    pending_points: Dict[int, int] = field(default_factory=dict)
