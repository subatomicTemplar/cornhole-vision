from __future__ import annotations

from typing import Any, List

from cornhole_cv.events.models import BagEvent, BagTerminalState
from cornhole_cv.scoring.models import ScoreState


class ScoringEngine:
    """Scoring engine.

    Phase 1 limitation:
    - no team ownership; everything goes to Team A as placeholder
    - cancellation scoring is still implemented in a way you can extend once ownership exists
    """

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.cfg = cfg
        self.state = ScoreState()

    def update(self, events: List[BagEvent]) -> ScoreState:
        self.state.last_frame = events[-1].frame_idx if events else self.state.last_frame

        # Placeholder ownership: treat all events as team_a for now.
        for ev in events:
            if ev.state in (BagTerminalState.WOODY, BagTerminalState.HOLED, BagTerminalState.OFF):
                self.state.pending_points[ev.track_id] = int(ev.score_hint)

        # NOTE: In Phase 2 you'll group by inning and ownership, then apply cancellation per inning.
        # For now we just accumulate raw points into team A so overlays show something.
        self.state.team_a = sum(self.state.pending_points.values())
        self.state.team_b = 0
        return self.state
