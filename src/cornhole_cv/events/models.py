from __future__ import annotations

from enum import Enum
from typing import Any, Dict, Optional, Tuple

from pydantic import BaseModel, Field


class BagTerminalState(str, Enum):
    UNKNOWN = "unknown"
    WOODY = "woody"   # at rest on board
    HOLED = "holed"   # through hole
    OFF = "off"       # off board (dead)


class BagEvent(BaseModel):
    frame_idx: int
    track_id: int
    state: BagTerminalState
    board_xy_in: Optional[Tuple[float, float]] = None
    score_hint: int = Field(0, description="woody=1, holed=3, off=0; scoring engine applies ruleset")
    confidence: float = 0.0
    reason: str = Field("", description="Human-readable explanation of terminal state decision")
    evidence: Dict[str, Any] = Field(default_factory=dict, description="Numeric evidence supporting the decision")
