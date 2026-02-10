# Integrating with your webapp

Phase 1 integration should be **read-only**:
- the CV pipeline emits events
- your webapp displays score + a correction UI

## Recommended integration steps

1) Start by consuming the JSONL event log produced by `cornhole run`.
2) Once stable, add WebSocket streaming so your UI updates live.
3) Add manual overrides:
   - correct a bag terminal state
   - finalize an inning
   - undo last throw

## Why manual override is required

- occlusions happen
- lighting changes
- bags overlap
- people step in front of the camera

Your system needs a safe way to recover without ruining the match record.
