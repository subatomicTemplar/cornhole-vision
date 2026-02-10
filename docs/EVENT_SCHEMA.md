# Event schema

Events are written as JSON Lines by default to `out/events.jsonl`.

Each line is a JSON object matching `cornhole_cv.events.models.BagEvent`.

## Example

```json
{
  "frame_idx": 1234,
  "track_id": 7,
  "state": "woody",
  "board_xy_in": [10.2, 34.1],
  "score_hint": 1,
  "confidence": 0.6
}
```

## Fields

- `frame_idx`: frame number in the processed stream
- `track_id`: tracker-assigned bag identity (not player identity)
- `state`: terminal state (`woody`, `holed`, `off`, `unknown`)
- `board_xy_in`: (x,y) in board inches when last observed
- `score_hint`: 0/1/3 suggestion; scoring engine applies rules per inning/team later
- `confidence`: heuristic confidence (0..1)

## Why events?

You want all higher-level logic to consume events, not raw pixels:
- scoring
- stats
- recommendations
- UI
