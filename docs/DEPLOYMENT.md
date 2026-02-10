# Deployment

## Local laptop (Phase 1–3)

- Use a fixed camera mount.
- Calibrate once per venue if camera position stays fixed.
- Run the pipeline and stream events to your existing webapp via JSONL or websocket.

## Event integration

The pipeline can emit:
- JSONL events to a file (default)
- (Optional) WebSocket messages (enable extra `.[ws]` dependency)

Your webapp should always support manual override/correction.

## Performance notes
- CPU-only is often enough for Phase 1 if ROI is tight and model is small.
- For higher FPS or multi-camera, use a GPU.
