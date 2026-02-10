# Wireframe 3D Cornhole Simulator

Deterministic, physics-based throw simulator with wireframe rendering.

## Coordinate System

```
        +z (up)
         |
         |
         +-------→ +x (board width, 0..24)
        /
       /
      ↓ +y (board length, 0..48; thrower at large +y)
```

- Board surface at `z = 0`
- Board rect: `x ∈ [0, 24]`, `y ∈ [0, 48]` (inches)
- Hole center: `(12.0, 9.0, 0.0)` — matches `BoardModel.hole_center_xy_in`
- Thrower stands at large +y (default y=300), throws in **−y direction**

## What's Modeled

- **Flight**: gravity (386.088 in/s²) + optional linear air drag
- **Board impact**: interpolated landing point, board-bounds check, hole-entry check
- **Sliding friction**: Coulomb model with velocity-reversal clamping
- **Hole detection**: during impact and sliding phases
- **Terminal states**: `HOLED`, `WOODY`, `OFF`, `TIMEOUT`

## What's NOT Modeled

- Bag spin / rotation
- Bag deformation or bounce
- Board surface angle (incline)
- Wind
- Bag-to-bag collisions

## CLI Usage

```bash
# Run with defaults
cornhole sim

# Custom config and output
cornhole sim --config configs/sim_default.yaml --out out/sim3d.mp4

# Show live preview window
cornhole sim --show
```

## Config (sim_default.yaml)

Key sections under `sim3d`:

| Section | Parameters |
|---------|-----------|
| `throw` | release position (x,y,z), speed, elevation, azimuth |
| `physics` | timestep, gravity, drag, friction, stop threshold |
| `camera` | image size, FOV, position, look-at, up vector |
| `render_fps` | output video frame rate |
| `debug_text` | overlay position/phase text |

## Tuning Guide

### Getting a WOODY
- Lower `speed_in_s` (try 150–180)
- Increase `slide_mu` (more friction)
- Increase `stop_speed_in_s` (stops sooner)

### Getting a HOLED
- Aim for hole center: `release_x_in=12.0`, `azimuth_deg=0.0`
- Tune `elevation_deg` and `speed_in_s` so the bag lands near `(12, 9)`

### Camera Angles
- Side view: `cam_pos_in: [60.0, 24.0, 30.0]`
- Behind thrower: `cam_pos_in: [12.0, 320.0, 80.0]`
- Bird's eye: `cam_pos_in: [12.0, 24.0, 200.0]`, `look_at_in: [12.0, 24.0, 0.0]`

## Roadmap

- Board incline angle (regulation 3–4° slope)
- Bag bounce model (coefficient of restitution)
- Multi-throw sequences with scoring
- Integration with tracked-dot overlay for real vs simulated comparison
