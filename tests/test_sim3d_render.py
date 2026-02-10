from __future__ import annotations

import inspect

import numpy as np

from cornhole_cv.geometry.board_model import BoardModel
from cornhole_cv.sim3d import render as render_module
from cornhole_cv.sim3d.camera import PinholeCamera
from cornhole_cv.sim3d.physics import simulate_throw
from cornhole_cv.sim3d.render import render_frame
from cornhole_cv.sim3d.types import CameraParams, PhysicsParams, SimResult, ThrowParams


def _setup() -> tuple[PinholeCamera, BoardModel, SimResult]:
    board = BoardModel()
    throw = ThrowParams()
    phys = PhysicsParams()
    result = simulate_throw(board, throw, phys)
    cam = PinholeCamera(CameraParams())
    return cam, board, result


def test_render_frame_shape_and_dtype() -> None:
    cam, board, result = _setup()
    img = render_frame(cam, board, result, frame_idx=0, time_s=0.0)
    assert img.shape == (540, 960, 3)
    assert img.dtype == np.uint8


def test_render_frame_has_green_pixels() -> None:
    """Board wireframe should produce bright green pixels."""
    cam, board, result = _setup()
    # Pick a mid-simulation frame where the board is visible
    mid = len(result.times_s) // 2
    img = render_frame(cam, board, result, frame_idx=mid, time_s=result.times_s[mid])
    green_mask = img[:, :, 1] > 200
    assert np.any(green_mask), "Expected green pixels from board wireframe"


def test_render_frame_has_red_pixels() -> None:
    """Bag and trajectory should produce red pixels."""
    cam, board, result = _setup()
    mid = len(result.times_s) // 2
    img = render_frame(cam, board, result, frame_idx=mid, time_s=result.times_s[mid])
    red_mask = img[:, :, 2] > 150
    assert np.any(red_mask), "Expected red pixels from bag/trajectory"


def test_render_frame_debug_text() -> None:
    """Debug text on should produce more non-black pixels than off."""
    cam, board, result = _setup()
    mid = len(result.times_s) // 2
    t = result.times_s[mid]
    img_on = render_frame(cam, board, result, frame_idx=mid, time_s=t, debug_text=True)
    img_off = render_frame(
        cam, board, result, frame_idx=mid, time_s=t, debug_text=False
    )
    nonblack_on = np.count_nonzero(img_on.sum(axis=2))
    nonblack_off = np.count_nonzero(img_off.sum(axis=2))
    assert nonblack_on > nonblack_off


def test_render_no_imshow() -> None:
    """The render module must not call cv2.imshow anywhere."""
    source = inspect.getsource(render_module)
    assert "imshow" not in source
