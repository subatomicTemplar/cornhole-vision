from __future__ import annotations

from cornhole_cv.geometry.board_model import BoardModel


def test_hole_center_defaults() -> None:
    b = BoardModel()
    x, y = b.hole_center_xy_in
    assert x == 12.0
    assert y == 9.0
