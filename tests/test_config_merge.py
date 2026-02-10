from __future__ import annotations

from cornhole_cv.config import deep_merge


def test_deep_merge() -> None:
    a = {"a": 1, "b": {"c": 2}}
    b = {"b": {"d": 3}}
    out = deep_merge(a, b)
    assert out["a"] == 1
    assert out["b"]["c"] == 2
    assert out["b"]["d"] == 3
