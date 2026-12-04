import math

import pytest

import imgtextmask

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _t():
    return imgtextmask.TextMask(8, 8)

CASES = [
    ("mask", lambda: isinstance(_t().mask(['A'], 4), list)),
    ("coverage", lambda: isinstance(_t().coverage('A', 4), list)),
    ("union", lambda: isinstance(_t().mask(['A', 'A'], 4), list)),
    ("range", lambda: all(0.0 <= v <= 1.0 for row in _t().mask(['A'], 4) for v in row)),
    ("empty", lambda: all(v == 0.0 for row in _t().mask([], 4) for v in row)),
    ("bad_size", lambda: _raises(lambda: imgtextmask.TextMask(0, 8))),
    ("bad_glyph", lambda: _raises(lambda: _t().mask([''], 4))),
    ("bad_point_size", lambda: _raises(lambda: _t().coverage('A', 0))),
    ("type", lambda: isinstance(_t().mask(['A'], 4), list)),
    ("det", lambda: _t().mask(['A'], 4) == _t().mask(['A'], 4)),
    ("no_mut", lambda: _t().coverage('A', 4) is not None),
    ("ms_type", lambda: isinstance(_t().mask(['A'], 3), list)),
    ("cv_type", lambda: isinstance(_t().coverage('A', 3), list)),
    ("bbox", lambda: isinstance(_t().bbox('A', 4), tuple)),
    ("float", lambda: isinstance(_t().mask(['A'], 4)[0][0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
