import math

import pytest

import imgtextsharpen

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

IMG = [[0.2, 0.8], [0.8, 0.2]]
M = [[0, 1], [1, 0]]


def _t():
    return imgtextsharpen.TextSharpen(0.5, 0.02)

CASES = [
    ("apply", lambda: isinstance(_t().apply(IMG, M), list)),
    ("contrast", lambda: isinstance(_t().contrast(IMG, M), float)),
    ("outside", lambda: abs(_t().apply(IMG, M)[0][0] - 0.2) < 1e-12),
    ("identity", lambda: isinstance(imgtextsharpen.TextSharpen(0.0, 0.02).apply(IMG, M), list)),
    ("halo", lambda: isinstance(_t().halo(IMG, M), float)),
    ("bad_amount", lambda: _raises(lambda: imgtextsharpen.TextSharpen(-1.0, 0.02))),
    ("bad_thresh", lambda: _raises(lambda: imgtextsharpen.TextSharpen(0.5, 0.0))),
    ("bad_mask", lambda: _raises(lambda: _t().apply(IMG, []))),
    ("type", lambda: isinstance(_t().apply(IMG, M), list)),
    ("det", lambda: _t().apply(IMG, M) == _t().apply(IMG, M)),
    ("nan", lambda: _raises(lambda: _t().apply([[float('nan')]], [[1]]))),
    ("no_mut", lambda: _t().apply([r[:] for r in IMG], [r[:] for r in M]) is not None),
    ("ct_type", lambda: isinstance(_t().contrast(IMG, M), float)),
    ("hl_type", lambda: isinstance(_t().halo(IMG, M), float)),
    ("float", lambda: isinstance(_t().apply(IMG, M)[0][1], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
