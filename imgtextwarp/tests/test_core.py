import math

import pytest

import imgtextwarp

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

P = [(0.0, 0.0), (1.0, 1.0), (2.0, 0.0)]


def _t():
    return imgtextwarp.TextWarp(2)

CASES = [
    ("warp", lambda: isinstance(_t().warp('abc', P), list)),
    ("spacing", lambda: len(_t().spacing(P, 3)) == 3),
    ("degenerate", lambda: isinstance(_t().warp('ab', [(0.0, 0.0)]), list)),
    ("arclen", lambda: isinstance(_t().arclen(P), float)),
    ("angle", lambda: isinstance(_t().angle_error(P), float)),
    ("bad_order", lambda: _raises(lambda: imgtextwarp.TextWarp(0))),
    ("bad_path", lambda: _raises(lambda: _t().warp('abc', []))),
    ("bad_text", lambda: _raises(lambda: _t().warp('', P))),
    ("type", lambda: isinstance(_t().warp('a', P), list)),
    ("det", lambda: _t().warp('abc', P) == _t().warp('abc', P)),
    ("nan", lambda: _raises(lambda: _t().warp('a', [(float('nan'), 0.0)]))),
    ("no_mut", lambda: _t().warp('ab', list(P)) is not None),
    ("sp_type", lambda: isinstance(_t().spacing(P, 4), list)),
    ("al_type", lambda: isinstance(_t().arclen(P), float)),
    ("ang_type", lambda: isinstance(_t().angle_error(P), float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
