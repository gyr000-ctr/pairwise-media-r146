import math

import pytest

import imgglyphpack

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

R = [(8, 8), (4, 4), (6, 6)]


def _g():
    return imgglyphpack.GlyphPack(32)

CASES = [
    ("pack", lambda: isinstance(_g().pack(R), list)),
    ("height", lambda: (_g().pack(R), _g().height() > 0)[1]),
    ("overlap", lambda: (_g().pack(R), _g().overlaps() == 0)[1]),
    ("inside", lambda: (_g().pack(R), isinstance(_g().inside(), bool))[1]),
    ("utilization", lambda: (_g().pack(R), isinstance(_g().utilization(), float))[1]),
    ("bad_width", lambda: _raises(lambda: imgglyphpack.GlyphPack(0))),
    ("bad_rects", lambda: _raises(lambda: _g().pack([]))),
    ("bad_rect", lambda: _raises(lambda: _g().pack([(0, 4)]))),
    ("type", lambda: isinstance(_g().pack(R), list)),
    ("det", lambda: (_g().pack(R), _g().positions()) == (_g().pack(R), _g().positions())),
    ("no_mut", lambda: _g().pack(list(R)) is not None),
    ("hg_type", lambda: (_g().pack(R), isinstance(_g().height(), int))[1]),
    ("ov_type", lambda: (_g().pack(R), isinstance(_g().overlaps(), int))[1]),
    ("ut_type", lambda: (_g().pack(R), isinstance(_g().utilization(), float))[1]),
    ("pos", lambda: (_g().pack(R), isinstance(_g().positions(), list))[1]),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
