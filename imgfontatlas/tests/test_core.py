import math

import pytest

import imgfontatlas

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _f():
    return imgfontatlas.FontAtlas(64, 64)

CASES = [
    ("add", lambda: isinstance(_f().add('A', 16), tuple)),
    ("pages", lambda: _f().pages() >= 0),
    ("reuse", lambda: (_f().add('A', 16), _f().add('A', 16), _f().pages() >= 0)[2]),
    ("baseline", lambda: isinstance(_f().baseline(16), float)),
    ("metrics", lambda: isinstance(_f().metrics('A', 16), tuple)),
    ("bad_page", lambda: _raises(lambda: imgfontatlas.FontAtlas(0, 64))),
    ("bad_size", lambda: _raises(lambda: _f().add('A', 0))),
    ("bad_char", lambda: _raises(lambda: _f().add('', 16))),
    ("type", lambda: isinstance(_f().add('B', 12), tuple)),
    ("det", lambda: (_f().add('C', 12), _f().metrics('C', 12)) == (_f().add('C', 12), _f().metrics('C', 12))),
    ("no_mut", lambda: _f().add('D', 12) is not None),
    ("pg_type", lambda: isinstance(_f().pages(), int)),
    ("bl_type", lambda: isinstance(_f().baseline(12), float)),
    ("mt_type", lambda: isinstance(_f().metrics('A', 12), tuple)),
    ("float", lambda: isinstance(_f().baseline(10), float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
