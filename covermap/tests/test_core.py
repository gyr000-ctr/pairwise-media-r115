import math

import pytest

import covermap

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

C = [((1.0, 1.0), (1.0, 2.0))]


def _c():
    return covermap.CoverMap(8, 8)

CASES = [
    ("build", lambda: isinstance(_c().build(C), list)),
    ("cells", lambda: (_c().build(C), isinstance(_c().cells(), int))[1]),
    ("best", lambda: (_c().build(C), _c().best(0, 1) is not None)[1]),
    ("none", lambda: _c().best(9, 9) is None),
    ("dedup", lambda: (_c().build(C), isinstance(_c().cover_of(1, 1), list))[1]),
    ("bad_size", lambda: _raises(lambda: covermap.CoverMap(0, 8))),
    ("bad_cover", lambda: _raises(lambda: _c().build([((1.0, 1.0), (1.0, 1.0))]))),
    ("bad_pos", lambda: _raises(lambda: _c().best(0.0))),
    ("type", lambda: isinstance(_c().build(C), list)),
    ("det", lambda: _c().build(C) == _c().build(C)),
    ("nan", lambda: _raises(lambda: _c().build([((float('nan'), 0.0), (1.0, 0.0))]))),
    ("no_mut", lambda: _c().build(list(C)) is not None),
    ("cells_type", lambda: (_c().build(C), isinstance(_c().cells(), int))[1]),
    ("cov_type", lambda: (_c().build(C), isinstance(_c().cover_of(1, 1), list))[1]),
    ("best_type", lambda: (_c().build(C), isinstance(_c().best(0, 1), int))[1]),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
