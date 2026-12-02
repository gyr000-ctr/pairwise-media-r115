import math

import pytest

import spatialhash

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _s():
    return spatialhash.SpatialHash(1.0)

CASES = [
    ("insert", lambda: isinstance(_s().insert('a', (0.0, 0.0), 0.1), bool)),
    ("query", lambda: (_s().insert('a', (0.0, 0.0), 0.1), isinstance(_s().query((0.0, 0.0), 1.0), list))[1]),
    ("hit", lambda: (lambda s: (s.insert('a', (0.0, 0.0), 0.1), s.query((0.0, 0.0), 1.0) == ['a'])[1])(_s())),
    ("miss", lambda: _s().query((9.0, 9.0), 0.5) == []),
    ("dedup", lambda: (lambda s: (s.insert('b', (0.9, 0.9), 0.5), len(s.query((0.9, 0.9), 1.0)) == 1)[1])(_s())),
    ("bad_cell", lambda: _raises(lambda: spatialhash.SpatialHash(0.0))),
    ("bad_radius", lambda: _raises(lambda: _s().query((0.0, 0.0), 0.0))),
    ("bad_point", lambda: _raises(lambda: _s().insert('a', (0.0,), 0.1))),
    ("type", lambda: isinstance(_s().insert('a', (0.0, 0.0), 0.1), bool)),
    ("det", lambda: (_s().insert('a', (0.0, 0.0), 0.1), _s().query((0.0, 0.0), 1.0))[1] == (_s().insert('a', (0.0, 0.0), 0.1), _s().query((0.0, 0.0), 1.0))[1]),
    ("nan", lambda: _raises(lambda: _s().query((float('nan'), 0.0), 1.0))),
    ("no_mut", lambda: _s().insert('a', (0.0, 0.0), 0.1) is not None),
    ("q_type", lambda: (_s().insert('a', (0.0, 0.0), 0.1), isinstance(_s().query((0.0, 0.0), 1.0), list))[1]),
    ("cells", lambda: isinstance(_s().cells(), int)),
    ("size", lambda: isinstance(_s().size(), int)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
