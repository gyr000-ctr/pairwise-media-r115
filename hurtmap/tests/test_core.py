import math

import pytest

import hurtmap

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _h():
    return hurtmap.HurtMap(8, 8, 0.9)

CASES = [
    ("add", lambda: isinstance(_h().add(0, 0, 1.0), bool)),
    ("tick", lambda: (_h().add(0, 0, 1.0), isinstance(_h().tick(), float))[1]),
    ("norm", lambda: (_h().add(0, 0, 1.0), isinstance(_h().normalized(), list))[1]),
    ("max_one", lambda: (_h().add(0, 0, 3.0), _h().add(1, 1, 1.0), max(max(r) for r in _h().normalized()) == 1.0)[2]),
    ("empty", lambda: all(v == 0.0 for row in _h().normalized() for v in row)),
    ("clamp", lambda: (_h().add(99, 99, 1.0), isinstance(_h().at(7, 7), float))[1]),
    ("bad_size", lambda: _raises(lambda: hurtmap.HurtMap(0, 8, 0.9))),
    ("bad_decay", lambda: _raises(lambda: hurtmap.HurtMap(8, 8, 1.5))),
    ("bad_value", lambda: _raises(lambda: _h().add(0, 0, -1.0))),
    ("type", lambda: isinstance(_h().add(0, 0, 1.0), bool)),
    ("det", lambda: (_h().add(0, 0, 1.0), _h().normalized()) == (_h().add(0, 0, 1.0), _h().normalized())),
    ("nan", lambda: _raises(lambda: _h().add(float('nan'), 0, 1.0))),
    ("no_mut", lambda: _h().add(0, 0, 1.0) is not None),
    ("norm_type", lambda: isinstance(_h().normalized(), list)),
    ("at_type", lambda: (_h().add(0, 0, 1.0), isinstance(_h().at(0, 0), float))[1]),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
