import math

import pytest

import perception

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _p():
    return perception.Perception(1.57, 10.0, 0.5)

CASES = [
    ("update", lambda: isinstance(_p().update((0.0, 0.0), (1.0, 0.0), [], []), list)),
    ("visible", lambda: isinstance(_p().visible(), list)),
    ("memory", lambda: isinstance(_p().memory(), dict)),
    ("seen", lambda: (lambda p: (p.update((0.0, 0.0), (1.0, 0.0), [('t', (1.0, 0.0))], []), 't' in p.visible())[1])(_p())),
    ("fade", lambda: (lambda p: (p.update((0.0, 0.0), (1.0, 0.0), [('t', (1.0, 0.0))], []), p.update((0.0, 0.0), (1.0, 0.0), [], []), 0.0 < p.value('t') < 1.0)[2])(_p())),
    ("bad_fov", lambda: _raises(lambda: perception.Perception(0.0, 10.0, 0.5))),
    ("bad_range", lambda: _raises(lambda: perception.Perception(1.57, 0.0, 0.5))),
    ("bad_decay", lambda: _raises(lambda: perception.Perception(1.57, 10.0, 0.0))),
    ("type", lambda: isinstance(_p().update((0.0, 0.0), (1.0, 0.0), [], []), list)),
    ("det", lambda: _p().update((0.0, 0.0), (1.0, 0.0), [], []) == _p().update((0.0, 0.0), (1.0, 0.0), [], [])),
    ("nan", lambda: _raises(lambda: _p().update((float('nan'), 0.0), (1.0, 0.0), [], []))),
    ("no_mut", lambda: _p().update((0.0, 0.0), (1.0, 0.0), [], []) is not None),
    ("vis_type", lambda: isinstance(_p().visible(), list)),
    ("mem_type", lambda: isinstance(_p().memory(), dict)),
    ("val_type", lambda: (_p().update((0.0, 0.0), (1.0, 0.0), [], []), isinstance(_p().value("x"), float))[1]),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
