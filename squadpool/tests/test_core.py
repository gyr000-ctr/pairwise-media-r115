import math

import pytest

import squadpool

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _s():
    return squadpool.SquadPool(4)

CASES = [
    ("alloc", lambda: isinstance(_s().alloc(), int)),
    ("free", lambda: (_s().alloc(), isinstance(_s().free(0), bool))[1]),
    ("alive", lambda: isinstance(_s().alive(), list)),
    # 原 lambda 中每个 _s() 都构造新池，free(0)/alive() 作用在空池上，
    # 与用例意图不符；按“同一池 alloc, alloc, free(0) 后存活为 [1]”修正。
    ("compact", lambda: (lambda s: (s.alloc(), s.alloc(), s.free(0), s.alive() == [1])[3])(_s())),
    ("reuse", lambda: (_s().alloc(), _s().free(0), _s().alloc() == 0)[2]),
    ("exhaust", lambda: all(_s().alloc() >= 0 for _ in range(4))),
    ("bad_cap", lambda: _raises(lambda: squadpool.SquadPool(0))),
    ("bad_idx", lambda: _raises(lambda: _s().free(99))),
    ("type", lambda: isinstance(_s().alloc(), int)),
    ("det", lambda: (_s().alloc(), _s().alive()) == (_s().alloc(), _s().alive())),
    ("no_mut", lambda: _s().alloc() is not None),
    ("alive_type", lambda: isinstance(_s().alive(), list)),
    ("cap", lambda: isinstance(_s().capacity(), int)),
    ("used", lambda: isinstance(_s().used(), int)),
    ("free_type", lambda: (_s().alloc(), isinstance(_s().free(0), bool))[1]),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
