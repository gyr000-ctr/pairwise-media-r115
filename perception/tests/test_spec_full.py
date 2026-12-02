"""perception 详细规格回归测试（对应题面的全部量化约束）。

与 test_core.py 的冒烟用例互补：这里用单实例序列验证视锥、射线遮挡、
记忆衰减解析式、阈值清除、重新看到恢复、错误可区分性与性能预算。
仅依赖标准库与 pytest。
"""

import math
import time

import pytest

import perception
from perception import (
    Perception,
    FovError,
    DecayError,
    RangeError,
    InvalidFovError,
    InvalidDecayError,
    MEMORY_THRESHOLD,
)


def make(fov=math.pi / 2, rng=10.0, decay=0.5):
    return Perception(fov, rng, decay)


# ---------------------------------------------------------------- 视锥 / 距离
def test_cone_front_and_back():
    p = make()
    assert p.update((0, 0), (1, 0), [("t", (5, 0))], []) == ["t"]
    assert p.visible() == ["t"]
    assert p.update((0, 0), (1, 0), [("t", (-5, 0))], []) == []
    assert p.visible() == []


def test_cone_angle_limits():
    p = make(fov=math.pi / 2)  # 半角 45°
    # 30° 在锥内
    assert p.update((0, 0), (1, 0), [("in", (math.sqrt(3), 1))], []) == ["in"]
    # 60° 在锥外
    assert p.update((0, 0), (1, 0), [("out", (1, math.sqrt(3)))], []) == []


def test_range_limit():
    p = make(rng=10.0)
    assert p.update((0, 0), (1, 0), [("t", (10, 0))], []) == ["t"]
    assert p.update((0, 0), (1, 0), [("t", (10.5, 0))], []) == []


def test_non_unit_direction():
    p = make()
    assert p.update((0, 0), (3, 0), [("t", (9, 0))], []) == ["t"]
    assert p.update((0, 0), (1, 1), [("t", (2, 2))], []) == ["t"]


def test_full_fov_is_omnidirectional():
    p = make(fov=2 * math.pi)
    assert p.update((0, 0), (1, 0), [("back", (-1, 0)), ("side", (0, 1))], []) == [
        "back",
        "side",
    ]


# ---------------------------------------------------------------- 射线遮挡
SEG_WALL = [((3.0, -2.0), (3.0, 2.0))]


def test_segment_occlusion():
    p = make()
    assert p.update((0, 0), (1, 0), [("t", (8, 0))], SEG_WALL) == []
    # 掩体在目标之后 -> 不遮挡
    assert p.update((0, 0), (1, 0), [("t", (2, 0))], SEG_WALL) == ["t"]
    # 掩体在观察者之后 -> 不遮挡
    assert p.update((0, 0), (1, 0), [("t", (8, 0))], [((-3, -2), (-3, 2))]) == ["t"]
    # 墙不与射线相交
    assert p.update((0, 0), (1, 0), [("t", (8, 0))], [((3, 1), (3, 3))]) == ["t"]


def test_diagonal_and_collinear_walls():
    p = make()
    assert p.update((0, 0), (1, 0), [("t", (8, 0))],
                     [((1.0, -1.0), (5.0, 1.0))]) == []
    assert p.update((0, 0), (1, 0), [("t", (8, 0))],
                     [((2.0, 0.0), (5.0, 0.0))]) == []
    assert p.update((0, 0), (1, 0), [("t", (3, 0))],
                     [((5.0, 0.0), (8.0, 0.0))]) == ["t"]


@pytest.mark.parametrize("obstacle", [
    [(4.0, 0.0, 0.5)],
    [((4.0, 0.0), 0.5)],
    [(4.0, 0.0, 0.5)],
    [("wall", ((3.0, -2.0), (3.0, 2.0)))],
    [[(3.0, -2.0), (3.0, 0.0), (3.0, 2.0)]],
    [(3.0, -2.0, 3.0, 2.0)],
])
def test_obstacle_formats_block(obstacle):
    p = make()
    assert p.update((0, 0), (1, 0), [("t", (8, 0))], obstacle) == []


def test_any_obstacle_blocks():
    p = make()
    obstacles = [((0, 5), (1, 5)), (4.0, 4.0, 0.3), SEG_WALL[0]]
    assert p.update((0, 0), (1, 0), [("t", (8, 0))], obstacles) == []


# ---------------------------------------------------------------- 记忆衰减
def test_decay_matches_analytic_formula():
    decay = 0.5
    p = make(decay=decay)
    p.update((0, 0), (1, 0), [("t", (1, 0))], [])
    max_err = 0.0
    for k in range(1, 40):
        p.update((0, 0), (1, 0), [], [])
        max_err = max(max_err, abs(p.value("t") - math.exp(-decay * k)))
    assert max_err <= 1e-9


@pytest.mark.parametrize("decay", [0.01, 0.5, 1.0, 2.5])
def test_decay_series_various_constants(decay):
    p = make(fov=math.pi / 3, decay=decay)
    p.update((0, 0), (1, 0), [("t", (1, 0))], [])
    for k in range(1, 25):
        p.update((0, 0), (1, 0), [], [])
        assert abs(p.value("t") - math.exp(-decay * k)) <= 1e-9


def test_memory_dict_reflects_values():
    p = make()
    p.update((0, 0), (1, 0), [("t", (1, 0))], [])
    p.update((0, 0), (1, 0), [], [])
    assert set(p.memory()) == {"t"}
    assert abs(p.memory()["t"] - p.value("t")) < 1e-15
    assert isinstance(p.value("missing"), float)
    assert p.value("missing") == 0.0


def test_purge_below_threshold():
    p = make(decay=1.0)
    p.update((0, 0), (1, 0), [("t", (1, 0))], [])
    cleared = None
    for k in range(1, 200):
        p.update((0, 0), (1, 0), [], [])
        if "t" not in p.memory():
            cleared = k
            break
    assert cleared is not None
    # 阈值 1e-12：e^-k < 1e-12 对应 k >= 28
    assert cleared == math.ceil(math.log(1.0 / MEMORY_THRESHOLD)) or cleared >= 27
    assert p.value("t") == 0.0


def test_resee_restores_memory_to_one():
    p = make(decay=0.5)
    p.update((0, 0), (1, 0), [("t", (1, 0))], [])
    for _ in range(6):
        p.update((0, 0), (1, 0), [], [])
    assert 0.0 < p.value("t") < 1.0
    assert p.update((0, 0), (1, 0), [("t", (1, 0))], []) == ["t"]
    assert abs(p.value("t") - 1.0) <= 1e-12
    assert p.memory()["t"] == 1.0
    # 再次离开后从 1 重新衰减
    p.update((0, 0), (1, 0), [], [])
    assert abs(p.value("t") - math.exp(-0.5)) <= 1e-12


def test_two_state_sets_are_independent():
    p = make()
    p.update((0, 0), (1, 0), [("a", (1, 0)), ("b", (2, 1))], [])
    assert p.visible() == ["a", "b"]
    assert p.memory() == {"a": 1.0, "b": 1.0}
    p.update((0, 0), (1, 0), [("a", (1, 0)), ("b", (-1, 0))], [])
    assert p.visible() == ["a"]
    assert p.memory()["a"] == 1.0
    assert abs(p.memory()["b"] - math.exp(-0.5)) <= 1e-9
    # 返回快照，外部修改不影响内部
    vis = p.visible()
    vis.append("intruder")
    mem = p.memory()
    mem["x"] = 1.0
    assert p.visible() == ["a"]
    assert "x" not in p.memory()


def test_never_seen_target_not_remembered():
    p = make()
    p.update((0, 0), (1, 0), [("ghost", (-5, 0))], [])
    assert p.memory() == {}
    assert p.value("ghost") == 0.0


def test_dedup_and_order():
    p = make()
    assert p.update((0, 0), (1, 0),
                    [("t", (1, 0)), ("t", (2, 0)), ("t", (-9, 0))], []) == ["t"]
    p2 = make()
    assert p2.update((0, 0), (1, 0),
                      [("c", (1, 0)), ("a", (2, 0)), ("b", (3, 0))], []) == [
        "c", "a", "b"
    ]


def test_instance_isolation():
    p1 = Perception(0.5, 5.0, 0.1)
    p2 = Perception(2.0, 20.0, 2.0)
    p1.update((0, 0), (1, 0), [("t", (1, 0))], [])
    assert p2.visible() == []
    assert p2.memory() == {}


def test_deterministic():
    args = ((0.0, 0.0), (1.0, 0.0), [("t", (1.0, 0.0)), ("u", (2.0, 0.0))], SEG_WALL)
    a = make()
    b = make()
    assert a.update(*args) == b.update(*args)
    assert a.visible() == b.visible()
    assert a.memory() == b.memory()


# ---------------------------------------------------------------- 错误处理
def test_bad_fov_distinguishable_from_bad_decay():
    with pytest.raises(FovError):
        Perception(0.0, 10.0, 0.5)
    with pytest.raises(InvalidFovError):
        Perception(-1.0, 10.0, 0.5)
    with pytest.raises(DecayError):
        Perception(1.57, 10.0, 0.0)
    with pytest.raises(InvalidDecayError):
        Perception(1.57, 10.0, -0.2)
    with pytest.raises(RangeError):
        Perception(1.57, 0.0, 0.5)

    try:
        Perception(0.0, 10.0, 0.5)
    except ValueError as e_fov:
        try:
            Perception(1.57, 10.0, 0.0)
        except ValueError as e_dec:
            assert type(e_fov) is not type(e_dec)
            assert isinstance(e_fov, FovError)
            assert isinstance(e_dec, DecayError)
            assert "视野" in str(e_fov) or "fov" in str(e_fov).lower()
            assert "衰减" in str(e_dec) or "decay" in str(e_dec).lower()


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -0.1])
def test_non_finite_params(bad):
    with pytest.raises(ValueError):
        Perception(bad, 10.0, 0.5)
    with pytest.raises(ValueError):
        Perception(1.57, 10.0, bad)
    with pytest.raises(ValueError):
        Perception(1.57, bad, 0.5)


def test_nan_coordinates_raise():
    p = make()
    with pytest.raises(ValueError):
        p.update((float("nan"), 0.0), (1.0, 0.0), [], [])
    with pytest.raises(ValueError):
        p.update((0.0, 0.0), (float("nan"), 0.0), [], [])
    with pytest.raises(ValueError):
        p.update((0.0, 0.0), (1.0, 0.0), [("t", (float("nan"), 0.0))], [])


def test_zero_direction_raises():
    p = make()
    with pytest.raises(ValueError):
        p.update((0, 0), (0, 0), [("t", (1, 0))], [])


def test_malformed_obstacle_raises():
    p = make()
    with pytest.raises(ValueError):
        p.update((0, 0), (1, 0), [("t", (1, 0))], [((0, 0),)])


def test_public_api_names_exported():
    for name in ["Perception", "FovError", "DecayError", "RangeError",
                 "InvalidFovError", "InvalidDecayError", "MEMORY_THRESHOLD"]:
        assert hasattr(perception, name)


# ---------------------------------------------------------------- 性能
def test_100k_updates_under_500ms():
    p = make(fov=1.57, rng=100.0, decay=0.5)
    targets = [("t", (1.0, 0.0))]
    t0 = time.perf_counter()
    for _ in range(100_000):
        p.update((0.0, 0.0), (1.0, 0.0), targets, [])
    elapsed = time.perf_counter() - t0
    assert elapsed <= 0.5, f"100k updates took {elapsed*1000:.1f} ms"
    assert p.visible() == ["t"]
