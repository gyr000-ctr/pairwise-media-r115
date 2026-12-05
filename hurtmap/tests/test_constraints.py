"""hurtmap 题面约束的可测验收（双缓冲 / 解析式 / 清零 / 归一 / 钳制 / 性能 / 报错）。"""

import math
import time

import pytest

import hurtmap

TOL = 1e-9


def _analytic(t, hits, decay):
    """解析式：第 t 帧后某格的累积值 = sum_k hits[k] * decay^(t - k)。"""
    return sum(v * decay ** (t - k) for k, v in hits)


def test_decay_matches_analytic_all_cells():
    """逐格：每帧衰减后数值与解析式一致（≤1e-9）。"""
    w, h, d = 7, 5, 0.85
    m = hurtmap.HurtMap(w, h, d)
    rng = __import__("random").Random(1234)
    events = []  # 每帧若干 (x, y, v)
    for f in range(40):
        batch = [(rng.randrange(w), rng.randrange(h), rng.uniform(0.1, 3.0))
                 for _ in range(6)]
        for x, y, v in batch:
            m.add(x, y, v)
        events.append(batch)
        m.tick()
        for cy in range(h):
            for cx in range(w):
                exp = sum(v * d ** (f - k)
                          for k, batch in enumerate(events)
                          for (x, y, v) in batch if (x, y) == (cx, cy))
                assert abs(m.at(cx, cy) - exp) <= TOL, (f, cx, cy, m.at(cx, cy), exp)


def test_swap_clears_old_front_per_cell():
    """交换后旧帧缓冲必须逐格清零（可测）。"""
    m = hurtmap.HurtMap(4, 3, 0.5)
    m.add(0, 0, 8.0)
    m.add(3, 2, 2.0)
    m.tick()
    # tick 后 active 为新帧，pending（旧帧位置）必须全零
    a, p = m.buffers()
    assert any(v != 0.0 for v in a)
    assert p == [0.0] * (4 * 3)
    # 再推进一帧，上一帧旧缓冲仍为零
    m.tick()
    a, p = m.buffers()
    assert p == [0.0] * (4 * 3)
    # 连续空推进不应残留任何旧值
    for _ in range(5):
        m.tick()
    a, p = m.buffers()
    assert p == [0.0] * (4 * 3)


def test_buffers_are_two_distinct_objects_and_alternate():
    m = hurtmap.HurtMap(2, 2, 0.9)
    m.add(0, 0, 1.0)
    b0 = m.buffers()
    m.tick()
    b1 = m.buffers()
    assert b0[0] is b1[1] and b0[1] is b1[0]
    assert b0[0] is not b0[1]


def test_normalized_range_and_exact_max():
    m = hurtmap.HurtMap(8, 8, 0.9)
    m.add(0, 0, 3.0)
    m.add(1, 1, 1.0)
    m.add(7, 7, 0.5)
    g = m.normalized()
    assert all(0.0 <= v <= 1.0 for row in g for v in row)
    assert abs(max(max(r) for r in g) - 1.0) <= 1e-12


def test_normalized_all_zero():
    m = hurtmap.HurtMap(5, 4, 0.9)
    g = m.normalized()
    assert len(g) == 4 and all(len(r) == 5 for r in g)
    assert all(v == 0.0 for row in g for v in row)
    # 衰减到全零后依然全零（decay=0 时残留值下一帧即归零）
    m = hurtmap.HurtMap(5, 4, 0.0)
    m.add(2, 2, 1.0)
    m.tick()
    assert abs(m.at(2, 2) - 1.0) <= TOL      # 本帧伤害计入新帧
    m.tick()
    assert all(v == 0.0 for row in m.normalized() for v in row)


def test_clamp_each_cell_not_dropped():
    """越界坐标钳制而非丢弃，逐格可测。"""
    m = hurtmap.HurtMap(6, 6, 1.0)
    cases = [
        (-1, -1, 0, 0), (-500, 3, 0, 3), (3, -500, 3, 0),
        (99, 99, 5, 5), (6, 2, 5, 2), (2, 6, 2, 5),
        (10 ** 9, -10 ** 9, 5, 0),
    ]
    for bx, by, cx, cy in cases:
        m2 = hurtmap.HurtMap(6, 6, 1.0)
        m2.add(bx, by, 2.0)
        assert abs(m2.at(cx, cy) - 2.0) <= TOL, (bx, by)
        # 其它格不应收到该伤害（钳制而非丢弃后仍在网格内）
        assert m2.raw()[cy][cx] == 2.0
    # 越界与钳制目标必须指向同一格
    m.add(99, 99, 1.0)
    assert m.at(5, 5) == m.at(99, 99) == 1.0


def test_float_coords_floor_and_clamp():
    m = hurtmap.HurtMap(4, 4, 1.0)
    m.add(-0.5, 1.9, 1.0)   # -> (0, 1)
    m.add(4.5, 0.1, 1.0)    # -> (3, 0)
    assert m.at(0, 1) == 1.0
    assert m.at(3, 0) == 1.0


def test_perf_100k_cells_100_frames():
    """10 万格 × 100 帧 ≤ 600 ms（若每帧再归一，也必须在预算内）。"""
    w, h, d = 400, 250, 0.9
    m = hurtmap.HurtMap(w, h, d)
    rng = __import__("random").Random(7)
    t0 = time.perf_counter()
    for f in range(100):
        for _ in range(20):
            m.add(rng.randrange(w), rng.randrange(h), 1.0)
        m.tick()
        m.normalized()          # 归一本身也要在预算内
    dt = time.perf_counter() - t0
    assert dt <= 0.600, f"{dt:.3f}s > 0.600s"


def test_perf_sparse_no_normalized():
    """仅推进（含少量写入）10 万格 × 100 帧的余量更大，同样 ≤ 600 ms。"""
    m = hurtmap.HurtMap(400, 250, 0.9)
    for i in range(0, 400 * 250, 17):
        m.add(i % 400, i // 400, 1.0)
    t0 = time.perf_counter()
    for _ in range(100):
        m.add(0, 0, 1.0)
        m.tick()
    dt = time.perf_counter() - t0
    assert dt <= 0.600, f"{dt:.3f}s > 0.600s"


def test_perf_dense_grid_no_hits():
    """不写任何伤害，纯衰减 10 万格 100 帧，确保 tick 本身不超预算。"""
    m = hurtmap.HurtMap(500, 200, 0.95)
    for cy in range(0, 200, 20):
        for cx in range(0, 500, 50):
            m.add(cx, cy, 1.0)
    t0 = time.perf_counter()
    for _ in range(100):
        m.tick()
    dt = time.perf_counter() - t0
    assert dt <= 0.600, f"{dt:.3f}s > 0.600s"


def test_perf_dense_writes_sparse_reading():
    """稀疏读取型负载下的稠密写入：同一帧内大量格被写，tick 必须仍线性可接受。"""
    w, h = 100, 100
    m = hurtmap.HurtMap(w, h, 0.9)
    rng = __import__("random").Random(3)
    t0 = time.perf_counter()
    for _ in range(100):
        for _ in range(500):
            m.add(rng.randrange(w), rng.randrange(h), 1.0)
        m.tick()
    dt = time.perf_counter() - t0
    # 1 万格 × 100 帧，每帧 500 次写入：远低于 600 ms 的按比例预算
    assert dt <= 0.600, f"{dt:.3f}s > 0.600s"


def test_bad_size_and_bad_decay_distinguishable():
    """非法网格尺寸与非法衰减系数必须可区分报错（异常类型/消息均不同）。"""
    errors = []
    for args in [(0, 8, 0.9), (8, 0, 0.9), (-1, 8, 0.9), (8, -2, 0.9)]:
        with pytest.raises(hurtmap.GridSizeError) as ei:
            hurtmap.HurtMap(*args)
        errors.append(ei.value)
    decay_errors = []
    for bad in (1.5, -0.5, float("nan"), float("inf"), 2):
        with pytest.raises(hurtmap.DecayError) as ei:
            hurtmap.HurtMap(8, 8, bad)
        decay_errors.append(ei.value)
    # 两类异常互不为子类关系之外的同一种，且消息可区分
    assert not issubclass(hurtmap.GridSizeError, hurtmap.DecayError)
    assert not issubclass(hurtmap.DecayError, hurtmap.GridSizeError)
    assert all(hurtmap.BAD_SIZE_MSG in str(e) for e in errors)
    assert all(hurtmap.BAD_DECAY_MSG in str(e) for e in decay_errors)
    assert hurtmap.BAD_SIZE_MSG != hurtmap.BAD_DECAY_MSG
    # 必须是 ValueError 子类，便于通用捕获
    assert isinstance(errors[0], ValueError)
    assert isinstance(decay_errors[0], ValueError)


def test_decay_edges_zero_and_one():
    m = hurtmap.HurtMap(3, 3, 0.0)
    m.add(1, 1, 5.0)
    m.tick()
    assert m.at(1, 1) == 5.0          # 本帧伤害保留
    m.tick()
    assert all(v == 0.0 for v in m.buffers()[0])

    m = hurtmap.HurtMap(3, 3, 1.0)
    for _ in range(10):
        m.add(1, 1, 1.0)
        m.tick()
    assert abs(m.at(1, 1) - 10.0) <= TOL


def test_bad_inputs_rejected():
    m = hurtmap.HurtMap(4, 4, 0.9)
    for bad in (-1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            m.add(0, 0, bad)
    with pytest.raises(ValueError):
        m.add(float("nan"), 0, 1.0)
    with pytest.raises(ValueError):
        m.add(0, float("inf"), 1.0)
    with pytest.raises(ValueError):
        m.at(float("nan"), 0)
    with pytest.raises(ValueError):
        hurtmap.HurtMap(True, 8, 0.9)   # bool 不算尺寸
    with pytest.raises(ValueError):
        hurtmap.HurtMap(8.0, 8, 0.9)    # 浮点尺寸拒绝


def test_determinism():
    def run():
        m = hurtmap.HurtMap(8, 8, 0.9)
        m.add(0, 0, 3.0)
        m.add(3, 3, 1.0)
        m.tick()
        m.add(1, 1, 2.0)
        return m.normalized()
    assert run() == run()


def test_ticks_do_not_lose_pending_across_exchange():
    """交换后 pending 清空，但未 tick 的 add 必须在下一帧正确计入。"""
    m = hurtmap.HurtMap(4, 4, 0.5)
    m.add(0, 0, 4.0)
    m.tick()                          # active=4
    m.add(0, 0, 2.0)                  # pending=2
    assert m.at(0, 0) == 6.0
    m.tick()                          # 4*0.5 + 2 = 4
    assert abs(m.at(0, 0) - 4.0) <= TOL
    assert m.buffers()[1] == [0.0] * 16
    m.add(0, 0, 1.0)
    m.tick()                          # 4*0.5 + 1 = 3
    assert abs(m.at(0, 0) - 3.0) <= TOL
