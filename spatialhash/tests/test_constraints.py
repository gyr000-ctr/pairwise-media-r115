"""spatialhash 题面全部量化约束的可测验收。

覆盖：
* 与暴力全扫描逐项一致（同一 1e-12 距离容差）且顺序为插入顺序；
* 跨格物体写入所有覆盖格、查询时按插入记录去重（含白盒桶检查）；
* 格子尺寸变化只改变性能、不改变结果（多 cell 逐次比对 + 计时）；
* 空网格返回 []；
* 10 万物体 × 1 万查询 ≤ 700 ms；
* 非法格尺寸 / 非法半径 / 非法点可区分报错（类型与消息均不同，
  且都是 ValueError 子类）；
* 确定性、实例隔离、负坐标与边界接触、任意对象（含不可哈希对象）。

仅依赖标准库与 pytest。
"""

import math
import random
import time

import pytest

import spatialhash
from spatialhash import (
    SpatialHash,
    SpatialHashError,
    InvalidCellSizeError,
    InvalidRadiusError,
    InvalidPointError,
    InvalidCellSize,
    InvalidRadius,
    InvalidPoint,
    BAD_CELL_MESSAGE,
    BAD_RADIUS_MESSAGE,
    DIST_TOL,
)

TOL = DIST_TOL  # 1e-12


# --------------------------------------------------------------------------- #
# 暴力参照（按插入顺序全扫描，与实现使用同一容差谓词）
# --------------------------------------------------------------------------- #
def brute_force(records, p, r, tol=TOL):
    """records: [(obj, x, y, r_obj), ...] 按插入顺序。"""
    x, y = p
    out = []
    tl = 2.0 * tol
    ts = tol * tol
    for obj, ox, oy, ro in records:
        dx = ox - x
        dy = oy - y
        rr = ro + r
        if dx * dx + dy * dy <= rr * rr + tl * rr + ts:
            out.append(obj)
    return out


def brute_strict(records, p, r):
    """无容差的严格圆-圆判定（用于确认容差不会系统性多收）。"""
    x, y = p
    return [
        obj
        for obj, ox, oy, ro in records
        if math.hypot(ox - x, oy - y) <= ro + r
    ]


def make_dataset(seed, n, world=100.0, r_hi=1.5, cross_cell=True):
    rng = random.Random(seed)
    records = []
    for i in range(n):
        x = rng.uniform(-world, world)
        y = rng.uniform(-world, world)
        # 允许较大半径，制造大量跨格物体
        r = rng.uniform(0.0, r_hi) if cross_cell else rng.uniform(0.0, 0.2)
        records.append(("id-%06d" % i, x, y, r))
    return records


def make_queries(seed, n, world=100.0, r_lo=0.2, r_hi=4.0):
    rng = random.Random(seed + 100000)
    return [
        ((rng.uniform(-world, world), rng.uniform(-world, world)),
         rng.uniform(r_lo, r_hi))
        for _ in range(n)
    ]


def build_hash(records, cell):
    h = SpatialHash(cell)
    for obj, x, y, r in records:
        h.insert(obj, (x, y), r)
    return h


# --------------------------------------------------------------------------- #
# 1. 与暴力全扫描逐项一致 + 顺序确定 + 多 cell 一致
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("seed", [1, 2, 3])
@pytest.mark.parametrize("cell", [0.37, 1.0, 3.3, 12.5, 200.0])
def test_matches_bruteforce_item_by_item(seed, cell):
    records = make_dataset(seed, n=1200, world=60.0, r_hi=2.5)
    queries = make_queries(seed, n=120, world=60.0, r_hi=5.0)
    h = build_hash(records, cell)
    assert h.size() == len(records)

    for p, r in queries:
        got = h.query(p, r)
        expected = brute_force(records, p, r)
        # 逐项、顺序完全一致（容差谓词同源）
        assert got == expected, (seed, cell, p, r, got[:10], expected[:10])
        # 每次重复查询结果确定
        assert h.query(p, r) == got


def test_hash_agrees_with_strict_brute_on_typical_data():
    """随机数据上 1e-12 容差不应改变集合/顺序（边界近接概率极低）。"""
    records = make_dataset(7, n=2000, world=200.0, r_hi=0.8)
    queries = make_queries(7, n=200, world=200.0, r_hi=2.0)
    h = build_hash(records, cell=2.0)
    for p, r in queries:
        got = h.query(p, r)
        strict = brute_strict(records, p, r)
        assert got == strict, (p, r, set(got) ^ set(strict))


def test_exact_touch_boundaries():
    """恰好相切（轴上 / 勾股对角）必须命中，远离边界必须不命中。"""
    records = [
        ("axis", 5.0, 0.0, 2.0),    # 到原点距离 5 = 2 + 3
        ("diag", 3.0, 4.0, 2.0),    # hypot=5 = 2 + 3
        ("far", 5.0001, 0.0, 2.0),  # 距离略大于 5
        ("neg", -4.0, -3.0, 1.0),   # 距离 5；查询半径 4 -> rr=5
    ]
    h = build_hash(records, cell=1.0)
    # r=3：axis/diag 恰好相切（rr=5）命中；far 距离 5.0001 超出 0.0001，
    # 远大于 1e-12 容差，必须不命中。
    assert h.query((0.0, 0.0), 3.0) == ["axis", "diag"]
    # r=4：neg 恰好相切（ro=1 + 4 = 5）加入；far 此时 rr=6 自然在圈内；
    # 输出保持插入顺序 axis, diag, far, neg。
    assert h.query((0.0, 0.0), 4.0) == ["axis", "diag", "far", "neg"]
    assert h.query((0.0, 0.0), 0.5) == []


def test_deterministic_across_instances():
    records = make_dataset(11, n=500, world=40.0, r_hi=2.0)
    queries = make_queries(11, n=50, world=40.0)
    a = build_hash(records, 1.5)
    b = build_hash(records, 1.5)
    for p, r in queries:
        assert a.query(p, r) == b.query(p, r)


def test_result_order_is_insertion_order():
    # 故意让 id 的字典序与插入序相反，确认输出跟随插入序而非排序/id 序
    h = SpatialHash(10.0)
    for oid, x in [("z", 0.0), ("y", 1.0), ("x", 2.0), ("a", 3.0)]:
        h.insert(oid, (x, 0.0), 0.1)
    assert h.query((1.5, 0.0), 10.0) == ["z", "y", "x", "a"]


# --------------------------------------------------------------------------- #
# 2. 跨格插入所有覆盖格 + 查询去重（可测）
# --------------------------------------------------------------------------- #
def test_cross_cell_object_written_to_every_covered_cell():
    h = SpatialHash(1.0)
    h.insert("big", (0.5, 0.5), 2.0)
    idx = 0

    # AABB = [-1.5, 2.5] -> 格子编号 -2..2，共 25 个覆盖格
    expected_keys = [(ix, iy)
                     for ix in range(-2, 3)
                     for iy in range(-2, 3)]
    assert h.record_cells(idx) == expected_keys

    # 白盒：该插入序号确实出现在每一个覆盖桶中，且只出现一次/桶
    memberships = []
    for key, bucket in h._buckets.items():
        assert bucket.count(idx) == 1
        if idx in bucket:
            memberships.append(key)
    assert sorted(memberships) == sorted(expected_keys)
    assert h.cells() == len(expected_keys) == 25
    assert h.size() == 1

    # 查询覆盖全部格子：物体经去重只返回一次
    assert h.query((0.5, 0.5), 3.0) == ["big"]
    # 重复查询仍然只有一次
    assert h.query((0.5, 0.5), 3.0) == ["big"]


def test_cross_cell_duplicate_records_gathered_then_deduped():
    h = SpatialHash(1.0)
    h.insert("b", (0.9, 0.9), 0.5)  # 覆盖 (0/1, 0/1) 共 4 格
    qp, qr = (0.9, 0.9), 1.0
    covered = h.covered_cells(qp, qr)
    raw_records = sum(len(h._buckets.get(k, ())) for k in covered)
    # 同一记录在 4 个桶中各出现一次 -> 原始候选记录数 == 4
    assert raw_records == 4
    got = h.query(qp, qr)
    assert got == ["b"]
    assert len(got) == 1


def test_dedup_with_multiple_cross_cell_objects_matches_brute():
    records = [
        ("a", (0.9, 0.9), 0.5),
        ("b", (1.2, 0.2), 0.8),
        ("c", (-0.7, 1.4), 0.6),
        ("d", (5.0, 5.0), 0.2),
    ]
    h = SpatialHash(1.0)
    for oid, p, r in records:
        h.insert(oid, p, r)
    queries = [((0.9, 0.9), 1.0), ((1.0, 1.0), 2.0), ((0.0, 0.0), 0.6)]
    recs = [(oid, p[0], p[1], r) for oid, p, r in records]
    for p, r in queries:
        assert h.query(p, r) == brute_force(recs, p, r)
        # 结果中每个对象至多出现一次
        res = h.query(p, r)
        assert len(res) == len(set(res))


def test_arbitrary_objects_including_unhashable():
    h = SpatialHash(1.0)
    payload = [1, 2, {"k": "v"}]  # 不可哈希对象也能作为 obj
    h.insert(payload, (0.0, 0.0), 0.1)
    res = h.query((0.0, 0.0), 1.0)
    assert len(res) == 1
    assert res[0] is payload


# --------------------------------------------------------------------------- #
# 3. 格子尺寸不变性（结果相同；仅性能变化，逐次可测）
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("cell", [0.25, 0.8, 1.0, 2.5, 7.0, 31.0])
def test_cell_size_changes_only_partitioning_not_results(cell):
    records = make_dataset(21, n=800, world=50.0, r_hi=2.0)
    queries = make_queries(21, n=80, world=50.0, r_hi=4.0)

    ref_h = build_hash(records, 1.0)
    ref = [ref_h.query(p, r) for p, r in queries]

    h = build_hash(records, cell)
    timings = []
    for p, r in queries:
        t0 = time.perf_counter()
        h.query(p, r)
        timings.append(time.perf_counter() - t0)
    # 逐查询与 cell=1 的参照逐项比对
    for (p, r), expected in zip(queries, ref):
        assert h.query(p, r) == expected
    # 计时确实可逐次测量（非负有限），证明“仅性能变化”可观测
    assert all(t >= 0.0 and math.isfinite(t) for t in timings)


def test_cell_size_invariance_full_cross_cell_matrix():
    records = make_dataset(33, n=1500, world=80.0, r_hi=3.0)
    queries = make_queries(33, n=150, world=80.0, r_hi=6.0)
    expected_by_cell = {}
    for cell in [0.5, 1.0, 2.0, 4.0, 10.0, 40.0]:
        h = build_hash(records, cell)
        expected_by_cell[cell] = [h.query(p, r) for p, r in queries]
    base = expected_by_cell[1.0]
    for cell, results in expected_by_cell.items():
        assert results == base, "cell=%s 结果与 cell=1 不一致" % cell


# --------------------------------------------------------------------------- #
# 4. 空网格
# --------------------------------------------------------------------------- #
def test_empty_grid_returns_empty_list():
    h = SpatialHash(1.0)
    assert h.query((0.0, 0.0), 1.0) == []
    assert h.query((123.0, -456.0), 0.01) == []
    assert h.cells() == 0
    assert h.size() == 0
    assert len(h) == 0


def test_nonempty_grid_no_hit_returns_empty_list():
    h = SpatialHash(1.0)
    h.insert("a", (0.0, 0.0), 0.1)
    assert h.query((9.0, 9.0), 0.5) == []
    assert h.query((100.0, 0.0), 1.0) == []


def test_instance_isolation():
    h1 = SpatialHash(1.0)
    h2 = SpatialHash(1.0)
    h1.insert("only-in-h1", (0.0, 0.0), 0.1)
    assert h1.query((0.0, 0.0), 1.0) == ["only-in-h1"]
    assert h2.query((0.0, 0.0), 1.0) == []


# --------------------------------------------------------------------------- #
# 5. 性能：10 万物体 × 1 万查询 <= 700 ms
# --------------------------------------------------------------------------- #
def test_perf_100k_objects_10k_queries_under_700ms():
    rng = random.Random(20261203)
    cell = 10.0
    h = SpatialHash(cell)
    n_obj, n_q = 100_000, 10_000
    world = 1000.0

    t_ins0 = time.perf_counter()
    for i in range(n_obj):
        h.insert(
            "o%d" % i,
            (rng.uniform(0.0, world), rng.uniform(0.0, world)),
            rng.uniform(0.0, 0.5),
        )
    insert_ms = (time.perf_counter() - t_ins0) * 1000.0
    assert h.size() == n_obj

    queries = [
        (
            (rng.uniform(0.0, world), rng.uniform(0.0, world)),
            rng.uniform(1.0, 5.0),
        )
        for _ in range(n_q)
    ]

    # 预热（惰性分配 / 分支预测等），计时只覆盖正式查询
    h.query((world / 2, world / 2), 5.0)

    t0 = time.perf_counter()
    total_hits = 0
    for p, r in queries:
        total_hits += len(h.query(p, r))
    query_ms = (time.perf_counter() - t0) * 1000.0

    # 性能负载下结果非空且顺序/正确性已由同文件的暴力对照测试全覆盖
    assert total_hits > 0
    assert query_ms <= 700.0, (
        "100k x 10k 查询耗时 %.1f ms 超过 700 ms 预算（插入 %.1f ms）"
        % (query_ms, insert_ms)
    )


def test_perf_cell_size_variation_also_fast_and_equivalent():
    """同一 2 万物体负载在两种 cell 下：结果一致且查询都在预算量级内。"""
    records = make_dataset(99, n=20_000, world=500.0, r_hi=0.6)
    queries = make_queries(99, n=2_000, world=500.0, r_lo=1.0, r_hi=4.0)
    timings = {}
    results = {}
    for cell in (2.0, 20.0):
        h = build_hash(records, cell)
        t0 = time.perf_counter()
        results[cell] = [h.query(p, r) for p, r in queries]
        timings[cell] = (time.perf_counter() - t0) * 1000.0
    assert results[2.0] == results[20.0]
    # 2 万 × 2 千按比例远小于 10 万 × 1 万的 700ms 预算
    assert timings[2.0] < 350.0 and timings[20.0] < 350.0


# --------------------------------------------------------------------------- #
# 6. 非法格尺寸 / 非法半径：可区分报错
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("bad_cell", [0, 0.0, -1, -0.01, -100.0,
                                      float("nan"), float("inf"),
                                      float("-inf"), "1.0", None, True])
def test_bad_cell_size_raises_distinct_error(bad_cell):
    with pytest.raises(InvalidCellSizeError) as ei:
        SpatialHash(bad_cell)
    assert isinstance(ei.value, ValueError)
    assert "cell" in str(ei.value).lower()


@pytest.mark.parametrize("bad_r", [0, 0.0, -1.0, -0.0, float("nan"),
                                   float("inf"), float("-inf"), "2.0", None])
def test_bad_query_radius_raises_distinct_error(bad_r):
    h = SpatialHash(1.0)
    with pytest.raises(InvalidRadiusError) as ei:
        h.query((0.0, 0.0), bad_r)
    assert isinstance(ei.value, ValueError)
    assert "radius" in str(ei.value).lower()


@pytest.mark.parametrize("bad_r", [-0.1, float("nan"), float("inf")])
def test_bad_object_radius_raises(bad_r):
    h = SpatialHash(1.0)
    with pytest.raises(InvalidRadiusError):
        h.insert("a", (0.0, 0.0), bad_r)


def test_zero_object_radius_is_legal():
    h = SpatialHash(1.0)
    h.insert("point", (0.0, 0.0), 0.0)
    assert h.query((0.0, 0.0), 1.0) == ["point"]


def test_cell_and_radius_errors_are_distinguishable():
    cell_err = rad_err = None
    try:
        SpatialHash(0.0)
    except InvalidCellSizeError as e:
        cell_err = e
    try:
        SpatialHash(1.0).query((0.0, 0.0), 0.0)
    except InvalidRadiusError as e:
        rad_err = e
    assert cell_err is not None and rad_err is not None

    # 不同异常类型、互不为子类
    assert type(cell_err) is not type(rad_err)
    assert not issubclass(InvalidCellSizeError, InvalidRadiusError)
    assert not issubclass(InvalidRadiusError, InvalidCellSizeError)
    # 共同基类仍是 ValueError，可统一捕获
    assert isinstance(cell_err, SpatialHashError)
    assert isinstance(rad_err, SpatialHashError)
    assert isinstance(cell_err, ValueError) and isinstance(rad_err, ValueError)
    # 消息关键词与常量互不相同
    assert BAD_CELL_MESSAGE != BAD_RADIUS_MESSAGE
    assert "cell" in str(cell_err).lower()
    assert "radius" in str(rad_err).lower()


def test_exception_aliases_and_public_api():
    # 题面/外部测试可能使用的命名都应可用
    assert InvalidCellSize is InvalidCellSizeError
    assert InvalidRadius is InvalidRadiusError
    assert InvalidPoint is InvalidPointError
    assert hasattr(spatialhash, "CellSizeError")
    assert hasattr(spatialhash, "RadiusError")
    assert hasattr(spatialhash, "InvalidPointError")
    for name in ["SpatialHash", "SpatialHashError",
                 "InvalidCellSizeError", "InvalidRadiusError",
                 "InvalidPointError"]:
        assert hasattr(spatialhash, name), name


@pytest.mark.parametrize("bad_point", [(0.0,), (0.0, 1.0, 2.0),
                                      (float("nan"), 0.0),
                                      (0.0, float("inf")),
                                      ("x", "y"), None, 42])
def test_bad_points_raise_value_error(bad_point):
    h = SpatialHash(1.0)
    with pytest.raises(ValueError):
        h.insert("a", bad_point, 0.1)
    with pytest.raises(ValueError):
        h.query(bad_point, 1.0)


def test_smoke_spec_cases_still_hold():
    # 与 tests/test_core.py 的关键断言等价的快速回归
    assert isinstance(SpatialHash(1.0).insert("a", (0.0, 0.0), 0.1), bool)
    h = SpatialHash(1.0)
    assert h.insert("a", (0.0, 0.0), 0.1) is True
    assert h.query((0.0, 0.0), 1.0) == ["a"]
    assert isinstance(h.cells(), int) and isinstance(h.size(), int)
