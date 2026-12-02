"""squadpool 题面全部量化约束的可测验收。

覆盖：
* （池号, 索引, 世代号）三元组句柄 + 句柄到物理槽位的间接表；
* 回收后旧句柄失效（世代错误），新句柄复用同槽位且世代号递增；
* LIFO 空闲表的分配/复用顺序可观测；
* 不同实体类型分池、实例隔离；
* 跨池迁移保持句柄有效、物理槽位不变、O(1)（槽位分配计数不增加）；
* 遍历期间新增/回收/迁移进延迟队列，结束统一结算，不漏不重；
* 整理压紧后所有句柄仍有效、载荷保留、后续分配不冲突；
* 统计守恒：分配数 = 存活数 + 回收数 + 迁移数（≤1e-12）；
* 10 万次操作 ≤ 600 ms；
* 非法池号 / 非法槽位 / 非法世代号三类异常可区分（互不为子类，
  均为 ValueError 子类），并检查公开别名面。

仅依赖标准库与 pytest。
"""

import random
import time

import pytest

import squadpool
from squadpool import (
    BAD_GENERATION_MESSAGE,
    BAD_POOL_MESSAGE,
    BAD_SLOT_MESSAGE,
    Handle,
    InvalidPoolError,
    InvalidSlotError,
    PoolGroup,
    SquadPool,
    SquadPoolError,
    StaleGenerationError,
)


# --------------------------------------------------------------------------- #
# 1. 句柄三元组与间接层
# --------------------------------------------------------------------------- #
def test_handle_is_three_tuple_with_generation_alias():
    g = PoolGroup(2, 8)
    h = g.alloc(0)
    assert isinstance(h, Handle)
    assert tuple(h) == (0, 0, 0)
    assert h.pool == 0
    assert h.index == 0
    assert h.generation == 0
    assert h.gen == 0
    # 句柄经间接表解析到物理槽位（初始恒等，但访问必须走表）
    assert g.slot_of(h) == g.indirect_table()[h.index] == 0
    assert g.resolve(h) == Handle(0, 0, 0)


def test_construction_validation():
    with pytest.raises(ValueError):
        PoolGroup(0, 4)
    with pytest.raises(ValueError):
        PoolGroup(2, 0)
    with pytest.raises(ValueError):
        PoolGroup("2", 4)
    with pytest.raises(ValueError):
        PoolGroup(2, -1)
    with pytest.raises(ValueError):
        SquadPool(0)
    with pytest.raises(ValueError):
        SquadPool(-3)


def test_recycle_invalidates_old_handle_reuses_slot_and_bumps_generation():
    g = PoolGroup(1, 4)
    h1 = g.alloc(0, "squad-A")
    sid1 = g.slot_of(h1)
    assert g.get(h1) == "squad-A"

    assert g.free(h1) is True

    # 旧句柄失效，且精确报“世代号”错误
    with pytest.raises(StaleGenerationError):
        g.resolve(h1)
    with pytest.raises(StaleGenerationError):
        g.free(h1)
    with pytest.raises(StaleGenerationError):
        g.get(h1)

    # 新句柄复用同一下标/物理槽位，世代号递增
    h2 = g.alloc(0, "squad-B")
    assert h2.index == h1.index
    assert g.slot_of(h2) == sid1
    assert h2.generation == h1.generation + 1 == 1
    assert g.get(h2) == "squad-B"

    # 旧句柄依旧失效，当前句柄有效
    with pytest.raises(StaleGenerationError):
        g.resolve(h1)
    assert g.resolve(h2) == h2
    assert g.generation_of(h2) == 1


def test_repeated_recycle_cycles_keep_bumping_generation():
    g = PoolGroup(1, 2)
    h = g.alloc(0)
    gens = [h.generation]
    for _ in range(5):
        g.free(h)
        h = g.alloc(0)
        gens.append(h.generation)
    assert gens == [0, 1, 2, 3, 4, 5]
    assert g.slot_of(h) == 0
    with pytest.raises(StaleGenerationError):
        g.resolve(Handle(0, 0, 0))


# --------------------------------------------------------------------------- #
# 2. LIFO 空闲表（分配顺序可测）
# --------------------------------------------------------------------------- #
def test_initial_allocation_order_is_ascending_indices():
    g = PoolGroup(1, 6)
    hs = [g.alloc(0) for _ in range(6)]
    assert [h.index for h in hs] == [0, 1, 2, 3, 4, 5]
    assert [g.slot_of(h) for h in hs] == [0, 1, 2, 3, 4, 5]


def test_lifo_reuse_order_matches_free_order_reversed():
    g = PoolGroup(1, 8)
    hs = [g.alloc(0) for _ in range(4)]  # 下标 0..3
    assert g.free_handle_stack()[-1] == 4  # 剩余栈顶是下一个新下标 4

    g.free(hs[0])  # 回收下标 0
    g.free(hs[2])  # 回收下标 2（最近回收 -> 栈顶）

    nxt = g.alloc(0)
    assert nxt.index == 2 and nxt.generation == 1  # LIFO 先取最近回收的 2
    nxt2 = g.alloc(0)
    assert nxt2.index == 0 and nxt2.generation == 1  # 再取 0


def test_physical_slot_lifo_reuse_same_slot():
    g = PoolGroup(1, 4)
    h0 = g.alloc(0)
    h1 = g.alloc(0)
    assert (g.slot_of(h0), g.slot_of(h1)) == (0, 1)
    g.free(h0)
    h2 = g.alloc(0)
    assert g.slot_of(h2) == 0  # 物理槽位也走 LIFO，复用刚回收的槽 0


# --------------------------------------------------------------------------- #
# 3. 分池 / 隔离
# --------------------------------------------------------------------------- #
def test_different_entity_types_have_separate_pools():
    g = PoolGroup(3, 16)
    infantry = g.alloc(0, "infantry")
    tank = g.alloc(1, "tank")
    air = g.alloc(2, "air")

    assert [h.pool for h in g.alive(0)] == [0]
    assert g.alive(1)[0].index == tank.index
    assert g.alive(2)[0].index == air.index
    assert g.used(0) == g.used(1) == g.used(2) == 1
    assert g.used() == 3
    assert g.get(infantry) == "infantry"
    assert g.get(tank) == "tank"
    assert g.get(air) == "air"


def test_instances_are_isolated():
    a = PoolGroup(2, 4)
    b = PoolGroup(2, 4)
    ha = a.alloc(0)
    hb = b.alloc(0)
    assert ha == hb == Handle(0, 0, 0)
    a.free(ha)
    assert a.alive(0) == []
    assert b.alive(0) == [hb]


def test_arbitrary_payloads_including_unhashable():
    g = PoolGroup(1, 4)
    payload = [1, 2, {"k": "v"}]
    h = g.alloc(0, payload)
    assert g.get(h) is payload
    g.compact()
    assert g.get(h) is payload


# --------------------------------------------------------------------------- #
# 4. 三类非法输入可区分报错
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("bad_pool", [-1, 3, 99, -100, "0", None, 1.0, True])
def test_bad_pool_raises_invalid_pool_error(bad_pool):
    g = PoolGroup(3, 8)
    with pytest.raises(InvalidPoolError) as ei:
        g.alloc(bad_pool)
    assert isinstance(ei.value, SquadPoolError)
    assert isinstance(ei.value, ValueError)
    assert "pool" in str(ei.value).lower()


@pytest.mark.parametrize("bad_index", [-1, 8, 99, "0", None, 1.0, True])
def test_bad_slot_raises_invalid_slot_error(bad_index):
    g = PoolGroup(2, 8)
    g.alloc(0)
    for call in (
        lambda: g.slot_of((0, bad_index, 0)),
        lambda: g.resolve((0, bad_index, 0)),
        lambda: g.free((0, bad_index, 0)),
    ):
        with pytest.raises(InvalidSlotError):
            call()


def test_bad_generation_raises_stale_generation_error():
    g = PoolGroup(2, 8)
    h = g.alloc(0)
    with pytest.raises(StaleGenerationError) as ei:
        g.resolve(Handle(0, h.index, 999))
    assert "generation" in str(ei.value).lower()
    with pytest.raises(StaleGenerationError):
        g.free((0, h.index, 1))  # 世代不匹配，实体仍存活


def test_three_error_categories_are_distinct_sibling_types():
    g = PoolGroup(2, 4)
    g.alloc(0)
    errors = []
    for fn in (
        lambda: g.alloc(9),
        lambda: g.slot_of((0, 7, 0)),
        lambda: g.resolve((0, 0, 5)),
    ):
        try:
            fn()
        except ValueError as exc:
            errors.append(exc)

    assert len(errors) == 3
    assert type(errors[0]) is InvalidPoolError
    assert type(errors[1]) is InvalidSlotError
    assert type(errors[2]) is StaleGenerationError

    for exc in errors:
        assert isinstance(exc, SquadPoolError)
        assert isinstance(exc, ValueError)

    assert not issubclass(InvalidPoolError, InvalidSlotError)
    assert not issubclass(InvalidSlotError, InvalidPoolError)
    assert not issubclass(InvalidPoolError, StaleGenerationError)
    assert not issubclass(InvalidSlotError, StaleGenerationError)

    assert BAD_POOL_MESSAGE != BAD_SLOT_MESSAGE
    assert BAD_SLOT_MESSAGE != BAD_GENERATION_MESSAGE
    assert "pool" in BAD_POOL_MESSAGE.lower()
    assert "slot" in BAD_SLOT_MESSAGE.lower()
    assert "generation" in BAD_GENERATION_MESSAGE.lower()


def test_exception_aliases_and_public_api_surface():
    assert squadpool.InvalidPool is InvalidPoolError
    assert squadpool.InvalidSlot is InvalidSlotError
    assert squadpool.StaleGeneration is StaleGenerationError
    assert squadpool.PoolHandle is Handle
    for name in (
        "SquadPool", "PoolGroup", "SquadPoolGroup", "PoolManager",
        "EntityPool", "SquadGroup", "PoolRegistry", "Handle", "PoolHandle",
        "SquadPoolError", "PoolError", "InvalidPoolError", "InvalidSlotError",
        "StaleGenerationError", "PoolExhaustedError",
        "BAD_POOL_MESSAGE", "BAD_SLOT_MESSAGE", "BAD_GENERATION_MESSAGE",
    ):
        assert hasattr(squadpool, name), name


# --------------------------------------------------------------------------- #
# 5. 跨池迁移：句柄有效、槽位不变、O(1)（计数可测）
# --------------------------------------------------------------------------- #
def test_migrate_keeps_handle_and_physical_slot_without_slot_realloc():
    g = PoolGroup(3, 16)
    h0 = g.alloc(0, "a")
    h1 = g.alloc(0, "b")
    h2 = g.alloc(0, "c")
    g.free(h1)  # 制造稀疏：池0 稠密数组发生 swap-remove

    slot_before = g.slot_alloc_count
    sid0 = g.slot_of(h0)

    moved = g.migrate(h0, 1)
    assert moved == Handle(1, h0.index, h0.generation)  # 仅池号变化
    assert moved.index == h0.index
    assert moved.generation == h0.generation
    assert g.slot_of(moved) == sid0                      # 物理槽位不变
    assert g.slot_alloc_count == slot_before              # 没有重新分配槽位
    assert g.get(moved) == "a"                            # 载荷随槽位保留

    moved2 = g.migrate(h2, 2)
    assert moved2 == Handle(2, h2.index, h2.generation)
    assert g.slot_of(moved2) == g.slot_of(h2)
    assert g.slot_alloc_count == slot_before
    assert g.get(moved2) == "c"

    # 池归属与稠密集合正确：h1 已回收，h0/h2 分别迁至池1/池2，池0 清空
    assert g.alive(0) == []
    assert [h.pool for h in g.alive(1)] == [1]
    assert [h.pool for h in g.alive(2)] == [2]
    assert g.migrate_count == 2
    assert g.stats()["migrated"] == 2

    # 同池迁移是 no-op，不计迁移数
    before = g.migrate_count
    assert g.migrate(moved, 1) == moved
    assert g.migrate_count == before


def test_migrate_is_o1_operation_counter_proof():
    """大批量存活实体下迁移只做常数次表操作：槽位分配计数恒定。"""
    g = PoolGroup(4, 2000)
    hs = [g.alloc(0) for _ in range(1000)]
    slot_allocs_after_setup = g.slot_alloc_count
    for h in hs[:500]:
        g.migrate(h, 1)
    assert g.slot_alloc_count == slot_allocs_after_setup
    assert g.migrate_count == 500
    # 迁移后所有句柄仍可解析
    for h in hs[:500]:
        nh = Handle(1, h.index, h.generation)
        assert g.resolve(nh).index == h.index


# --------------------------------------------------------------------------- #
# 6. 遍历期间延迟结算：不漏不重
# --------------------------------------------------------------------------- #
def test_traversal_context_defers_mutations_and_settles_after_exit():
    g = PoolGroup(1, 32)
    h0 = g.alloc(0, 0)
    h1 = g.alloc(0, 1)

    visited = []
    queue_len_inside = None
    with g.iterate(0) as snap:
        visited.extend(snap)
        h2 = g.alloc(0, 2)   # 遍历期间新增
        g.free(h0)           # 遍历期间回收
        h3 = g.alloc(0, 3)   # 遍历期间新增
        queue_len_inside = len(g.pending_queue())
        assert g._depth == 1
        # 快照固定为进入时刻的两个实体，顺序确定且无重复
        assert [h.index for h in snap] == [0, 1]
        assert len({h.index for h in snap}) == 2

    assert queue_len_inside == 3  # add/free/add 全部进了延迟队列

    # 结算后：被回收的 h0 旧句柄失效
    with pytest.raises(StaleGenerationError):
        g.resolve(h0)
    # 其余三个存活（h1 原快照 + h2/h3 延迟新增）
    assert sorted(g.alive_indices(0)) == [1, 2, 3]
    for h in (h1, h2, h3):
        assert g.resolve(h).generation == 0

    # 第二次遍历恰好访问 3 个，不漏不重
    second = []
    with g.iterate(0) as snap2:
        second.extend(h.index for h in snap2)
    assert sorted(second) == [1, 2, 3]
    assert len(second) == len(set(second)) == 3


def test_traversal_for_loop_style_and_break_settles():
    g = PoolGroup(1, 16)
    for _ in range(3):
        g.alloc(0)
    seen = []
    for h in g.iterate(0):
        seen.append(h.index)
        if h.index == 0:
            g.free(h)
    assert seen == [0, 1, 2]  # 快照顺序，每个一次
    assert sorted(g.alive_indices(0)) == [1, 2]
    assert g.free_count == 1


def test_traversal_break_still_flushes_queue():
    g = PoolGroup(1, 16)
    for _ in range(4):
        g.alloc(0)
    for h in g.iterate(0):
        g.free(h)
        break  # 提前退出生成器 -> finally 结算
    assert g.free_count == 1
    assert len(g.alive(0)) == 3


def test_traversal_visits_each_live_entity_once_randomized():
    rng = random.Random(7)
    g = PoolGroup(2, 500)
    live = []
    for _ in range(300):
        live.append(g.alloc(rng.randrange(2)))

    for _ in range(20):
        pool = rng.randrange(2)
        expected = sorted(h.index for h in g.alive(pool))
        seen = []
        with g.iterate(pool) as snap:
            seen = [h.index for h in snap]
            # 遍历中做少量变更（不应影响本次快照）
            if snap:
                g.free(snap[rng.randrange(len(snap))])
            g.alloc(pool)
        assert sorted(seen) == expected
        assert len(seen) == len(set(seen))
        # 每次遍历后静止守恒
        assert g.check_conservation()


# --------------------------------------------------------------------------- #
# 7. 整理（compact）
# --------------------------------------------------------------------------- #
def test_compact_packs_slots_keeps_all_handles_valid_and_alloc_conflict_free():
    g = PoolGroup(2, 16)
    h0 = g.alloc(0, "p0-0")
    h1 = g.alloc(0, "p0-1")
    h2 = g.alloc(0, "p0-2")
    h3 = g.alloc(0, "p0-3")
    h4 = g.alloc(0, "p0-4")
    g.free(h1)
    g.free(h3)
    t0 = g.alloc(1, "p1-0")  # 可能复用刚回收的句柄/槽位
    t1 = g.alloc(1, "p1-1")

    live_handles = [h0, h2, h4, t0, t1]
    live_names = ["p0-0", "p0-2", "p0-4", "p1-0", "p1-1"]

    assert g.compact() is True

    # 所有句柄仍有效，载荷原样可取
    for h, name in zip(live_handles, live_names):
        assert g.resolve(h) == h
        assert g.get(h) == name

    # 物理槽位被压紧为连续区间（池0 三个 -> {0,1,2}，池1 两个 -> {3,4}）
    p0_slots = sorted(g.slot_of(h) for h in (h0, h2, h4))
    p1_slots = sorted(g.slot_of(h) for h in (t0, t1))
    assert p0_slots == [0, 1, 2]
    assert p1_slots == [3, 4]
    assert sorted(g.dense_slots(0)) == [0, 1, 2]
    assert sorted(g.dense_slots(1)) == [3, 4]

    # 间接表与 slot_of 一致
    for h in live_handles:
        assert g.indirect_table()[h.index] == g.slot_of(h)

    # 后续分配进入压紧后的空闲区，不与存活槽位冲突
    new1 = g.alloc(0, "new-0")
    new2 = g.alloc(1, "new-1")
    used_slots = [g.slot_of(h) for h in live_handles]
    used_slots += [g.slot_of(new1), g.slot_of(new2)]
    assert len(used_slots) == len(set(used_slots)) == 7
    assert min(g.slot_of(new1), g.slot_of(new2)) >= 5
    assert g.get(new1) == "new-0" and g.get(new2) == "new-1"

    # 整理后继续回收/分配/迁移仍守恒且句柄可用
    g.free(new1)
    assert g.check_conservation()
    again = g.alloc(0, "again")
    assert g.get(again) == "again"
    assert g.check_conservation()


def test_compact_on_empty_pool_group_is_safe():
    g = PoolGroup(3, 8)
    assert g.compact() is True
    h = g.alloc(0)
    assert g.slot_of(h) == 0
    assert g.resolve(h) == Handle(0, 0, 0)


def test_squadpool_compact_keeps_integer_indices_valid():
    sp = SquadPool(8)
    a, b, c = sp.alloc(), sp.alloc(), sp.alloc()
    assert (a, b, c) == (0, 1, 2)
    assert sp.free(1) is True
    assert sorted(sp.alive()) == [0, 2]

    assert sp.compact() is True
    # 整数索引（句柄下标）不变且仍有效
    assert sp.handle(2) == Handle(0, 2, 0)
    assert sp.slot_of(2) in (0, 1)  # 物理槽位被压紧
    assert sorted(sp.alive()) == [0, 2]

    nxt = sp.alloc()
    assert isinstance(nxt, int)
    assert sp.free(nxt) is True
    assert sp.check_conservation()


# --------------------------------------------------------------------------- #
# 8. 统计守恒
# --------------------------------------------------------------------------- #
def test_stats_conservation_on_deterministic_mixed_sequence():
    g = PoolGroup(3, 64)
    h = g.alloc(0)
    g.alloc(0)
    g.alloc(1)
    g.free(Handle(0, 1, 0))   # 回收下标 1
    g.migrate(h, 2)           # 迁移下标 0 -> 池2
    st = g.stats()
    # allocs=3, frees=1, migrates=1, alive=2
    assert st["alloc_count"] == 3
    assert st["free_count"] == 1
    assert st["migrate_count"] == 1
    assert st["alive"] == 2
    assert abs(st["allocated"] - st["alive"] - st["freed"] - st["migrated"]) <= 1e-12
    assert st["conserved"] is True
    # 纯分配账本恒等式
    assert st["alloc_count"] == st["alive"] + st["free_count"]


def test_stats_conservation_randomized_long_workload():
    rng = random.Random(20261203)
    g = PoolGroup(4, 100_000)
    live = []
    for step in range(20_000):
        roll = rng.random()
        if roll < 0.45:
            live.append(g.alloc(rng.randrange(4), step))
        elif roll < 0.72 and live:
            idx = rng.randrange(len(live))
            g.free(live.pop(idx))
        elif live:
            idx = rng.randrange(len(live))
            h = live[idx]
            live[idx] = g.migrate(h, rng.randrange(4))

    st = g.stats()
    assert st["conserved"]
    assert abs(
        st["allocated"] - st["alive"] - st["freed"] - st["migrated"]
    ) <= 1e-12
    assert st["alloc_count"] == st["alive"] + st["free_count"]
    # 独立口径核对存活数
    assert sum(len(g.alive(p)) for p in range(4)) == st["alive"] == len(live)
    # 统计字典支持属性访问
    assert st.alive == st["alive"]


def test_stats_conservation_after_deferred_traversal_workload():
    g = PoolGroup(2, 1000)
    for i in range(500):
        g.alloc(i % 2)
    with g.iterate(0) as snap:
        for _ in range(50):
            g.alloc(0)
        for h in snap[:10]:
            g.free(h)
    st = g.stats()
    assert st["conserved"]
    assert abs(
        st["allocated"] - st["alive"] - st["freed"] - st["migrated"]
    ) <= 1e-12


# --------------------------------------------------------------------------- #
# 9. 性能：10 万次操作 ≤ 600 ms
# --------------------------------------------------------------------------- #
def test_perf_100k_mixed_operations_under_600ms():
    g = PoolGroup(4, 200_000)
    live = []
    t0 = time.perf_counter()
    for i in range(100_000):
        op = i % 4
        if op < 2:  # 50k 分配
            live.append(g.alloc(i % 4))
        elif op == 2 and live:  # 25k 回收
            g.free(live.pop())
        elif op == 3 and live:  # 25k 迁移
            h = live[-1]
            live[-1] = g.migrate(h, (h.pool + 1) % 4)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert g.stats()["conserved"]
    assert elapsed_ms <= 600.0, (
        "100k 次混合操作耗时 %.1f ms，超过 600 ms 预算" % elapsed_ms
    )


def test_perf_100k_alloc_free_cycles_fast():
    sp = SquadPool(100_000)
    t0 = time.perf_counter()
    for i in range(100_000):
        idx = sp.alloc()
        sp.free(idx)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert sp.used() == 0
    assert elapsed_ms <= 600.0, (
        "100k alloc/free 循环耗时 %.1f ms，超过 600 ms" % elapsed_ms
    )


# --------------------------------------------------------------------------- #
# 10. 题面 test_core 冒烟语义的回归
# --------------------------------------------------------------------------- #
def test_baseline_smoke_cases():
    assert isinstance(SquadPool(4).alloc(), int)
    s = SquadPool(4)
    s.alloc()
    assert isinstance(s.free(0), bool)
    assert isinstance(s.alive(), list)
    assert SquadPool(4).capacity() == 4
    assert isinstance(SquadPool(4).used(), int)
    with pytest.raises(ValueError):
        SquadPool(0)
    with pytest.raises(ValueError):
        SquadPool(4).free(99)

    s = SquadPool(4)
    s.alloc()
    s.alloc()
    s.free(0)
    assert s.alive() == [1]

    s = SquadPool(4)
    s.alloc()
    s.free(0)
    assert s.alloc() == 0  # LIFO 复用
