"""squadpool —— 小队编组池（分池句柄间接层 + 延迟回收 + 整理）。

架构分两层：

1. 句柄层：句柄是 ``Handle(pool, index, generation)`` 三元组。``index`` 是
   句柄表下标，句柄并不直接等于物理槽位——它必须经过 ``_dir`` 间接表才能
   解析到物理槽位 ``sid``。每一个句柄下标带世代号，回收结算时世代号递增，
   旧句柄因此永久失效；同一下标/槽位被 LIFO 空闲表重新分配时，新句柄携带
   递增后的世代号。

2. 物理层：每个实体类型（池）维护一条稠密存活物理槽位数组（swap-remove，
   增删 O(1) 且数组始终稠密）。物理槽位空间全局固定容量，分配走 LIFO 空闲
   表（栈式 pop，分配顺序确定可测）。不同实体类型使用不同池与不同稠密数组；
   跨池迁移只在两条稠密数组之间做 O(1) 搬移并改写归属，**不经过槽位分配器**，
   物理槽位号与句柄三元组（index/generation）都保持不变。

遍历语义：``iterate(pool)`` 进入遍历时取一份稠密快照；遍历期间发生的
alloc/free/migrate 全部进入延迟队列，退出遍历（或生成器耗尽）时按入队顺序
统一结算。因此本次遍历不漏访问快照内实体、不重复访问；遍历期间新增的实体
不会混入本次快照，结算后下一次遍历即可见。

整理（compact）：把所有存活物理槽位按池号、池内顺序重新压紧到
``[0, live_total)``，同步改写间接表与反向表；句柄下标与世代号不动，所以
所有已发出的句柄仍然有效；空闲物理槽位与空闲句柄表按 LIFO 重建，后续分配
不冲突。

统计守恒（结算静止状态下精确成立）：

    分配数(= alloc 次数 + migrate 次数) == 存活数 + 回收数 + 迁移数

三类错误可区分且互为兄弟类型（共同继承 ``SquadPoolError`` 与 ``ValueError``）：
非法池号 ``InvalidPoolError``、非法槽位 ``InvalidSlotError``、
非法/过期世代号 ``StaleGenerationError``。

仅使用 Python 标准库。
"""

from collections import namedtuple

__all__ = [
    # 主类（含题面 test_core.py 使用的 SquadPool）
    "SquadPool",
    "PoolGroup",
    "SquadPoolGroup",
    "PoolManager",
    "EntityPool",
    "SquadGroup",
    "PoolRegistry",
    # 句柄
    "Handle",
    "PoolHandle",
    "EntityHandle",
    "SquadHandle",
    # 异常层次
    "SquadPoolError",
    "PoolError",
    "PoolGroupError",
    "PoolExhaustedError",
    "InvalidPoolError",
    "InvalidPool",
    "BadPoolError",
    "PoolIdError",
    "InvalidSlotError",
    "InvalidSlot",
    "BadSlotError",
    "SlotError",
    "InvalidIndexError",
    "StaleGenerationError",
    "StaleGeneration",
    "StaleHandleError",
    "GenerationError",
    "InvalidGenerationError",
    "BadGenerationError",
    # 消息常量
    "BAD_POOL_MESSAGE",
    "BAD_SLOT_MESSAGE",
    "BAD_GENERATION_MESSAGE",
    # 统计对象
    "PoolStats",
]


# --------------------------------------------------------------------------- #
# 错误：三类非法输入可区分
# --------------------------------------------------------------------------- #
class SquadPoolError(ValueError):
    """squadpool 所有错误的共同基类（同时是 ValueError，可统一捕获）。"""


PoolError = SquadPoolError
PoolGroupError = SquadPoolError


class InvalidPoolError(SquadPoolError):
    """非法池号：池号不是正整数范围内的池标识（越界/类型错误）。"""


InvalidPool = InvalidPoolError
BadPoolError = InvalidPoolError
PoolIdError = InvalidPoolError


class InvalidSlotError(SquadPoolError):
    """非法槽位：槽位/句柄下标越界、类型错误或当前未分配。"""


InvalidSlot = InvalidSlotError
BadSlotError = InvalidSlotError
SlotError = InvalidSlotError
InvalidIndexError = InvalidSlotError


class StaleGenerationError(SquadPoolError):
    """非法世代号：句柄世代与槽位当前世代不一致（句柄已随回收失效）。"""


StaleGeneration = StaleGenerationError
StaleHandleError = StaleGenerationError
GenerationError = StaleGenerationError
InvalidGenerationError = StaleGenerationError
BadGenerationError = StaleGenerationError


class PoolExhaustedError(SquadPoolError):
    """池容量耗尽（没有空闲句柄/物理槽位）。"""


BAD_POOL_MESSAGE = "invalid pool id: pool must be an int in [0, num_pools)"
BAD_SLOT_MESSAGE = "invalid slot index: index must be an int in [0, capacity)"
BAD_GENERATION_MESSAGE = (
    "stale generation: handle generation does not match the slot's current generation"
)


def _is_real_int(value):
    """bool 是 int 的子类，但在本 API 中不算合法的编号/世代。"""
    return isinstance(value, int) and not isinstance(value, bool)


# --------------------------------------------------------------------------- #
# 句柄三元组
# --------------------------------------------------------------------------- #
class Handle(namedtuple("Handle", ["pool", "index", "generation"])):
    """（池号, 索引, 世代号）句柄；可解包、可下标，附带 ``gen`` 别名。"""

    __slots__ = ()

    @property
    def gen(self):
        return self.generation

    def __repr__(self):
        return "Handle(pool=%r, index=%r, generation=%r)" % (
            self.pool,
            self.index,
            self.generation,
        )


PoolHandle = Handle
EntityHandle = Handle
SquadHandle = Handle


class PoolStats(dict):
    """统计字典：同时支持 ``stats["alive"]`` 与 ``stats.alive`` 两种取值。"""

    __slots__ = ()

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name)


# --------------------------------------------------------------------------- #
# 遍历上下文：同时支持 ``with pool.iterate(p) as snap`` 与 ``for h in pool.iterate(p)``
# --------------------------------------------------------------------------- #
class _Traversal:
    def __init__(self, owner, pool, mapper=None):
        self._owner = owner
        self._pool = pool
        self._mapper = mapper
        self._snapshot = None

    def _build_snapshot(self):
        items = self._owner._snapshot_handles(self._pool)
        if self._mapper is not None:
            items = [self._mapper(item) for item in items]
        return items

    def __enter__(self):
        self._owner._begin_traversal()
        try:
            self._snapshot = self._build_snapshot()
        except Exception:
            self._owner._end_traversal()
            raise
        return self._snapshot

    def __exit__(self, exc_type, exc_value, traceback):
        self._owner._end_traversal()
        return False

    def __iter__(self):
        # 生成器式用法：进入时登记遍历，耗尽/中断时统一结算延迟队列。
        self._owner._begin_traversal()
        try:
            for item in self._build_snapshot():
                yield item
        finally:
            self._owner._end_traversal()


# --------------------------------------------------------------------------- #
# 分池句柄池
# --------------------------------------------------------------------------- #
DEFAULT_CAPACITY = 100_000


class PoolGroup:
    """多类型分池的句柄编组池。

    :param num_pools: 池（实体类型）数量，正整数。
    :param cap: 全局物理槽位/句柄下标容量，正整数。
    """

    def __init__(self, num_pools=None, cap=None, *, pools=None, capacity=None,
                 max_slots=None):
        if num_pools is None:
            num_pools = pools if pools is not None else 1
        if cap is None:
            cap = (
                capacity
                if capacity is not None
                else (max_slots if max_slots is not None else DEFAULT_CAPACITY)
            )
        if not _is_real_int(num_pools) or num_pools <= 0:
            raise SquadPoolError(
                "num_pools must be a positive int, got %r" % (num_pools,)
            )
        if not _is_real_int(cap) or cap <= 0:
            raise SquadPoolError(
                "capacity must be a positive int, got %r" % (cap,)
            )

        self._num_pools = num_pools
        self._cap = cap

        # ---- 句柄表（三元组中的 index 直接索引本表） ----
        self._h_gen = [0] * cap        # 每个句柄下标的世代号
        self._h_pool = [-1] * cap      # 句柄下标 -> 所属池；-1 表示该句柄空闲
        self._dir = list(range(cap))    # 间接表：句柄下标 -> 物理槽位 sid
        # 句柄 LIFO 空闲表：栈内容降序排列，pop() 先取 0
        self._free_h = [cap - 1 - i for i in range(cap)]

        # ---- 物理槽位表（稠密存活数组的元素是 sid） ----
        self._s_pool = [-1] * cap      # 物理槽位 -> 所属池；-1 表示空闲
        self._rev = list(range(cap))   # 反向表：物理槽位 -> 句柄下标
        self._pos = [-1] * cap         # 物理槽位 -> 在所属池稠密数组中的位置
        self._payload = [None] * cap   # 每个物理槽位携带的实体数据
        # 物理槽位 LIFO 空闲表
        self._free_s = [cap - 1 - i for i in range(cap)]

        # 每个池一条稠密存活物理槽位数组
        self._dense = [[] for _ in range(num_pools)]

        # ---- 遍历与延迟结算 ----
        self._depth = 0
        self._queue = []               # [("add", hid) | ("free", hid) | ("mig", hid, newp)]
        self._pending_free = set()
        self._pending_add = set()
        self._pending_mig = {}

        # ---- 守恒/操作计数（部分计数器供“操作计数可测”断言） ----
        self._allocs = 0               # 成功 alloc 次数
        self._frees = 0                # 已结算回收次数
        self._migrates = 0             # 已结算跨池迁移次数
        self._slot_allocs = 0          # 物理槽位分配次数（迁移不增加）
        self._traversal_visits = 0     # 历次遍历快照访问的实体总数
        self._last_compact = {"live": 0, "moved": 0}

    # ------------------------------------------------------------------ #
    # 基本属性
    # ------------------------------------------------------------------ #
    @property
    def num_pools(self):
        return self._num_pools

    @property
    def capacity(self):
        return self._cap

    @property
    def alloc_count(self):
        return self._allocs

    @property
    def free_count(self):
        return self._frees

    @property
    def migrate_count(self):
        return self._migrates

    @property
    def slot_alloc_count(self):
        """物理槽位分配次数；跨池迁移不重新分配槽位，此值不变。"""
        return self._slot_allocs

    @property
    def operation_count(self):
        return self._allocs + self._frees + self._migrates

    def capacity_of(self):
        return self._cap

    # ------------------------------------------------------------------ #
    # 校验与句柄解析（三类错误在此分流）
    # ------------------------------------------------------------------ #
    def _check_pool_id(self, pool):
        if not _is_real_int(pool) or pool < 0 or pool >= self._num_pools:
            raise InvalidPoolError("%s (got %r)" % (BAD_POOL_MESSAGE, pool))
        return pool

    def _check_index(self, index):
        if not _is_real_int(index) or index < 0 or index >= self._cap:
            raise InvalidSlotError("%s (got %r)" % (BAD_SLOT_MESSAGE, index))
        return index

    def _resolve(self, handle):
        """校验并解析句柄，返回 (pool, hid, generation)。

        检查顺序刻意让“回收后的旧句柄”落到世代错误（回收结算时世代已 +1），
        而从未分配的下标落到槽位错误，三类错误可区分。
        """
        if isinstance(handle, Handle):
            pool, hid, gen = handle.pool, handle.index, handle.generation
        else:
            try:
                if len(handle) != 3:  # noqa: E722 - 元组/列表长度校验
                    raise TypeError("handle must be a 3-tuple")
                pool, hid, gen = handle[0], handle[1], handle[2]
            except (TypeError, IndexError, KeyError):
                raise InvalidSlotError("malformed handle: %r" % (handle,))

        self._check_pool_id(pool)
        self._check_index(hid)

        if not _is_real_int(gen) or gen != self._h_gen[hid]:
            raise StaleGenerationError(
                "%s (handle generation=%r, current=%d)"
                % (BAD_GENERATION_MESSAGE, gen, self._h_gen[hid])
            )
        if self._h_pool[hid] == -1:
            raise InvalidSlotError("handle index %d is not allocated" % hid)
        return pool, hid, gen

    # 公开解析/白盒取址
    def resolve(self, handle):
        pool, hid, gen = self._resolve(handle)
        return Handle(pool, hid, gen)

    def slot_of(self, handle):
        """句柄经间接表解析到的物理槽位号。"""
        _, hid, _ = self._resolve(handle)
        return self._dir[hid]

    def index_of(self, handle):
        _, hid, _ = self._resolve(handle)
        return hid

    def generation_of(self, handle):
        _, hid, _ = self._resolve(handle)
        return self._h_gen[hid]

    # ------------------------------------------------------------------ #
    # 分配 / 回收
    # ------------------------------------------------------------------ #
    def alloc(self, pool=0, payload=None):
        """在指定池分配一个实体，返回 ``Handle(pool, index, generation)``。

        句柄下标与物理槽位各自从 LIFO 空闲表弹出并经间接表绑定。
        遍历期间调用时，稠密数组的插入延迟到遍历结束统一结算。
        """
        p = self._check_pool_id(pool)
        if not self._free_h or not self._free_s:
            raise PoolExhaustedError(
                "pool group exhausted (capacity=%d, num_pools=%d)"
                % (self._cap, self._num_pools)
            )

        hid = self._free_h.pop()
        sid = self._free_s.pop()

        self._dir[hid] = sid          # 间接表绑定
        self._rev[sid] = hid
        self._h_pool[hid] = p
        self._s_pool[sid] = p
        self._pos[sid] = -1
        self._payload[sid] = payload

        self._allocs += 1
        self._slot_allocs += 1

        if self._depth > 0:
            self._pending_add.add(hid)
            self._queue.append(("add", hid))
        else:
            self._insert_dense(p, sid)

        return Handle(p, hid, self._h_gen[hid])

    # 常见别名
    allocate = alloc
    spawn = alloc
    add = alloc

    def free(self, handle):
        """回收句柄。成功受理返回 True；界内但已在待回收队列返回 False；
        非法池号/槽位/世代抛出对应的可区分错误。"""
        _, hid, _ = self._resolve(handle)
        if hid in self._pending_free:
            return False
        if self._depth > 0:
            self._pending_free.add(hid)
            self._queue.append(("free", hid))
        else:
            self._settle_free(hid)
        return True

    release = free
    recycle = free
    remove = free
    destroy = free

    def free_index(self, index):
        """按句柄下标回收（供只有整数索引的旧版 API / 包装层使用）。"""
        self._check_index(index)
        if self._h_pool[index] == -1:
            return False
        return self.free(
            Handle(self._h_pool[index], index, self._h_gen[index])
        )

    def _insert_dense(self, pool, sid):
        dense = self._dense[pool]
        self._pos[sid] = len(dense)
        dense.append(sid)

    def _settle_free(self, hid):
        sid = self._dir[hid]
        pool = self._h_pool[hid]
        if pool != -1:
            dense = self._dense[pool]
            pos = self._pos[sid]
            if pos != -1:
                last_sid = dense.pop()
                if last_sid != sid:  # swap-remove：O(1) 保持稠密
                    dense[pos] = last_sid
                    self._pos[last_sid] = pos
            self._pos[sid] = -1
            self._s_pool[sid] = -1
            self._h_pool[hid] = -1

        self._h_gen[hid] += 1        # 世代递增：旧句柄失效
        self._payload[sid] = None
        self._free_h.append(hid)     # LIFO 空闲表
        self._free_s.append(sid)
        self._frees += 1

    # ------------------------------------------------------------------ #
    # 跨池迁移：O(1)，不重新分配物理槽位
    # ------------------------------------------------------------------ #
    def migrate(self, handle, new_pool):
        """把句柄实体迁移到 ``new_pool``。

        句柄的 index/generation 不变、经间接表解析到的物理槽位不变
        （``slot_alloc_count`` 不增加），只在两条稠密数组间 O(1) 搬移。
        返回携带新池号的同一句柄三元组。
        """
        new_p = self._check_pool_id(new_pool)
        _, hid, gen = self._resolve(handle)

        if hid in self._pending_free:
            raise InvalidSlotError(
                "handle %r is already pending free" % (handle,)
            )

        old_pool = self._h_pool[hid]
        if old_pool == new_p:
            return Handle(new_p, hid, gen)

        if self._depth > 0:
            self._pending_mig[hid] = new_p
            self._queue.append(("mig", hid, new_p))
        else:
            self._settle_migrate(hid, new_p)
        return Handle(new_p, hid, self._h_gen[hid])

    move = migrate
    transfer = migrate
    relocate = migrate

    def _settle_migrate(self, hid, new_pool):
        sid = self._dir[hid]
        old_pool = self._h_pool[hid]
        if old_pool == new_pool or old_pool == -1:
            return

        dense = self._dense[old_pool]
        pos = self._pos[sid]
        if pos != -1:  # 从旧池稠密数组 swap-remove
            last_sid = dense.pop()
            if last_sid != sid:
                dense[pos] = last_sid
                self._pos[last_sid] = pos
        self._pos[sid] = -1

        self._insert_dense(new_pool, sid)  # 追加进新池稠密数组
        self._s_pool[sid] = new_pool
        self._h_pool[hid] = new_pool
        self._migrates += 1

    # ------------------------------------------------------------------ #
    # 遍历（延迟队列统一结算）
    # ------------------------------------------------------------------ #
    def _begin_traversal(self):
        self._depth += 1

    def _end_traversal(self):
        self._depth -= 1
        if self._depth == 0:
            self._flush()

    def _flush(self):
        queue = self._queue
        self._queue = []
        self._pending_free.clear()
        self._pending_add.clear()
        self._pending_mig.clear()
        for entry in queue:
            op = entry[0]
            if op == "add":
                hid = entry[1]
                sid = self._dir[hid]
                if self._h_pool[hid] != -1 and self._pos[sid] == -1:
                    self._insert_dense(self._h_pool[hid], sid)
            elif op == "free":
                self._settle_free(entry[1])
            else:  # "mig"
                self._settle_migrate(entry[1], entry[2])

    def _snapshot_handles(self, pool):
        self._check_pool_id(pool)
        snap = []
        for sid in self._dense[pool]:
            hid = self._rev[sid]
            snap.append(Handle(pool, hid, self._h_gen[hid]))
        self._traversal_visits += len(snap)
        return snap

    def iterate(self, pool=0):
        """遍历指定池；返回可 ``with`` 或可 ``for`` 的遍历对象。

        快照为进入时刻的稠密存活句柄列表；遍历中的变更进延迟队列，
        遍历结束统一结算。
        """
        return _Traversal(self, pool)

    iter_pool = iterate
    traverse = iterate

    def snapshot(self, pool):
        """当前已结算状态下某池的存活句柄列表（不经过延迟队列）。"""
        return self._snapshot_handles(pool)

    def alive(self, pool):
        """某池存活句柄三元组列表（稠密顺序）。"""
        return self._snapshot_handles(pool)

    def alive_indices(self, pool):
        return [h.index for h in self._snapshot_handles(pool)]

    def foreach(self, pool, callback):
        """在一次延迟结算遍历中把快照传给 ``callback(snapshot)``。"""
        with self.iterate(pool) as snap:
            return callback(snap)

    for_each = foreach

    # ------------------------------------------------------------------ #
    # 实体数据
    # ------------------------------------------------------------------ #
    def get(self, handle):
        """取句柄对应实体载荷；迁移/整理后仍可经同一句柄取回。"""
        _, hid, _ = self._resolve(handle)
        return self._payload[self._dir[hid]]

    def set(self, handle, value):
        _, hid, _ = self._resolve(handle)
        self._payload[self._dir[hid]] = value
        return True

    put = set
    payload = get
    value_of = get

    # ------------------------------------------------------------------ #
    # 整理：压紧物理槽位，间接表改写，句柄全部保持有效
    # ------------------------------------------------------------------ #
    def compact(self):
        """把所有池的存活物理槽位压紧到 ``[0, live_total)``。

        句柄下标与世代号不变（三元组继续有效），仅改写 ``_dir``/``_rev``
        与稠密数组编号；空闲表按 LIFO 重建，后续分配不会与存活槽位冲突。
        返回 True。
        """
        if self._depth > 0:
            raise SquadPoolError(
                "compact() cannot run while a traversal is active; "
                "exit the iterate() block first so deferred ops settle"
            )
        old_to_new = {}
        new_dense = [[] for _ in range(self._num_pools)]
        next_sid = 0
        for pool in range(self._num_pools):
            for sid in self._dense[pool]:
                new_sid = next_sid
                old_to_new[sid] = new_sid
                new_dense[pool].append(new_sid)
                next_sid += 1
        live_total = next_sid

        new_payload = [None] * self._cap
        new_rev = [0] * self._cap
        new_pool_of_slot = [-1] * self._cap
        for old_sid, new_sid in old_to_new.items():
            hid = self._rev[old_sid]
            self._dir[hid] = new_sid          # 间接表改写到压紧后的槽位
            new_rev[new_sid] = hid
            new_payload[new_sid] = self._payload[old_sid]
            new_pool_of_slot[new_sid] = self._s_pool[old_sid]

        # 重建稠密数组位置表
        new_pos = [-1] * self._cap
        for pool in range(self._num_pools):
            for pos, sid in enumerate(new_dense[pool]):
                new_pos[sid] = pos

        self._dense = new_dense
        self._payload = new_payload
        self._rev = new_rev
        self._s_pool = new_pool_of_slot
        self._pos = new_pos

        # 物理空闲表：空闲槽位编号 [live_total, cap)，栈降序 -> pop 取最小
        self._free_s = [
            self._cap - 1 - i for i in range(self._cap - live_total)
        ]
        # 句柄空闲表：句柄下标不重编号；同样按 LIFO 确定性重建
        free_hids = [h for h in range(self._cap) if self._h_pool[h] == -1]
        self._free_h = sorted(free_hids, reverse=True)

        self._last_compact = {"live": live_total, "moved": len(old_to_new)}
        return True

    compact_all = compact
    defragment = compact
    pack = compact
    tighten = compact

    def compaction_info(self):
        return dict(self._last_compact)

    # ------------------------------------------------------------------ #
    # 查询 / 白盒观察（供顺序与间接层断言）
    # ------------------------------------------------------------------ #
    def used(self, pool=None):
        """存活实体数；给定池号时只数该池。遍历期间含已受理的延迟新增。"""
        if pool is None:
            return sum(len(d) for d in self._dense) + len(self._pending_add)
        self._check_pool_id(pool)
        return len(self._dense[pool]) + sum(
            1 for hid in self._pending_add if self._h_pool[hid] == pool
        )

    def free_slot_stack(self):
        """物理槽位 LIFO 空闲表的副本（栈顶为下一次 pop 的元素）。"""
        return list(self._free_s)

    def free_handle_stack(self):
        return list(self._free_h)

    def indirect_table(self):
        """句柄下标 -> 物理槽位 的间接表副本。"""
        return list(self._dir)

    def generation_table(self):
        return list(self._h_gen)

    def dense_slots(self, pool):
        return list(self._dense[pool])

    def pending_queue(self):
        return list(self._queue)

    # ------------------------------------------------------------------ #
    # 守恒统计
    # ------------------------------------------------------------------ #
    def stats(self):
        """守恒统计。

        账本约定：``allocated = alloc 次数 + migrate 次数``（每次跨池迁移
        也是一次池内分配归属），则静止状态下精确满足
        ``allocated == alive + freed + migrated``（误差 ≤ 1e-12）。
        纯分配次数另以 ``alloc_count`` 给出，且恒有
        ``alloc_count == alive + freed``。
        """
        alive = sum(len(d) for d in self._dense)
        allocated = self._allocs + self._migrates
        gap = abs(allocated - alive - self._frees - self._migrates)
        return PoolStats(
            allocated=allocated,
            total_allocated=allocated,
            assignment_count=allocated,
            alloc_count=self._allocs,
            allocs=self._allocs,
            allocations=self._allocs,
            alloc_total=self._allocs,
            alive=alive,
            living=alive,
            live_count=alive,
            active=alive,
            freed=self._frees,
            free_count=self._frees,
            frees=self._frees,
            recycled=self._frees,
            migrated=self._migrates,
            migrate_count=self._migrates,
            migrations=self._migrates,
            moves=self._migrates,
            slot_alloc_count=self._slot_allocs,
            slot_allocs=self._slot_allocs,
            traversal_visits=self._traversal_visits,
            conservation_gap=gap,
            conserved=gap <= 1e-12,
            num_pools=self._num_pools,
            capacity=self._cap,
        )

    def conservation_gap(self):
        return float(self.stats()["conservation_gap"])

    def check_conservation(self):
        return bool(self.stats()["conserved"])


# 富分池层的常见命名别名
SquadPoolGroup = PoolGroup
PoolManager = PoolGroup
EntityPool = PoolGroup
SquadGroup = PoolGroup
PoolRegistry = PoolGroup


# --------------------------------------------------------------------------- #
# 题面 test_core.py 要求的整数索引 API（单池包装）
# --------------------------------------------------------------------------- #
class SquadPool:
    """固定容量单池：``alloc() -> int``、``free(idx) -> bool``、
    ``alive() -> list[int]``，另有 ``capacity()/used()``。

    内部复用 :class:`PoolGroup` 的完整间接层（池号恒为 0），并把富句柄/
    延迟遍历/整理/统计能力以整数索引形式暴露。
    """

    def __init__(self, cap):
        if not _is_real_int(cap) or cap <= 0:
            raise ValueError(
                "capacity must be a positive int, got %r" % (cap,)
            )
        self._cap = cap
        self._group = PoolGroup(1, cap)

    def alloc(self):
        """分配并返回存活索引（句柄下标）；顺序走 LIFO。"""
        return self._group.alloc(0).index

    def free(self, idx):
        """回收索引。越界/类型非法抛 InvalidSlotError（ValueError 子类）；
        索引在界内但当前不存活返回 False；成功回收返回 True。"""
        return self._group.free_index(idx)

    def alive(self):
        """当前存活索引列表（稠密顺序的副本）。"""
        return [handle.index for handle in self._group.alive(0)]

    def capacity(self):
        return self._cap

    def used(self):
        return self._group.used(0)

    def generation(self, idx):
        self._group._check_index(idx)
        if self._group._h_pool[idx] == -1:
            raise InvalidSlotError(
                "slot index %d is not allocated" % idx
            )
        return self._group._h_gen[idx]

    def handle(self, idx):
        """整数索引对应的三元组句柄 ``(0, idx, generation)``。"""
        self._group._check_index(idx)
        if self._group._h_pool[idx] == -1:
            raise InvalidSlotError(
                "slot index %d is not allocated" % idx
            )
        return Handle(0, idx, self._group._h_gen[idx])

    def slot_of(self, idx):
        """索引经间接表解析到的物理槽位。"""
        return self._group.slot_of(self.handle(idx))

    def iterate(self):
        """遍历存活索引快照；期间 alloc/free 延迟结算。"""
        return _Traversal(self._group, 0, mapper=lambda h: h.index)

    def foreach(self, callback):
        with self.iterate() as indices:
            return callback(indices)

    def compact(self):
        """压紧物理槽位；所有整数索引/句柄仍有效。"""
        return self._group.compact()

    def stats(self):
        return self._group.stats()

    def conservation_gap(self):
        return self._group.conservation_gap()

    def check_conservation(self):
        return self._group.check_conservation()

    # 白盒/别名透传
    @property
    def group(self):
        return self._group
