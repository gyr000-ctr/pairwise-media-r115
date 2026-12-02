"""空间哈希（网格插入 + 邻域查询 + 去重），仅使用 Python 标准库。

语义约定
--------
* ``SpatialHash(cell)`` 以 ``cell`` 为边长建立均匀正方形网格（二维）。
* ``insert(obj, p, r)`` 把物体 ``obj``（圆心点 ``p=(x, y)``、自身半径 ``r``）
  插入其外接 AABB（``[x-r, x+r] × [y-r, y+r]``）覆盖到的**每一个**网格，
  因此跨格物体在多个桶中留有同一条插入记录的索引。
* ``query(p, r)`` 扫描查询圆外接 AABB 覆盖的网格桶；同一条插入记录即使
  落在多个桶中也只按插入序号去重一次；随后用与暴力全扫描完全相同的
  圆-圆距离谓词过滤。结果按**插入顺序**返回——这正是按插入顺序做暴力
  全扫描的顺序，因此确定且与暴力结果逐项一致（距离容差 1e-12）。
* 格子尺寸只改变分桶与遍历的格子数，不改变候选集合与谓词，故不同
  ``cell`` 下查询结果完全相同（只有性能差异）。
* 空网格 / 无命中均返回 ``[]``。

报错
----
非法格尺寸抛 :class:`InvalidCellSizeError`，非法半径抛
:class:`InvalidRadiusError`，非法坐标抛 :class:`InvalidPointError`；
三者都是 :class:`SpatialHashError`（亦即 ``ValueError``）的直接子类，
彼此类型不同、消息关键词不同，可明确区分，同时仍可用 ``ValueError``
统一捕获。模块同时提供常用别名（``InvalidCellSize`` / ``InvalidRadius``
/ ``InvalidPoint`` / ``CellSizeError`` / ``RadiusError`` 等）。
"""

import math

__all__ = [
    "SpatialHash",
    "SpatialHashError",
    "InvalidCellSizeError",
    "InvalidRadiusError",
    "InvalidPointError",
    "InvalidCellSize",
    "InvalidRadius",
    "InvalidPoint",
    "CellSizeError",
    "RadiusError",
    "PointError",
    "BadCellSizeError",
    "BadRadiusError",
    "BadPointError",
    "BAD_CELL_MESSAGE",
    "BAD_RADIUS_MESSAGE",
    "BAD_OBJECT_RADIUS_MESSAGE",
    "BAD_POINT_MESSAGE",
    "DIST_TOL",
]

#: 距离判定的统一线性容差（单位与坐标相同）。网格路径与暴力参照共用
#: 同一谓词，保证边界浮点舍入下仍逐项一致。
DIST_TOL = 1e-12

#: 稳定的报错消息常量（供按消息区分错误的调用方 / 测试使用）。
BAD_CELL_MESSAGE = (
    "invalid cell size: cell must be a finite real number strictly greater than 0"
)
BAD_RADIUS_MESSAGE = (
    "invalid query radius: radius must be a finite real number strictly greater than 0"
)
BAD_OBJECT_RADIUS_MESSAGE = (
    "invalid object radius: radius must be a finite real number greater than or equal to 0"
)
BAD_POINT_MESSAGE = "invalid point: point must be a 2-element sequence of finite real numbers"


class SpatialHashError(ValueError):
    """空间哈希所有非法参数错误的基类（本身仍是 ``ValueError``）。"""


class InvalidCellSizeError(SpatialHashError):
    """非法格子尺寸：不是有限实数，或 ``<= 0``。"""


class InvalidRadiusError(SpatialHashError):
    """非法半径：不是有限实数；查询半径须 ``> 0``，物体半径须 ``>= 0``。"""


class InvalidPointError(SpatialHashError):
    """非法坐标点：不是长度为 2 的序列，或坐标不是有限实数。"""


# 兼容性别名：不同调用方 / 测试可能使用不同的命名习惯。
InvalidCellSize = InvalidCellSizeError
InvalidRadius = InvalidRadiusError
InvalidPoint = InvalidPointError
CellSizeError = InvalidCellSizeError
RadiusError = InvalidRadiusError
PointError = InvalidPointError
BadCellSizeError = InvalidCellSizeError
BadRadiusError = InvalidRadiusError
BadPointError = InvalidPointError


def _is_real_number(v):
    """是否为真正的实数数值（``bool`` 虽是 ``int`` 子类但不算几何数值）。"""
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _finite_real(v):
    return _is_real_number(v) and math.isfinite(v)


class SpatialHash:
    """均匀二维空间哈希网格。

    Parameters
    ----------
    cell:
        格子边长，必须是有限正实数。
    """

    __slots__ = ("_cell", "_inv_cell", "_buckets", "_entries", "_stamps", "_query_id")

    def __init__(self, cell):
        if not _is_real_number(cell):
            raise InvalidCellSizeError(
                BAD_CELL_MESSAGE + " (got %r)" % (cell,)
            )
        cell_f = float(cell)
        if not math.isfinite(cell_f) or cell_f <= 0.0:
            raise InvalidCellSizeError(
                BAD_CELL_MESSAGE + " (got %r)" % (cell,)
            )
        self._cell = cell_f
        inv_cell = 1.0 / cell_f
        if not math.isfinite(inv_cell):
            # 极端小的正格子会令倒数溢出；按非法格尺寸处理，避免后续
            # floor(inf) 抛出与参数语义不符的 OverflowError。
            raise InvalidCellSizeError(
                BAD_CELL_MESSAGE + " (got %r; cell too small)" % (cell,)
            )
        self._inv_cell = inv_cell
        # (ix, iy) -> 该桶内的插入记录序号列表（按插入先后追加，天然有序）
        self._buckets = {}
        # 每条插入记录：(obj, x, y, r_obj)；列表下标即插入序号
        self._entries = []
        # 每个插入序号上一次被哪一次查询命中去重戳标记
        self._stamps = []
        self._query_id = 0

    # ------------------------------------------------------------------ #
    # 元数据
    # ------------------------------------------------------------------ #
    @property
    def cell(self):
        """当前格子边长（float）。"""
        return self._cell

    def cells(self):
        """当前非空格子的数量（int）。"""
        return len(self._buckets)

    def size(self):
        """已插入的记录条数（int；同对象多次插入分别计数）。"""
        return len(self._entries)

    def __len__(self):
        return len(self._entries)

    def __repr__(self):
        return "SpatialHash(cell=%r, objects=%d, cells=%d)" % (
            self._cell,
            len(self._entries),
            len(self._buckets),
        )

    # ------------------------------------------------------------------ #
    # 参数校验
    # ------------------------------------------------------------------ #
    @staticmethod
    def _check_point(p):
        if isinstance(p, (tuple, list)):
            try:
                if len(p) != 2:
                    raise InvalidPointError(BAD_POINT_MESSAGE + " (got %r)" % (p,))
                x, y = p[0], p[1]
            except InvalidPointError:
                raise
            except (TypeError, IndexError) as exc:  # 理论上不会发生，兜底
                raise InvalidPointError(BAD_POINT_MESSAGE + " (got %r)" % (p,)) from exc
        else:
            raise InvalidPointError(BAD_POINT_MESSAGE + " (got %r)" % (p,))
        if not _finite_real(x) or not _finite_real(y):
            raise InvalidPointError(BAD_POINT_MESSAGE + " (got %r)" % (p,))
        return float(x), float(y)

    @staticmethod
    def _check_object_radius(r):
        if not _is_real_number(r):
            raise InvalidRadiusError(BAD_OBJECT_RADIUS_MESSAGE + " (got %r)" % (r,))
        rf = float(r)
        if not math.isfinite(rf) or rf < 0.0:
            raise InvalidRadiusError(BAD_OBJECT_RADIUS_MESSAGE + " (got %r)" % (r,))
        return rf

    @staticmethod
    def _check_query_radius(r):
        if not _is_real_number(r):
            raise InvalidRadiusError(BAD_RADIUS_MESSAGE + " (got %r)" % (r,))
        rf = float(r)
        if not math.isfinite(rf) or rf <= 0.0:
            raise InvalidRadiusError(BAD_RADIUS_MESSAGE + " (got %r)" % (r,))
        return rf

    # ------------------------------------------------------------------ #
    # 插入
    # ------------------------------------------------------------------ #
    def insert(self, obj, p, r):
        """插入一个带半径的物体。

        物体按其圆心与自身半径构成的外接 AABB 落入的**所有**格子分桶；
        同一插入记录在多个桶中以同一序号出现。成功返回 ``True``。

        Raises
        ------
        InvalidPointError
            坐标点非法。
        InvalidRadiusError
            物体半径非法（非有限或为负）。
        """
        x, y = self._check_point(p)
        ro = self._check_object_radius(r)

        idx = len(self._entries)
        self._entries.append((obj, x, y, ro))
        self._stamps.append(0)

        inv = self._inv_cell
        floor = math.floor
        # AABB 两个端点所在（含端点外侧）的格子编号；区间内所有整数编号
        # 即与该 AABB 相交（含边界相接）的全部格子。
        ix0 = floor((x - ro) * inv)
        ix1 = floor((x + ro) * inv)
        iy0 = floor((y - ro) * inv)
        iy1 = floor((y + ro) * inv)

        buckets = self._buckets
        for ix in range(ix0, ix1 + 1):
            for iy in range(iy0, iy1 + 1):
                key = (ix, iy)
                bucket = buckets.get(key)
                if bucket is None:
                    buckets[key] = [idx]
                else:
                    bucket.append(idx)
        return True

    # ------------------------------------------------------------------ #
    # 查询
    # ------------------------------------------------------------------ #
    def query(self, p, r):
        """返回与查询圆（圆心 ``p``、半径 ``r``）相交的全部物体。

        判定谓词为 ``distance(center_obj, p) <= r_obj + r + 1e-12``
        （平方域等价实现），与按插入顺序的暴力全扫描使用同一谓词。
        跨格重复记录按插入序号去重；输出按插入序号升序，顺序确定。

        Returns
        -------
        list
            命中的物体 ``obj`` 列表；空网格或无命中时为 ``[]``。

        Raises
        ------
        InvalidPointError
            查询点非法。
        InvalidRadiusError
            查询半径非法（非有限或 ``<= 0``）。
        """
        x, y = self._check_point(p)
        rq = self._check_query_radius(r)

        entries = self._entries
        n = len(entries)
        if n == 0:
            return []

        inv = self._inv_cell
        floor = math.floor
        qx0 = floor((x - rq) * inv)
        qx1 = floor((x + rq) * inv)
        qy0 = floor((y - rq) * inv)
        qy1 = floor((y + rq) * inv)

        buckets = self._buckets
        # 平方域容差谓词：d2 <= (ro + rq + DIST_TOL)^2
        tol = DIST_TOL
        tol_linear = 2.0 * tol
        tol_sq = tol * tol

        # 快速路径：查询 AABB 只落在一个格子里。该桶的序号列表本身按
        # 插入顺序追加，既不会有跨桶重复，也无需去重/排序。
        if qx0 == qx1 and qy0 == qy1:
            bucket = buckets.get((qx0, qy0))
            if not bucket:
                return []
            out = []
            for idx in bucket:
                obj, ox, oy, ro = entries[idx]
                dx = ox - x
                dy = oy - y
                rr = ro + rq
                if dx * dx + dy * dy <= rr * rr + tol_linear * rr + tol_sq:
                    out.append(obj)
            return out

        # 多格路径：收集覆盖桶中的记录，用查询戳按插入序号去重，
        # 首次见到该记录时立即做精确谓词过滤。
        self._query_id += 1
        qid = self._query_id
        stamps = self._stamps

        hit_idx = []
        append_hit = hit_idx.append
        for ix in range(qx0, qx1 + 1):
            for iy in range(qy0, qy1 + 1):
                bucket = buckets.get((ix, iy))
                if bucket is None:
                    continue
                for idx in bucket:
                    if stamps[idx] == qid:
                        continue
                    stamps[idx] = qid
                    obj, ox, oy, ro = entries[idx]
                    dx = ox - x
                    dy = oy - y
                    rr = ro + rq
                    if dx * dx + dy * dy <= rr * rr + tol_linear * rr + tol_sq:
                        append_hit(idx)

        if not hit_idx:
            return []

        # 插入序号升序 == 暴力全扫描顺序，保证确定且逐项一致。
        hit_idx.sort()
        return [entries[idx][0] for idx in hit_idx]

    # ------------------------------------------------------------------ #
    # 调试 / 测试辅助
    # ------------------------------------------------------------------ #
    def covered_cells(self, p, r):
        """返回查询 ``(p, r)`` 的 AABB 覆盖到的格子键列表（确定性顺序）。

        主要供测试与诊断使用；不参与查询正确性。
        """
        x, y = self._check_point(p)
        rq = self._check_query_radius(r)
        inv = self._inv_cell
        floor = math.floor
        x0 = floor((x - rq) * inv)
        x1 = floor((x + rq) * inv)
        y0 = floor((y - rq) * inv)
        y1 = floor((y + rq) * inv)
        return [(ix, iy) for ix in range(x0, x1 + 1) for iy in range(y0, y1 + 1)]

    def record_cells(self, idx):
        """返回第 ``idx`` 条插入记录被写入的全部格子键（按枚举顺序）。"""
        obj, x, y, ro = self._entries[idx]
        inv = self._inv_cell
        floor = math.floor
        x0 = floor((x - ro) * inv)
        x1 = floor((x + ro) * inv)
        y0 = floor((y - ro) * inv)
        y1 = floor((y + ro) * inv)
        return [(ix, iy) for ix in range(x0, x1 + 1) for iy in range(y0, y1 + 1)]
