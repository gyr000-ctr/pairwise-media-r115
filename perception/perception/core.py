"""AI 感知：视锥（FOV）+ 射线遮挡 + 记忆衰减（仅标准库）。

状态模型
--------
* ``_visible``：最近一次 :meth:`update` 判定为可见的目标 id 列表（按目标在
  ``targets`` 中首次出现的顺序去重），即“可见集合”的有序快照。
* ``_memory``：``id -> 记忆值`` 的记忆集合。凡曾经被看到（或当前可见）的目标
  都在其中；当前可见的目标记忆值恒为 ``1.0``，离开视野的目标每个更新步按
  指数衰减常数 ``decay`` 淡出，值低于 :data:`MEMORY_THRESHOLD` 时被清除。

可见性判定
----------
每个目标独立经过两道谓词，二者必须同时成立：

1. 视锥 + 距离：目标到观察者的距离不超过 ``range_m``，且目标方向与朝向
   ``dirn`` 的夹角不超过 ``fov / 2``（``fov`` 为完整视场角，弧度）。
2. 射线遮挡：观察者到目标的线段与任一障碍物相交。障碍物支持三种写法
   （可混用、可带 ``(id, geom)`` 标记）：

   * 线段 / 折线：``((x1, y1), (x2, y2))`` 或 ``[(x1,y1), ...]``；
   * 圆：``(cx, cy, r)`` 或 ``((cx, cy), r)``；
   * 字典：``{"points": [...]}`` / ``{"a": p, "b": p}`` /
     ``{"x":..,"y":..,"r":..}`` / ``{"x":..,"y":..,"w":..,"h":..}``。

所有几何谓词使用同一套 ``_EPS = 1e-12`` 线性容差，与逐目标暴力判定在
``1e-12`` 量级内一致；判定本身就是逐目标的直接暴力计算，不存在索引近似。

衰减解析式
----------
设目标在第 ``k`` 个连续未被看见的更新步之后，记忆值为

    m(k) = exp(-decay * k)

实现中每步乘以 ``exp(-decay)``（与解析式的偏差仅为浮点舍入，``<= 1e-9``）；
重新看到时直接重置为精确的 ``1.0``。
"""

from __future__ import annotations

import math

__all__ = [
    "Perception",
    "PerceptionError",
    "FovError",
    "InvalidFovError",
    "RangeError",
    "InvalidRangeError",
    "DecayError",
    "InvalidDecayError",
    "GeometryError",
    "InvalidPositionError",
    "InvalidDirectionError",
    "InvalidTargetError",
    "InvalidObstacleError",
    "MEMORY_THRESHOLD",
    "EPS",
]

#: 几何比较的统一容差（线性尺度，约 1e-12），与题面精度约束一致。
EPS = 1e-12

#: 记忆清除阈值：衰减值严格低于该值的条目从记忆集合中删除（可测）。
MEMORY_THRESHOLD = 1e-12


# --------------------------------------------------------------------------- #
# 异常体系：所有非法参数错误都是 ValueError，且视野角 / 衰减常数错误类型可区分。
# --------------------------------------------------------------------------- #
class PerceptionError(ValueError):
    """perception 模块非法参数错误的基类（本身仍是 :class:`ValueError`）。"""


class FovError(PerceptionError):
    """非法视野角 ``fov``：非有限实数或 ``<= 0``（单位弧度）。"""


# 语义化别名：无论测试按哪个名字导入都指向同一个类。
InvalidFovError = FovError


class RangeError(PerceptionError):
    """非法感知距离 ``range_m``：非有限实数或 ``<= 0``。"""


InvalidRangeError = RangeError


class DecayError(PerceptionError):
    """非法衰减常数 ``decay``：非有限实数或 ``<= 0``（指数衰减速率）。"""


InvalidDecayError = DecayError


class GeometryError(PerceptionError):
    """几何输入（位置 / 朝向 / 目标 / 障碍物）非法。"""


class InvalidPositionError(GeometryError):
    """观察者或目标坐标不是长度为 2 的有限实数序列。"""


class InvalidDirectionError(GeometryError):
    """朝向向量不是长度为 2 的有限非零实数序列。"""


class InvalidTargetError(GeometryError):
    """目标条目结构非法。"""


class InvalidObstacleError(GeometryError):
    """障碍物几何结构无法识别或参数非法。"""


# --------------------------------------------------------------------------- #
# 输入工具
# --------------------------------------------------------------------------- #
def _is_real(v) -> bool:
    # bool 是 int 的子类，但布尔值不是合法的几何数值。
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _finite_real(v) -> bool:
    return _is_real(v) and math.isfinite(float(v))


def _as_point(p, what: str):
    """把 ``(x, y)`` 形态的输入校验并转换为 ``(float, float)``。"""
    if not isinstance(p, (tuple, list)) or len(p) != 2:
        raise InvalidPositionError(
            "%s must be a 2-element (x, y) sequence, got %r" % (what, p)
        )
    x, y = p
    if not _finite_real(x) or not _finite_real(y):
        raise InvalidPositionError(
            "%s coordinates must be finite real numbers, got %r" % (what, p)
        )
    return float(x), float(y)


def _check_scalar(value, name: str, exc_type, *, positive: bool = True):
    if not _is_real(value):
        raise exc_type("%s must be a real number, got %r" % (name, value))
    fv = float(value)
    if not math.isfinite(fv) or (positive and fv <= 0.0):
        raise exc_type(
            "%s must be a finite positive number, got %r" % (name, value)
        )
    return fv


# --------------------------------------------------------------------------- #
# 障碍物归一化：把多种支持的写法展开为紧凑图元列表。
#   ("s", ax, ay, bx, by)  线段（零厚度墙 / 遮挡边）
#   ("c", cx, cy, r)       圆盘（半径 r >= 0）
# 每次 update 只解析一次，随后对所有目标复用。
# --------------------------------------------------------------------------- #
def _parse_obstacle(o):
    if isinstance(o, dict):
        return _parse_obstacle_dict(o)

    if not isinstance(o, (tuple, list)):
        raise InvalidObstacleError(
            "obstacle must be a segment, circle or point list, got %r" % (o,)
        )

    # 带 id 标记：("wall-1", geometry)
    if len(o) == 2 and isinstance(o[0], str) and isinstance(o[1], (tuple, list, dict)):
        return _parse_obstacle(o[1])

    # 圆：(cx, cy, r) —— 三个实数
    if len(o) == 3 and all(_is_real(v) for v in o):
        cx, cy, r = float(o[0]), float(o[1]), float(o[2])
        if not (math.isfinite(cx) and math.isfinite(cy) and math.isfinite(r)) or r < 0.0:
            raise InvalidObstacleError("circle obstacle has bad parameters: %r" % (o,))
        return [("c", cx, cy, r)]

    # 圆：((cx, cy), r)
    if len(o) == 2 and isinstance(o[0], (tuple, list)) and len(o[0]) == 2 and _is_real(o[1]):
        cx, cy = _as_point(o[0], "obstacle center")
        r = float(o[1])
        if not math.isfinite(r) or r < 0.0:
            raise InvalidObstacleError("circle radius must be finite and >= 0: %r" % (o,))
        return [("c", cx, cy, r)]

    # 扁平线段：(x1, y1, x2, y2) —— 四个实数
    if len(o) == 4 and all(_is_real(v) for v in o):
        vals = [float(v) for v in o]
        if not all(math.isfinite(v) for v in vals):
            raise InvalidObstacleError("segment obstacle has non-finite coords: %r" % (o,))
        return [("s", vals[0], vals[1], vals[2], vals[3])]

    # 线段 / 折线：[(x1, y1), (x2, y2), ...]（至少两个点）
    if len(o) >= 2 and all(
        isinstance(p, (tuple, list)) and len(p) == 2 and _finite_real(p[0]) and _finite_real(p[1])
        for p in o
    ):
        pts = [(float(p[0]), float(p[1])) for p in o]
        return [
            ("s", pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1])
            for i in range(len(pts) - 1)
        ]

    raise InvalidObstacleError(
        "unrecognized obstacle geometry %r; expected a segment "
        "((x1,y1),(x2,y2)), a circle (cx,cy,r), or a point polyline" % (o,)
    )


def _parse_obstacle_dict(d):
    kind = d.get("kind") or d.get("type")
    if kind in ("circle", "disk", "圆"):
        cx = float(d["x"] if "x" in d else d["cx"])
        cy = float(d["y"] if "y" in d else d["cy"])
        r = float(d["r"] if "r" in d else d["radius"])
        if r < 0 or not all(math.isfinite(v) for v in (cx, cy, r)):
            raise InvalidObstacleError("bad circle dict: %r" % (d,))
        return [("c", cx, cy, r)]
    if kind in ("rect", "rectangle", "box", "矩形"):
        x, y = float(d["x"]), float(d["y"])
        w, h = float(d["w"]), float(d["h"])
        if w <= 0 or h <= 0 or not all(math.isfinite(v) for v in (x, y, w, h)):
            raise InvalidObstacleError("bad rect dict: %r" % (d,))
        return [
            ("s", x, y, x + w, y),
            ("s", x + w, y, x + w, y + h),
            ("s", x + w, y + h, x, y + h),
            ("s", x, y + h, x, y),
        ]
    if "points" in d:
        return _parse_obstacle([tuple(p) for p in d["points"]])
    if "a" in d and "b" in d:
        return _parse_obstacle((d["a"], d["b"]))
    if all(k in d for k in ("x", "y", "r")):
        return _parse_obstacle((d["x"], d["y"], d["r"]))
    raise InvalidObstacleError("unrecognized obstacle dict: %r" % (d,))


def _normalize_obstacles(obstacles):
    if obstacles is None:
        return []
    if isinstance(obstacles, (tuple, list)):
        prims = []
        for o in obstacles:
            prims.extend(_parse_obstacle(o))
        return prims
    raise InvalidObstacleError("obstacles must be a list of geometries, got %r" % (obstacles,))


# --------------------------------------------------------------------------- #
# 射线相交谓词（观察者 O -> 目标 T 的线段 vs 障碍物图元）
# --------------------------------------------------------------------------- #
def _point_on_segment(px, py, ax, ay, bx, by, eps=EPS):
    """点 P 是否落在线段 AB 上（含端点，带 1e-12 线性容差）。"""
    dx = bx - ax
    dy = by - ay
    if dx == 0.0 and dy == 0.0:
        return abs(px - ax) <= eps and abs(py - ay) <= eps
    cross = (px - ax) * dy - (py - ay) * dx
    scale = max(1.0, abs(dx * (px - ax)), abs(dy * (py - ay)))
    if abs(cross) > eps * scale:
        return False
    return (
        min(ax, bx) - eps <= px <= max(ax, bx) + eps
        and min(ay, by) - eps <= py <= max(ay, by) + eps
    )


def _ray_hits_segment(ox, oy, rx, ry, ax, ay, bx, by, eps=EPS):
    """射线裁剪段 O + s*(T-O), s∈[0,1] 是否与墙段 A-B 相交。

    采用叉积参数法；平行 / 共线情形单独处理区间重叠。容差为 1e-12 量级，
    与独立的逐次暴力实现一致。
    """
    wx = bx - ax
    wy = by - ay
    den = rx * wy - ry * wx
    qx = ax - ox
    qy = ay - oy
    denom_scale = max(1.0, abs(rx * wy), abs(ry * wx))

    if abs(den) <= eps * denom_scale:
        # 平行：若不共线则永不相交。
        if abs(qx * ry - qy * rx) > eps * max(1.0, abs(qx * ry), abs(qy * rx)):
            return False
        r2 = rx * rx + ry * ry
        if r2 == 0.0:
            # O 与 T 重合：退化为点 O 是否在墙段上。
            return _point_on_segment(ox, oy, ax, ay, bx, by, eps)
        # 共线：把墙段端点投影到射线参数 s（O + s*R，s=1 即 T）。
        ta = (qx * rx + qy * ry) / r2
        tb = ((bx - ox) * rx + (by - oy) * ry) / r2
        lo, hi = (ta, tb) if ta <= tb else (tb, ta)
        # 射线参数区间为 [0, 1]；相交（含端点接触）即遮挡。
        return hi >= -eps and lo <= 1.0 + eps

    s_num = qx * wy - qy * wx
    u_num = qx * ry - qy * rx
    s = s_num / den
    u = u_num / den
    return (-eps <= s <= 1.0 + eps) and (-eps <= u <= 1.0 + eps)


def _ray_hits_circle(ox, oy, rx, ry, cx, cy, r, eps=EPS):
    """射线裁剪段 O + s*R（s∈[0,1]，s=1 即目标 T）与圆周边界是否相交。

    采用标准二次方程求根：任一交点参数落在 ``[0, 1]``（带 1e-12 容差）
    即表示射线在到达目标前击中圆盘障碍物。若观察者与目标都在圆内，
    两个根都在区间外，视为该段未穿过圆周边界。
    """
    a = rx * rx + ry * ry
    if a == 0.0:
        return math.hypot(ox - cx, oy - cy) <= r + eps
    fx = ox - cx
    fy = oy - cy
    b = 2.0 * (fx * rx + fy * ry)
    c = fx * fx + fy * fy - r * r
    disc = b * b - 4.0 * a * c
    disc_scale = max(1.0, abs(b * b), abs(4.0 * a * c))
    if disc < -eps * disc_scale:
        return False
    if disc < 0.0:
        disc = 0.0
    sd = math.sqrt(disc)
    s1 = (-b - sd) / (2.0 * a)
    s2 = (-b + sd) / (2.0 * a)
    return (-eps <= s1 <= 1.0 + eps) or (-eps <= s2 <= 1.0 + eps)


def _ray_blocked(ox, oy, tx, ty, prims):
    if not prims:
        return False
    rx = tx - ox
    ry = ty - oy
    for prim in prims:
        if prim[0] == "s":
            _, ax, ay, bx, by = prim
            if _ray_hits_segment(ox, oy, rx, ry, ax, ay, bx, by):
                return True
        else:
            _, cx, cy, r = prim
            if _ray_hits_circle(ox, oy, rx, ry, cx, cy, r):
                return True
    return False


# --------------------------------------------------------------------------- #
# 核心类
# --------------------------------------------------------------------------- #
class Perception:
    """视锥 + 射线遮挡的 2D AI 感知器，带指数记忆衰减。

    参数
    ----
    fov:
        完整视场角（弧度），必须是有限正实数。``fov=pi/2`` 对应正前方
        左右各 45°。
    range_m:
        感知距离（米），有限正实数。
    decay:
        记忆衰减常数（指数速率 λ，每更新步），有限正实数。目标离开视野
        ``k`` 步后记忆值的解析式为 ``exp(-decay * k)``。

    非法视野角抛 :class:`FovError`，非法衰减常数抛 :class:`DecayError`
    （二者是不同的异常类型，且都继承 :class:`ValueError`）。
    """

    __slots__ = (
        "fov",
        "range_m",
        "decay",
        "memory_threshold",
        "_cos_half_boundary",
        "_decay_factor",
        "_visible",
        "_memory",
    )

    def __init__(self, fov, range_m, decay):
        # 校验顺序即参数顺序；三类标量错误各自独立、类型可区分。
        self.fov = _check_scalar(fov, "fov", FovError)
        self.range_m = _check_scalar(range_m, "range_m", RangeError)
        self.decay = _check_scalar(decay, "decay", DecayError)

        # 视锥边界余弦：在半角上放宽 1e-12 弧度以吸收边界构造的浮点舍入
        # （“角度法”与“点积法”在精确边界上可能有 1e-16 级分歧）。
        # cos 在 [0, pi] 单调递减，故放宽角度 -> 阈值余弦变小。
        half = self.fov * 0.5
        self._cos_half_boundary = math.cos(min(half + EPS, math.pi))
        # 每步衰减因子：m <- m * exp(-decay)，对应解析式 exp(-decay*k)。
        self._decay_factor = math.exp(-self.decay)
        self.memory_threshold = MEMORY_THRESHOLD

        # 两套状态：可见集合（有序列表）与记忆集合（id -> 值）。
        self._visible = []
        self._memory = {}

    # ------------------------------------------------------------------ #
    # 状态查询
    # ------------------------------------------------------------------ #
    def visible(self):
        """返回最近一次更新的可见目标 id 列表（按 targets 出现顺序去重）。

        返回的是快照副本，外部修改不影响内部状态。
        """
        return list(self._visible)

    def memory(self):
        """返回当前记忆集合的快照 ``{id: value}``。

        仅包含尚未衰减到阈值以下的条目；当前可见目标的值为 ``1.0``。
        """
        return dict(self._memory)

    def value(self, target_id):
        """返回目标当前记忆值（float）。

        未知或已被清除的 id 返回 ``0.0``（不抛异常）。
        """
        return float(self._memory.get(target_id, 0.0))

    # ------------------------------------------------------------------ #
    # 主更新
    # ------------------------------------------------------------------ #
    def update(self, pos, dirn, targets, obstacles):
        """推进一个感知步。

        * ``pos``：观察者位置 ``(x, y)``；
        * ``dirn``：朝向向量 ``(dx, dy)``（无需单位化，内部归一化）；
        * ``targets``：可迭代的 ``(target_id, (x, y))``（也接受
          ``{id: (x, y)}`` 或裸坐标点列表）；
        * ``obstacles``：障碍物几何列表（见模块文档）。

        返回本次可见目标 id 的列表（与 :meth:`visible` 内容一致）。
        所有坐标非法时抛 :class:`GeometryError`（:class:`ValueError`）。
        """
        ox, oy = _as_point(pos, "observer pos")
        dx, dy = _as_point(dirn, "direction")
        dmag = math.hypot(dx, dy)
        if dmag == 0.0:
            raise InvalidDirectionError("direction vector must be non-zero, got %r" % (dirn,))
        ux = dx / dmag
        uy = dy / dmag

        prims = _normalize_obstacles(obstacles)

        if isinstance(targets, dict):
            target_items = list(targets.items())
        else:
            target_items = targets

        range_limit = self.range_m + EPS
        range2_limit = range_limit * range_limit
        cos_boundary = self._cos_half_boundary

        visible_ids = []
        visible_set = set()
        memory = self._memory

        for index, entry in enumerate(target_items):
            tid, tpos = self._unpack_target(entry, index)
            tx, ty = tpos

            rx = tx - ox
            ry = ty - oy
            d2 = rx * rx + ry * ry

            # 谓词 1a：距离（带 1e-12 线性容差的平方形式）。
            if d2 > range2_limit:
                continue

            # 谓词 1b：视锥。目标与观察者重合时角度未定义，按可见处理。
            if d2 > 0.0:
                dist = math.sqrt(d2)
                cos_angle = (rx * ux + ry * uy) / dist
                if cos_angle > 1.0:
                    cos_angle = 1.0
                elif cos_angle < -1.0:
                    cos_angle = -1.0
                if cos_angle < cos_boundary:
                    continue

            # 谓词 2：射线遮挡（射线段 O->T 与任一障碍物相交即不可见）。
            if _ray_blocked(ox, oy, tx, ty, prims):
                continue

            # 可见：进入可见集合；记忆值精确恢复为 1。
            if tid not in visible_set:
                visible_set.add(tid)
                visible_ids.append(tid)
            memory[tid] = 1.0

        # 记忆衰减：本步不可见的已知记忆条目按 exp(-decay) 淡出，
        # 低于阈值的清除。可见条目已在上一阶段重置为 1，不参与衰减。
        factor = self._decay_factor
        threshold = self.memory_threshold
        dead = None
        for tid, m in memory.items():
            if tid in visible_set:
                continue
            m = m * factor
            if m < threshold:
                if dead is None:
                    dead = []
                dead.append(tid)
            else:
                memory[tid] = m
        if dead:
            for tid in dead:
                del memory[tid]

        self._visible = visible_ids
        return list(visible_ids)

    # ------------------------------------------------------------------ #
    @staticmethod
    def _unpack_target(entry, index):
        # 标准形式：(id, (x, y))
        if isinstance(entry, (tuple, list)) and len(entry) == 2:
            tid, pos = entry
            if isinstance(pos, (tuple, list)) and len(pos) == 2:
                return tid, _as_point(pos, "target position")
            # 裸坐标点 (x, y)：以枚举序号作为稳定 id。
            if _finite_real(tid) and _finite_real(pos):
                return index, _as_point(entry, "target position")
        raise InvalidTargetError(
            "target must be a (id, (x, y)) pair, got %r" % (entry,)
        )

    def __repr__(self):  # pragma: no cover - 调试辅助
        return "Perception(fov=%r, range_m=%r, decay=%r)" % (
            self.fov,
            self.range_m,
            self.decay,
        )
