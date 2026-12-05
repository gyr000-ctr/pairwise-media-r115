"""hurtmap 核心 API（仅使用 Python 标准库）。

双缓冲伤害热力图
================

网格用两个等长的一维平铺数组表示（行优先，索引 ``y * w + x``）：

* ``_active``  —— 上一次 ``tick()`` 之后、已完成衰减的当前帧累积值；
* ``_pending`` —— 自上一次 ``tick()`` 以来，由 ``add()`` 累加的待合成伤害。

``add()`` 只写 ``_pending``；``at()`` / ``normalized()`` 读两缓冲之和，
因此尚未推进帧时也能立刻看到本帧写入的伤害。

``tick()`` 按解析式逐格合成新帧::

    new[i] = active[i] * decay + pending[i]

随后**交换**两个缓冲（装新帧的 pending 变成 active，旧 active 变成
pending），并把交换后成为 pending 的旧帧缓冲逐格清零，保证旧数据不泄漏
到下一帧（``buffers()`` 可直接逐格检查）。

未被写过的格 ``pending[i] == 0``，新帧恰为 ``active[i] * decay``，因此
整帧衰减可以用一次列表推导完成，再只回填被写过的少数格——既与解析式
逐格一致，又避免字典/集合级别的逐格 Python 开销。

坐标越界一律**钳制**到网格内（负数钳到 0，超过上界钳到 w-1 / h-1），
而不是丢弃；浮点坐标先向下取整再钳制。
"""

from __future__ import annotations

import math
import numbers
from typing import List, Tuple

__all__ = [
    "HurtMap",
    "GridSizeError",
    "DecayError",
    "BAD_SIZE_MSG",
    "BAD_DECAY_MSG",
]


class GridSizeError(ValueError):
    """非法网格尺寸：宽度或高度不是正整数。"""


class DecayError(ValueError):
    """非法衰减系数：不是 ``[0, 1]`` 内的有限实数。"""


BAD_SIZE_MSG = "非法网格尺寸：宽度与高度必须为正整数"
BAD_DECAY_MSG = "非法衰减系数：必须在 [0,1] 内"


def _is_int(value) -> bool:
    """真正的整数（排除 bool）。"""
    return isinstance(value, numbers.Integral) and not isinstance(value, bool)


def _is_real(value) -> bool:
    """有限实数（排除 bool、NaN、Inf 以及非数值类型）。"""
    return (
        isinstance(value, numbers.Real)
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _as_coord(value) -> float:
    """校验坐标分量并转 float；非有限实数一律拒绝。"""
    if not _is_real(value):
        raise ValueError(f"坐标必须是有限实数，收到 {value!r}")
    return float(value)


class HurtMap:
    """双缓冲伤害热力图。

    参数
    ----
    w, h:
        网格宽度 / 高度，必须为正整数，否则抛 :class:`GridSizeError`。
    decay:
        每帧衰减系数，取 ``[0, 1]`` 内的有限实数，否则抛
        :class:`DecayError`。``0`` 表示上一帧下一帧完全消失，
        ``1`` 表示不衰减。
    """

    __slots__ = (
        "_w", "_h", "_decay",
        "_active", "_pending", "_zero",
        "_touched",
        "_active_max", "_active_idx",
        "_max_total", "_max_idx",
        "_version",
    )

    def __init__(self, w, h, decay) -> None:
        if not _is_int(w) or not _is_int(h) or int(w) <= 0 or int(h) <= 0:
            raise GridSizeError(f"{BAD_SIZE_MSG}，收到 w={w!r}, h={h!r}")
        if not _is_real(decay) or not (0.0 <= float(decay) <= 1.0):
            raise DecayError(f"{BAD_DECAY_MSG}，收到 decay={decay!r}")

        self._w = int(w)
        self._h = int(h)
        self._decay = float(decay)

        size = self._w * self._h
        self._active: List[float] = [0.0] * size
        self._pending: List[float] = [0.0] * size
        # 只读全零模板：清空旧帧时切片赋值，避免每帧重新分配。
        self._zero: List[float] = [0.0] * size

        # 自上次 tick 起被 add 写过的格索引（可能重复）。
        self._touched: List[int] = []

        # 最大值缓存，使归一化无需每帧全网格扫描：
        #   _active_max / _active_idx —— active 缓冲最大值及其格索引；
        #   _max_total / _max_idx     —— active+pending 的当前最大值。
        self._active_max = 0.0
        self._active_idx = 0
        self._max_total = 0.0
        self._max_idx = 0

        self._version = 0

    # ------------------------------------------------------------- 元信息
    @property
    def width(self) -> int:
        return self._w

    @property
    def height(self) -> int:
        return self._h

    @property
    def decay(self) -> float:
        return self._decay

    @property
    def size(self) -> int:
        return self._w * self._h

    @property
    def cells(self) -> int:
        return self._w * self._h

    @property
    def version(self) -> int:
        """已执行的 ``tick()`` 次数。"""
        return self._version

    # ------------------------------------------------------------- 坐标
    def _clamp_index(self, x, y) -> int:
        """把坐标校验、取整、钳制后转成一维格索引。"""
        fx = _as_coord(x)
        fy = _as_coord(y)
        cx = min(max(math.floor(fx), 0), self._w - 1)
        cy = min(max(math.floor(fy), 0), self._h - 1)
        return cy * self._w + cx

    # ------------------------------------------------------------- 写入
    def add(self, x, y, v) -> bool:
        """把非负伤害 ``v`` 累加到 ``(x, y)`` 格，返回 ``True``。

        坐标越界会被钳制到网格内而非丢弃；``v`` 必须是非负有限实数
        （负数 / NaN / Inf / 非数值抛 :class:`ValueError`）。
        """
        if not _is_real(v) or float(v) < 0.0:
            raise ValueError(f"伤害值必须是非负有限实数，收到 v={v!r}")

        w, h = self._w, self._h
        # 整数坐标走无浮点转换的快速钳制分支。
        if (
            isinstance(x, int) and not isinstance(x, bool)
            and isinstance(y, int) and not isinstance(y, bool)
        ):
            cx = 0 if x < 0 else (w - 1 if x >= w else x)
            cy = 0 if y < 0 else (h - 1 if y >= h else y)
            idx = cy * w + cx
        else:
            idx = self._clamp_index(x, y)

        fv = float(v)
        self._pending[idx] += fv
        self._touched.append(idx)

        # 本帧最大值（active+pending）只可能随写入增大。
        total = self._active[idx] + self._pending[idx]
        if total > self._max_total:
            self._max_total = total
            self._max_idx = idx
        return True

    # ------------------------------------------------------------- 读取
    def at(self, x, y) -> float:
        """读取 ``(x, y)`` 格当前数值（已衰减值 + 待合成值）；越界钳制。"""
        idx = self._clamp_index(x, y)
        return float(self._active[idx] + self._pending[idx])

    def raw(self) -> List[List[float]]:
        """当前数值（active+pending）的二维快照，不归一。"""
        w = self._w
        total = [a + p for a, p in zip(self._active, self._pending)]
        return [total[r * w:(r + 1) * w] for r in range(self._h)]

    @property
    def active(self) -> List[float]:
        """当前帧缓冲（已衰减）。"""
        return self._active

    @property
    def pending(self) -> List[float]:
        """待合成缓冲（自上次 tick 起的增量）。"""
        return self._pending

    def buffers(self) -> Tuple[List[float], List[float]]:
        """返回 ``(active, pending)`` 两个内部缓冲，便于逐格检查。"""
        return self._active, self._pending

    # ------------------------------------------------------------- 推进
    def tick(self) -> float:
        """推进一帧，返回推进后网格内的最大值（``float``）。

        解析式 ``new[i] = active[i] * decay + pending[i]``；交换缓冲后
        旧帧缓冲逐格清零。
        """
        a = self._active
        p = self._pending
        d = self._decay
        n = len(a)

        # 按写入密度选路径：稀疏只回填被写格，稠密直接整帧逐格合成。
        touched = self._touched
        dense = len(touched) > n // 8

        if dense:
            # 稠密写入：一次列表推导整帧合成 new = active*decay + pending。
            p[:] = [ai * d + pi for ai, pi in zip(a, p)]
            inc: List[int] = []
        else:
            # 稀疏写入：先取出被写格的本帧增量，再整帧衰减，最后回填。
            inc = list(dict.fromkeys(touched))
            increments = [p[i] for i in inc]
            if d == 1.0:
                p[:] = a
            elif d == 0.0:
                p[:] = self._zero
            else:
                p[:] = [ai * d for ai in a]
            for i, inc_value in zip(inc, increments):
                p[i] += inc_value

        # 缓冲交换：装新帧的 p 成为 active，旧 active（a）成为 pending。
        self._active, self._pending = p, a
        # 旧帧数据必须逐格清零，不得泄漏到下一帧。
        a[:] = self._zero

        # 新帧最大值：未写格至多为 decay * 旧最大值，再与各被写格比较。
        if dense:
            new_max = max(p)
            new_idx = p.index(new_max) if new_max > 0.0 else 0
        else:
            new_max = self._active_max * d
            new_idx = self._active_idx
            for i in inc:
                value = p[i]
                if value > new_max:
                    new_max = value
                    new_idx = i

        self._active_max = new_max
        self._active_idx = new_idx
        self._max_total = new_max
        self._max_idx = new_idx
        self._touched = []
        self._version += 1
        return float(new_max)

    # ------------------------------------------------------------- 归一
    def normalized(self) -> List[List[float]]:
        """归一化热力图。

        各格 ∈ ``[0, 1]``，最大值格精确置为 ``1.0``；全零时返回全零
        二维列表（尺寸仍为 ``h`` 行 × ``w`` 列）。
        """
        w, h = self._w, self._h
        peak = self._max_total
        if peak <= 0.0:
            return [[0.0] * w for _ in range(h)]

        a = self._active
        p = self._pending
        if self._touched:
            # 存在待合成增量：当前值 = active + pending。
            flat = [(ai + pi) / peak for ai, pi in zip(a, p)]
        else:
            # tick 之后 pending 已全零，当前值即 active。
            flat = [ai / peak for ai in a]

        # 最大值格直接置 1.0：既省一次除法，又保证最大值精确为 1。
        flat[self._max_idx] = 1.0
        return [flat[r * w:(r + 1) * w] for r in range(h)]

    def __len__(self) -> int:
        return self._w * self._h

    def __repr__(self) -> str:  # pragma: no cover - 调试辅助
        return (
            f"HurtMap({self._w}, {self._h}, decay={self._decay!r}, "
            f"version={self._version})"
        )
