"""imgglyphpack 核心 API（仅用 Python 标准库）。

实现思路
--------
字形矩形按行（shelf / 行填充）打包：每条货架上的矩形自左向右依次排列，
货架高度取该货架内矩形的最大高度，宽度不超过页宽；新货架紧贴上一货架底部。
因此任意两个矩形内部互不相交，且全部落在页内。

为降低页高，本模块运行若干确定性候选并取页高最小的方案：

* Next-Fit Decreasing Height（NFDH）：按某个确定性顺序逐块放置，当前货架
  放不下就另起一条；
* First-Fit Decreasing Height（FFDH）：按高度降序放置，把矩形放进剩余宽度
  足够的最靠前货架（用线段树查找，O(n log n)）。

NFDH 对任意顺序都安全；FFDH 的安全性依赖高度降序（保证后放置的矩形不高于
任何已开货架，因此只用宽度判断即可）。排序键均以输入下标作为最后的平局判决，
所以输入顺序固定时结果完全确定。

坐标约定
--------
位置 ``(x, y)`` 为矩形左上角（y 轴向下），``w`` / ``h`` 为输入给出的宽高；
``pack`` / ``rects`` 按输入顺序返回 ``(x, y, w, h)``，``positions`` 按输入
顺序返回 ``(x, y)``。

异常
----
非法页宽抛出 :class:`PageWidthError`，非法矩形抛出 :class:`RectError`
（矩形宽于页宽时抛出其子类 :class:`RectTooLargeError`）。三者都是
``ValueError`` 的子类，可用异常类型区分页宽错误与矩形错误。
"""

from __future__ import annotations

import math
from bisect import bisect_right

__all__ = [
    "GlyphPack",
    "PageWidthError",
    "RectError",
    "RectTooLargeError",
    "EPS",
]

# 题面给出的几何容差。
EPS = 1e-12


# ---------------------------------------------------------------------------
# 异常
# ---------------------------------------------------------------------------

class PageWidthError(ValueError):
    """非法页宽（0、负数、非有限数、非数值等）。"""


class RectError(ValueError):
    """非法矩形（空列表、非二元组、非正数、非有限数等）。"""


class RectTooLargeError(RectError):
    """矩形宽度超过页宽，单条货架放不下。"""


# 便于以更直观的名字引用。
InvalidPageWidth = PageWidthError
InvalidRect = RectError


# ---------------------------------------------------------------------------
# 输入校验
# ---------------------------------------------------------------------------

def _is_real(value):
    """是否为有限实数（bool 视为非法）。"""
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _int_if_integral(value):
    """积分值返回 int，非积分值原样返回。"""
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def _validate_width(width):
    if not _is_real(width) or width <= 0:
        raise PageWidthError(
            "invalid page width: expected a positive finite number, got %r"
            % (width,)
        )
    return width


def _validate_rects(rects, page_width):
    """校验并规范化矩形列表，返回按输入顺序的 [(w, h), ...]。"""
    if isinstance(rects, (str, bytes, bytearray, dict)) or rects is None:
        raise RectError(
            "invalid rects: expected a non-empty sequence of (w, h) pairs, got %r"
            % (rects,)
        )
    try:
        items = list(rects)
    except TypeError:
        raise RectError(
            "invalid rects: expected a non-empty sequence of (w, h) pairs"
        ) from None
    if not items:
        raise RectError("invalid rects: empty rectangle list")

    dims = []
    for i, rect in enumerate(items):
        if isinstance(rect, (str, bytes, bytearray, dict)) or not isinstance(
            rect, (tuple, list)
        ):
            raise RectError(
                "invalid rect at index %d: expected a (w, h) pair, got %r"
                % (i, rect)
            )
        if len(rect) != 2:
            raise RectError(
                "invalid rect at index %d: expected exactly 2 values, got %d"
                % (i, len(rect))
            )
        w, h = rect[0], rect[1]
        if not _is_real(w) or not _is_real(h):
            raise RectError(
                "invalid rect at index %d: width and height must be finite "
                "numbers, got %r" % (i, rect)
            )
        if w <= 0 or h <= 0:
            raise RectError(
                "invalid rect at index %d: width and height must be positive, "
                "got %r" % (i, rect)
            )
        if w > page_width:
            raise RectTooLargeError(
                "invalid rect at index %d: width %r exceeds page width %r"
                % (i, w, page_width)
            )
        dims.append((w, h))
    return dims


# ---------------------------------------------------------------------------
# 候选排序（全部确定：数值键 + 输入下标兜底）
# ---------------------------------------------------------------------------

def _height_order(dims):
    """高度降序；同高时宽者优先，再按下标。"""
    return sorted(
        range(len(dims)),
        key=lambda i: (-dims[i][1], -dims[i][0], i),
    )


def _height_order_narrow_first(dims):
    """高度降序；同高时窄者优先，再按下标。"""
    return sorted(
        range(len(dims)),
        key=lambda i: (-dims[i][1], dims[i][0], i),
    )


def _width_order(dims):
    """宽度降序；同宽时高者优先，再按下标。"""
    return sorted(
        range(len(dims)),
        key=lambda i: (-dims[i][0], -dims[i][1], i),
    )


def _area_order(dims):
    """面积降序；同面积时高者优先，再按下标。"""
    return sorted(
        range(len(dims)),
        key=lambda i: (-(dims[i][0] * dims[i][1]), -dims[i][1], i),
    )


def _longest_side_order(dims):
    """最长边降序；平局用短边降序，再按下标。"""
    return sorted(
        range(len(dims)),
        key=lambda i: (
            -max(dims[i][0], dims[i][1]),
            -min(dims[i][0], dims[i][1]),
            i,
        ),
    )


# ---------------------------------------------------------------------------
# 行填充候选实现
# ---------------------------------------------------------------------------

def _next_fit_shelf(order, dims, page_width):
    """Next-Fit shelf 打包，返回按输入下标的 placements 与页高。"""
    placements = [None] * len(dims)
    y = 0
    shelf_used = 0
    shelf_h = 0
    first = True
    for i in order:
        w, h = dims[i]
        if first:
            placements[i] = (0, y)
            shelf_used = w
            shelf_h = h
            first = False
        elif shelf_used + w <= page_width:
            placements[i] = (shelf_used, y)
            shelf_used += w
            if h > shelf_h:
                shelf_h = h
        else:
            y += shelf_h
            placements[i] = (0, y)
            shelf_used = w
            shelf_h = h
    height = max(
        (placements[i][1] + dims[i][1] for i in range(len(dims))),
        default=0,
    )
    return placements, height


def _first_fit_shelf(order, dims, page_width):
    """First-Fit Decreasing Height：线段树查找剩余宽度足够的最靠前货架。

    ``order`` 必须是高度降序；此时新矩形一定不高于任何已开货架，故只按宽度
    查找即可保证不越出货架高度。返回按输入下标的 placements 与页高。
    """
    n = len(dims)
    if n == 0:
        return [], 0

    size = 1
    while size < n:
        size <<= 1
    # 线段树叶子存每条货架的剩余宽度；内部节点存子树最大值。
    tree = [-1] * (2 * size)
    placements = [None] * n
    shelf_used = []
    shelf_y = []
    shelf_count = 0
    total_height = 0
    remaining = page_width

    def find(w):
        if tree[1] < w:
            return -1
        node = 1
        while node < size:
            left = node << 1
            node = left if tree[left] >= w else left + 1
        return node - size

    def update(pos, value):
        node = pos + size
        tree[node] = value
        node >>= 1
        while node:
            left = node << 1
            best = tree[left] if tree[left] >= tree[left + 1] else tree[left + 1]
            if tree[node] == best:
                break
            tree[node] = best
            node >>= 1

    for i in order:
        w, h = dims[i]
        slot = find(w)
        if 0 <= slot < shelf_count:
            used = shelf_used[slot]
            placements[i] = (used, shelf_y[slot])
            new_left = remaining - (used + w)
            shelf_used[slot] = used + w
            update(slot, new_left)
        else:
            placements[i] = (0, total_height)
            shelf_used.append(w)
            shelf_y.append(total_height)
            update(shelf_count, remaining - w)
            shelf_count += 1
            total_height += h
    height = max(
        (placements[i][1] + dims[i][1] for i in range(n)),
        default=0,
    )
    return placements, height


def _pack_best(dims, page_width):
    """运行所有确定性 shelf 候选，返回页高最小者（同高取先出现者）。

    返回 (placements, height)，placements 按输入下标索引。
    """
    n = len(dims)
    if n == 0:
        return [], 0

    best = None

    # Next-Fit：任意顺序都安全。
    for order in (
        _height_order(dims),
        _width_order(dims),
        _area_order(dims),
        _longest_side_order(dims),
    ):
        placements, height = _next_fit_shelf(order, dims, page_width)
        if best is None or height < best[1]:
            best = (placements, height)

    # First-Fit：只使用高度降序以保证货架高度约束。
    for order in (
        _height_order(dims),
        _height_order_narrow_first(dims),
    ):
        placements, height = _first_fit_shelf(order, dims, page_width)
        if height < best[1]:
            best = (placements, height)

    return best


# ---------------------------------------------------------------------------
# 公开 API
# ---------------------------------------------------------------------------

class GlyphPack:
    """字形矩形打包器（行填充 / shelf 算法）。"""

    def __init__(self, width):
        """构造。``width`` 必须是正的有限数，否则抛出 PageWidthError。"""
        self._width = _validate_width(width)
        self._dims = []
        self._placed = []  # 按输入顺序的 (x, y, w, h)
        self._positions = []  # 按输入顺序的 (x, y)
        # 尚未打包时的默认页高（正方形页面）；打包后为实际页高。
        self._height = width

    # -- 打包 ----------------------------------------------------------
    def pack(self, rects):
        """打包矩形列表，返回按输入顺序的 ``(x, y, w, h)`` 列表。

        输入不会被修改；返回值是新列表，修改它不影响内部状态。
        非法矩形抛出 RectError；非法页宽在构造时由 PageWidthError 报出。
        """
        dims = _validate_rects(rects, self._width)
        placements, height = _pack_best(dims, self._width)

        placed = []
        positions = []
        for (x, y), (w, h) in zip(placements, dims):
            placed.append((x, y, w, h))
            positions.append((x, y))

        self._dims = dims
        self._placed = placed
        self._positions = positions
        self._height = height
        return list(placed)

    # -- 查询 ----------------------------------------------------------
    def height(self):
        """页高（各货架高度之和，等于 max(y + h)）。积分值返回 int。"""
        return _int_if_integral(self._height)

    def positions(self):
        """按输入顺序返回每个矩形左上角坐标 ``(x, y)``。"""
        return list(self._positions)

    def rects(self):
        """按输入顺序返回 ``(x, y, w, h)`` 列表。"""
        return list(self._placed)

    def inside(self):
        """所有矩形是否完整落在页内（容差 1e-12）。"""
        tol = EPS
        for x, y, w, h in self._placed:
            if x < -tol or y < -tol:
                return False
            if x + w > self._width + tol:
                return False
            if y + h > self._height + tol:
                return False
        return True

    def overlaps(self):
        """互相重叠（内部相交）的矩形对数；边缘或顶点相接不算重叠。

        校验不依赖构造前提：按 y 起点分组（同一货架共享 y），组内用扫描线统计
        x 区间相交对数；跨组只对那些 y 区间确实重叠的组做检查。
        """
        placed = self._placed
        n = len(placed)
        if n < 2:
            return 0
        tol = EPS

        # 按 y 起点分组；同一起点意味着同一货架。
        groups = {}
        for rect in placed:
            groups.setdefault(rect[1], []).append(rect)

        count = 0
        active = []  # 仍可能在 y 方向与后续组相交的组: (bottom, rects)
        for y, group in sorted(groups.items(), key=lambda kv: kv[0]):
            # 退出 y 方向已结束的组（bottom <= y + tol 不算重叠）。
            active = [a for a in active if a[0] > y + tol]
            for bottom, others in active:
                for _ax, ay, aw, ah in group:
                    for bx, by, bw, bh in others:
                        ox = min(_ax + aw, bx + bw) - max(_ax, bx)
                        if ox > tol and min(ay + ah, by + bh) - max(ay, by) > tol:
                            count += 1
            bottom = max(y + h for _x, _yy, _w, h in group)
            active.append((bottom, group))

            # 组内：同一 y 起点、正高度，y 区间必然相交，只需检查 x 区间。
            # 按左边缘升序做扫描线（输入顺序与 x 顺序无关，必须重新排序）。
            rights = []
            for x, _y, w, _h in sorted(group, key=lambda r: r[0]):
                k = bisect_right(rights, x + tol)
                count += len(rights) - k
                rights.insert(k, x + w)
        return count

    def utilization(self):
        """面积利用率 = 矩形总面积 / 页面面积，位于 [0, 1]。"""
        if not self._dims or self._height <= 0:
            return 0.0
        used = math.fsum(w * h for w, h in self._dims)
        total = self._width * self._height
        if total <= 0:
            return 0.0
        value = used / total
        if value < 0.0:
            return 0.0
        if value > 1.0:
            return 1.0
        return float(value)
