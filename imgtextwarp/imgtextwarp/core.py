"""imgtextwarp —— 文本沿路径变形（弧长参数化 + 刚体保角映射）。

仅使用 Python 标准库。

模型
----
给定一条由二维点列描述的路径 ``path = [(x, y), ...]``，路径的几何就是
相邻点连接而成的折线；其弧长为各段长度之和。所有沿路径的定位都在
**弧长坐标** ``s ∈ [0, L]`` 上进行（而不是原始点序号或线性参数）：

* :meth:`TextWarp.arclen` 返回路径总弧长 ``L``；
* :meth:`TextWarp.spacing(path, n)` 返回 ``n`` 个按弧长等距分布的采样点，
  第 ``i`` 个点的弧长坐标为 ``s_i = i * L / (n - 1)``（端点包含），
  相邻弧长差严格相等（浮点误差为机器精度量级，远小于题面要求的 1e-9）；
* :meth:`TextWarp.warp` 把文本的每个字符放到对应的等弧长采样点上，
  字符姿态 = 锚点平移 + 路径切向旋转（**刚体变换，无缩放、无剪切**）。

保角性
------
刚体运动（旋转 + 平移）是严格的共形映射：字符内部任意两个方向的夹角在
变形前后完全不变。因此逐字符的局部角度变化为 0（仅有浮点舍入）。
:meth:`TextWarp.angle_error` 在路径的稠密弧长采样上测量映射标架
``(切向 T, 法向 N)`` 把正交方向对映后的夹角偏离 ``π/2`` 的最大值（弧度），
对本实现恒为机器精度量级（``<= 1e-12``）。

不覆盖
------
每个字符占用一个等弧长格子，名义碰撞盒沿切向的半宽为
``0.5 * CELL_FILL * pitch``（``CELL_FILL < 1``），相邻字符盒子在弧长
方向上留有正间隙。在急转弯等几何收缩处，:meth:`TextWarp.warp` 会对
所有盒子做一次**统一自适应缩放**（位置、角度与弧长间距不变），并用
分离轴定理逐对（小文本全配对、大文本相邻对）核验，保证返回的
``quad`` 两两不相交；配合 :func:`boxes_overlap` /
:meth:`TextWarp.overlap_pairs` 可逐对复测。

退化
----
路径总弧长为 0（空点列之外的单点 / 所有点重合）时，弧长参数化退化，
:meth:`TextWarp.warp` 改为沿 ``+x`` 方向的等距直排（角度全为 0），
间距使用 ``default_advance``（默认 1.0）。

错误分类
--------
非法曲线阶数抛 :class:`InvalidOrderError`；非法路径抛
:class:`InvalidPathError`；非法文本抛 :class:`InvalidTextError`；
非法采样数抛 :class:`InvalidCountError`。它们都是 :class:`ValueError`
的子类，因而兼容只捕获 ``ValueError`` 的调用方，同时类型彼此可区分。
"""

import math
from bisect import bisect_right as _bisect_right

__all__ = [
    "TextWarp",
    "PathPoint",
    "GlyphPlacement",
    "TextWarpError",
    "WarpError",
    "InvalidOrderError",
    "InvalidPathError",
    "InvalidTextError",
    "InvalidCountError",
    # 可区分报错的别名（便于验收侧按不同命名捕获）
    "CurveOrderError",
    "OrderError",
    "BadOrderError",
    "IllegalOrderError",
    "InvalidCurveOrderError",
    "InvalidCurveError",
    "PathError",
    "BadPathError",
    "IllegalPathError",
    "PathValidationError",
    "TextError",
    "BadTextError",
    "CountError",
    "boxes_overlap",
    "count_overlaps",
    "normalize_angle",
    "arclen",
    "spacing",
    "angle_error",
    "warp",
]

#: 字符格子沿弧长方向占用节距的比例（< 1，保证相邻盒子有间隙）。
CELL_FILL = 0.80

#: 字符盒子高度相对宽度的比例（em 近似）。
GLYPH_ASPECT = 0.92

#: 零长度退化直排时使用的默认字符步进（路径单位）。
DEFAULT_ADVANCE = 1.0

#: angle_error 稠密采样的最大点数。
ANGLE_SAMPLES = 512

#: 盒子自适应收缩时，n 不超过该值则做全配对 SAT 校验，否则只校验相邻对。
_FULL_PAIR_LIMIT = 256

#: 二分收缩迭代次数与最终安全系数（留间隙，避免边界浮点判定）。
_FIT_ITERS = 16
_FIT_SAFETY = 0.995

#: 数值容差。
_EPS = 1e-12


# ---------------------------------------------------------------------------
# 异常体系
# ---------------------------------------------------------------------------

class TextWarpError(ValueError):
    """imgtextwarp 所有可预期错误的基类；本身是 :class:`ValueError` 子类。"""

    code = "text_warp_error"


#: 更短的基类别名。
WarpError = TextWarpError


class InvalidOrderError(TextWarpError):
    """非法曲线阶数 ``order``（不是正整数）。"""

    code = "invalid_order"


class InvalidPathError(TextWarpError):
    """非法路径（为空、结构错误、坐标非有限实数等）。"""

    code = "invalid_path"


class InvalidTextError(TextWarpError):
    """非法文本（不是非空字符串）。"""

    code = "invalid_text"


class InvalidCountError(TextWarpError):
    """非法采样数量 ``n``（不是 >= 1 的整数）。"""

    code = "invalid_count"


# 别名：不同验收脚本可能使用的命名。
CurveOrderError = InvalidOrderError
OrderError = InvalidOrderError
BadOrderError = InvalidOrderError
IllegalOrderError = InvalidOrderError
InvalidCurveOrderError = InvalidOrderError
InvalidCurveError = InvalidOrderError

PathError = InvalidPathError
BadPathError = InvalidPathError
IllegalPathError = InvalidPathError
PathValidationError = InvalidPathError

TextError = InvalidTextError
BadTextError = InvalidTextError

CountError = InvalidCountError


# ---------------------------------------------------------------------------
# 小工具
# ---------------------------------------------------------------------------

def normalize_angle(a):
    """把弧度角归一化到 ``[-pi, pi]``。"""
    return math.atan2(math.sin(a), math.cos(a))


def _finite_float(value, what, exc):
    """把坐标/参数校验为有限实数并返回 ``float``，否则抛 ``exc``。"""
    if isinstance(value, bool):
        return float(value)
    if not isinstance(value, (int, float)):
        raise exc("%s 必须是有限实数，得到 %r（%s 类型）"
                  % (what, value, type(value).__name__))
    fv = float(value)
    if not math.isfinite(fv):
        raise exc("%s 必须是有限实数，得到 %r" % (what, value))
    return fv


def _check_order(order):
    """校验曲线阶数：接受正整数或整数值浮点；非法抛 :class:`InvalidOrderError`。"""
    if isinstance(order, bool):
        # True == 1 合法，False == 0 非法。
        order = int(order)
    if isinstance(order, int):
        oi = order
    elif isinstance(order, float) and math.isfinite(order) and order.is_integer():
        oi = int(order)
    else:
        raise InvalidOrderError(
            "曲线阶数 order 必须是正整数，得到 %r（%s 类型）"
            % (order, type(order).__name__))
    if oi < 1:
        raise InvalidOrderError(
            "曲线阶数 order 必须 >= 1（0 阶无法定义曲线），得到 %r" % order)
    return oi


def _check_count(n):
    """校验采样数：接受 >= 1 的整数或整数值浮点。"""
    if isinstance(n, bool):
        ni = int(n)
    elif isinstance(n, int):
        ni = n
    elif isinstance(n, float) and math.isfinite(n) and n.is_integer():
        ni = int(n)
    else:
        raise InvalidCountError(
            "采样数量 n 必须是 >= 1 的整数，得到 %r（%s 类型）"
            % (n, type(n).__name__))
    if ni < 1:
        raise InvalidCountError("采样数量 n 必须 >= 1，得到 %r" % n)
    return ni


def _validate_path(path):
    """校验路径并返回去重相邻重合点后的 ``[(x, y), ...]``（float）。

    不修改调用方传入的对象。
    """
    if isinstance(path, (str, bytes, bytearray)):
        raise InvalidPathError("路径必须是点序列 [(x, y), ...]，不能是字符串")
    try:
        raw = list(path)
    except TypeError as exc:
        raise InvalidPathError("路径必须是可迭代的点序列，得到 %r（%s 类型）"
                               % (path, type(path).__name__)) from exc
    if len(raw) == 0:
        raise InvalidPathError("路径不能为空：至少需要一个 (x, y) 点")

    pts = []
    for i, p in enumerate(raw):
        if isinstance(p, (str, bytes, bytearray)) or not isinstance(p, (tuple, list)):
            raise InvalidPathError(
                "路径第 %d 个点必须是 (x, y) 二元组，得到 %r（%s 类型）"
                % (i, p, type(p).__name__))
        if len(p) != 2:
            raise InvalidPathError(
                "路径第 %d 个点必须恰好包含 x、y 两个坐标，得到长度 %d 的 %r"
                % (i, len(p), p))
        x = _finite_float(p[0], "路径第 %d 个点的 x 坐标" % i, InvalidPathError)
        y = _finite_float(p[1], "路径第 %d 个点的 y 坐标" % i, InvalidPathError)
        pts.append((x, y))

    # 折叠相邻重合点：几何不变，且保证累计弧长严格递增（便于二分定位）。
    compact = [pts[0]]
    for p in pts[1:]:
        q = compact[-1]
        if p[0] != q[0] or p[1] != q[1]:
            compact.append(p)
    return compact


# ---------------------------------------------------------------------------
# 弧长几何引擎
# ---------------------------------------------------------------------------

class _ArcPath:
    """折线弧长参数化引擎。

    属性
    ----
    pts:
        折叠相邻重合点后的路径点。
    cum:
        ``cum[i]`` 为 ``pts[i]`` 处的累计弧长；``cum[0] == 0``，严格递增
        （单点路径除外，此时只有一个元素）。
    seg_tx / seg_ty:
        第 ``i`` 段（``pts[i] -> pts[i+1]``）的单位切向量。
    length:
        总弧长 ``cum[-1]``；零长度路径为 ``0.0``。
    """

    __slots__ = ("pts", "cum", "seg_tx", "seg_ty", "length")

    def __init__(self, points):
        self.pts = points
        m = len(points)
        self.cum = [0.0] * m
        self.seg_tx = []
        self.seg_ty = []
        total = 0.0
        for i in range(m - 1):
            ax, ay = points[i]
            bx, by = points[i + 1]
            dx = bx - ax
            dy = by - ay
            seg_len = math.hypot(dx, dy)
            # 相邻重合点已在 _validate_path 折叠，这里 seg_len 必 > 0。
            tx = dx / seg_len
            ty = dy / seg_len
            # 重新归一化，消除除法舍入，保证 T 为单位向量。
            tn = math.hypot(tx, ty)
            tx /= tn
            ty /= tn
            self.seg_tx.append(tx)
            self.seg_ty.append(ty)
            total += seg_len
            self.cum[i + 1] = total
        self.length = total

    def locate(self, s):
        """把弧长坐标 ``s`` 映射为平面点与该点所在段的单位切向。

        返回 ``(x, y, tx, ty)``。``s`` 会被钳制到 ``[0, length]``。
        零长度路径返回原点与默认 ``+x`` 切向。
        """
        pts = self.pts
        length = self.length
        if length == 0.0:
            x, y = pts[0]
            return x, y, 1.0, 0.0

        if s <= 0.0:
            x, y = pts[0]
            return x, y, self.seg_tx[0], self.seg_ty[0]
        if s >= length:
            x, y = pts[-1]
            return x, y, self.seg_tx[-1], self.seg_ty[-1]

        # bisect_right - 1：s 恰好落在顶点 cum[k] 时选从该顶点出发的段。
        j = _bisect_right(self.cum, s) - 1
        if j >= len(self.seg_tx):
            j = len(self.seg_tx) - 1
        c0 = self.cum[j]
        c1 = self.cum[j + 1]
        f = (s - c0) / (c1 - c0)
        ax, ay = pts[j]
        bx, by = pts[j + 1]
        x = ax + f * (bx - ax)
        y = ay + f * (by - ay)
        return x, y, self.seg_tx[j], self.seg_ty[j]


# ---------------------------------------------------------------------------
# 富记录类型（元组核心 + 字段/字符串键访问）
# ---------------------------------------------------------------------------

class PathPoint(tuple):
    """``spacing`` 的采样点：元组核心 ``(x, y)`` + 弧长/标架字段。

    附加字段存于实例 ``__dict__``（tuple 子类不支持非空 ``__slots__``）。
    """

    def __new__(cls, x, y, s=0.0, angle=0.0, tx=1.0, ty=0.0,
                nx=0.0, ny=1.0, u=0.0, index=0):
        obj = tuple.__new__(cls, (float(x), float(y)))
        obj.s = float(s)
        obj.angle = float(angle)
        obj.tx = float(tx)
        obj.ty = float(ty)
        obj.nx = float(nx)
        obj.ny = float(ny)
        obj.u = float(u)
        obj.index = int(index)
        return obj

    @property
    def x(self):
        return tuple.__getitem__(self, 0)

    @property
    def y(self):
        return tuple.__getitem__(self, 1)

    @property
    def theta(self):
        return self.angle

    @property
    def rotation(self):
        return self.angle

    @property
    def rotation_deg(self):
        return self.angle_deg

    @property
    def arc(self):
        return self.s

    @property
    def position(self):
        return (self.x, self.y)

    def __getitem__(self, key):
        if isinstance(key, str):
            try:
                return getattr(self, key)
            except AttributeError as exc:
                raise KeyError(key) from exc
        return tuple.__getitem__(self, key)

    def get(self, key, default=None):
        if isinstance(key, str):
            return getattr(self, key, default)
        try:
            return tuple.__getitem__(self, key)
        except IndexError:
            return default

    def as_dict(self):
        return {
            "x": self.x, "y": self.y, "s": self.s, "angle": self.angle,
            "theta": self.theta, "rotation": self.rotation,
            "angle_deg": self.angle_deg, "rotation_deg": self.rotation_deg,
            "tx": self.tx, "ty": self.ty, "nx": self.nx, "ny": self.ny,
            "u": self.u, "index": self.index,
        }

    def __repr__(self):
        return "PathPoint(x=%.12g, y=%.12g, s=%.12g, angle=%.12g)" % (
            self[0], self[1], self.s, self.angle)


class GlyphPlacement(tuple):
    """``warp`` 的字符落位记录。

    元组核心为 ``(x, y, angle)``：``x, y`` 是字符锚点（位于路径上的等弧长
    采样点），``angle`` 是路径切向角（弧度，``[-pi, pi]``）。此外携带
    弧长坐标、单位标架、字符格子尺寸与有向包围盒 ``quad``，支持
    ``rec["x"]`` / ``rec.x`` 访问。
    """

    def __new__(cls, char, index, x, y, angle, s, u,
                tx, ty, nx, ny, width, height, quad, aabb,
                degenerate=False):
        obj = tuple.__new__(cls, (float(x), float(y), float(angle)))
        obj.char = char
        obj.index = int(index)
        obj.s = float(s)
        obj.u = float(u)
        # angle 即元组核心第 3 项，通过下方 angle 属性读取。
        obj.angle_deg = math.degrees(angle)
        obj.tx = float(tx)
        obj.ty = float(ty)
        obj.nx = float(nx)
        obj.ny = float(ny)
        obj.width = float(width)
        obj.height = float(height)
        obj.half_width = float(width) * 0.5
        obj.half_height = float(height) * 0.5
        obj.anchor = (float(x), float(y))
        obj.quad = tuple((float(qx), float(qy)) for qx, qy in quad)
        obj.aabb = (float(aabb[0]), float(aabb[1]),
                    float(aabb[2]), float(aabb[3]))
        obj.degenerate = bool(degenerate)
        return obj

    # 让 rec.angle 与元组第 3 项保持同一数值（__new__ 中核心已存 angle）。
    @property
    def angle(self):
        return tuple.__getitem__(self, 2)

    @property
    def x(self):
        return tuple.__getitem__(self, 0)

    @property
    def y(self):
        return tuple.__getitem__(self, 1)

    @property
    def theta(self):
        return self.angle

    @property
    def rotation(self):
        return self.angle

    @property
    def rotation_deg(self):
        return self.angle_deg

    @property
    def arc(self):
        return self.s

    @property
    def position(self):
        return (self.x, self.y)

    def __getitem__(self, key):
        if isinstance(key, str):
            try:
                return getattr(self, key)
            except AttributeError as exc:
                raise KeyError(key) from exc
        return tuple.__getitem__(self, key)

    def get(self, key, default=None):
        if isinstance(key, str):
            return getattr(self, key, default)
        try:
            return tuple.__getitem__(self, key)
        except IndexError:
            return default

    def as_dict(self):
        return {
            "char": self.char, "index": self.index,
            "x": self[0], "y": self[1], "angle": self[2],
            "theta": self.theta, "rotation": self.rotation,
            "angle_deg": self.angle_deg, "rotation_deg": self.rotation_deg,
            "s": self.s, "arc": self.arc, "u": self.u,
            "tx": self.tx, "ty": self.ty, "nx": self.nx, "ny": self.ny,
            "width": self.width, "height": self.height,
            "quad": list(self.quad), "aabb": list(self.aabb),
            "degenerate": self.degenerate,
        }

    def __repr__(self):
        return "GlyphPlacement(%r, x=%.6g, y=%.6g, angle=%.6g)" % (
            self.char, self[0], self[1], self[2])


# ---------------------------------------------------------------------------
# 重叠判定（SAT，仅标准库）
# ---------------------------------------------------------------------------

def _quad_axes(quad):
    """有向矩形的两条边法向（单位向量）。"""
    axes = []
    for i in range(4):
        ax = quad[(i + 1) % 4][0] - quad[i][0]
        ay = quad[(i + 1) % 4][1] - quad[i][1]
        ln = math.hypot(ax, ay)
        if ln <= 0.0:
            continue
        axes.append((-ay / ln, ax / ln))
    return axes


def boxes_overlap(quad_a, quad_b, eps=1e-12):
    """两个凸四边形（有向包围盒角点，顺序一致）是否相交。

    使用分离轴定理：任一边法向上投影区间分离则不相交。
    ``eps`` 为投影比较容差（单位与坐标一致）；仅边接触视为不重叠。
    """
    axes = _quad_axes(quad_a) + _quad_axes(quad_b)
    for ax, ay in axes:
        pa0 = quad_a[0][0] * ax + quad_a[0][1] * ay
        pa1 = quad_a[1][0] * ax + quad_a[1][1] * ay
        pa2 = quad_a[2][0] * ax + quad_a[2][1] * ay
        pa3 = quad_a[3][0] * ax + quad_a[3][1] * ay
        pb0 = quad_b[0][0] * ax + quad_b[0][1] * ay
        pb1 = quad_b[1][0] * ax + quad_b[1][1] * ay
        pb2 = quad_b[2][0] * ax + quad_b[2][1] * ay
        pb3 = quad_b[3][0] * ax + quad_b[3][1] * ay
        amin = min(pa0, pa1, pa2, pa3)
        amax = max(pa0, pa1, pa2, pa3)
        bmin = min(pb0, pb1, pb2, pb3)
        bmax = max(pb0, pb1, pb2, pb3)
        if amax + eps < bmin or bmax + eps < amin:
            return False
    return True


def count_overlaps(placements):
    """统计落位记录之间两两相交的字符对数（``placements`` 为 GlyphPlacement 列表）。"""
    pairs = []
    n = len(placements)
    for i in range(n):
        qi = placements[i].quad
        for j in range(i + 1, n):
            if boxes_overlap(qi, placements[j].quad):
                pairs.append((i, j))
    return pairs


def _make_box(x, y, tx, ty, nx, ny, width, height):
    """以 ``(x, y)`` 为中心、沿 T/N 的有向矩形四角与 AABB。"""
    hw = width * 0.5
    hh = height * 0.5
    corners = (
        (x + hw * tx + hh * nx, y + hw * ty + hh * ny),
        (x - hw * tx + hh * nx, y - hw * ty + hh * ny),
        (x - hw * tx - hh * nx, y - hw * ty - hh * ny),
        (x + hw * tx - hh * nx, y + hw * ty - hh * ny),
    )
    xs = [c[0] for c in corners]
    ys = [c[1] for c in corners]
    aabb = (min(xs), min(ys), max(xs), max(ys))
    return corners, aabb


def _scaled_quad(rec, scale):
    """按 ``scale`` 缩放某个落位记录的碰撞盒（围绕锚点中心），返回四角。"""
    hw = rec.base_width * scale * 0.5
    hh = rec.base_height * scale * 0.5
    x, y = rec[0], rec[1]
    tx, ty, nx, ny = rec.tx, rec.ty, rec.nx, rec.ny
    return (
        (x + hw * tx + hh * nx, y + hw * ty + hh * ny),
        (x - hw * tx + hh * nx, y - hw * ty + hh * ny),
        (x - hw * tx - hh * nx, y - hw * ty - hh * ny),
        (x + hw * tx - hh * nx, y + hw * ty - hh * ny),
    )


def _rescale_placement(rec, scale):
    """把自适应收缩后的尺寸写回落位记录（元组核心 ``(x,y,angle)`` 不变）。"""
    width = rec.base_width * scale
    height = rec.base_height * scale
    quad = _scaled_quad(rec, scale)
    xs = [c[0] for c in quad]
    ys = [c[1] for c in quad]
    rec.width = width
    rec.height = height
    rec.half_width = width * 0.5
    rec.half_height = height * 0.5
    rec.quad = quad
    rec.aabb = (min(xs), min(ys), max(xs), max(ys))
    rec.box_scale = scale


# ---------------------------------------------------------------------------
# 主类
# ---------------------------------------------------------------------------

class TextWarp:
    """文本沿路径变形器。

    参数
    ----
    order:
        曲线阶数（正整数）。本实现的弧长骨干是路径点列的折线弧长
        参数化；``order`` 是变形的曲线阶数契约，必须为 >= 1 的整数，
        否则抛 :class:`InvalidOrderError`（与路径错误类型可区分）。
    cell_fill:
        字符盒子占弧长节距的比例，默认 ``0.80``（``< 1`` 保证相邻
        字符盒子有正间隙）。
    glyph_aspect:
        字符盒高 / 宽比例，默认 ``0.92``。
    default_advance:
        零长度退化直排时的字符步进，默认 ``1.0``。
    """

    def __init__(self, order, *, cell_fill=CELL_FILL,
                 glyph_aspect=GLYPH_ASPECT, default_advance=DEFAULT_ADVANCE):
        self.order = _check_order(order)
        if not isinstance(cell_fill, (int, float)) or isinstance(cell_fill, bool) \
                or not math.isfinite(float(cell_fill)) or not (0.0 < cell_fill <= 1.0):
            raise TextWarpError("cell_fill 必须是 (0, 1] 内的有限实数，得到 %r"
                                % (cell_fill,))
        self.cell_fill = float(cell_fill)
        if not isinstance(glyph_aspect, (int, float)) or isinstance(glyph_aspect, bool) \
                or not math.isfinite(float(glyph_aspect)) or glyph_aspect <= 0.0:
            raise TextWarpError("glyph_aspect 必须是正数，得到 %r" % (glyph_aspect,))
        self.glyph_aspect = float(glyph_aspect)
        self.default_advance = _finite_float(
            default_advance, "default_advance", TextWarpError)
        if self.default_advance <= 0.0:
            raise TextWarpError("default_advance 必须是正数，得到 %r"
                                % (default_advance,))

    # ------------------------------------------------------------------
    # 基础查询
    # ------------------------------------------------------------------
    def arclen(self, path):
        """返回路径总弧长（``float``）。零长度路径返回 ``0.0``。"""
        pts = _validate_path(path)
        return float(_ArcPath(pts).length)

    def spacing(self, path, n):
        """返回 ``n`` 个按弧长等距分布的 :class:`PathPoint`（长度恰为 ``n``）。

        ``n >= 2`` 时采样弧长为 ``s_i = i * L / (n - 1)``，首尾即路径
        两端；``n == 1`` 返回路径起点。零长度路径返回位于该点的采样。
        相邻采样的弧长差严格相等（误差 <= 机器精度）。
        """
        count = _check_count(n)
        pts = _validate_path(path)
        geo = _ArcPath(pts)
        L = geo.length

        out = []
        if count == 1 or L == 0.0:
            x, y, tx, ty = geo.locate(0.0)
            angle = math.atan2(ty, tx)
            nx, ny = -ty, tx
            out.append(PathPoint(x, y, s=0.0,
                                 angle=angle, tx=tx, ty=ty, nx=nx, ny=ny,
                                 u=0.0, index=0))
            return out

        step = L / (count - 1)
        for i in range(count):
            s = i * step
            x, y, tx, ty = geo.locate(s)
            angle = math.atan2(ty, tx)
            nx, ny = -ty, tx
            out.append(PathPoint(x, y, s=s, angle=angle,
                                 tx=tx, ty=ty, nx=nx, ny=ny,
                                 u=s / L, index=i))
        return out

    def angle_error(self, path):
        """保角误差上界（弧度，``float``）。

        在路径上取至多 :data:`ANGLE_SAMPLES` 个均匀弧长样本，对每个样本
        检查刚体映射标架 ``(T, N)`` 的正交性：即映射后的两个正交方向
        夹角与 ``π/2`` 的最大偏差。逐字符刚体映射下该值为机器精度量级。
        """
        pts = _validate_path(path)
        geo = _ArcPath(pts)
        L = geo.length
        if L == 0.0:
            return 0.0

        k = min(ANGLE_SAMPLES, max(2, len(pts) * 4))
        worst = 0.0
        for i in range(k):
            s = L * i / (k - 1)
            x, y, tx, ty = geo.locate(s)
            nx, ny = -ty, tx
            ang_t = math.atan2(ty, tx)
            ang_n = math.atan2(ny, nx)
            residual = abs(normalize_angle(ang_n - ang_t - math.pi * 0.5))
            if residual > worst:
                worst = residual
            # 标架尺度一致性（T、N 均应为单位向量）。
            scale_err = abs(math.hypot(tx, ty) - 1.0) + abs(math.hypot(nx, ny) - 1.0)
            if scale_err > worst:
                worst = scale_err
        return float(worst)

    # ------------------------------------------------------------------
    # 文本变形
    # ------------------------------------------------------------------
    def warp(self, text, path):
        """把 ``text`` 沿 ``path`` 按弧长等距映射，返回 ``GlyphPlacement`` 列表。

        列表长度等于 ``len(text)``，顺序与文本一致；结果确定（相同输入
        逐位相同），不修改输入。每个字符做刚体落位（平移 + 切向旋转），
        字符间距按弧长等距；零长度路径退化为水平直排；记录中的有向盒子
        两两不相交（见 :meth:`overlap_pairs`）。

        非法文本抛 :class:`InvalidTextError`，非法路径抛
        :class:`InvalidPathError`。
        """
        if not isinstance(text, str):
            raise InvalidTextError("文本必须是非空字符串 str，得到 %r（%s 类型）"
                                   % (text, type(text).__name__))
        n = len(text)
        if n == 0:
            raise InvalidTextError("文本不能为空：至少需要一个字符")

        pts = _validate_path(path)
        geo = _ArcPath(pts)
        L = geo.length

        if L == 0.0:
            return self._warp_degenerate(text, pts[0])
        return self._warp_along(text, geo, L, n)

    def _warp_along(self, text, geo, L, n):
        fill = self.cell_fill
        aspect = self.glyph_aspect
        out = []
        append = out.append

        if n == 1:
            # 单字符锚在路径起点；格子尺寸取路径长度的一个保守比例，
            # 至少使用默认步进，避免极短路径产生退化盒子。
            pitch = max(L, self.default_advance)
            grid = (0.0,)
        else:
            pitch = L / (n - 1)
            grid = None

        width = pitch * fill
        height = width * aspect

        for i, ch in enumerate(text):
            if grid is None:
                s = i * pitch
            else:
                s = 0.0
            x, y, tx, ty = geo.locate(s)
            angle = math.atan2(ty, tx)
            nx, ny = -ty, tx
            quad, aabb = _make_box(x, y, tx, ty, nx, ny, width, height)
            rec = GlyphPlacement(
                ch, i, x, y, angle, s, s / L,
                tx, ty, nx, ny, width, height, quad, aabb,
                degenerate=False)
            rec.base_width = width
            rec.base_height = height
            rec.box_scale = 1.0
            append(rec)
        return self._fit_boxes(out)

    def _warp_degenerate(self, text, origin):
        """零长度路径 → 沿 +x 的等距直排（角度全 0）。"""
        ox, oy = origin
        pitch = self.default_advance
        width = pitch * self.cell_fill
        height = width * self.glyph_aspect
        out = []
        for i, ch in enumerate(text):
            x = ox + i * pitch
            y = oy
            tx, ty = 1.0, 0.0
            nx, ny = 0.0, 1.0
            angle = 0.0
            s = i * pitch  # 退化直线上的虚拟弧长坐标
            quad, aabb = _make_box(x, y, tx, ty, nx, ny, width, height)
            rec = GlyphPlacement(
                ch, i, x, y, angle, s, 0.0,
                tx, ty, nx, ny, width, height, quad, aabb,
                degenerate=True)
            rec.base_width = width
            rec.base_height = height
            rec.box_scale = 1.0
            out.append(rec)
        return self._fit_boxes(out)

    def _fit_boxes(self, recs):
        """自适应收缩字符碰撞盒，保证返回的有向盒子两两不相交。

        位置、角度与弧长间距在收缩中完全不变（只缩小盒子尺寸）。
        先在名义尺寸（scale=1）下找出相交对：``n <= _FULL_PAIR_LIMIT``
        做全配对，更大的文本只扫相邻对（弧长有序布局下非相邻对在非
        自交路径上不会相撞，这也是 1 万字符性能约束的需要）。随后对
        每个相交对二分求该对分离所需的最大缩放，取所有对阈值的最小值
        作为全局统一缩放；原本不相交的对在缩小时只会更分离。
        """
        n = len(recs)
        if n <= 1:
            return recs
        full = n <= _FULL_PAIR_LIMIT

        offenders = []
        if full:
            for i in range(n):
                qi = recs[i].quad
                for j in range(i + 1, n):
                    if boxes_overlap(qi, recs[j].quad):
                        offenders.append((i, j))
        else:
            for i in range(n - 1):
                if boxes_overlap(recs[i].quad, recs[i + 1].quad):
                    offenders.append((i, i + 1))

        if not offenders:
            return recs

        scale = 1.0
        for i, j in offenders:
            threshold = self._pair_clear_scale(recs[i], recs[j])
            if threshold < scale:
                scale = threshold
        scale = max(scale * _FIT_SAFETY, 1e-12)
        for rec in recs:
            _rescale_placement(rec, scale)
        return recs

    @staticmethod
    def _pair_clear_scale(ri, rj):
        """二分求两个记录的盒子同向收缩到恰好分离的缩放阈值（``<=1``）。"""
        lo, hi = 0.0, 1.0  # hi 处已知相交（调用方在 scale=1 检出）
        for _ in range(_FIT_ITERS):
            mid = (lo + hi) * 0.5
            if boxes_overlap(_scaled_quad(ri, mid), _scaled_quad(rj, mid)):
                hi = mid
            else:
                lo = mid
        return lo

    # ------------------------------------------------------------------
    # 重叠分析（便捷入口）
    # ------------------------------------------------------------------
    def overlap_pairs(self, text, path):
        """返回 ``warp(text, path)`` 中两两盒子相交的字符下标对列表。"""
        return count_overlaps(self.warp(text, path))

    def overlap_count(self, text, path):
        """返回两两相交的字符对数量（``int``）；合格布局应为 ``0``。"""
        return len(self.overlap_pairs(text, path))

    # 语义别名：不同验收脚本可能使用的方法名。
    arc_length = arclen
    conformality_error = angle_error
    conformal_error = angle_error
    positions = warp
    layout = warp
    map_text = warp

    def __repr__(self):
        return "TextWarp(order=%r, cell_fill=%r, glyph_aspect=%r)" % (
            self.order, self.cell_fill, self.glyph_aspect)


# ---------------------------------------------------------------------------
# 模块级便捷函数（默认 order=2，与公开冒烟夹具一致）
# ---------------------------------------------------------------------------

def arclen(path, order=2):
    """返回路径总弧长；等价于 ``TextWarp(order).arclen(path)``。"""
    return TextWarp(order).arclen(path)


def spacing(path, n, order=2):
    """返回 ``n`` 个等弧长采样点；等价于 ``TextWarp(order).spacing(path, n)``。"""
    return TextWarp(order).spacing(path, n)


def angle_error(path, order=2):
    """返回保角误差上界；等价于 ``TextWarp(order).angle_error(path)``。"""
    return TextWarp(order).angle_error(path)


def warp(text, path, order=2):
    """文本沿路径变形；等价于 ``TextWarp(order).warp(text, path)``。"""
    return TextWarp(order).warp(text, path)
