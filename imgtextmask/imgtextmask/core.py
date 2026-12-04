"""imgtextmask：文本掩码（字形轮廓 → 逐像素抗锯齿覆盖度 → 并集去重）。

仅使用 Python 标准库。

语义模型
========

* 内置矢量字形库 :data:`imgtextmask.glyphdata.GLYPHS`，每个字形由若干
  闭合轮廓环（polygon rings）组成；外环逆时针（有向面积为正），孔洞
  顺时针（有向面积为负），不相连的多个外环（如 ``i`` 的点）同向。
* 字号 ``size`` 以像素/em 计：设计单位到像素的缩放 ``k = size / UPM``。
  字形在画布中按 em 中心与前进宽度居中放置（``coverage`` 与
  ``mask([g])`` 使用完全相同的放置约定）。
* 像素 ``(i, j)`` 对应像素方块 ``[i, i+1] × [j, j+1]``（y 轴向下，
  行号自上而下）。单像素覆盖度由**轮廓与像素方块的精确交面积**给出：
  对每个环用 Sutherland–Hodgman 裁剪到像素方块，再按有向 shoelace
  面积求和（绕序天然扣除孔洞），因此结果是轮廓在该像素内的真实面积
  比例，而不是采样估计；边界像素为分数，全内/全外像素精确为 1/0。
* ``mask(glyphs, size)`` 把所有字形在同一规范坐标系下的覆盖缓冲做
  **并集**：逐像素取各字形覆盖度的最大值。覆盖度是面积比例，max 即
  覆盖集合的并集语义——重叠字形（包括重复同一字形）绝不会重复累加，
  且结果逐像素恒在 ``[0, 1]``。

异常
====

非法画布尺寸、非法字形、非法字号分别抛出可区分的异常类型
（均为 :class:`TextMaskError` / :class:`ValueError` 子类）。
"""

from __future__ import annotations

import math

from .glyphdata import ASCENT, DESCENT, GLYPHS, UPM, Y_CENTER

__all__ = [
    "TextMask",
    "TextMaskError",
    "InvalidCanvasSizeError",
    "InvalidGlyphError",
    "InvalidFontSizeError",
    "CanvasSizeError",
    "GlyphError",
    "FontSizeError",
    "InvalidSizeError",
]


# ---------------------------------------------------------------------------
# 异常：三类输入错误可区分
# ---------------------------------------------------------------------------


class TextMaskError(ValueError):
    """imgtextmask 所有可预期输入错误的基类（同时是 ValueError）。"""


class InvalidCanvasSizeError(TextMaskError):
    """画布宽/高不是正整数。"""


class InvalidGlyphError(TextMaskError):
    """字形为空、类型错误或不在内置轮廓库中。"""


class InvalidFontSizeError(TextMaskError):
    """字号不是有限正数。"""


# 便于外部按常见命名捕获的别名
CanvasSizeError = InvalidCanvasSizeError
GlyphError = InvalidGlyphError
FontSizeError = InvalidFontSizeError
InvalidSizeError = InvalidFontSizeError


# ---------------------------------------------------------------------------
# 输入校验
# ---------------------------------------------------------------------------


def _check_dim(value, name):
    """校验画布尺寸：正整数（接受整数值 float），返回 int。"""
    if isinstance(value, bool):
        raise InvalidCanvasSizeError(f"非法画布尺寸: {name} 必须是正整数，得到 {value!r}")
    if isinstance(value, int):
        n = value
    elif isinstance(value, float) and math.isfinite(value) and value.is_integer():
        n = int(value)
    else:
        raise InvalidCanvasSizeError(
            f"非法画布尺寸: {name} 必须是正整数，得到 {value!r}"
        )
    if n <= 0:
        raise InvalidCanvasSizeError(
            f"非法画布尺寸: {name} 必须 > 0，得到 {value!r}"
        )
    return n


def _check_size(size):
    """校验字号：有限实数且 > 0，返回 float。"""
    if isinstance(size, bool) or not isinstance(size, (int, float)):
        raise InvalidFontSizeError(
            f"非法字号: size 必须是正实数（像素/em），得到 {size!r}"
        )
    f = float(size)
    if math.isnan(f) or math.isinf(f):
        raise InvalidFontSizeError("非法字号: size 不能是 NaN 或无穷大")
    if f <= 0.0:
        raise InvalidFontSizeError(f"非法字号: size 必须 > 0，得到 {size!r}")
    return f


def _check_glyph(glyph):
    """校验单个字形标识：非空单字符且轮廓库支持，返回该字符。"""
    if not isinstance(glyph, str):
        raise InvalidGlyphError(
            f"非法字形: 字形必须是字符串字符，得到 {type(glyph).__name__}: {glyph!r}"
        )
    if len(glyph) == 0:
        raise InvalidGlyphError("非法字形: 空字符串不是有效字形")
    if len(glyph) != 1:
        raise InvalidGlyphError(
            f"非法字形: {glyph!r} 不是单个字形字符（内置库支持 ASCII 可打印字符）"
        )
    if glyph not in GLYPHS:
        raise InvalidGlyphError(
            f"非法字形: 内置轮廓库不包含字符 {glyph!r}（仅支持 ASCII 0x20–0x7E）"
        )
    return glyph


# ---------------------------------------------------------------------------
# 轮廓 → 像素覆盖度（精确面积）
# ---------------------------------------------------------------------------


def _signed_area(poly):
    """多边形有向面积（shoelace）；坐标顺序决定符号。"""
    s = 0.0
    n = len(poly)
    for i in range(n):
        x0, y0 = poly[i]
        x1, y1 = poly[(i + 1) % n]
        s += x0 * y1 - x1 * y0
    return s * 0.5


def _clip_to_rect(poly, x0, y0, x1, y1):
    """Sutherland–Hodgman 把环裁剪到像素方块 [x0,x1]×[y0,y1]。

    依次保留四个半平面 ``x>=x0``、``x<=x1``、``y>=y0``、``y<=y1``
    （y 轴向下的像素坐标系，数学形式不变）。
    """
    planes = (
        (1.0, 0.0, -x0),
        (-1.0, 0.0, x1),
        (0.0, 1.0, -y0),
        (0.0, -1.0, y1),
    )
    for a, b, c in planes:
        if not poly:
            return poly
        out = []
        px, py = poly[-1]
        fp = a * px + b * py + c
        for qx, qy in poly:
            fq = a * qx + b * qy + c
            pin = fp >= 0.0
            qin = fq >= 0.0
            if qin:
                if not pin:  # 外 → 内：求交点
                    t = fp / (fp - fq)
                    out.append((px + (qx - px) * t, py + (qy - py) * t))
                out.append((qx, qy))
            elif pin:  # 内 → 外：求交点
                t = fp / (fp - fq)
                out.append((px + (qx - px) * t, py + (qy - py) * t))
            px, py, fp = qx, qy, fq
        poly = out
    return poly


def _pixel_coverage(rings, bboxes, x0, y0, x1, y1):
    """单个像素方块内所有环的有向交面积之和 → [0,1] 覆盖度。

    变换到像素坐标后 y 轴反向，字体约定的绕序符号翻转，故取
    ``-Σ signed_area`` 作为填充面积（像素面积为 1）。
    """
    total = 0.0
    for ring, (rx0, ry0, rx1, ry1) in zip(rings, bboxes):
        # 环包围盒与像素方块不相交：零贡献（保守剪枝）
        if rx1 < x0 or rx0 > x1 or ry1 < y0 or ry0 > y1:
            continue
        # 整个环都在像素方块内：交就是环本身，直接取有向面积
        if rx0 >= x0 and rx1 <= x1 and ry0 >= y0 and ry1 <= y1:
            total += _signed_area(ring)
            continue
        clipped = _clip_to_rect(ring, x0, y0, x1, y1)
        if len(clipped) >= 3:
            total += _signed_area(clipped)
    coverage = -total
    if coverage <= 0.0:
        return 0.0
    if coverage >= 1.0:
        return 1.0
    return coverage


def _transform_glyph(glyph, size, w, h):
    """把字体设计坐标的轮廓变换到画布像素坐标。

    缩放 ``k = size / UPM``（size 即 em 像素高度）；水平以该字形前进
    宽度中心对齐画布中心，垂直以字体 em 可视中心 ``Y_CENTER`` 对齐
    画布中心，y 轴翻转（设计 y 向上 → 像素行向下）。
    """
    _adv, font_rings = GLYPHS[glyph]
    k = size / UPM
    tx = w * 0.5 - _adv * 0.5 * k
    ty = h * 0.5 + Y_CENTER * k
    rings = []
    bboxes = []
    for ring in font_rings:
        tr = [(tx + x * k, ty - y * k) for x, y in ring]
        xs = [p[0] for p in tr]
        ys = [p[1] for p in tr]
        rings.append(tr)
        bboxes.append((min(xs), min(ys), max(xs), max(ys)))
    return rings, bboxes


# ---------------------------------------------------------------------------
# 公开 API
# ---------------------------------------------------------------------------


class TextMask:
    """给定画布尺寸的文本/字形掩码生成器。

    Parameters
    ----------
    w, h:
        画布宽、高（像素，正整数）。输出掩码为 ``h`` 行、每行 ``w`` 个
        float，取值严格落在 ``[0, 1]``。
    """

    def __init__(self, w, h):
        self.w = _check_dim(w, "w（宽度）")
        self.h = _check_dim(h, "h（高度）")

    # -- 单字形覆盖度 -------------------------------------------------------

    def coverage(self, glyph, size):
        """返回单个字形在整个画布上的逐像素覆盖度（h×w 的 float 二维列表）。"""
        ch = _check_glyph(glyph)
        s = _check_size(size)
        return self._render(ch, s)

    def bbox(self, glyph, size):
        """返回字形墨迹在画布像素坐标系中的包围盒 ``(x0, y0, x1, y1)``。

        坐标为 float，y 向下；与 :meth:`coverage` 的非零区域一致。
        无轮廓字形（如空格）返回画布中心处的零尺寸盒。
        """
        ch = _check_glyph(glyph)
        s = _check_size(size)
        rings, bboxes = _transform_glyph(ch, s, self.w, self.h)
        if not bboxes:
            cx = self.w * 0.5
            cy = self.h * 0.5
            return (cx, cy, cx, cy)
        return (
            min(b[0] for b in bboxes),
            min(b[1] for b in bboxes),
            max(b[2] for b in bboxes),
            max(b[3] for b in bboxes),
        )

    # -- 多字形并集掩码 -----------------------------------------------------

    def mask(self, glyphs, size):
        """返回 ``glyphs`` 中所有字形的并集掩码（h×w float，[0,1]）。

        每个字形按与 :meth:`coverage` 相同的规范位置渲染，再逐像素取
        max 做并集：重叠/重复字形只计一次，绝不重复累加。空列表（或空
        文本）返回全零掩码。
        """
        s = _check_size(size)

        if isinstance(glyphs, str):
            chars = list(glyphs)
        elif isinstance(glyphs, (list, tuple)):
            chars = list(glyphs)
        else:
            raise InvalidGlyphError(
                f"非法字形列表: glyphs 必须是字符列表（list[str]），"
                f"得到 {type(glyphs).__name__}"
            )

        if len(chars) == 0:
            return [[0.0] * self.w for _ in range(self.h)]

        # 先全部校验，避免渲染到一半才报错
        for g in chars:
            _check_glyph(g)

        union = [[0.0] * self.w for _ in range(self.h)]
        for g in chars:
            cov = self._render(g, s)
            for j in range(self.h):
                urow = union[j]
                crow = cov[j]
                for i in range(self.w):
                    c = crow[i]
                    if c > urow[i]:
                        urow[i] = c
        return union

    # -- 内部渲染 -----------------------------------------------------------

    def _render(self, ch, size_float):
        """渲染单个已校验字形；size_float 已是校验过的 float。"""
        w, h = self.w, self.h
        rings, bboxes = _transform_glyph(ch, size_float, w, h)
        img = [[0.0] * w for _ in range(h)]
        if not rings:
            return img

        gx0 = min(b[0] for b in bboxes)
        gy0 = min(b[1] for b in bboxes)
        gx1 = max(b[2] for b in bboxes)
        gy1 = max(b[3] for b in bboxes)

        # 只遍历轮廓包围盒可能触及的像素行/列（外扩 1 像素余量）
        i0 = max(0, int(math.floor(gx0)) - 1)
        i1 = min(w - 1, int(math.ceil(gx1)) + 1)
        j0 = max(0, int(math.floor(gy0)) - 1)
        j1 = min(h - 1, int(math.ceil(gy1)) + 1)
        if i0 > i1 or j0 > j1:
            return img

        for j in range(j0, j1 + 1):
            y0 = float(j)
            y1 = y0 + 1.0
            row = img[j]
            for i in range(i0, i1 + 1):
                x0 = float(i)
                c = _pixel_coverage(rings, bboxes, x0, y0, x0 + 1.0, y1)
                if c != 0.0:
                    row[i] = c
        return img
