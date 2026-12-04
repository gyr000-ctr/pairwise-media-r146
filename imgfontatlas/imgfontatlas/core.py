"""imgfontatlas 核心 API（仅标准库）。

设计要点（与 README 题面逐条对应）：

* **字形度量**：内置确定性的合成字体度量表，单位 1/64 em，全部为二进制
  可精确表示的分数。``metrics(ch, size)`` 返回
  ``(advance, left, top, width, height)``，位图 ``top``/``width``/``height``
  为整数像素，``advance``/``left`` 为像素 float（可精确表示）。
* **基线**：``baseline(size)`` 为解析式 ``13/16 * size``（ascent 比例，
  二进制精确），返回 float，误差 0。基线对齐按每个货架（shelf）统一：
  同一货架上所有字形都满足 ``y + top == shelf_baseline``（整数精确），
  任意字形的对齐偏移为 ``baseline_offset = baseline(size) - top``。
* **自动分页**：按货架打包，当前页装不下整个货架时自动新开一页；
  ``pages()`` 返回页数，``page_of()``/``placement()`` 可测。
* **同字形复用**：同一 ``(ch, size)`` 在图集中只有一个位置；重复 ``add``
  幂等，不新增条目、不改变位置与页数（``layout()`` 前后完全一致）。
* **留白一致**：与页面左/上边距恒为 ``padding``，同货架相邻字形水平间距
  恒为 ``padding``，相邻货架垂直间距恒为 ``padding``，右/下边距不小于
  ``padding``；``padding_ok()`` 可测，``page_gaps()`` 可读。
* **性能**：O(n) 惰性打包并缓存，1 万字形远低于 700 ms。
* **错误区分**：页尺寸非法抛 :class:`InvalidPageSize`，字号非法抛
  :class:`InvalidFontSize`，字符非法抛 :class:`InvalidChar`。三者互不
  相同、消息不同，均为 ``ValueError`` 子类。
"""

import math
from functools import lru_cache

__all__ = [
    "FontAtlas",
    "InvalidFontSize",
    "InvalidPageSize",
    "InvalidChar",
    "FontMetrics",
    "GlyphPlacement",
    "UNITS_PER_EM",
    "DEFAULT_PADDING",
    "MIN_FONT_SIZE",
    "MAX_FONT_SIZE",
    "font_metrics",
    "baseline_of",
    "line_height",
    "vertical_metrics",
]

# 1 em = 1024 单位；本实现内部所有度量均为 1/64 em 的整数倍。
UNITS_PER_EM = 1024
_EM_DENOM = 64
DEFAULT_PADDING = 1
MIN_FONT_SIZE = 1
MAX_FONT_SIZE = 4096

# ascent / descent / line_gap，均为二进制精确分数。
_ASCENT_RATIO = 13.0 / 16.0      # 0.8125
_DESCENT_RATIO = 3.0 / 16.0      # 0.1875
_LINE_GAP_RATIO = 4.0 / 16.0     # 0.25
# 行高 = ascent + descent + line_gap = 1.25 em
_LINE_RATIO = _ASCENT_RATIO + _DESCENT_RATIO + _LINE_GAP_RATIO


# --------------------------------------------------------------------------- #
# 输入校验
# --------------------------------------------------------------------------- #
class InvalidPageSize(ValueError):
    """页面尺寸（或留白）非法。"""


class InvalidFontSize(ValueError):
    """字号非法。"""


class InvalidChar(ValueError):
    """字符非法。"""


def _check_page_dim(value, name):
    if isinstance(value, bool):
        raise InvalidPageSize(
            "页面尺寸非法：%s 不允许布尔值 %r" % (name, value))
    if isinstance(value, float):
        if not math.isfinite(value) or value != int(value):
            raise InvalidPageSize(
                "页面尺寸非法：%s 必须为有限正整数，实际 %r" % (name, value))
        value = int(value)
    elif not isinstance(value, int):
        raise InvalidPageSize(
            "页面尺寸非法：%s 必须为整数，实际类型 %s"
            % (name, type(value).__name__)
        )
    if value <= 0:
        raise InvalidPageSize(
            "页面尺寸非法：%s 必须为正数，实际 %r" % (name, value))
    return value


def _check_padding(value):
    if isinstance(value, bool):
        raise InvalidPageSize("留白非法：不允许布尔值 %r" % (value,))
    if isinstance(value, float):
        if not math.isfinite(value) or value != int(value):
            raise InvalidPageSize("留白非法：必须为有限整数，实际 %r" % (value,))
        value = int(value)
    elif not isinstance(value, int):
        raise InvalidPageSize(
            "留白非法：必须为整数，实际类型 %s" % (type(value).__name__,)
        )
    if value < 0:
        raise InvalidPageSize("留白非法：必须非负，实际 %r" % (value,))
    return value


def _check_size(value):
    if isinstance(value, bool):
        raise InvalidFontSize("字号非法：不允许布尔值 %r" % (value,))
    if isinstance(value, float):
        if not math.isfinite(value) or value != int(value):
            raise InvalidFontSize("字号非法：必须为有限整数，实际 %r" % (value,))
        value = int(value)
    elif not isinstance(value, int):
        raise InvalidFontSize(
            "字号非法：必须为整数，实际类型 %s" % (type(value).__name__,)
        )
    if not (MIN_FONT_SIZE <= value <= MAX_FONT_SIZE):
        raise InvalidFontSize(
            "字号非法：须在 [%d, %d] 内，实际 %d"
            % (MIN_FONT_SIZE, MAX_FONT_SIZE, value)
        )
    return value


def _check_char(ch):
    if not isinstance(ch, str):
        raise InvalidChar("字符非法：必须为 str，实际类型 %s" % (type(ch).__name__,))
    if len(ch) != 1:
        raise InvalidChar("字符非法：必须恰好一个字符，实际长度 %d" % (len(ch),))
    if ch in ("\x00", "\n", "\r", "\t") or not ch.isprintable():
        raise InvalidChar("字符非法：不允许控制字符或空字符 %r" % (ch,))
    return ch


# --------------------------------------------------------------------------- #
# 合成字体度量表
# --------------------------------------------------------------------------- #
# 每类字符的包围盒（单位 1/64 em）：(x_min, x_max, y_min, y_max)。
# y 轴向上为正，基线为 y = 0。
_CLASS_BBOX = {
    "digit": (4, 36, 0, 46),
    "upper": (5, 40, 0, 46),
    "lower": (4, 35, -2, 32),
    "punctuation": (6, 23, -3, 42),
    "space": (0, 19, 0, 0),
}


def _class_of(ch):
    if ch == " ":
        return "space"
    if "0" <= ch <= "9":
        return "digit"
    if ("A" <= ch <= "Z") or (0x00C0 <= ord(ch) <= 0x017F):
        return "upper"
    if "a" <= ch <= "z":
        return "lower"
    if ord(ch) < 128:
        return "punctuation"
    return "lower"


def _em_metrics(ch):
    """返回 (x_min, x_max, y_min, y_max, advance)，单位 1/64 em（整数）。"""
    x_min, x_max, y_min, y_max = _CLASS_BBOX[_class_of(ch)]
    # 基于 ord 的确定性微调（不使用 hash，跨进程稳定）。
    j = ord(ch) % 3            # 0..2
    k = (ord(ch) + 3) % 4      # 0..3
    x_min = x_min + k
    x_max = max(x_min + 4, x_max - j)
    advance = x_max + 3 + ((ord(ch) * 5 + 1) % 3)
    return x_min, x_max, y_min, y_max, advance


class FontMetrics:
    """不可变的字形+字号度量快照。

    字段（``top``/``width``/``height`` 为整数像素，其余为 float）：

    * ``advance`` —— 前进宽度
    * ``left``    —— 位图相对笔位（基线原点）的左偏移
    * ``top``     —— 位图顶部到基线的像素距离（>= 0）
    * ``width``   —— 位图宽（>= 0）
    * ``height``  —— 位图高（>= 0）；``height == top + 基线以下高度``
    """

    __slots__ = ("ch", "size", "advance", "left", "top", "width", "height")

    def __init__(self, ch, size, advance, left, top, width, height):
        object.__setattr__(self, "ch", ch)
        object.__setattr__(self, "size", size)
        object.__setattr__(self, "advance", advance)
        object.__setattr__(self, "left", left)
        object.__setattr__(self, "top", top)
        object.__setattr__(self, "width", width)
        object.__setattr__(self, "height", height)

    def __setattr__(self, name, value):  # 不可变
        raise AttributeError("FontMetrics 不可变")

    def as_tuple(self):
        return (self.advance, self.left, self.top, self.width, self.height)

    def _key(self):
        return (self.ch, self.size, self.as_tuple())

    def __eq__(self, other):
        if isinstance(other, FontMetrics):
            return self._key() == other._key()
        return NotImplemented

    def __hash__(self):
        return hash(self._key())

    def __repr__(self):
        return "FontMetrics(%r, size=%r, advance=%r, left=%r, top=%r, %dx%d)" % (
            self.ch, self.size, self.advance, self.left, self.top,
            self.width, self.height,
        )


class GlyphPlacement:
    """字形在图集中的放置（页序 + 页面坐标），坐标均为整数像素。

    * ``x`` / ``y``：位图左上角（页面坐标，原点为页面左上角）；
    * ``baseline``：该字形基线的页面 y 坐标；
    * ``height``：位图高。
    """

    __slots__ = ("ch", "size", "page", "x", "y", "width", "height", "baseline")

    def __init__(self, ch, size, page, x, y, width, height, baseline):
        object.__setattr__(self, "ch", ch)
        object.__setattr__(self, "size", size)
        object.__setattr__(self, "page", page)
        object.__setattr__(self, "x", x)
        object.__setattr__(self, "y", y)
        object.__setattr__(self, "width", width)
        object.__setattr__(self, "height", height)
        object.__setattr__(self, "baseline", baseline)

    def __setattr__(self, name, value):
        raise AttributeError("GlyphPlacement 不可变")

    @property
    def rect(self):
        """``(page, x, y, width, height)``"""
        return (self.page, self.x, self.y, self.width, self.height)

    def _key(self):
        return self.rect + (self.baseline,)

    def __eq__(self, other):
        if isinstance(other, GlyphPlacement):
            return self._key() == other._key()
        return NotImplemented

    def __hash__(self):
        return hash(self._key())

    def __iter__(self):
        # 便于解包：page, x, y, width, height
        return iter(self.rect)

    def __repr__(self):
        return (
            "GlyphPlacement(%r, size=%r, page=%d, x=%d, y=%d, %dx%d, baseline=%d)"
            % (self.ch, self.size, self.page, self.x, self.y,
               self.width, self.height, self.baseline)
        )


@lru_cache(maxsize=65536)
def _metrics_cached(ch, size):
    """按 (ch, size) 计算不可变度量；缓存后重复调用 O(1)。

    所有中间量都是 ``整数 * size / 64``（除以 2 的幂），二进制精确。
    """
    x_min, x_max, y_min, y_max, advance_u = _em_metrics(ch)
    left = x_min * size / _EM_DENOM
    width_f = max(0, x_max - x_min) * size / _EM_DENOM
    top_f = max(0, y_max) * size / _EM_DENOM
    bottom_f = max(0, -y_min) * size / _EM_DENOM
    advance = advance_u * size / _EM_DENOM
    # 上/下各向上取整到整像素，保证不裁切且基线落在整像素线上。
    top_i = int(math.ceil(top_f - 1e-12))
    bottom_i = int(math.ceil(bottom_f - 1e-12))
    width_i = int(math.ceil(width_f - 1e-12))
    if width_i == 0 and width_f > 0:
        width_i = 1
    return FontMetrics(ch, size, advance, float(left), top_i,
                       width_i, top_i + bottom_i)


def font_metrics(ch, size):
    """公开的度量查询（校验后返回 :class:`FontMetrics`）。"""
    return _metrics_cached(_check_char(ch), _check_size(size))


@lru_cache(maxsize=256)
def _baseline_cached(size):
    return size * 13 / 16.0          # 等价于 _ASCENT_RATIO * size，二进制精确


def baseline_of(size):
    """解析式基线 ``ascent = 13/16 * size``（float，误差 0）。"""
    return _baseline_cached(_check_size(size))


@lru_cache(maxsize=256)
def _line_height_cached(size):
    return size * 20 / 16.0          # (13 + 3 + 4) / 16 * size


def line_height(size):
    """行高 = (ascent + descent + line_gap) * size = 1.25 * size。"""
    return _line_height_cached(_check_size(size))


@lru_cache(maxsize=256)
def _vertical_metrics_cached(size):
    ascent = size * 13 / 16.0
    descent = size * 3 / 16.0
    return (ascent, descent, ascent + descent)


def vertical_metrics(size):
    """``(ascent, descent, ascent + descent)``，与 ``baseline(size)`` 严格一致。"""
    return _vertical_metrics_cached(_check_size(size))


# --------------------------------------------------------------------------- #
# 图集
# --------------------------------------------------------------------------- #
class FontAtlas:
    """基于整货架（shelf）打包的多页字形图集，货架内按基线对齐。"""

    def __init__(self, page_w, page_h, padding=DEFAULT_PADDING):
        self._page_w = _check_page_dim(page_w, "page_w")
        self._page_h = _check_page_dim(page_h, "page_h")
        self._padding = _check_padding(padding)
        pad = self._padding
        # 两倍留白之外至少还要 1 像素内容空间。
        if self._page_w < 2 * pad + 1 or self._page_h < 2 * pad + 1:
            raise InvalidPageSize(
                "页面尺寸非法：%dx%d 放不下留白 %d（每边留白且至少 1 像素内容）"
                % (self._page_w, self._page_h, pad)
            )
        self._glyphs = []          # 插入顺序：(ch, size)
        self._seen = set()         # 去重键
        self._layout = None        # 惰性构建：dict[(ch, size)] -> GlyphPlacement
        self._page_count = None
        self._shelves = None       # 惰性构建：每页的货架元数据

    # -- 基本访问 ---------------------------------------------------------- #
    @property
    def page_size(self):
        return (self._page_w, self._page_h)

    @property
    def padding(self):
        return self._padding

    @property
    def page_width(self):
        return self._page_w

    @property
    def page_height(self):
        return self._page_h

    def __len__(self):
        return len(self._glyphs)

    def __contains__(self, item):
        return item in self._seen

    def __iter__(self):
        return iter(self._glyphs)

    # -- 增加字形 ---------------------------------------------------------- #
    def add(self, ch, size):
        """加入字形；返回 ``(ch, size)``。

        幂等：相同 ``(ch, size)`` 重复调用不新增条目、不改变位置或页数。
        """
        ch = _check_char(ch)
        size = _check_size(size)
        key = (ch, size)
        if key not in self._seen:
            self._validate_fits(ch, size)
            self._seen.add(key)
            self._glyphs.append(key)
            self._layout = None
            self._page_count = None
            self._shelves = None
        return key

    def add_all(self, chars, size):
        """批量加入同字号字符，返回键列表。"""
        return [self.add(ch, size) for ch in chars]

    def _validate_fits(self, ch, size):
        """单个字形加留白必须能放进一页，否则视为页尺寸非法。"""
        m = _metrics_cached(ch, size)
        pad = self._padding
        if m.width + 2 * pad > self._page_w or m.height + 2 * pad > self._page_h:
            raise InvalidPageSize(
                "页面尺寸非法：%r@%d 的位图 %dx%d 加留白 %d 放不进 %dx%d 的页"
                % (ch, size, m.width, m.height, pad, self._page_w, self._page_h)
            )

    # -- 度量 -------------------------------------------------------------- #
    def baseline(self, size):
        """解析式基线（float）。"""
        return baseline_of(size)

    def metrics(self, ch, size):
        """``(advance, left, top, width, height)``，确定且可复用。"""
        return font_metrics(ch, size).as_tuple()

    def metrics_obj(self, ch, size):
        return font_metrics(ch, size)

    def baseline_offset(self, ch, size):
        """位图顶部到基线的像素距离 = ``metrics[...][2]``（即 ``top``）。

        与放置一致：``placement.baseline - placement.y == baseline_offset``。
        """
        return float(font_metrics(ch, size).top)

    def vertical_metrics(self, size):
        return vertical_metrics(size)

    def line_height(self, size):
        return line_height(size)

    # -- 打包 / 分页 -------------------------------------------------------- #
    def _build_layout(self):
        if self._layout is not None:
            return self._layout
        pad = self._padding
        page_w = self._page_w
        page_h = self._page_h
        right_limit = page_w - pad     # 内容 x 不得超过此值
        bottom_limit = page_h - pad    # 内容底不得超过此值

        placements = {}
        shelves = []                   # [(page, shelf_baseline, keys)]
        page = 0
        shelf_y = pad
        i = 0
        n = len(self._glyphs)

        while i < n:
            # 1) 按宽度收集一整个货架；遇到放不下的字形即停止（标准 shelf 打包）。
            shelf_keys = []
            x = pad
            while i < n:
                ch, size = self._glyphs[i]
                m = _metrics_cached(ch, size)
                if x + m.width > right_limit:
                    break
                shelf_keys.append((ch, size, m))
                x += m.width + pad
                i += 1

            # 2) 货架高度 = max(top) + max(below baseline)，基线放在 max(top)。
            max_top = max(m.top for _, _, m in shelf_keys)
            max_bottom = max(m.height - m.top for _, _, m in shelf_keys)
            shelf_h = max_top + max_bottom

            # 3) 当前页放不下整个货架则换页。
            if shelf_y + shelf_h > bottom_limit:
                page += 1
                shelf_y = pad

            baseline_y = shelf_y + max_top
            x = pad
            for ch, size, m in shelf_keys:
                y = baseline_y - m.top
                placements[(ch, size)] = GlyphPlacement(
                    ch, size, page, x, y, m.width, m.height, baseline_y
                )
                x += m.width + pad

            shelves.append((page, baseline_y, [(k[0], k[1]) for k in shelf_keys]))
            shelf_y += shelf_h + pad

        self._layout = placements
        self._page_count = page + 1 if self._glyphs else 0
        self._shelves = shelves
        return placements

    def layout(self):
        """``dict[(ch, size)] -> GlyphPlacement``；构建后缓存。"""
        return dict(self._build_layout())

    def pages(self):
        """页数（int）；空图集为 0。"""
        self._build_layout()
        return self._page_count

    def placement(self, ch, size):
        ch = _check_char(ch)
        size = _check_size(size)
        key = (ch, size)
        if key not in self._seen:
            raise KeyError("字形 %r@%d 未加入图集" % (ch, size))
        return self._build_layout()[key]

    def page_of(self, ch, size):
        """字形所在页序（0 起）。"""
        return self.placement(ch, size).page

    def glyph_rect(self, ch, size):
        """``(page, x, y, width, height)``。"""
        return self.placement(ch, size).rect

    def page_placements(self, page):
        """某页上的全部放置（按 y、x 排序）。"""
        if isinstance(page, bool) or not isinstance(page, int) or page < 0:
            raise ValueError("页序非法：%r" % (page,))
        out = [p for p in self._build_layout().values() if p.page == page]
        out.sort(key=lambda p: (p.y, p.x))
        return out

    def shelves(self):
        """返回 ``[(page, baseline_y, [(ch, size), ...]), ...]``（基线对齐可测）。"""
        self._build_layout()
        return list(self._shelves)

    # -- 留白 / 重叠可测 ---------------------------------------------------- #
    def page_content_bounds(self, page):
        """内容外包盒 ``(min_x, min_y, max_x, max_y)``；空页返回 ``None``。"""
        ps = self.page_placements(page)
        if not ps:
            return None
        return (
            min(p.x for p in ps),
            min(p.y for p in ps),
            max(p.x + p.width for p in ps),
            max(p.y + p.height for p in ps),
        )

    def page_gaps(self, page):
        """四边实际留白 ``(left, top, right, bottom)``；空页返回 ``None``。"""
        b = self.page_content_bounds(page)
        if b is None:
            return None
        return (b[0], b[1], self._page_w - b[2], self._page_h - b[3])

    def padding_ok(self):
        """校验留白规则（左/上边距与内部间距均为 padding，右/下不小于）。"""
        pad = self._padding
        for page in range(self.pages()):
            gaps = self.page_gaps(page)
            if gaps is None:
                continue
            left, top, right, bottom = gaps
            if left != pad or top != pad:
                return False
            if right < pad or bottom < pad:
                return False
            ps = self.page_placements(page)
            for a, b in zip(ps, ps[1:]):
                if a.y == b.y:  # 同一货架：水平间距必须等于 padding
                    lo, hi = sorted((a, b), key=lambda p: p.x)
                    if hi.x - (lo.x + lo.width) != pad:
                        return False
        # 货架间垂直间距必须等于 padding。
        by_page = {}
        for page, baseline_y, keys in self._shelves:
            min_y = min(self._layout[k].y for k in keys)
            max_b = max(self._layout[k].y + self._layout[k].height for k in keys)
            by_page.setdefault(page, []).append((min_y, max_b))
        for spans in by_page.values():
            spans.sort()
            for (_, prev_bottom), (next_top, _) in zip(spans, spans[1:]):
                if next_top - prev_bottom != pad:
                    return False
        return True

    def overlaps(self):
        """同页放置对的重叠数量（应为 0）。"""
        ps = list(self._build_layout().values())
        count = 0
        for i in range(len(ps)):
            a = ps[i]
            for j in range(i + 1, len(ps)):
                b = ps[j]
                if a.page != b.page:
                    continue
                if (a.x < b.x + b.width and b.x < a.x + a.width and
                        a.y < b.y + b.height and b.y < a.y + a.height):
                    count += 1
        return count

    def __repr__(self):
        return "FontAtlas(%dx%d, padding=%d, glyphs=%d, pages=%d)" % (
            self._page_w, self._page_h, self._padding, len(self._glyphs),
            self.pages(),
        )
