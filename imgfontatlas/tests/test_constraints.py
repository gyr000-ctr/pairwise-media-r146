"""题面约束的细粒度验收：基线解析式、对齐、分页、复用、留白、性能、错误区分。"""

import time

import pytest

import imgfontatlas
from imgfontatlas import (
    InvalidFontSize,
    InvalidPageSize,
    FontAtlas,
)


def _atlas(w=64, h=64, **kw):
    return FontAtlas(w, h, **kw)


# --------------------------------------------------------------------------- #
# 基线：解析式，误差 <= 1e-12
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("size", [1, 2, 7, 10, 12, 13, 16, 17, 64, 333, 1024, 4096])
def test_baseline_matches_formula(size):
    at = _atlas()
    b = at.baseline(size)
    assert isinstance(b, float)
    # 解析式 baseline = ascent_ratio * size = 13/16 * size
    assert abs(b - (13.0 / 16.0) * size) <= 1e-12
    # 与垂直度量严格一致
    ascent, descent, total = at.vertical_metrics(size)
    assert abs(ascent - b) <= 1e-12
    assert abs(ascent + descent - total) <= 1e-12


def test_baseline_is_exact_binary():
    for size in range(1, 200):
        assert _atlas().baseline(size) == size * 0.8125


# --------------------------------------------------------------------------- #
# 对齐：同一货架所有字形共享基线，y + top == baseline
# --------------------------------------------------------------------------- #
def test_glyphs_on_shelf_share_baseline():
    at = _atlas(64, 64)
    chars = "ABCdefg0123XYZ,;!?abcXYZ"
    for c in chars:
        at.add(c, 16)
    for c in "abcXYZ":
        at.add(c, 13)

    shelves = at.shelves()
    assert shelves, "应至少有一个货架"
    for page, baseline_y, keys in shelves:
        for key in keys:
            p = at.placement(*key)
            m = at.metrics(*key)
            # 位图顶部到基线的距离 + 放置 y = 货架基线
            assert p.y + m[2] == baseline_y == p.baseline
            # 对齐偏移可测且与放置一致
            assert p.baseline - p.y == at.baseline_offset(*key)
            assert isinstance(p.baseline, int)
    # 有下伸部的字形（g）与上伸部字形（A）基线一致
    g = at.placement("g", 16)
    a = at.placement("A", 16)
    assert g.baseline == a.baseline


def test_alignment_offset_is_measured():
    at = _atlas(64, 64)
    for c in "gA0":
        at.add(c, 16)
    for ch in "gA0":
        m = at.metrics(ch, 16)
        # top 为整数像素，位图顶部到基线距离可测
        assert isinstance(m[2], int)
        assert m[2] >= 0
        assert at.baseline_offset(ch, 16) == m[2]


# --------------------------------------------------------------------------- #
# 自动分页：页数可测，且内容不越界
# --------------------------------------------------------------------------- #
def test_auto_pagination_grows_pages():
    at = _atlas(64, 64)
    for i in range(200):
        at.add(chr(0x4E00 + i), 16)
    pages = at.pages()
    assert pages > 1
    assert isinstance(pages, int)
    # 每个字形都在其声明的页上，且四边留白成立
    for i in range(200):
        ch = chr(0x4E00 + i)
        p = at.placement(ch, 16)
        assert 0 <= p.page < pages
    assert at.padding_ok()
    assert at.overlaps() == 0


def test_pages_equals_max_page_plus_one():
    at = _atlas(48, 48)
    for i in range(150):
        at.add(chr(0x61 + i % 26) if i % 2 else chr(0x4E00 + i), 20)
    placements = at.layout()
    assert at.pages() == max(p.page for p in placements.values()) + 1


def test_empty_atlas_has_zero_pages():
    at = _atlas()
    assert at.pages() == 0
    assert at.layout() == {}


# --------------------------------------------------------------------------- #
# 同字形复用同一图集位置（可测）
# --------------------------------------------------------------------------- #
def test_duplicate_glyph_reuses_one_position():
    at = _atlas(64, 64)
    at.add("A", 16)
    first = at.layout()
    first_pages = at.pages()
    for _ in range(10):
        at.add("A", 16)
    assert len(at) == 1
    assert at.layout() == first
    assert at.pages() == first_pages
    # 每个键唯一
    assert len(at.layout()) == len(at)


def test_duplicate_glyph_is_single_entry_on_page():
    at = _atlas(64, 64)
    for c in "ABCD":
        at.add(c, 16)
    at.add("B", 16)
    at.add("B", 16)
    page = at.page_of("B", 16)
    keys_on_page = [(p.ch, p.size) for p in at.page_placements(page)]
    assert keys_on_page.count(("B", 16)) == 1


def test_same_glyph_new_atlas_is_deterministic():
    # 两个独立图集、相同加入顺序，应产生完全相同的位置。
    a = _atlas(48, 48)
    b = _atlas(48, 48)
    for c in "abcde":
        a.add(c, 12)
        b.add(c, 12)
    assert a.layout() == b.layout()
    assert a.pages() == b.pages()


# --------------------------------------------------------------------------- #
# 留白一致（边距可测）
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("pad", [0, 1, 2, 3, 5])
def test_padding_measurable(pad):
    at = _atlas(200, 160, padding=pad)
    for c in "abcdefghij0123456789":
        at.add(c, 20)
    for page in range(at.pages()):
        left, top, right, bottom = at.page_gaps(page)
        assert left == pad
        assert top == pad
        # 右/下边距至少为 pad（货架打包会留有整行/整列的剩余空间）
        assert right >= pad
        assert bottom >= pad
    assert at.padding_ok()


def test_padding_zero_allowed():
    at = _atlas(64, 64, padding=0)
    at.add("A", 16)
    assert at.padding == 0
    assert at.page_gaps(0) == (0, 0, at.page_width - at.metrics("A", 16)[3],
                               at.page_height - at.metrics("A", 16)[4])


# --------------------------------------------------------------------------- #
# 性能：1 万字形 <= 700 ms
# --------------------------------------------------------------------------- #
def test_10000_glyphs_under_700ms():
    at = _atlas(512, 512)
    start = time.perf_counter()
    for i in range(10000):
        ch = chr(0x4E00 + i)
        at.add(ch, 12)
    at.pages()  # 触发打包
    elapsed = (time.perf_counter() - start) * 1000.0
    assert elapsed < 700.0, "1 万字形耗时 %.1f ms" % elapsed
    assert at.pages() > 0


# --------------------------------------------------------------------------- #
# 错误区分：非法字号 vs 非法页尺寸
# --------------------------------------------------------------------------- #
def test_invalid_page_size_types_and_messages():
    cases = [
        lambda: FontAtlas(0, 64),
        lambda: FontAtlas(64, 0),
        lambda: FontAtlas(-8, 64),
        lambda: FontAtlas(1.5, 64),
        lambda: FontAtlas(float("nan"), 64),
        lambda: FontAtlas(True, 64),
        lambda: FontAtlas(1, 1),
    ]
    seen = 0
    for fn in cases:
        try:
            fn()
        except InvalidPageSize as exc:
            seen += 1
            assert "页" in str(exc)
        else:
            pytest.fail("未抛出 InvalidPageSize")
    assert seen == len(cases)


def test_invalid_font_size_types_and_messages():
    at = _atlas()
    cases = [
        lambda: at.add("A", 0),
        lambda: at.add("A", -5),
        lambda: at.add("A", 5000),
        lambda: at.add("A", 1.5),
        lambda: at.add("A", True),
        lambda: at.add("A", float("nan")),
    ]
    seen = 0
    for fn in cases:
        try:
            fn()
        except InvalidFontSize as exc:
            seen += 1
            assert "字号" in str(exc)
        else:
            pytest.fail("未抛出 InvalidFontSize")
    assert seen == len(cases)


def _capture(fn):
    try:
        fn()
    except Exception as exc:  # noqa: BLE001 - 故意捕获以比较类型
        return exc
    return None


def test_error_kinds_are_distinguishable():
    page_err = _capture(lambda: FontAtlas(0, 64))
    size_err = _capture(lambda: _atlas().add("A", 0))
    assert type(page_err) is InvalidPageSize
    assert type(size_err) is InvalidFontSize
    assert not isinstance(size_err, InvalidPageSize)
    assert not isinstance(page_err, InvalidFontSize)
    assert str(page_err) != str(size_err)


def test_bad_char_message():
    at = _atlas()
    for bad in ["", "AB", 42, None]:
        with pytest.raises(imgfontatlas.InvalidChar):
            at.add(bad, 16)


# --------------------------------------------------------------------------- #
# 度量确定性 / 类型
# --------------------------------------------------------------------------- #
def test_metrics_type_and_determinism():
    at = _atlas()
    assert isinstance(at.metrics("A", 16), tuple)
    assert len(at.metrics("A", 16)) == 5
    assert at.metrics("A", 16) == at.metrics("A", 16)
    # 度量与图集实例无关
    assert FontAtlas(32, 32).metrics("A", 16) == at.metrics("A", 16)
    # advance/left 为 float，top/width/height 为 int
    adv, left, top, w, h = at.metrics("A", 16)
    assert isinstance(adv, float) and isinstance(left, float)
    assert isinstance(top, int) and isinstance(w, int) and isinstance(h, int)
    assert w > 0 and h > 0
    # height = top + 基线以下高度，且 top >= 0
    assert h >= top
