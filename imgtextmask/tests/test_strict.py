"""imgtextmask 严格约束验收（题面中文约束的可执行校验）。

覆盖：
- 按字形轮廓计算的逐像素覆盖度与独立精确面积恒等式一致（<=1e-9）；
- 覆盖度与独立的逐像素网格超采样对照，且随超采样倍数收敛；
- 并集去重：重复/重叠字形不重复累加（['A','A'] 与 coverage('A') 逐值相等）；
- 覆盖度逐像素在 [0,1]；空文本 / 空格字形返回全零；
- 非法字形与非法字号抛出可区分的异常类型；
- 1 万像素 × 10 字形性能上界 700 ms；
- 确定性、返回值隔离、bbox 一致性。

运行：cd imgtextmask && python -m pytest tests -q
"""

import math
import time

import pytest

import imgtextmask
from imgtextmask import core as _core
from imgtextmask.glyphdata import GLYPHS, UPM, Y_CENTER


# ---------------------------------------------------------------------------
# 独立参考实现：逐像素网格超采样 + 射线法点在轮廓内（与被测代码不同路径）
# ---------------------------------------------------------------------------


def _supersample_reference(ch, size, w, h, factor):
    adv, rings = GLYPHS[ch]
    k = size / UPM
    tx = w * 0.5 - adv * 0.5 * k
    ty = h * 0.5 + Y_CENTER * k
    prings = [[(tx + x * k, ty - y * k) for x, y in ring] for ring in rings]

    def inside(x, y):
        hit = False
        for r in prings:
            n = len(r)
            j = n - 1
            for i in range(n):
                xi, yi = r[i]
                xj, yj = r[j]
                if (yi > y) != (yj > y):
                    xc = (xj - xi) * (y - yi) / (yj - yi + 1e-30) + xi
                    if x < xc:
                        hit = not hit
                j = i
        return hit

    out = [[0.0] * w for _ in range(h)]
    f2 = factor * factor
    for j in range(h):
        for i in range(w):
            cnt = 0
            for sy in range(factor):
                y = j + (sy + 0.5) / factor
                for sx in range(factor):
                    x = i + (sx + 0.5) / factor
                    cnt += int(inside(x, y))
            out[j][i] = cnt / f2
    return out


def _max_abs_diff(a, b):
    return max(
        abs(x - y)
        for ra, rb in zip(a, b)
        for x, y in zip(ra, rb)
    )


def _design_signed_area(ch):
    total = 0.0
    for r in GLYPHS[ch][1]:
        s = 0.0
        n = len(r)
        for i in range(n):
            x0, y0 = r[i]
            x1, y1 = r[(i + 1) % n]
            s += x0 * y1 - x1 * y0
        total += s * 0.5
    return total


# ---------------------------------------------------------------------------
# API 形态 / 基础契约
# ---------------------------------------------------------------------------


def test_api_shapes_and_types():
    t = imgtextmask.TextMask(8, 8)
    m = t.mask(["A"], 4)
    c = t.coverage("A", 4)
    b = t.bbox("A", 4)
    assert isinstance(m, list) and len(m) == 8 and all(len(row) == 8 for row in m)
    assert isinstance(c, list) and len(c) == 8 and all(len(row) == 8 for row in c)
    assert isinstance(m[0][0], float) and isinstance(c[0][0], float)
    assert isinstance(b, tuple) and len(b) == 4
    assert all(isinstance(v, float) for v in b)
    # 构造参数被保存为正整数
    assert t.w == 8 and t.h == 8


def test_deterministic_and_fresh_outputs():
    t = imgtextmask.TextMask(24, 16)
    a = t.mask(["A", "B"], 18)
    b = t.mask(["A", "B"], 18)
    assert a == b
    c1 = t.coverage("A", 12)
    c2 = t.coverage("A", 12)
    assert c1 == c2
    # 调用方篡改返回矩阵不得影响后续结果（无共享缓存/别名）
    a[0][0] = 9.99
    c1[3][3] = 123.0
    assert t.mask(["A", "B"], 18)[0][0] != 9.99
    assert t.coverage("A", 12)[3][3] != 123.0
    # 入参列表不被修改
    glyphs = ["A", "A"]
    t.mask(glyphs, 10)
    assert glyphs == ["A", "A"]


# ---------------------------------------------------------------------------
# [0,1] 逐像素覆盖度
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ch", list("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789") + ["O", "B", "?", "@", "."])
@pytest.mark.parametrize("size", [3, 4, 12, 32])
def test_coverage_bounded_every_pixel(ch, size):
    t = imgtextmask.TextMask(48, 32)
    m = t.coverage(ch, size)
    assert len(m) == 32 and all(len(row) == 48 for row in m)
    for row in m:
        for v in row:
            assert isinstance(v, float)
            assert 0.0 <= v <= 1.0


@pytest.mark.parametrize("w,h", [(1, 1), (8, 8), (100, 100), (3, 57)])
def test_mask_bounded_across_canvases(w, h):
    t = imgtextmask.TextMask(w, h)
    for glyphs in (["A"], list("ABCDEFGHIJ"), ["O", "0", "B"]):
        m = t.mask(glyphs, 16)
        assert len(m) == h and all(len(row) == w for row in m)
        assert all(0.0 <= v <= 1.0 for row in m for v in row)


# ---------------------------------------------------------------------------
# 空文本 / 空字形
# ---------------------------------------------------------------------------


def test_empty_text_all_zero():
    t = imgtextmask.TextMask(16, 12)
    m = t.mask([], 4)
    assert len(m) == 12 and all(len(row) == 16 for row in m)
    assert all(v == 0.0 for row in m for v in row)
    # 每次返回全新矩阵
    assert m is not t.mask([], 4)
    m[0][0] = 1.0
    assert all(v == 0.0 for row in t.mask([], 4) for v in row)


def test_space_glyph_is_zero_but_valid():
    t = imgtextmask.TextMask(16, 12)
    m = t.coverage(" ", 16)
    assert all(v == 0.0 for row in m for v in row)
    u = t.mask([" ", "A"], 16)
    assert u == t.coverage("A", 16)


# ---------------------------------------------------------------------------
# 并集去重
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("size", [4, 12, 24, 40])
def test_duplicate_glyph_dedup_exact(size):
    t = imgtextmask.TextMask(60, 40)
    single = t.coverage("A", size)
    twice = t.mask(["A", "A"], size)
    thrice = t.mask(["A", "A", "A"], size)
    # 重复同一字形：并集必须与单字形覆盖逐值相等（不重复累加）
    assert twice == single
    assert thrice == single


def test_union_is_pointwise_max_no_double_count():
    t = imgtextmask.TextMask(48, 32)
    cA = t.coverage("A", 22)
    cB = t.coverage("B", 22)
    u = t.mask(["A", "B"], 22)
    for j in range(32):
        for i in range(48):
            assert u[j][i] == max(cA[j][i], cB[j][i])
            # 并集不得小于任一成员，也不得因相加而超过 1
            assert u[j][i] >= cA[j][i] - 1e-15
            assert u[j][i] >= cB[j][i] - 1e-15
            assert u[j][i] <= 1.0


def test_union_order_independent():
    t = imgtextmask.TextMask(40, 24)
    ab = t.mask(["A", "B", "O"], 20)
    ba = t.mask(["O", "B", "A"], 20)
    assert ab == ba


# ---------------------------------------------------------------------------
# 按轮廓精确计算：面积恒等式 <=1e-9 + 低层几何单元
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ch", ["A", "O", "B", "0", "8", "i", "@", "S", "?", "C"])
def test_coverage_matches_outline_area_to_1e9(ch):
    """画布足够大、字形完整在内：逐像素覆盖度之和必须等于轮廓有向面积×k²。

    这是“按字形轮廓计算每像素覆盖度”的精确性恒等式；解析裁剪积分的
    浮点误差在 1e-11 量级，远优于题面 1e-9。
    """
    w = h = 220
    size = 130
    t = imgtextmask.TextMask(w, h)
    m = t.coverage(ch, size)
    total = sum(sum(row) for row in m)
    expected = _design_signed_area(ch) * (size / UPM) ** 2
    assert abs(total - expected) <= 1e-9, (ch, total, expected, abs(total - expected))


def test_pixel_coverage_primitive_exact_geometry():
    """直接用已知轮廓环校验单像素覆盖数学（符号/孔洞/半覆盖）。"""
    # 变换后外环节点方向（y 向下）为有向面积 -1 的整像素方块
    full_outer = [(0.0, 0.0), (0.0, 1.0), (1.0, 1.0), (1.0, 0.0)]
    bb = (0.0, 0.0, 1.0, 1.0)
    assert _core._pixel_coverage([full_outer], [bb], 0.0, 0.0, 1.0, 1.0) == pytest.approx(1.0, abs=1e-12)

    # 左半矩形 → 0.5
    half = [(0.0, 0.0), (0.0, 1.0), (0.5, 1.0), (0.5, 0.0)]
    bb_half = (0.0, 0.0, 0.5, 1.0)
    assert _core._pixel_coverage([half], [bb_half], 0.0, 0.0, 1.0, 1.0) == pytest.approx(0.5, abs=1e-12)

    # 外方块 + 中心 0.5×0.5 孔洞（变换后孔洞环符号为正）→ 0.75
    hole = [(0.25, 0.25), (0.75, 0.25), (0.75, 0.75), (0.25, 0.75)]
    bb_hole = (0.25, 0.25, 0.75, 0.75)
    c = _core._pixel_coverage([full_outer, hole], [bb, bb_hole], 0.0, 0.0, 1.0, 1.0)
    assert c == pytest.approx(0.75, abs=1e-12)

    # 完全不相交 → 0
    outside = [(5.0, 5.0), (5.0, 6.0), (6.0, 6.0), (6.0, 5.0)]
    bb_out = (5.0, 5.0, 6.0, 6.0)
    assert _core._pixel_coverage([outside], [bb_out], 0.0, 0.0, 1.0, 1.0) == 0.0


# ---------------------------------------------------------------------------
# 与逐像素超采样对照（独立射线法参考；随倍数收敛）
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ch", ["A", "O", "B"])
def test_coverage_agrees_with_pixel_supersampling(ch):
    w, h, size = 24, 16, 26
    t = imgtextmask.TextMask(w, h)
    analytic = t.coverage(ch, size)

    ss_coarse = _supersample_reference(ch, size, w, h, 6)
    ss_fine = _supersample_reference(ch, size, w, h, 20)
    d_coarse = _max_abs_diff(analytic, ss_coarse)
    d_fine = _max_abs_diff(analytic, ss_fine)

    # 20×20=400 样本/像素的网格超采样与解析面积覆盖应高度一致
    assert d_fine < 0.06, (ch, d_fine)
    # 提高超采样倍数误差必须下降（收敛到解析解）
    assert d_fine < d_coarse, (ch, d_coarse, d_fine)


def test_supersampling_total_area_converges():
    """超采样的总覆盖面积随倍数逼近轮廓精确面积。"""
    ch, w, h, size = "O", 60, 40, 40
    k = size / UPM
    exact_area = _design_signed_area(ch) * k * k
    for factor, tol in ((4, 0.05), (16, 0.01)):
        ss = _supersample_reference(ch, size, w, h, factor)
        total = sum(sum(row) for row in ss)
        # 画布足够大，字形完整在内
        assert abs(total - exact_area) / max(1.0, abs(exact_area)) < tol


# ---------------------------------------------------------------------------
# 非法字形 / 非法字号：可区分报错
# ---------------------------------------------------------------------------


def test_invalid_canvas_size_distinct():
    with pytest.raises(imgtextmask.InvalidCanvasSizeError):
        imgtextmask.TextMask(0, 8)
    with pytest.raises(imgtextmask.InvalidCanvasSizeError):
        imgtextmask.TextMask(8, -3)
    with pytest.raises(ValueError):
        imgtextmask.TextMask("x", 8)


def test_invalid_glyph_raises_glyph_error():
    t = imgtextmask.TextMask(8, 8)
    with pytest.raises(imgtextmask.InvalidGlyphError):
        t.mask([""], 4)
    with pytest.raises(imgtextmask.InvalidGlyphError):
        t.coverage("", 4)
    with pytest.raises(imgtextmask.InvalidGlyphError):
        t.coverage("€", 4)  # 不在内置 ASCII 轮廓库
    with pytest.raises(imgtextmask.InvalidGlyphError):
        t.mask([65], 4)
    with pytest.raises(imgtextmask.InvalidGlyphError):
        t.mask([["A"]], 4)


def test_invalid_font_size_raises_size_error():
    t = imgtextmask.TextMask(8, 8)
    for bad in (0, -1, -0.5, float("nan"), float("inf"), "4", None):
        with pytest.raises(imgtextmask.InvalidFontSizeError):
            t.coverage("A", bad)
        with pytest.raises(imgtextmask.InvalidFontSizeError):
            t.mask(["A"], bad)


def test_glyph_and_size_errors_are_distinguishable():
    t = imgtextmask.TextMask(8, 8)
    glyph_err = size_err = None
    try:
        t.mask([""], 4)
    except imgtextmask.InvalidGlyphError as e:
        glyph_err = e
    try:
        t.coverage("A", 0)
    except imgtextmask.InvalidFontSizeError as e:
        size_err = e
    assert glyph_err is not None and size_err is not None
    assert type(glyph_err) is not type(size_err)
    assert isinstance(glyph_err, ValueError) and isinstance(size_err, ValueError)
    # 别名可用
    assert imgtextmask.GlyphError is imgtextmask.InvalidGlyphError
    assert imgtextmask.FontSizeError is imgtextmask.InvalidFontSizeError
    # 错误消息分别点明字形 / 字号
    assert "字形" in str(glyph_err)
    assert "字号" in str(size_err)


# ---------------------------------------------------------------------------
# 性能：1 万像素 × 10 字形 <= 700 ms
# ---------------------------------------------------------------------------


def test_perf_10k_pixels_10_glyphs_under_700ms():
    t = imgtextmask.TextMask(100, 100)  # 10_000 像素
    glyphs = list("ABCDEFGHIJ")          # 10 个字形
    t.mask(glyphs, 32)                   # 预热（轮廓变换等）
    best = float("inf")
    for _ in range(3):
        t0 = time.perf_counter()
        result = t.mask(glyphs, 32)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        best = min(best, elapsed_ms)
    assert len(result) == 100 and all(len(row) == 100 for row in result)
    assert best < 700.0, f"best={best:.1f}ms exceeds 700ms"


def test_perf_single_large_glyph_set_still_fast():
    # 更重的对抗情形：曲线密集字形 + 大字号
    t = imgtextmask.TextMask(100, 100)
    glyphs = list("OOOOOOOOOO")
    t.mask(glyphs, 48)
    t0 = time.perf_counter()
    t.mask(glyphs, 48)
    assert (time.perf_counter() - t0) * 1000.0 < 700.0


# ---------------------------------------------------------------------------
# bbox 与覆盖区域一致
# ---------------------------------------------------------------------------


def test_bbox_matches_ink_extent():
    t = imgtextmask.TextMask(60, 40)
    ch, size = "A", 30
    x0, y0, x1, y1 = t.bbox(ch, size)
    m = t.coverage(ch, size)
    nz_i = [i for j in range(40) for i in range(60) if m[j][i] > 0.0]
    nz_j = [j for j in range(40) for i in range(60) if m[j][i] > 0.0]
    assert nz_i and nz_j
    # bbox 是轮廓顶点的精确包围盒；非零像素索引范围与它相差不超过 2px
    assert x0 <= min(nz_i) + 1.0 and x1 >= max(nz_i) - 1.0
    assert y0 <= min(nz_j) + 1.0 and y1 >= max(nz_j) - 1.0
    assert x1 > x0 and y1 > y0
    # 空格 bbox 为元组
    assert isinstance(t.bbox(" ", 10), tuple) and len(t.bbox(" ", 10)) == 4
