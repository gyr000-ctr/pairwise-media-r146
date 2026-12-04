"""题面硬性约束的细粒度验收（仅标准库 + pytest）。

覆盖：掩码外逐像素不变、amount=0 恒等、笔画边缘对比度提升、光晕钳制、
错误可区分、确定性/无突变、输入校验、10 万像素性能。
"""

import random
import time

import pytest

import imgtextsharpen
from imgtextsharpen import (
    TextSharpen,
    TextSharpenError,
    InvalidAmountError,
    InvalidHaloThresholdError,
    InvalidImageError,
    InvalidMaskError,
)

IMG = [[0.2, 0.8], [0.8, 0.2]]
MASK = [[0, 1], [1, 0]]


# --------------------------------------------------------------------------- #
# 辅助构造
# --------------------------------------------------------------------------- #
def _bar_scene(height=24, width=40, bg=0.1, stroke=0.9,
               x0=15, x1=26, y0=4, y1=20):
    """亮/暗竖条笔画场景：图像 + 二值笔画掩码。"""
    image = [[bg] * width for _ in range(height)]
    mask = [[0.0] * width for _ in range(height)]
    for i in range(y0, y1):
        for j in range(x0, x1):
            image[i][j] = stroke
            mask[i][j] = 1.0
    return image, mask


def _boundary_edges(image, mask):
    h, w = len(image), len(image[0])
    edges = []
    for i in range(h):
        for j in range(w):
            if j + 1 < w and bool(mask[i][j]) != bool(mask[i][j + 1]):
                edges.append((image[i][j], image[i][j + 1]))
            if i + 1 < h and bool(mask[i][j]) != bool(mask[i + 1][j]):
                edges.append((image[i][j], image[i + 1][j]))
    return edges


def _mean_boundary_contrast(image, mask):
    edges = _boundary_edges(image, mask)
    assert edges, "测试场景必须存在掩码边界"
    return sum(abs(a - b) for a, b in edges) / len(edges)


def _max_displacement(image, out, mask):
    vals = [abs(out[i][j] - image[i][j])
            for i in range(len(image))
            for j in range(len(image[0]))
            if mask[i][j] != 0]
    return max(vals, default=0.0)


def _outside_max_diff(image, out, mask):
    return max(abs(out[i][j] - image[i][j])
               for i in range(len(image))
               for j in range(len(image[0]))
               if mask[i][j] == 0)


# --------------------------------------------------------------------------- #
# 冒烟夹具（与 tests/test_core.py 同一组 IMG/M）
# --------------------------------------------------------------------------- #
def test_smoke_fixture_contract():
    sharp = TextSharpen(0.5, 0.02)
    out = sharp.apply(IMG, MASK)
    # 掩码外两个角逐像素不变
    assert out[0][0] == IMG[0][0] == 0.2
    assert out[1][1] == IMG[1][1] == 0.2
    # 掩码内的亮笔画被向外增强
    assert out[0][1] > IMG[0][1]
    assert out[1][0] > IMG[1][0]
    # 对比度提升（包内度量与独立度量一致方向）
    assert sharp.contrast(out, MASK) > sharp.contrast(IMG, MASK)
    assert _mean_boundary_contrast(out, MASK) > _mean_boundary_contrast(IMG, MASK)
    # 光晕被钳制到阈值
    assert sharp.halo(IMG, MASK) <= 0.02 + 1e-12
    assert _max_displacement(IMG, out, MASK) <= 0.02 + 1e-12


# --------------------------------------------------------------------------- #
# 掩码外逐像素不变（<=1e-12，实际逐值相等）
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("amount,thresh", [(0.5, 0.02), (1.0, 0.05), (3.0, 0.1)])
def test_outside_mask_pixels_unchanged(amount, thresh):
    random.seed(11)
    for trial in range(8):
        image = [[random.random() for _ in range(16)] for _ in range(12)]
        mask = [[0.0] * 16 for _ in range(12)]
        for _ in range(3):
            x0, y0 = random.randint(1, 10), random.randint(1, 8)
            for i in range(y0, min(12, y0 + 3)):
                for j in range(x0, min(16, x0 + 4)):
                    mask[i][j] = 1.0
                    image[i][j] = random.choice([0.05, 0.95])
        out = TextSharpen(amount, thresh).apply(image, mask)
        assert _outside_max_diff(image, out, mask) <= 1e-12
        # 严格逐值相等（没有任何运算落到掩码外像素上）
        for i in range(12):
            for j in range(16):
                if mask[i][j] == 0:
                    assert out[i][j] == image[i][j]


def test_all_zero_mask_is_exact_identity():
    image = [[0.1 * i + 0.01 * j for j in range(8)] for i in range(6)]
    mask = [[0] * 8 for _ in range(6)]
    out = TextSharpen(2.0, 0.02).apply(image, mask)
    assert out == [row[:] for row in image]


# --------------------------------------------------------------------------- #
# amount = 0 恒等
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("image,mask", [
    (IMG, MASK),
    ([[0.0, 0.0], [1.0, 1.0]], [[1, 0], [0, 1]]),
    (_bar_scene()[0], _bar_scene()[1]),
    ([[random.Random(0).random() for _ in range(10)] for _ in range(8)],
     [[(i + j) % 2 for j in range(10)] for i in range(8)]),
])
def test_amount_zero_identity(image, mask):
    out = TextSharpen(0.0, 0.02).apply(image, mask)
    assert max(abs(a - b) for ra, rb in zip(out, image) for a, b in zip(ra, rb)) <= 1e-12
    assert TextSharpen(0.0, 0.02).halo(image, mask) == 0.0


# --------------------------------------------------------------------------- #
# 边缘对比度必须提升（多种极性/几何/参数，包内度量 + 独立度量）
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("bg,stroke", [(0.1, 0.9), (0.9, 0.1), (0.0, 1.0), (1.0, 0.0), (0.25, 0.75)])
@pytest.mark.parametrize("amount,thresh", [(0.5, 0.02), (1.0, 0.05), (2.0, 0.1)])
def test_stroke_edge_contrast_increases(bg, stroke, amount, thresh):
    image, mask = _bar_scene(bg=bg, stroke=stroke)
    sharp = TextSharpen(amount, thresh)
    c0 = sharp.contrast(image, mask)
    out = sharp.apply(image, mask)
    c1 = sharp.contrast(out, mask)
    assert c1 > c0 + 1e-12, (bg, stroke, amount, thresh, c0, c1)
    # 独立重算的边界均值/最大值同样提升
    assert _mean_boundary_contrast(out, mask) > _mean_boundary_contrast(image, mask) + 1e-12
    assert max(abs(a - b) for a, b in _boundary_edges(out, mask)) > \
        max(abs(a - b) for a, b in _boundary_edges(image, mask)) + 1e-12


def test_contrast_monotone_in_amount():
    image, mask = _bar_scene()
    thresh = 0.05
    values = []
    for amount in (0.0, 0.1, 0.25, 0.5, 1.0, 2.0):
        sharp = TextSharpen(amount, thresh)
        out = sharp.apply(image, mask)
        values.append(sharp.contrast(out, mask) if amount > 0 else sharp.contrast(image, mask))
    assert all(b >= a - 1e-12 for a, b in zip(values, values[1:])), values


# --------------------------------------------------------------------------- #
# 光晕钳制：包内 halo() 与独立逐像素位移都不超过阈值
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("amount,thresh", [(0.5, 0.02), (1.0, 0.03), (5.0, 0.01), (0.2, 0.2)])
def test_halo_clamped(amount, thresh):
    random.seed(3)
    for trial in range(5):
        image, mask = _bar_scene(
            height=20, width=32,
            bg=random.choice([0.05, 0.5, 0.95]),
            stroke=random.choice([0.0, 0.1, 0.9, 1.0]),
        )
        sharp = TextSharpen(amount, thresh)
        out = sharp.apply(image, mask)
        assert sharp.halo(image, mask) <= thresh + 1e-12
        assert _max_displacement(image, out, mask) <= thresh + 1e-12
        # 输出相对原图全局量程的过冲也不超过阈值
        lo = min(min(r) for r in image)
        hi = max(max(r) for r in image)
        assert all(lo - thresh - 1e-12 <= v <= hi + thresh + 1e-12
                   for row in out for v in row)


def test_halo_matches_applied_correction():
    image, mask = _bar_scene()
    sharp = TextSharpen(0.5, 0.02)
    out = sharp.apply(image, mask)
    assert abs(sharp.halo(image, mask) - _max_displacement(image, out, mask)) <= 1e-12


# --------------------------------------------------------------------------- #
# 非法参数可区分报错（不同异常类型，且都是 ValueError）
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("bad", [-1.0, -0.01, -3, float("nan"), float("inf"), "0.5", None, True])
def test_invalid_amount_distinct_error(bad):
    with pytest.raises(InvalidAmountError):
        TextSharpen(bad, 0.02)
    with pytest.raises(ValueError):
        TextSharpen(bad, 0.02)


@pytest.mark.parametrize("bad", [0.0, -0.1, -1, float("nan"), float("inf"), "0.02", None, False])
def test_invalid_halo_threshold_distinct_error(bad):
    with pytest.raises(InvalidHaloThresholdError):
        TextSharpen(0.5, bad)
    with pytest.raises(ValueError):
        TextSharpen(0.5, bad)


def test_amount_and_threshold_errors_are_distinguishable():
    e_amount = None
    e_thresh = None
    try:
        TextSharpen(-1.0, 0.02)
    except InvalidAmountError as exc:
        e_amount = exc
    assert e_amount is not None, "bad amount did not raise InvalidAmountError"
    try:
        TextSharpen(0.5, 0.0)
    except InvalidHaloThresholdError as exc:
        e_thresh = exc
    assert e_thresh is not None, "bad threshold did not raise InvalidHaloThresholdError"
    assert type(e_amount) is not type(e_thresh)
    assert isinstance(e_amount, ValueError) and isinstance(e_thresh, ValueError)
    assert e_amount.field == "amount"
    assert e_thresh.field == "halo_thresh"
    assert not isinstance(e_amount, InvalidHaloThresholdError)
    assert not isinstance(e_thresh, InvalidAmountError)
    assert issubclass(InvalidAmountError, TextSharpenError)
    assert issubclass(InvalidHaloThresholdError, TextSharpenError)


# --------------------------------------------------------------------------- #
# 运行期输入校验
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("image,mask", [
    (IMG, []),
    (IMG, [[0, 1], [1]]),                # 掩码锯齿
    (IMG, [[0, 0, 0], [1, 1, 1]]),       # 形状不一致
    ([[float("nan")]], [[1]]),           # 图像 NaN
    ([[float("inf")]], [[1]]),           # 图像 Inf
    ([], MASK),                          # 空图像
    ([[0.0, 1.0], [0.0]], MASK),         # 图像锯齿
    ([["a", "b"], ["c", "d"]], MASK),    # 非数值像素
    (IMG, [[float("nan"), 1], [1, 0]]),  # 掩码 NaN
    (IMG, [[0, 2], [1, 0]]),             # 掩码权重超出 [0,1]
    (IMG, [[0, -0.5], [1, 0]]),          # 掩码权重为负
])
def test_runtime_validation(image, mask):
    sharp = TextSharpen(0.5, 0.02)
    with pytest.raises(ValueError):
        sharp.apply(image, mask)


def test_contrast_and_halo_validate_inputs():
    sharp = TextSharpen(0.5, 0.02)
    with pytest.raises(InvalidImageError):
        sharp.contrast([[float("nan")]], [[1]])
    with pytest.raises(InvalidMaskError):
        sharp.halo(IMG, [])


# --------------------------------------------------------------------------- #
# 确定性 / 不修改输入 / 输出类型
# --------------------------------------------------------------------------- #
def test_deterministic_and_no_mutation():
    image, mask = _bar_scene()
    img_snap = [r[:] for r in image]
    mask_snap = [r[:] for r in mask]
    sharp = TextSharpen(0.5, 0.02)
    first = sharp.apply(image, mask)
    second = sharp.apply(image, mask)
    assert first == second
    assert image == img_snap
    assert mask == mask_snap
    assert isinstance(first, list) and all(isinstance(r, list) for r in first)
    assert all(isinstance(v, float) for row in first for v in row)
    # 返回值互相独立
    first[0][0] = 12345.0
    assert sharp.apply(image, mask)[0][0] != 12345.0


def test_tuple_inputs_accepted():
    out = TextSharpen(0.5, 0.02).apply(
        ((0.2, 0.8), (0.8, 0.2)), ((0, 1), (1, 0))
    )
    assert isinstance(out, list) and all(isinstance(r, list) for r in out)


# --------------------------------------------------------------------------- #
# 性能：10 万像素 <= 800 ms（best of 3，含预热）
# --------------------------------------------------------------------------- #
def test_performance_100k_pixels_under_800ms():
    h, w = 317, 316  # 100172 像素
    rng = random.Random(20261205)
    image = [[rng.random() for _ in range(w)] for _ in range(h)]
    mask = [[0.0] * w for _ in range(h)]
    for _ in range(8):
        x0 = rng.randint(5, w - 60)
        x1 = x0 + rng.randint(20, 60)
        y0 = rng.randint(5, h - 20)
        y1 = y0 + rng.randint(4, 12)
        tone = rng.choice([0.05, 0.95])
        for i in range(y0, y1):
            for j in range(x0, x1):
                mask[i][j] = 1.0
                image[i][j] = tone
    sharp = TextSharpen(0.5, 0.02)
    sharp.apply(image, mask)  # 预热
    best = float("inf")
    for _ in range(3):
        t0 = time.perf_counter()
        sharp.apply(image, mask)
        best = min(best, (time.perf_counter() - t0) * 1000.0)
    assert best < 800.0, f"100k pixels took {best:.1f} ms (limit 800 ms)"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
