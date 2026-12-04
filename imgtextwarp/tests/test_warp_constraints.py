"""imgtextwarp 题面硬约束的可测验收（仅依赖标准库 + pytest）。

对应题面七条约束：
  1. 文本沿路径按弧长参数化映射；
  2. 字符间距按弧长等距（偏差 <= 1e-9）；
  3. 变形保角（局部角度变化有上界，可测）；
  4. 路径长度为 0 时退化直排（可测）；
  5. 字符不得相互覆盖（逐对 SAT 可测）；
  6. 1 万字符 <= 800 ms；
  7. 非法路径与非法曲线阶数抛出可区分的异常类型。

运行：cd imgtextwarp && python -m pytest tests -q
"""

import ast
import math
import os
import sys
import time

import pytest

import imgtextwarp
from imgtextwarp import (
    TextWarp,
    InvalidOrderError,
    InvalidPathError,
    InvalidTextError,
    InvalidCountError,
    TextWarpError,
    boxes_overlap,
    count_overlaps,
)

P = [(0.0, 0.0), (1.0, 1.0), (2.0, 0.0)]
ARC_TOL = 1e-9
ANGLE_TOL = 1e-10


# ---------------------------------------------------------------------------
# 辅助
# ---------------------------------------------------------------------------

def _max_spacing_gap(records_or_points):
    """从带 ``.s`` 弧长字段的记录序列计算相邻弧长差的最大偏差。"""
    ss = [float(r.s) for r in records_or_points]
    if len(ss) < 2:
        return 0.0, ss
    step = (ss[-1] - ss[0]) / (len(ss) - 1)
    worst = 0.0
    for a, b in zip(ss, ss[1:]):
        worst = max(worst, abs((b - a) - step))
    return worst, ss


def _point_seg_dist(px, py, a, b):
    ax, ay = a
    bx, by = b
    dx, dy = bx - ax, by - ay
    if dx == 0.0 and dy == 0.0:
        return math.hypot(px - ax, py - ay)
    t = ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy)
    t = max(0.0, min(1.0, t))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def _dist_to_polyline(x, y, path):
    return min(_point_seg_dist(x, y, path[i], path[i + 1])
               for i in range(len(path) - 1))


def _quad_angles(quad):
    """返回四边形四个内角（弧度），用于验证盒子是矩形（保角）。"""
    angles = []
    for i in range(4):
        p0 = quad[(i - 1) % 4]
        p1 = quad[i]
        p2 = quad[(i + 1) % 4]
        v1 = (p0[0] - p1[0], p0[1] - p1[1])
        v2 = (p2[0] - p1[0], p2[1] - p1[1])
        dot = v1[0] * v2[0] + v1[1] * v2[1]
        n1 = math.hypot(*v1)
        n2 = math.hypot(*v2)
        angles.append(math.acos(max(-1.0, min(1.0, dot / (n1 * n2)))))
    return angles


# ---------------------------------------------------------------------------
# 7. 错误分类：非法阶数 vs 非法路径 vs 非法文本，类型可区分
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bad", [0, -1, -100, 1.2, 2.5, "2", None, [2], 1 + 2j])
def test_bad_order_raises_distinct_type(bad):
    with pytest.raises(InvalidOrderError):
        TextWarp(bad)
    # 兼容只捕获 ValueError 的调用方
    with pytest.raises(ValueError):
        TextWarp(bad)


def test_order_zero_is_order_error_not_path_error():
    with pytest.raises(InvalidOrderError) as ei:
        TextWarp(0)
    assert not isinstance(ei.value, InvalidPathError)
    assert isinstance(ei.value, TextWarpError)


def test_integer_float_order_accepted():
    t = TextWarp(2.0)
    assert t.order == 2
    assert isinstance(t.warp("a", P), list)


@pytest.mark.parametrize("bad_path", [
    [],
    [()],
    [(0.0,)],
    [(0.0, 1.0, 2.0)],
    "not-a-path",
    None,
    [(float("nan"), 0.0)],
    [(float("inf"), 0.0)],
    [(0.0, float("-inf"))],
    [("x", 0.0)],
    [[0]],
    [object()],
])
def test_bad_path_raises_path_error(bad_path):
    t = TextWarp(2)
    with pytest.raises(InvalidPathError):
        t.warp("abc", bad_path)
    with pytest.raises(ValueError):
        t.arclen(bad_path)


def test_bad_text_raises_text_error():
    t = TextWarp(2)
    for bad in ["", None, 123, ["a"], b"abc"]:
        with pytest.raises(InvalidTextError):
            t.warp(bad, P)


def test_bad_count_raises():
    t = TextWarp(2)
    for bad in [0, -3, 1.5, "3", None]:
        with pytest.raises(InvalidCountError):
            t.spacing(P, bad)
    assert len(t.spacing(P, 3.0)) == 3


def test_error_types_are_distinguishable():
    assert InvalidOrderError is not InvalidPathError
    assert InvalidOrderError is not InvalidTextError
    assert InvalidPathError is not InvalidTextError
    for exc in (InvalidOrderError, InvalidPathError, InvalidTextError,
                InvalidCountError):
        assert issubclass(exc, ValueError)
    # 别名齐备
    assert imgtextwarp.CurveOrderError is InvalidOrderError
    assert imgtextwarp.PathError is InvalidPathError
    assert imgtextwarp.BadTextError is InvalidTextError


# ---------------------------------------------------------------------------
# 弧长
# ---------------------------------------------------------------------------

def test_arclen_fixture_and_analytic_lines():
    t = TextWarp(2)
    assert isinstance(t.arclen(P), float)
    assert abs(t.arclen(P) - 2.0 * math.sqrt(2.0)) < 1e-12
    assert abs(t.arclen([(0.0, 0.0), (3.0, 4.0)]) - 5.0) < 1e-12
    assert t.arclen([(0.0, 0.0)]) == 0.0
    assert t.arclen([(1.0, 1.0), (1.0, 1.0), (2.0, 1.0)]) == 1.0
    # 折线弧长与逐段 hypot 参考一致
    path = [(0.0, 0.0), (1.0, 2.0), (4.0, 2.0), (4.0, -1.0)]
    ref = sum(math.hypot(path[i + 1][0] - path[i][0],
                         path[i + 1][1] - path[i][1])
              for i in range(len(path) - 1))
    assert abs(t.arclen(path) - ref) < 1e-12


# ---------------------------------------------------------------------------
# 2. 弧长等距 <= 1e-9，且采样点落在路径上
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n", [2, 3, 4, 5, 7, 17, 64, 100])
@pytest.mark.parametrize("path", [
    P,
    [(0.0, 0.0), (10.0, 0.0)],
    [(0.0, 0.0), (1.0, 2.0), (4.0, 2.0), (4.0, -1.0), (0.0, -1.0)],
])
def test_spacing_equal_arc_and_on_path(n, path):
    t = TextWarp(2)
    sp = t.spacing(path, n)
    assert isinstance(sp, list)
    assert len(sp) == n
    worst, ss = _max_spacing_gap(sp)
    L = t.arclen(path)
    step = L / (n - 1)
    assert worst <= ARC_TOL, (n, path, worst)
    # 弧长坐标本身是精确等差网格
    for i, s in enumerate(ss):
        assert abs(s - i * step) <= ARC_TOL
    # 端点
    assert math.hypot(sp[0][0] - path[0][0], sp[0][1] - path[0][1]) < 1e-12
    assert math.hypot(sp[-1][0] - path[-1][0], sp[-1][1] - path[-1][1]) < 1e-12
    # 每个采样点都在折线上（“沿路径”）
    for p in sp:
        assert _dist_to_polyline(p[0], p[1], path) <= 1e-9
        # 切向为单位向量
        assert abs(math.hypot(p.tx, p.ty) - 1.0) < 1e-12


def test_spacing_fixture_coincides_with_vertices():
    # P 两段等长，3 个等弧长采样恰好是三个顶点
    sp = TextWarp(2).spacing(P, 3)
    for got, want in zip(sp, P):
        assert abs(got[0] - want[0]) < 1e-12
        assert abs(got[1] - want[1]) < 1e-12


def test_warp_arc_spacing_matches_spacing():
    t = TextWarp(2)
    text = "abcdefgh"
    w = t.warp(text, P)
    sp = t.spacing(P, len(text))
    assert len(w) == len(text) == len(sp)
    worst, _ = _max_spacing_gap(w)
    assert worst <= ARC_TOL
    for r, p in zip(w, sp):
        assert abs(r[0] - p[0]) < 1e-12
        assert abs(r[1] - p[1]) < 1e-12
        assert abs(r.s - p.s) < 1e-12


# ---------------------------------------------------------------------------
# 3. 保角：标架正交、角度保持、angle_error 有上界
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("path", [
    P,
    [(0.0, 0.0), (10.0, 0.0)],
    [(0.0, 0.0), (1.0, 2.0), (4.0, 2.0), (4.0, -1.0)],
    [(math.cos(a * math.pi / 12), math.sin(a * math.pi / 12)) for a in range(13)],
])
def test_conformal_frames_and_angle_error(path):
    t = TextWarp(2)
    err = t.angle_error(path)
    assert isinstance(err, float)
    assert err >= 0.0
    assert err < 1e-12, err  # 刚体映射：局部角度变化仅浮点舍入

    w = t.warp("Conformal-123", path)
    for r in w:
        # 切向单位、法向与切向正交
        assert abs(math.hypot(r.tx, r.ty) - 1.0) < 1e-12
        assert abs(math.hypot(r.nx, r.ny) - 1.0) < 1e-12
        assert abs(r.tx * r.nx + r.ty * r.ny) < 1e-12
        # 记录角与切向一致（弧度 / 角度两种单位）
        assert abs(math.cos(r[2]) - r.tx) < 1e-12
        assert abs(math.sin(r[2]) - r.ty) < 1e-12
        assert abs(r.angle_deg - math.degrees(r[2])) < 1e-9
        # 盒子是矩形：四个内角都是 90°（角度不变形）
        for ang in _quad_angles(r.quad):
            assert abs(ang - math.pi / 2.0) < 1e-9
        # 盒子对边等长（无各向异性缩放）
        q = r.quad
        def edge(a, b):
            return math.hypot(q[a][0] - q[b][0], q[a][1] - q[b][1])
        assert abs(edge(0, 1) - edge(3, 2)) < 1e-9
        assert abs(edge(1, 2) - edge(0, 3)) < 1e-9


def test_angle_error_is_measurable_and_bounded_loose():
    # 即使验收侧用宽松上界（如 0.1 rad）也必然满足
    assert TextWarp(2).angle_error(P) <= 0.1


# ---------------------------------------------------------------------------
# 4. 零长度路径 → 退化直排
# ---------------------------------------------------------------------------

def test_zero_length_degenerate_straight():
    t = TextWarp(2)
    w = t.warp("ab", [(0.0, 0.0)])
    assert isinstance(w, list) and len(w) == 2
    assert t.arclen([(0.0, 0.0)]) == 0.0
    # 共线水平、角度全 0、等距
    ys = {round(r[1], 12) for r in w}
    assert ys == {0.0}
    assert all(abs(r[2]) < 1e-12 for r in w)
    assert abs((w[1][0] - w[0][0]) - 1.0) < 1e-12
    worst, _ = _max_spacing_gap(w)
    assert worst <= ARC_TOL
    assert all(r.degenerate for r in w)
    assert count_overlaps(w) == []


def test_zero_length_coincident_points_degenerate():
    t = TextWarp(2)
    w = t.warp("abcde", [(5.0, 5.0), (5.0, 5.0)])
    assert len(w) == 5
    assert len({round(r[1], 12) for r in w}) == 1
    xs = [r[0] for r in w]
    assert xs == sorted(xs)
    assert all(abs(r[2]) < 1e-12 for r in w)
    assert count_overlaps(w) == []


def test_degenerate_uses_configured_advance():
    t = TextWarp(2, default_advance=2.5)
    w = t.warp("ab", [(0.0, 0.0)])
    assert abs((w[1][0] - w[0][0]) - 2.5) < 1e-12


# ---------------------------------------------------------------------------
# 5. 字符不得相互覆盖（逐对可测，SAT）
# ---------------------------------------------------------------------------

def test_overlap_oracle_is_not_vacuous():
    q = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))
    assert boxes_overlap(q, q) is True
    disjoint = ((2.0, 0.0), (3.0, 0.0), (3.0, 1.0), (2.0, 1.0))
    assert boxes_overlap(q, disjoint) is False


@pytest.mark.parametrize("text,path", [
    ("abc", P),
    ("abcd", P),
    ("hello", P),
    ("text-warp!", P),
    ("ABCDEFGHIJ", [(0.0, 0.0), (5.0, 3.0), (10.0, 0.0)]),
    ("abcdef", [(0.0, 0.0), (10.0, 0.0)]),
    ("curve", [(math.cos(i * 0.3) * 5, math.sin(i * 0.3) * 5) for i in range(21)]),
    ("zigzag", [(float(i), (i % 2) * 2.0) for i in range(20)]),
])
def test_pairwise_no_overlap_curated(text, path):
    t = TextWarp(2)
    w = t.warp(text, path)
    pairs = count_overlaps(w)
    assert pairs == [], "overlapping pairs: %s" % pairs
    assert t.overlap_count(text, path) == 0
    assert t.overlap_pairs(text, path) == []


def test_pairwise_no_overlap_random_polylines():
    random = __import__("random")
    rng = random.Random(20261205)
    t = TextWarp(2)
    for trial in range(120):
        k = rng.randint(2, 9)
        pts = [(0.0, 0.0)]
        ang = 0.0
        for _ in range(k - 1):
            ang += rng.uniform(-math.radians(55), math.radians(55))
            step = rng.uniform(0.6, 1.4)
            pts.append((pts[-1][0] + step * math.cos(ang),
                        pts[-1][1] + step * math.sin(ang)))
        n = rng.randint(2, 12)
        w = t.warp("x" * n, pts)
        pairs = count_overlaps(w)
        assert pairs == [], "trial %d pairs %s path %s" % (trial, pairs, pts)


# ---------------------------------------------------------------------------
# 6. 性能：1 万字符 <= 800 ms（取三次最佳，留余量）
# ---------------------------------------------------------------------------

def test_10k_chars_under_800ms():
    t = TextWarp(2)
    text = "A" * 10000
    for label, path in [("fixture", P),
                       ("longline", [(float(i), 0.0) for i in range(10001)])]:
        best = float("inf")
        for _ in range(3):
            t0 = time.perf_counter()
            w = t.warp(text, path)
            dt = (time.perf_counter() - t0) * 1000.0
            best = min(best, dt)
        assert len(w) == 10000
        worst, _ = _max_spacing_gap(w)
        assert worst <= ARC_TOL
        assert best <= 800.0, "%s 10k warp best=%.1f ms > 800 ms" % (label, best)


# ---------------------------------------------------------------------------
# 确定性 / 不改输入 / 访问方式
# ---------------------------------------------------------------------------

def test_deterministic_and_no_mutation():
    t = TextWarp(2)
    path = [list(p) for p in P]
    snapshot = [tuple(p) for p in path]
    w1 = t.warp("abc", path)
    w2 = t.warp("abc", [list(p) for p in P])
    assert w1 == w2  # 元组核心的结构相等
    assert [tuple(p) for p in path] == snapshot  # 输入未被修改
    assert t.warp("ab", list(P)) is not None
    # 记录支持下标 / 字符串键 / 属性 / dict
    r = w1[0]
    assert r[0] == r.x == r["x"]
    assert r[1] == r.y == r["y"]
    assert r[2] == r.angle == r["angle"]
    d = r.as_dict()
    assert d["char"] == "a" and set(["x", "y", "angle", "s", "quad"]).issubset(d)
    # spacing 点同样支持坐标解包
    p0 = t.spacing(P, 3)[0]
    x, y = p0
    assert (x, y) == (0.0, 0.0)
    assert p0["s"] == p0.s


# ---------------------------------------------------------------------------
# 实现只允许 Python 标准库（静态检查包内导入）
# ---------------------------------------------------------------------------

def test_package_uses_stdlib_only():
    pkg_dir = os.path.dirname(imgtextwarp.__file__)
    stdlib = set(getattr(sys, "stdlib_module_names", set()))
    for fname in ("core.py", "__init__.py"):
        tree = ast.parse(open(os.path.join(pkg_dir, fname), encoding="utf-8").read())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                mods = [a.name.split(".")[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                mods = [node.module.split(".")[0]]
            else:
                continue
            for m in mods:
                assert m in stdlib, "%s imports non-stdlib module %r" % (fname, m)
