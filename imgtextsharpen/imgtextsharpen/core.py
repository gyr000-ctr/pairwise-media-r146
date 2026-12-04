"""文本锐化：笔画掩码引导的边缘增强 + 光晕钳制（仅使用 Python 标准库）。

处理模型
========

输入图像 ``image`` 是一个 ``H x W`` 的二维实数列表（取值通常在 ``[0, 1]``），
``mask`` 是同形状的笔画掩码：掩码为 0 的像素属于背景，必须逐像素原样保留；
掩码非 0 的像素属于笔画（``1`` 表示完全笔画，``(0, 1)`` 内的浮点值可作为
软覆盖权重）。

边缘增强采用经典的五点离散拉普拉斯校正（单位像素间距，边界复制最近邻样本，
即 Neumann 边界）::

    L(p) = up + down + left + right - 4 * p
    d    = amount * (-L(p))

``-L`` 在阶跃边缘处指向「远离邻域均值」的方向：亮笔画边缘被推得更亮、
暗笔画边缘被推得更暗，因此掩码边界两侧的灰度差（笔画边缘对比度）必然增大。
校正只施加在掩码非 0 的像素上（掩码值同时作为软权重），掩码外像素绝不参与
修改，保证逐像素不变。

光晕抑制
--------

锐化校正会在笔画边缘产生过冲（光晕）。对每个像素实际施加的校正量做对称
逐点钳制::

    d = clamp(mask_weight * amount * (-L), -halo_thresh, +halo_thresh)

于是任意被修改像素的绝对位移都不超过 ``halo_thresh``，即光晕幅度被硬钳制
在阈值之内，可由 :meth:`TextSharpen.halo` 测得。

度量
----

* :meth:`contrast`：掩码边界（一侧掩码为 0、另一侧非 0 的 4-邻接边）上
  平均绝对灰度差，直接刻画「笔画边缘对比度」；
* :meth:`halo`：按当前参数执行一次锐化后，所有掩码像素上实际校正量的最大
  绝对值（即本次增强达到的光晕幅度），恒满足 ``0 <= halo <= halo_thresh``
  （``amount == 0`` 时为 ``0.0``）。

所有非法参数抛出 :class:`TextSharpenError` 的具体子类（均为 ``ValueError``
子类），非法增强量与非法光晕阈值分别对应不同类型，可被区分捕获。

实现为纯函数式单遍/双遍循环，无随机数、无缓存、不修改输入；10 万像素量级
在标准 CPython 下远低于 800 ms 预算。
"""

from __future__ import annotations

import math

__all__ = [
    "TextSharpen",
    "TextSharpenError",
    "InvalidAmountError",
    "InvalidHaloThresholdError",
    "InvalidImageError",
    "InvalidMaskError",
    "KERNEL",
]

#: 五点拉普拉斯模板（仅作文档/外部核对之用；核心循环按等价的邻点求和实现）。
KERNEL = (
    (0.0, 1.0, 0.0),
    (1.0, -4.0, 1.0),
    (0.0, 1.0, 0.0),
)

#: 增强量的合法下界（上界不设限：任何有限非负强度都可接受）。
AMOUNT_MIN = 0.0
#: 光晕阈值的合法下界（必须严格为正；0 表示不允许任何位移，属于非法阈值）。
HALO_THRESH_MIN = 0.0


class TextSharpenError(ValueError):
    """imgtextsharpen 所有参数错误的基类。

    本身是 :class:`ValueError`，因此既有的 ``pytest.raises(ValueError)``
    与 ``_raises(fn)`` 风格断言都能捕获；具体子类保持不同非法字段可区分。

    ``field`` 标明出错的参数/数据字段，``value`` 保存触发错误的原始值。
    """

    def __init__(self, message, field=None, value=None):
        self.field = field
        self.value = value
        super().__init__(message)


class InvalidAmountError(TextSharpenError):
    """非法增强量 ``amount``：必须是有限实数且 ``>= 0``（布尔值除外）。"""


class InvalidHaloThresholdError(TextSharpenError):
    """非法光晕阈值 ``halo_thresh``：必须是严格为正的有限实数（布尔值除外）。"""


class InvalidImageError(TextSharpenError):
    """非法图像：必须是非空、矩形的二维实数数组，且像素有限（无 NaN/Inf）。"""


class InvalidMaskError(TextSharpenError):
    """非法笔画掩码：必须是非空、与图像同形状的二维有限数值数组。"""


def _as_nonneg_real(value, field, exc_type, *, strict_positive=False):
    """把构造参数校验为有限 float。

    布尔值是 int 的子类，但这里显式拒绝（``True`` 不应被当作强度 1）。
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise exc_type(
            "{} 必须是实数（int/float），收到 {!r}（{}）".format(
                field, value, type(value).__name__
            ),
            field=field,
            value=value,
        )
    try:
        number = float(value)
    except (OverflowError, ValueError) as exc:  # 防御性：超大 int 转 float 可能溢出
        raise exc_type(
            "{} 无法表示为有限实数：{!r}".format(field, value),
            field=field,
            value=value,
        ) from exc
    if not math.isfinite(number):
        raise exc_type(
            "{} 必须是有限实数，收到 {!r}".format(field, value),
            field=field,
            value=value,
        )
    if strict_positive:
        if number <= HALO_THRESH_MIN:
            raise exc_type(
                "{} 必须严格大于 {}，收到 {!r}".format(
                    field, HALO_THRESH_MIN, value
                ),
                field=field,
                value=value,
            )
    elif number < AMOUNT_MIN:
        raise exc_type(
            "{} 必须满足 >= {}，收到 {!r}".format(field, AMOUNT_MIN, value),
            field=field,
            value=value,
        )
    return number


def _coerce_grid(data, *, field, exc_type):
    """校验二维数组并转换为 ``list[list[float]]``。

    同时完成结构（非空、行非空、矩形）与像素级有限实数校验。
    """
    if isinstance(data, (str, bytes)) or not isinstance(data, (list, tuple)):
        raise exc_type(
            "{} 必须是二维序列（list/tuple 的行序列），收到 {!r}".format(
                field, type(data).__name__
            ),
            field=field,
            value=data,
        )
    if len(data) == 0:
        raise exc_type("{} 不能为空".format(field), field=field, value=data)

    grid = []
    width = None
    for row_index, row in enumerate(data):
        if isinstance(row, (str, bytes)) or not isinstance(row, (list, tuple)):
            raise exc_type(
                "{} 的第 {} 行必须是 list/tuple，收到 {!r}".format(
                    field, row_index, type(row).__name__
                ),
                field=field,
                value=data,
            )
        if len(row) == 0:
            raise exc_type(
                "{} 的第 {} 行为空".format(field, row_index),
                field=field,
                value=data,
            )
        if width is None:
            width = len(row)
        elif len(row) != width:
            raise exc_type(
                "{} 各行宽度必须一致：第 0 行宽 {}，第 {} 行宽 {}".format(
                    field, width, row_index, len(row)
                ),
                field=field,
                value=data,
            )

        float_row = []
        for column_index, pixel in enumerate(row):
            # 布尔像素按 0.0/1.0 接受（数据数组里 True/False 是合法掩码/图像取值）；
            # 但字符串、None、复数等一律拒绝。
            if isinstance(pixel, bool):
                number = float(pixel)
            elif isinstance(pixel, (int, float)):
                number = float(pixel)
            else:
                raise exc_type(
                    "{} 第 [{}][{}] 个像素不是实数：{!r}".format(
                        field, row_index, column_index, pixel
                    ),
                    field=field,
                    value=data,
                )
            if not math.isfinite(number):
                raise exc_type(
                    "{} 第 [{}][{}] 个像素必须有限（不得为 NaN/Inf）：{!r}".format(
                        field, row_index, column_index, pixel
                    ),
                    field=field,
                    value=data,
                )
            float_row.append(number)
        grid.append(float_row)
    return grid


class TextSharpen:
    """笔画掩码引导的文本锐化器。

    参数
    ----
    amount : float
        增强量（强度），必须是有限实数且 ``>= 0``。``amount == 0`` 时
        :meth:`apply` 与输入逐位恒等。
    halo_thresh : float
        光晕钳制阈值，必须是严格为正的有限实数；锐化产生的每个像素校正量
        （即光晕幅度）被钳制到 ``[-halo_thresh, halo_thresh]``。
    """

    def __init__(self, amount, halo_thresh):
        self.amount = _as_nonneg_real(
            amount, "amount", InvalidAmountError, strict_positive=False
        )
        self.halo_thresh = _as_nonneg_real(
            halo_thresh,
            "halo_thresh",
            InvalidHaloThresholdError,
            strict_positive=True,
        )

    # ------------------------------------------------------------------
    # 公共接口
    # ------------------------------------------------------------------
    def apply(self, image, mask):
        """按 ``mask`` 对 ``image`` 做边缘增强并钳制光晕，返回新的二维 list。

        掩码为 0 的像素与输入逐值相同（同一 float 值）；``amount == 0`` 时
        整张结果与输入恒等。输出为全新列表，不修改入参。
        """
        grid, mask_grid, height, width = self._validate(image, mask)
        result, _halo = self._enhance(grid, mask_grid, height, width)
        return result

    def contrast(self, image, mask):
        """返回掩码笔画边缘的平均对比度（float）。

        统计所有跨过掩码边界的 4-邻接边（一端掩码为 0、另一端非 0）上的
        ``|I(a) - I(b)|`` 均值。没有掩码边界时退化为全图 4-邻接梯度均值。
        该度量只依赖图像像素与掩码几何，因此可对锐化前后分别调用以验证
        对比度提升。
        """
        grid, mask_grid, height, width = self._validate(image, mask)
        return float(self._edge_contrast(grid, mask_grid, height, width))

    def halo(self, image, mask):
        """返回当前参数下锐化 ``image`` 所达到的最大光晕幅度（float）。

        即 :meth:`apply` 内部所有掩码像素上、钳制后实际校正量的最大绝对值；
        恒有 ``0.0 <= halo(image, mask) <= self.halo_thresh``，且
        ``amount == 0`` 时为 ``0.0``。
        """
        grid, mask_grid, height, width = self._validate(image, mask)
        _result, halo = self._enhance(grid, mask_grid, height, width)
        return float(halo)

    # ------------------------------------------------------------------
    # 校验与核心计算
    # ------------------------------------------------------------------
    def _validate(self, image, mask):
        grid = _coerce_grid(image, field="image", exc_type=InvalidImageError)
        height = len(grid)
        width = len(grid[0])
        mask_grid = _coerce_grid(mask, field="mask", exc_type=InvalidMaskError)
        if len(mask_grid) != height or len(mask_grid[0]) != width or any(
            len(row) != width for row in mask_grid
        ):
            raise InvalidMaskError(
                "mask 形状 {}x{} 与 image 形状 {}x{} 不一致".format(
                    len(mask_grid), len(mask_grid[0]), height, width
                ),
                field="mask",
                value=mask,
            )
        for i, row in enumerate(mask_grid):
            for j, weight in enumerate(row):
                if weight < 0.0 or weight > 1.0:
                    raise InvalidMaskError(
                        "mask 第 [{}][{}] 个权重 {} 超出 [0, 1]".format(i, j, weight),
                        field="mask",
                        value=mask,
                    )
        return grid, mask_grid, height, width

    def _enhance(self, grid, mask_grid, height, width):
        """执行掩码引导的拉普拉斯增强 + 光晕钳制。

        返回 ``(result, max_abs_delta)``。所有校正都基于原始 ``grid`` 一次性
        计算（不做迭代反馈），保证确定性。
        """
        amount = self.amount
        thresh = self.halo_thresh

        # amount == 0：恒等。返回校验后的 float 网格副本（位值与输入数值一致），
        # 提前返回可避开任何算术舍入，确保 <=1e-12（实际逐值相等）。
        if amount == 0.0:
            return [row[:] for row in grid], 0.0

        result = []
        max_halo = 0.0
        for i in range(height):
            row = grid[i]
            mrow = mask_grid[i]
            up = grid[i - 1] if i > 0 else row
            down = grid[i + 1] if i + 1 < height else row
            out_row = []
            append = out_row.append
            for j in range(width):
                m = mrow[j]
                p = row[j]

                # 掩码外像素：逐像素原样保留（直接放回同一个 float 值），
                # 不做任何运算，保证掩码外不变量精确成立。
                if m == 0.0:
                    append(p)
                    continue

                left = row[j - 1] if j > 0 else p
                right = row[j + 1] if j + 1 < width else p

                # 五点拉普拉斯（边界复制最近邻）。
                laplacian = up[j] + down[j] + left + right - 4.0 * p
                delta = amount * (-laplacian)

                # 掩码权重：0<m<1 视为软覆盖；m>=1 视为完全笔画。
                if m < 1.0:
                    delta *= m  # 此处 m 必在 (0, 1)（m>0 且 m<1）

                # 光晕硬钳制：实际位移不得超过阈值。
                if delta > thresh:
                    delta = thresh
                elif delta < -thresh:
                    delta = -thresh

                abs_delta = delta if delta >= 0.0 else -delta
                if abs_delta > max_halo:
                    max_halo = abs_delta

                append(p + delta)
            result.append(out_row)
        return result, max_halo

    @staticmethod
    def _edge_contrast(grid, mask_grid, height, width):
        """掩码边界 4-邻接边的平均绝对灰度差；无边界时用全图梯度均值兜底。"""
        total = 0.0
        count = 0
        fallback_total = 0.0
        fallback_count = 0

        for i in range(height):
            row = grid[i]
            mrow = mask_grid[i]
            for j in range(width):
                p = row[j]
                m_on = mrow[j] != 0.0

                if j + 1 < width:
                    q = row[j + 1]
                    fallback_total += abs(p - q)
                    fallback_count += 1
                    if m_on != (mask_grid[i][j + 1] != 0.0):
                        total += abs(p - q)
                        count += 1
                if i + 1 < height:
                    q = grid[i + 1][j]
                    fallback_total += abs(p - q)
                    fallback_count += 1
                    if m_on != (mask_grid[i + 1][j] != 0.0):
                        total += abs(p - q)
                        count += 1

        if count > 0:
            return total / count
        if fallback_count > 0:
            return fallback_total / fallback_count
        return 0.0
