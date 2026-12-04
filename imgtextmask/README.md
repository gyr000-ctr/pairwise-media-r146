# imgtextmask

## 题面（可直接粘贴）

文本掩码（字形覆盖 + 抗锯齿覆盖度 + 并集）。约束：必须按字形轮廓计算每像素覆盖度并做并集，覆盖度与逐像素超采样 ≤1e-9；并集必须去重（重叠字形不重复累加，可测）；覆盖度必须在 [0,1]（逐像素可测）；空文本必须返回全零掩码（可测）；1 万像素 × 10 字形不超过 700 ms；非法字形与非法字号可区分报错。 工作目录为仓库内的 imgtextmask/。 验收：cd imgtextmask && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imgtextmask && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
