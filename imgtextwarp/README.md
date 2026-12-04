# imgtextwarp

## 题面（可直接粘贴）

文本变形（路径映射 + 弧长参数化 + 保形）。约束：必须把文本沿路径按弧长参数化映射，字符间距必须按弧长等距（≤1e-9）；变形必须保角（局部角度变化有上界，可测）；路径长度为 0 时必须退化直排（可测）；字符不得相互覆盖（逐对可测）；1 万字符不超过 800 ms；非法路径与非法曲线阶数可区分报错。 工作目录为仓库内的 imgtextwarp/。 验收：cd imgtextwarp && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imgtextwarp && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
