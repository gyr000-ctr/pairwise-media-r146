# imgglyphpack

## 题面（可直接粘贴）

字形打包（行填充 + 最小页高 + 稳定性）。约束：必须用行填充（shelf）算法打包字形矩形，矩形两两不重叠（≤1e-12）且全部在页内（≤1e-12）；页高与解析式 ≤1e-12；输入顺序固定时结果必须确定（可测）；面积利用率与下界之差 ≤25%（可测）；1 万矩形不超过 700 ms；非法页宽与非法矩形可区分报错。 工作目录为仓库内的 imgglyphpack/。 验收：cd imgglyphpack && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imgglyphpack && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
