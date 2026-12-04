# imgfontatlas

## 题面（可直接粘贴）

字体图集（字形度量 + 基线对齐 + 图集页码）。约束：必须按字形度量计算基线并对齐，基线位置与解析式 ≤1e-12；超出一页必须自动分页且页数可测；同字形必须复用同一图集位置（可测）；留白必须一致（边距可测）；1 万字形不超过 700 ms；非法字号与非法页尺寸可区分报错。 工作目录为仓库内的 imgfontatlas/。 验收：cd imgfontatlas && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imgfontatlas && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
