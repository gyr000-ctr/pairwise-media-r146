# imgtextsharpen

## 题面（可直接粘贴）

文本锐化（笔画掩码 + 边缘增强 + 光晕抑制）。约束：必须按笔画掩码做边缘增强并抑制光晕，增强后笔画边缘对比度必须提升（可测）；光晕必须被钳制（不超过阈值，可测）；掩码外像素逐像素不变（≤1e-12）；增强量为 0 时恒等（≤1e-12）；10 万像素不超过 800 ms；非法增强量与非法光晕阈值可区分报错。 工作目录为仓库内的 imgtextsharpen/。 验收：cd imgtextsharpen && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imgtextsharpen && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
