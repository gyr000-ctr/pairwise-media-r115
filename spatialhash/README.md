# spatialhash

## 题面（可直接粘贴）

空间哈希（网格插入 + 邻域查询 + 去重）。约束：必须用空间哈希网格做邻域查询，查询结果与暴力全扫描逐项一致（≤1e-12）且顺序确定；跨格物体必须被插入所有覆盖格且查询时去重（可测）；格子尺寸变化后查询结果不变（仅性能变化，逐次可测）；空网格返回空列表；10 万物体 × 1 万次查询不超过 700 ms；非法格尺寸与非法半径可区分报错。 工作目录为仓库内的 spatialhash/。 验收：cd spatialhash && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd spatialhash && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：游戏开发
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
