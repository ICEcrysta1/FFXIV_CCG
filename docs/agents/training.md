# 训练

路径相对仓库根目录。返回[项目目录](./index.md)。

`packages/ccg-training/` 负责行为克隆训练与续训，包括优化器装配和指标累积。

模型清单使用顶层 `precision` 选择计算精度，`optimizers.bc` 提供优化器和调度参数。训练配置及其子节遇到未知字段时立即报错。

BC 续训使用保存有当前训练状态与 Benchmark 成绩的 checkpoint。优化器状态、调度步数和随机数状态从该文件恢复。基础学习率默认沿用 checkpoint，显式传入 `--lr` 时使用指定值，权重衰减取当前 `optimizers.bc.weight_decay`。

每轮训练后运行 `ccg-benchmark` 默认套件中适用于当前职业的全部场景。每个场景先对 `gcd.yaml` 的各档 PPCD 求平均，再按 YAML 的类别权重汇总，最高分对应的权重保存为 `best.pt`。TensorBoard 的 Benchmark 图组记录每轮 `benchmark/ppcd`、`benchmark/best_ppcd` 和各类别 PPCD。续训沿用与当前套件、设备类型、推理精度、合批大小和缓存执行方式匹配的成绩，评估设置改变时重新评分。更换输出目录时以续训来源建立首个最佳成绩。

根目录 `.env` 的 `BENCHMARK_BATCH_SIZE` 控制同一模型每次前向合批的场景数，默认 1。各场景保持独立战斗队列，按清单顺序汇总评分。

## 目录与职责

```text
FFXIV_CCG/
└── packages/ccg-training/                            BC 训练、续训和指标记录
    ├── pyproject.toml                                将 ccg_training 映射到 src/，声明工作区依赖
    ├── src/
    │   ├── __init__.py                               轻量包入口
    │   ├── bc/
    │   │   ├── __init__.py                           BC 包入口
    │   │   ├── checkpoint.py                         分开保存策略和 MTP 权重，校验模型输入和优化器等续训契约，恢复最佳指标和随机状态
    │   │   ├── config.py                             解析 BC 训练、MTP、可选技能价值偏好、历史裁剪、优化器、训练诊断和数据加载设置
    │   │   ├── dataloaders.py                        装配数据集、采样器与合批器，使用独立随机源启动 DataLoader
    │   │   ├── epochs.py                             训练单轮循环、批次编码、反向传播和优化器更新，累计交叉熵、各技能组准确率及 MTP 指标
    │   │   ├── loss.py                               计算等权交叉熵，组合可选技能价值偏好和按训练步加权的 MTP
    │   │   ├── progress.py                           异步展示每秒批次、有效决策数、剩余时间和训练指标
    │   │   └── trainer.py                            初始化模型和分层精度，装配或恢复 MTP，调度学习率与 MTP 权重，每轮运行 Benchmark 并保存 checkpoint
    │   ├── diagnostics.py                            记录窗口与决策数量、输入编码、注意力、FFN、反向传播和优化器各阶段的显存与耗时
    │   ├── metrics.py                                在设备端累积按样本加权的指标和按各自分母统计的分组指标，汇报时集中读取
    │   └── optimizer.py                              按模型参数及共享关系划分 Muon 和 AdamW 参数组，调用算子包构建优化器
    └── tests/                                        对应训练流程、运行诊断和指标的回归测试
```

## 相关入口

- 训练配置、数据集、算子和策略模型见[公共](./common.md)。
- `./ffxiv_ccg.sh` 的 `train`、`resume` 命令、缓存转换及 TensorBoard 监控见[命令行与工具](./tools.md)。
- 回归覆盖见[测试](./tests.md)。
