# 训练

路径相对仓库根目录。返回[项目目录](./index.md)。

`packages/ccg-training/` 提供 BC 和 GRPO 共用的优化器装配与指标累积。`src/bc/` 负责行为克隆预训练和续训，`src/grpo/` 提供离线强化学习更新。

BC 续训恢复 checkpoint 的优化器状态和调度步数。基础学习率默认沿用 checkpoint，显式传入 `--lr` 时使用指定值。权重衰减取当前训练配置的 `weight_decay`。每轮保存 checkpoint，并按当轮训练交叉熵最低更新 `best.pt`。

## 目录与职责

```text
FFXIV_CCG/
└── packages/ccg-training/                            共享训练组件、BC 预训练与离线 GRPO 更新
    ├── pyproject.toml                                将 ccg_training 映射到 src/，声明工作区依赖
    ├── src/
    │   ├── __init__.py                               轻量包入口
    │   ├── bc/
    │   │   ├── __init__.py                           BC 包入口
    │   │   ├── checkpoint.py                         分开保存策略和 MTP 权重，校验模型输入和优化器等续训契约，恢复最佳指标和随机状态
    │   │   ├── config.py                             解析 BC 训练、MTP、可选技能价值偏好、历史裁剪、优化器、训练诊断和数据加载设置
    │   │   ├── dataloaders.py                        从训练缓存读取密集窗口、洗牌并按设置裁剪历史
    │   │   ├── epochs.py                             训练单轮循环、批次编码、反向传播和优化器更新，累计交叉熵、各技能组准确率及 MTP 指标
    │   │   ├── loss.py                               计算等权交叉熵，组合可选技能价值偏好和按训练步加权的 MTP
    │   │   ├── progress.py                           异步展示每秒批次、有效决策数、剩余时间和训练指标
    │   │   └── trainer.py                            初始化模型和分层精度，安排编译预热、监控和每轮 checkpoint 保存，装配或恢复 MTP，按已完成步数和剩余批次调度学习率与 MTP 权重
    │   ├── grpo/                                     已有轨迹的存储、策略更新与 checkpoint 工具，文件职责见 grpo.md
    │   ├── diagnostics.py                            记录窗口与决策数量、输入编码、注意力、FFN、反向传播和优化器各阶段的显存与耗时
    │   ├── metrics.py                                在设备端累积按样本加权的指标和按各自分母统计的分组指标，汇报时集中读取
    │   └── optimizer.py                              按模型参数及共享关系划分 Muon 和 AdamW 参数组，调用算子包构建优化器
    └── tests/                                        对应训练流程、运行诊断和指标的回归测试
```

## 相关入口

- 训练配置、数据集、算子和策略模型见[公共](./common.md)。
- `./ffxiv_ccg.sh` 的 `train`、`resume` 命令、缓存转换及 TensorBoard 监控见[命令行与工具](./tools.md)。
- 后训练见[GRPO](./grpo.md)，回归覆盖见[tests](./tests.md)。
