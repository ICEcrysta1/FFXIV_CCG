# 训练

路径相对仓库根目录。返回[项目目录](./index.md)。

`packages/ccg-training/` 提供 BC 和 GRPO 共用的优化器装配与指标累积。`src/bc/` 负责行为克隆预训练和续训，`src/grpo/` 负责强化学习后训练。

BC 续训恢复 checkpoint 的学习率、优化器状态和 scheduler 步号，权重衰减使用当前训练配置的 `weight_decay`，使 `optimizer.yaml` 中的调整在续训时生效。

## 目录与职责

```text
FFXIV_CCG/
└── packages/ccg-training/                            共享训练组件、BC 预训练与 GRPO 后训练
    ├── pyproject.toml                                将 ccg_training 映射到 src/，声明工作区依赖
    ├── src/
    │   ├── __init__.py                               轻量包入口
    │   ├── bc/
    │   │   ├── __init__.py                           BC 包入口
    │   │   ├── checkpoint.py                         记录密集监督方式并校验续训条件，分开保存策略和 MTP 权重，恢复最佳指标、调度器与随机状态
    │   │   ├── config.py                             解析 BC 训练、MTP、动作质量损失、历史裁剪、优化器、诊断、PPS 和数据加载设置
    │   │   ├── dataloaders.py                        只读选择 VAL 缓存，训练和验证均按密集窗口合批，读取相同深度的 MTP 标签。仅训练时洗牌和随机裁剪历史
    │   │   ├── epochs.py                             训练与验证单轮循环、批次编码、反向传播和优化器更新。按决策统计主策略和 GCD、oGCD 分组准确率，按各级有效标签统计 MTP 准确率，验证价值偏好损失按全轮有效动作对取均值
    │   │   ├── loss.py                               组合主损失、动作质量权重、价值偏好辅助损失和按当前训练步加权的 MTP 损失
    │   │   ├── progress.py                           异步读取训练与验证指标，展示每秒批次和有效决策数、剩余时间、分组准确率与各场景 PPS
    │   │   └── trainer.py                            初始化模型和分层精度，安排编译预热、学习率调度、PPS 评估、监控和保存，装配或恢复 MTP，调度其总权重线性预热与余弦衰减（默认峰值 0.3、终值 0.1）
    │   ├── grpo/                                     自回归采样、轨迹存储、策略更新和贪心保护，文件职责见 grpo.md
    │   ├── diagnostics.py                            记录窗口与决策数量、输入编码、注意力、FFN、反向传播和优化器各阶段的显存与耗时
    │   ├── metrics.py                                在设备端累积按样本加权的指标和按各自分母统计的分组指标，汇报时集中读取
    │   └── optimizer.py                              按模型参数及共享关系划分 Muon 和 AdamW 参数组，调用算子包构建优化器
    └── tests/                                        对应训练流程、运行诊断和指标的回归测试
```

## 相关入口

- 训练配置、数据集、算子和策略模型见[公共](./common.md)。
- `./ffxiv_ccg.sh` 的 `train`、`resume` 和 `grpo` 命令、缓存转换、PPS 评估及 TensorBoard 监控见[命令行与工具](./tools.md)。
- 后训练见[GRPO](./grpo.md)，回归覆盖见[tests](./tests.md)。
