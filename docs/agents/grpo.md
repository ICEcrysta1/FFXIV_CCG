# GRPO

路径相对仓库根目录。返回[项目目录](./index.md)。

`packages/ccg-training/src/grpo/` 提供基于已采集轨迹的离线策略更新和 checkpoint 工具。

## 目录与职责

```text
FFXIV_CCG/
└── packages/ccg-training/src/grpo/                   GRPO 后训练流程
    ├── __init__.py                                   轻量包入口
    ├── checkpoint.py                                 保存训练状态，使用首轮 CPU 快照或上一轮 checkpoint 回滚模型、优化器和调度器
    ├── config.py                                     从策略清单构造 PolicyRunConfig 和 GrpoConfig，校验后训练参数
    ├── storage.py                                    原子写入格式 8 的轨迹和清单，保存采样与贪心 PPS，校验输入契约、死亡事件边界和动作顺序，按 minibatch 随机读取决策
    └── update.py                                     合批决策，调用 ccg-kernels 计算裁剪策略损失和 KL，执行反向传播与参数更新
```

## 相关入口

- 策略配置、模型、输入契约和损失算子见[公共](./common.md)，多队列引擎及死亡、复活规则见[状态机](./fight-engine.md)。
- BC 预训练、共用优化器和指标见[训练](./training.md)，GRPO 回归覆盖见[tests](./tests.md)。
