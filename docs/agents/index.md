# 项目目录

`docs/agents/` 下的文档供智能体按任务查阅。本文件仅提供分类索引，具体目录、文件职责和运行边界由对应分类维护；路径均相对仓库根目录。

| 分类 | 文档 | 范围 |
| --- | --- | --- |
| 状态机 | [状态机](./fight-engine.md) | `packages/ccg-fight-engine*/` 下的核心、两个职业库与 Python 原生扩展，引擎与队列生命周期、死亡复活、历史保留 |
| 训练 | [训练](./training.md) | `packages/ccg-training/`，优化器装配、指标累积、BC 训练循环与续训 |
| GRPO | [GRPO](./grpo.md) | `grpo/`，rollout、轨迹存储、策略更新与后训练编排 |
| 工具 | [命令行与工具](./tools.md) | `ffxiv_ccg.sh` 与 `packages/ccg-cli/` 统一入口、`packages/ccg-fflogs-download/` 下载包、`packages/ccg-fflogs-action-quality/` 标注包、`packages/ccg-fflogs-convert/` 转换包、`packages/ccg-models-analysis/` 模型分析包、`packages/ccg-models-export/` ONNX 导出包、`packages/ccg-models-replay/` 自回归回放包、`packages/ccg-runtime/` 共享的数据文件、引擎、ONNX Runtime 与场景工具、`packages/ccg-tensorboard/` 事件写入与监控服务，以及 `main.py`、`setup.sh` |
| 公共 | [公共](./common.md) | `packages/ccg-config/` 共享配置包、`packages/ccg-contracts/` 场景与数据契约包、`packages/ccg-data/` 数据集、采样、缓存和输入编码、`packages/ccg-kernels/` PyTorch 与 Triton 算子、`packages/ccg-models/` 策略模型、输入契约与权重加载、`config/`、共享数据与产物目录、根目录公共文件 |
| tests | [tests](./tests.md) | `tests/`、各 uv 工作区成员的 `packages/ccg-*/tests/`、`packages/ccg-fight-engine*/` 各包的 Rust 测试、根目录 pytest 配置与测试产物 |
