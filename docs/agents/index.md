# 项目目录

`docs/agents/` 下的文档供智能体按任务查阅。本文件仅提供分类索引，具体目录、文件职责和运行边界由对应分类维护；路径均相对仓库根目录。

| 分类 | 文档 | 范围 |
| --- | --- | --- |
| 状态机 | [状态机](./fight-engine.md) | `packages/ccg-fight-engine*/` 下的核心、两个职业库与 Python 原生扩展，引擎与队列生命周期、死亡复活、历史保留 |
| 训练 | [训练](./training.md) | `packages/ccg-training/`，共享优化器与指标、BC 训练和续训、GRPO 后训练 |
| GRPO | [GRPO](./grpo.md) | `packages/ccg-training/src/grpo/`，轨迹采样与存储、策略更新、贪心保护与回滚 |
| 工具 | [命令行与工具](./tools.md) | `ffxiv_ccg.sh` 与 `packages/ccg-cli/` 统一入口、`packages/ccg-fflogs-download/` 下载包、`packages/ccg-fflogs-action-quality/` 标注包、`packages/ccg-fflogs-convert/` 转换包、`packages/ccg-models-analysis/` 模型分析包、`packages/ccg-models-export/` ONNX 导出包、`packages/ccg-models-replay/` 自回归回放包、`packages/ccg-runtime/` 共享的数据文件、引擎、ONNX Runtime 与场景工具、`packages/ccg-tensorboard/` 事件写入与监控服务，以及 `main.py`、`setup.sh` |
| 公共 | [公共](./common.md) | `packages/ccg-config/` 文件读写、项目环境与版本管理、`packages/ccg-contracts/` 游戏、训练、模型与数据契约、`packages/ccg-data/` 数据集、采样、缓存和输入编码、`packages/ccg-kernels/` PyTorch 与 Triton 算子、`packages/ccg-models/` 策略模型、输入契约与权重加载、`config/`、共享数据与产物目录、根目录公共文件 |
| tests | [tests](./tests.md) | 各包的 Python、Node 和 Rust 测试、`packages/ccg-fixtures/` 的跨包测试夹具、根目录回归测试、pytest 配置与测试产物 |
