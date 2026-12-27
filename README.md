<p align="center">
  <img src="preview/Logo+Title.png" alt="FFXIV_CCG" />
</p>

<p align="center">
  <a href="https://github.com/ICEcrysta1/FFXIV_CCG/releases/latest"><img src="https://img.shields.io/github/v/release/ICEcrysta1/FFXIV_CCG?label=CCG&labelColor=555&color=blue&logo=github" alt="CCG 最新版本" /></a>
  <img src="https://img.shields.io/badge/VRAM-%3E%3D4Gi-76b900?labelColor=555" alt="VRAM >= 4Gi" />
  <img src="https://img.shields.io/badge/RAM-%3E%3D16Gi-ff6f00?labelColor=555" alt="RAM >= 16Gi" />
  <img src="https://img.shields.io/badge/python-%3E%3D3.12-brightgreen?labelColor=555&logo=python" alt="Python >= 3.12" />
  <img src="https://img.shields.io/badge/torch-2.12.0%2Bcu132-ee4c2c?labelColor=555&logo=pytorch" alt="torch 2.12.0+cu132" />
  <img src="https://img.shields.io/badge/CUDA-13.x-76b900?labelColor=555&logo=nvidia" alt="CUDA 13.x" />
  <img src="https://img.shields.io/badge/Rust-2024-dea584?labelColor=555&logo=rust" alt="Rust 2024" />
  <img src="https://img.shields.io/badge/license-GPL--3.0--only-blue?labelColor=555" alt="License: GPL-3.0-only" />
</p>

## 📄 FFXIV CCG 文档

[FFXIV CCG](https://github.com/ICEcrysta1/FFXIV_CCG)（Context Combat Generator）是一个面向《最终幻想 XIV》战斗场景的生成式决策模型系列，覆盖 FFLogs 战斗日志采集、行为克隆预训练、模型表征分析与张量推理，并提供 Bash 命令行入口统一调用。模型以 Transformer 为骨干，依靠注意力机制对战斗上下文进行长程建模；在实时推理约束下，建议采用较小规模的层数与维度配置（例如 6×768、8×512），以在推理时延与表征能力之间取得平衡。

---

## 🖥️ 训练配置最低要求

| 项目 | 最低要求 | 说明 |
|---|---|---|
| GPU 显存 | `>= 4 GiB` | 低于此容量不属于明确支持范围。 |
| GPU 型号 | NVIDIA RTX 3050 或更新型号 | RTX 3050 已完成12x768x12x3072 256上下文训练验证。 |
| 系统内存 | `>= 16 GiB` | 用于 raw JSON、compiled cache、DataLoader 和训练进程。 |

当前 `artzip` 配置不是最低训练配置，不能按上述最低硬件要求直接运行；它需要更高的显存和计算资源。最低硬件测试应使用单独缩小后的模型与训练 YAML，不应把当前 `artzip` 配置的失败归因于最低硬件要求本身。

---

## 🚀 通过命令快速开始

项目面向 Linux／WSL2，使用 uv 管理 Python 依赖。先安装 [uv](https://docs.astral.sh/uv/getting-started/installation/)、Python 3.12+ 及对应的开发头文件、rustup、C 编译器和 Git，以及支持 CUDA 13.x 的 NVIDIA 驱动。rustup 按根目录的 `rust-toolchain.toml` 选择 Rust 工具链。`setup.sh` 按 `uv.lock` 同步根目录 `.venv`，以 release 模式构建 Rust 原生扩展。详细参数见 [命令行使用说明](./docs/命令行使用说明.md)。

```bash
# 1) 准备项目环境，默认安装 GPU 依赖和开发工具
./setup.sh

# 2) 按 .env.example 配置职业、模型变体、FFLogs 凭证及本机参数
[ -f .env ] || cp .env.example .env

# 3) 验证配置与 Rust 状态机链路
uv run --locked python3 main.py validate --job-tag black_mage
uv run --locked python3 main.py smoke --job-tag black_mage

# 4) 启动工具菜单，输入 1～5 执行对应工具，6 退出
./ffxiv_ccg.sh
```

在仓库根目录运行 `uv sync --locked` 即可安装工作区的全部 Python 包。`ccg-config` 统一读取 YAML 和根目录 `.env`，提供共享的游戏、模型与训练配置。`ccg-contracts` 根据 `config/schema.yaml` 定义引擎输出和场景窗口字段，并维护训练样本、动作词表与模型输入规格。

`ccg-data` 负责训练缓存、数据集、采样、合批与输入编码。`ccg-models` 负责组装策略模型、分配各层参数精度、校验输入契约和加载权重。`ccg-training` 负责 BC 训练与续训，包括优化器装配和指标累积。`ccg-tensorboard` 负责训练事件写入和监控服务。

统一入口 `ccg-cli`、下载库 `ccg-fflogs-download`、转换库 `ccg-fflogs-convert` 和分析库 `ccg-models-analysis` 共用 `ccg-runtime` 提供的文件读写、场景处理和战斗引擎接口。副本下载代号由 `config/ccg-fflogs-download/` 配置，日志转换参数位于 `config/ccg-fflogs-convert/`。训练、分析和推理通过 `ccg-kernels` 共用 PyTorch、Triton 算子和 checkpoint 读取逻辑。

`ccg-models-inference` 通过 `ccg_models_inference.policy.PolicyInference` 加载一次 PyTorch checkpoint，反复接收已编码的张量批次并返回模型设备上的动作 logits。

用 `./ffxiv_ccg.sh --action benchmark --checkpoint <权重路径>` 运行 `ccg-benchmark`。场景为包内 JSON，类别权重由包内 YAML 管理。综合 PPCD 先求各类别的场景均值，再按类别权重汇总。

修改 Rust 源码或 `config/schema.yaml` 后，运行 `uv sync --locked --reinstall-package fight-engine-native`，再重启已加载扩展的进程。

Windows 的 `.venv` 无法在 Linux 中复用，需要在 Linux 重新运行 `./setup.sh`。

首次训练按以下顺序准备数据。重复运行下载和转换会复用经校验仍有效的产物。

| 顺序 | 菜单 | 产物与用途 |
|---|---|---|
| 1 | FFLogs 数据下载 | 国服分档训练日志，保存为 `raw/**/*.json.br` |
| 2 | 训练文件转换 | 按 `training.max_files` 准备训练缓存 |
| 3 | BC 预训练 / 恢复训练 | 只读取已有有效训练缓存，每轮保存 checkpoint |
| 4 | 模型分析 | 使用与当前输入契约兼容的 checkpoint；分析需指定原始日志 |

运行 `./ffxiv_ccg.sh --action convert` 按训练配额准备缓存。缓存按相对目录和文件名定位，可[整体迁移](./docs/命令行使用说明.md#2-训练文件转换)。BC 续训按当前配置选择数据，允许调整文件数。要转换指定目录下的全部 `.json.br` 文件，可运行 `./ffxiv_ccg.sh --action convert data/human/job/black_mage/raw`。

BC 每轮训练后运行默认 Benchmark 中适用于当前职业的全部合成场景，按清单权重汇总 PPCD，保留最高分的权重为 `best.pt`。交叉熵仍用于训练并记录到 TensorBoard。算法、数据语义和训练参数以 YAML 为准，根目录 `.env` 管理本机配置。优化器由 `optimizer.yaml` 的 `optimizers.bc` 配置。

`ccg-tensorboard` 提供本机 TensorBoard 服务。运行 `./ffxiv_ccg.sh --action tensorboard` 可手动启动，端口由 `.env` 的 `TENSORBOARD_PORT` 指定。手动启动的后台服务需自行关闭。

BC 训练和恢复训练按 `training.yaml` 中的 `training.tensorboard.enabled` 决定是否自动启动 TensorBoard。训练入口自动启动的服务会在就绪后打开浏览器，并在训练结束或中断后关闭。若该端口上的旧服务读取其他模型的事件目录，启动器会报错并提示关闭旧服务或换端口。

新训练 run 会写入以下面板，已有日志不会自动补齐缺少的数据：

| 面板 | 数据与用途 |
|---|---|
| Scalars / Custom Scalars | 记录区间的样本加权损失、整体准确率、GCD 和 oGCD Top-1、启用的各级 MTP Top-1 和 Top-3、实际更新学习率、梯度范数。Benchmark 图组展示每轮综合 PPCD、历史最佳 PPCD 与当前职业的各类别 PPCD。步号为累计优化器更新次数 |
| Graphs | 首个真实编码样本的 eval 前向结构图，仅代表该样本的形状与分支 |
| Histograms / Distributions | 权重、未缩放梯度、logits 与概率 |
| Projector | 分别展示输入技能 embedding 和独立输出动作头，带动作名、raw id、vocab id 和 GCD 类型，排除 padding 行 |
| Text / HParams | 模型结构、实际运行配置、指标语义和本次运行的最终指标，供跨 run 对比 |

`tensorboard.graph` 控制结构图，`histogram_every_steps` 控制分布频率，`max_histogram_values` 限制每项分布的确定性采样量；`embedding_every_epochs` 控制向量快照频率，初始状态也会保存。这些设置位于 `training.yaml`。诊断复用已有前向结果，不消耗训练随机数。HParams 在训练退出时写入最近一次完成的指标；训练中可先查看 Text 中的配置。

转换通过 PyO3 在当前 Python 进程内调用 Rust 状态机。核心与各职业为独立 crate，Python 原生扩展负责注册职业；执行和观测编码释放 GIL，各队列使用独立锁。观测通过基础值 pickle 包由 Python 标准库还原为独立字典和列表，转换子进程继续复用父进程中的引擎。

训练环境以 NVIDIA CUDA 为目标。张量推理优先使用 CUDA，在对应后端无法使用 GPU 时回落到 CPU。

不符合当前转换契约的缓存需通过转换入口重建。模型输入契约决定 checkpoint 能否加载。

---

## 📜 许可

Project-owned source code in this repository is licensed under the GNU
General Public License v3.0 only (GPL-3.0-only); see LICENSE. Third-party
materials remain under their own applicable licenses.

The Rust core and the Black Mage and Machinist library sources under
`packages/ccg-fight-engine/src/`, `packages/ccg-fight-engine-black-mage/src/`,
and `packages/ccg-fight-engine-machinist/src/`, together with their compiled code portions, have the
additional permission in [FightEngine GPLv3 Linking Exception, Version 1.1](./LICENSE-FightEngine-Linking-Exception).
Independent Modules need not disclose their source solely because they are
combined with the library; the GPLv3 source obligations for the library and
its modifications remain in effect. The three library Cargo packages carry
both the GPLv3 and exception texts.
The exception does not automatically apply to the Python binding code,
tests, tools, or third-party dependencies, nor to a combined native extension
as a whole. See the exception for the precise scope and conditions.

Copyright notices for the relevant material identify ICE_crystal and, for
the original Machinist implementation, SpikeHS.

---

## 💬 反馈方式

有关 [FFXIV CCG](https://github.com/ICEcrysta1/FFXIV_CCG) 的 bug 与功能建议，请访问 [GitHub Issues](https://github.com/ICEcrysta1/FFXIV_CCG/issues)。
