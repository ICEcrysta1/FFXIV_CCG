# 公共

路径相对仓库根目录。返回[项目目录](./index.md)。

本文件记录跨顶层模块共用的组件、策略模型与输入契约，以及共享配置、数据目录和仓库公共文件。模块内部的辅助代码仍在所属模块中说明。

## 共享组件

```text
FFXIV_CCG/
└── common/                                           跨顶层共享组件，按职责分包；模块内部 helper 留在所属顶层模块
    ├── policy/                                       跨预训练、GRPO、回放和 ONNX 共用的策略模型
    │   ├── model/                                    策略模型、输入层与训练和推理的编排
    │   │   ├── layers/                               场景、技能和状态输入投影
    │   │   │   ├── __init__.py                       轻量包入口
    │   │   │   └── input_encoder.py                  技能、状态与 scene 独立内容投影；死亡使用独立 FP32 embedding 并按动作边界插入，content 与 role 相加后统一无参数 RMSNorm，历史/当前状态共享参数，生成交错布局和逻辑位置，BC 训练可在投影前压紧有效行
    │   │   ├── __init__.py                           导出 CausalPolicyModel
    │   │   ├── model.py                              固定动作因果策略模型，trace 通过 collect_attention 控制注意力采集，独立无 bias 动作头、FP32 softcap 与 checkpoint 架构校验，输入技能 embedding 和输出头分别训练
    │   │   └── repetition.py                         连续重复动作软惩罚策略
    │   └── __init__.py                               策略共享层入口，不隐式导入可选依赖
    ├── training/                                     跨 BC 与 GRPO 共用的优化器、训练指标与监控组件
    │   ├── __init__.py                               轻量包入口，不隐式加载计算或监控依赖
    │   ├── metrics.py                                设备端指标累积与集中 CPU 读取
    │   ├── optimizer.py                              按模型参数名称和共享关系划分 Muon 与 AdamW 参数组，调用算子包构建优化器
    │   ├── tensorboard.py                            BC 与 GRPO 共用的可选 SummaryWriter，创建运行目录并写入有限数值标量
    │   ├── tensorboard_labels.py                     BC/GRPO 共用的中文展示标签；按实际参数路径动态生成层号，保留原始参数路径与动作标识，不修改训练指标键
    │   └── tensorboard_monitor.py                    BC/GRPO 模型诊断：真实输入结构图、确定性有界权重/梯度分布、输入技能/独立输出头 Projector、配置 Text/HParams 和 BC 验证混淆矩阵/PR 曲线
    └── __init__.py                                   共享层入口，不隐式导入可选依赖
```

## 配置、数据与仓库文件

```text
FFXIV_CCG/
├── .agents/                                          Codex/agent 本地辅助目录，不承载项目业务代码
├── .codex/                                           Codex 本地运行目录，存放会话和本地辅助数据，不属于项目实现
├── .git/                                             Git 元数据目录，记录版本历史、分支和对象数据，不手动修改内部内容
├── .node/                                            项目本地 Node 22、pnpm 10 与包缓存，setup.sh 自动安装并复用，不提交
├── .tmp/                                             临时输出目录，当前主要放 pytest 缓存和状态机示例导出文件
├── .venv/                                            uv 按锁文件同步的项目 Python 虚拟环境
├── .vscode/                                          VS Code 本地工作区配置目录，不属于项目实现
├── .zcode/                                           本地辅助运行目录，存放 plans 等本地辅助数据，不属于项目实现
├── artifacts/                                        训练运行时产物，自动生成不手动维护
│   ├── checkpoints/                                  训练中间检查点（断点续训用）
│   ├── exports/                                      导出文件（ONNX/TorchScript 等部署格式）
│   └── model_analysis/                               科研模型分析 PNG 与 metadata 输出
├── config/                                           模拟器 YAML 配置目录，存放项目级、系统级和职业级静态定义
│   ├── convert_fflogs/                               ccg-fflogs-convert 使用的转换配置，包含全局检测参数、职业日志解释和评估标签准入规则
│   │   ├── action_quality/                           各职业评估标签进入训练目标的准入配置；不按模型变体拆分
│   │   │   ├── black_mage.yaml                       黑魔建议、循环码和事件原因开关，仅允许可精确关联成功施法的建议进入 PT
│   │   │   └── machinist.yaml                        机工建议和通用事件原因开关，当前全部关闭技能负标签
│   │   ├── jobs/                                     FFLogs 转换职业配置目录，每个职业一个 YAML，只写该职业的日志解释与 GCD 探针规则
│   │   │   ├── black_mage.yaml                       黑魔 FFLogs 转换配置，定义基础 GCD 探针技能、`probe_skill_cast_time_seconds` 与需排除的加速 Buff ID
│   │   │   └── machinist.yaml                        机工 FFLogs 转换配置，定义机工基础 GCD 探针技能与职业专用日志解释参数
│   │   └── default.yaml                              FFLogs 转换全局 GCD 检测与连续速度阈值/采样参数；职业标签及转换 worker 分别读取根目录 `.env` 的 `FFXIV_JOB_TAG` 和 `CONVERT_FFLOGS_WORKERS`
│   ├── fflogs_scraper/                               ccg-fflogs-download 使用的批量下载比例与副本目标配置
│   │   ├── batch.yaml                                批量下载时验证集目标占训练集目标的比例
│   │   └── encounters.yaml                           副本代号到 Zone/Encounter ID 的映射：FRU、M1s～M11s、M12sI/II 与 DancingMad
│   ├── models/                                       训练与推理共用的策略模型配置，按 `.env` 的 `FFXIV_JOB_TAG` 与 `FFXIV_MODEL_VARIANT` 选择职业目录下的模型变体
│   │   └── <job_tag>/<variant>/                      模型变体配置目录；`action_quality.yaml` 定义动作质量监督的轻微/中等/严重等级权重，由 `config.yaml` 的 `action_quality_config` 引用并合并，与 `training.yaml` 的排名衰减曲线共同生成 BC 主交叉熵和价值辅助损失的逐样本学习权重；`config.yaml` 是清单，`model.yaml` 提供模型架构、输入数据阶段/output 与统一 precision（黑魔 Artzip 默认使用 annotated），`training.yaml` 提供预训练/DataLoader/增强/序列过采样，`optimizer.yaml` 由清单的 `optimizer_config` 引用，通过 `optimizers.bc` / `optimizers.grpo` 独立选择方法并集中维护学习率、权重衰减、warmup 和 Muon 参数；`grpo.yaml` 提供 GRPO rollout 与更新参数（当前 Artzip 每场 16 条样本、仅按 1200 秒时间上限终止），固定动作顺序由启用技能和 policy 配置生成并写入 cache/checkpoint
│   ├── policy/                                       跨训练与策略运行时共享的策略输入配置
│   │   └── normalizer.yaml                           训练、回放和部署共用的归一化尺度：MP 10000、相对时间与绝对时长分别为 270 秒、目标数 5、单次威力 2000
│   ├── skills/                                       职业配置目录，每个职业一个 YAML，只写该职业自己的静态定义
│   │   ├── black_mage.yaml                           黑魔职业配置，定义 timing、量谱上限与时间单位、statuses、统一字段的 skills；绝望/核爆最低 MP 均为 800
│   │   └── machinist.yaml                            机工职业配置，定义机工资源、状态、技能决策 `value`、野火延迟威力和冷却/连击规则所需的静态参数
│   ├── action_quality.yaml                           离线动作质量桥接运行配置，维护外部分析源码路径和单份分析超时；批量并发数读取根目录 `.env`，等级权重属于职业模型配置
│   ├── default.yaml                                  项目总配置入口，只注册 `runtime.job_configs` 职业配置映射和系统配置路径；当前职业严格由根目录 `.env` 的 `FFXIV_JOB_TAG` 选择，不再声明 `active_job` 或单一 `job_config`
│   ├── policy_actions.yaml                           独立 policy 控制动作配置；`ogcd_wait` 保留 raw id 0，但不进入 FightEngine SkillBook
│   ├── precision.yaml                                tensor 精度配置入口；`int_dtype` 用于技能 ID 与质量等级，`index_dtype` 用于交叉熵标签和 gather 索引，`float_dtype` 用于执行统计、监督值和权重；模型数值输入与归一化固定 FP32，mask 固定为 bool
│   ├── schema.yaml                                   共享 schema 定义（Rust 与 Python 单一事实来源）：共享常量（滑步窗口/绝对时间模式/scene context keys）、scene context 窗口字段模板与 segment kinds、canonical 输出顶层 keys 与状态向量分组、状态向量字段模板；动态部分（职业量谱/Buff/DoT 列表）仍由运行时推导
│   └── system.yaml                                   系统级共享配置，定义基础 GCD、技能表基准、战斗内自然回蓝 tick、目标威力倍率、爆发药及统一团辅窗口（含 `raid_buff_window.marker_skills` 与权威的 `duration_seconds`）
├── data/                                             原始训练数据目录，大文件不进版本控制
│   └── human/                                        人工战斗记录根目录
│       └── job/                                      按职业目录名存放训练数据
│           └── {job}/                                具体职业训练数据目录，转换输出与训练缓存按职业隔离
│               ├── .cache/                           最终 compiled cache，按 <副本>/<区间>/ 保存 manifest 与分片；独立或旧未分类输入保持对应层级，读取兼容旧平铺缓存
│               ├── annotated/                        原始 raw 与离线分析结果合并的 `.json.br`，复用公共目录映射保留 <副本>/<区间>/，不替换原始数据
│               ├── grpo/                             GRPO 自回归 rollout 持久化目录，按 run/iteration 保存 manifest 与轨迹 tensor，不纳入版本控制
│               └── raw/                              FFLogs 原始 `.json.br` 输入，只读，不接收转换输出
│                   └── .../                          各个副本原始日志目录
├── docs/                                             项目文档目录；agents/ 面向智能体，其他文件保留使用说明与时间戳分析记录
│   ├── agents/                                       智能体按任务查阅的项目目录与职责说明
│   │   ├── grpo.md                                   GRPO 后训练目录与职责
│   │   ├── tests.md                                  Rust、Python 与 Node 测试目录及覆盖职责
│   │   ├── common.md                                 共享组件、配置、数据目录及仓库公共文件
│   │   ├── fight-engine.md                           Rust 核心、职业和原生绑定及状态机运行边界
│   │   ├── tools.md                                  统一命令行、数据下载、标注、转换、回放、模型分析、导出、TensorBoard 服务及共享运行工具
│   │   ├── training.md                               BC 数据加载、损失与训练循环
│   │   └── index.md                                  类索引，按任务定位相关文档
│   ├── fflogs-timestamp-semantics-2026-09-14.md      FFLogs raw JSON 时间戳真实语义实测：begincast=读条开始+实际读条时长、cast=服务器提前结算、damage=落地按技能固定偏移、DoT 3s 节拍与 prepull 裁剪无负时间戳；转换层正常硬读条直接取 begincast，瞬发取 cast，仅开怪首个预读按配置 0.5s 滑步窗口恢复请求，随后统一归零
│   └── 命令行使用说明.md                               统一菜单及 FFLogs 下载、标记、转换、训练、GRPO、ONNX 导出、模型分析、自回归回放和 TensorBoard 服务的命令参数
├── old/                                              旧实现归档区，保留历史状态机、训练代码、数据和文档，不作为新代码入口
│   ├── data/                                         旧训练数据、战斗记录和回放样本
│   ├── docs/                                         旧文档目录，包含人工循环等参考资料
│   ├── State_Machine/                                旧状态机实现与相关资源
│   ├── Tools/                                        旧工具脚本和辅助程序
│   └── Training/                                     旧训练代码与配置
├── packages/
│   ├── ccg-cli/                                      uv 工作区成员，负责统一菜单、命令分发、checkpoint 选择、下载、标注、转换、模型分析、ONNX 导出、回放和 TensorBoard 启停
│   ├── ccg-config/                                   uv 工作区成员，统一读取 Python 端的 YAML 和根目录 .env，装配游戏、策略与训练配置
│   │   ├── pyproject.toml                            将 ccg_config 映射到 src/，声明 python-dotenv 和 PyYAML 依赖
│   │   ├── src/
│   │   │   ├── __init__.py                           轻量包入口
│   │   │   ├── action_quality.py                     解析标注分析器的路径与资源限制，以及训练损失的排名衰减曲线与等级权重
│   │   │   ├── fflogs_convert.py                     加载职业日志转换、GCD 检测、移动窗口和动作标签准入配置
│   │   │   ├── fflogs_download.py                    加载 FFLogs 下载目标与验证集比例，按代号或 Zone ID 解析副本
│   │   │   ├── game.py                               系统、职业、状态和技能数据类，职业契约校验与 SkillBook 技能索引
│   │   │   ├── normalization.py                      字段归一化配置加载与 FP32 有效尺度校验
│   │   │   ├── onnx.py                               解析 ONNX 导出、回放与发布验收的共享环境参数、路径和动作预算
│   │   │   ├── optimizer.py                          BC 和 GRPO 优化器选择、超参数解析与重复配置校验
│   │   │   ├── oversampling.py                       职业模型的过采样动作模式、忽略动作和序列权重解析
│   │   │   ├── policy.py                             按职业和模型变体合并策略清单，校验 ModelConfig 与 BC 和 GRPO 共用的 PolicyRunConfig，解析设备、checkpoint 与缓存路径
│   │   │   ├── policy_actions.py                     独立 policy 控制动作定义与校验
│   │   │   ├── precision.py                          校验模型与缓存精度配置，统一精度别名和 FP32 边界
│   │   │   ├── project.py                            统一读取 YAML 映射和根目录 .env，解析项目路径、并发数与端口，装配系统和职业配置，缓存 schema 与决策时序
│   │   │   ├── repetition.py                         解析训练与 checkpoint 的连续重复动作惩罚配置
│   │   │   ├── replay.py                             自回归回放配置数据类
│   │   │   ├── tensorboard.py                        BC 和 GRPO 的监控参数，按模型变体确定共享的事件根目录
│   │   │   └── training.py                           复用策略清单装配 BC 运行配置，解析历史裁剪、运行时诊断、价值偏好、PPG、优化器和数据加载参数
│   │   └── tests/                                    游戏、策略、BC 训练、FFLogs 与 ONNX 配置及 YAML 读取测试
│   ├── ccg-contracts/                                uv 工作区成员，依照 config/schema.yaml 定义引擎输出、日志转换与模型输入共用的上下文契约
│   │   ├── pyproject.toml                            将 ccg_contracts 映射到 src/，依赖 ccg-config 读取共享 schema
│   │   ├── src/
│   │   │   ├── __init__.py                           轻量契约包入口
│   │   │   ├── action_space.py                       启用技能与 policy 动作的固定输出顺序、词表行映射和 GCD 类型元数据
│   │   │   ├── context_fields.py                     数据读取、合批、编码和 ONNX 共用的张量字段、类型、逻辑轴及填充值
│   │   │   ├── data_spec.py                          从保存的 StateFeatureLayout 推导并核验基础/合并宽度和动作规格
│   │   │   ├── output.py                             引擎桥接版本、canonical 输出字段与版本、状态快照和向量分组元数据
│   │   │   ├── scene.py                              场景窗口键、滑步时长、字段模板、团辅来源和时间列索引校验
│   │   │   ├── schema.py                             训练样本、场景窗口、状态字段、快照顺序与死亡标记校验，恢复缓存和 checkpoint 中的训练结构
│   │   │   └── skill_vocab.py                        正式技能与 policy 动作组成的模型技能词表
│   │   └── tests/                                    状态布局、动作、词表与模型输入规格测试
│   ├── ccg-data/                                     uv 工作区成员，负责训练数据选择、缓存读写格式、样本合批和模型输入编码
│   │   ├── pyproject.toml                            声明配置、契约、运行工具和 ccg-kernels 依赖
│   │   ├── src/
│   │   │   ├── cache/                                转换、训练和回放共享的数据来源与缓存格式
│   │   │   │   ├── __init__.py                       轻量包入口
│   │   │   │   ├── compiled_cache.py                 校验缓存签名、清单和 FP32 历史数据，恢复字典或旧版序列化结构，编解码列式分片并按读取器隔离缓存
│   │   │   │   ├── prepared_sources.py               BC 与 GRPO 共享的只读训练数据选择器，并按验证副本固定配额校验 VAL compiled cache；训练进程不编译
│   │   │   │   ├── scene_source.py                   为模型分析与回放选择可读的高百分位参考场景，逐片验证样本
│   │   │   │   └── source_selection.py               转换与训练共用的副本比例配额、区间均分和同区间失败补位候选顺序
│   │   │   ├── encoding/                             模型外的输入编码与历史窗口
│   │   │   │   ├── __init__.py                       轻量包入口
│   │   │   │   ├── context_encoding.py               窗口提取、绝对状态编码、时间重锚与场景裁剪，使用共享归一化算子
│   │   │   │   ├── history_window.py                 完整历史游标到分段窗口长度的纯函数；场景、状态／动作和死亡事件共享预算，超限保留最近 K 条动作后重新累积
│   │   │   │   ├── normalizer.py                     字段缩放规则、时间尺度、职业单位和技能充能上限，调用共享 FP32 归一化算子
│   │   │   │   └── state_features.py                 canonical 状态的唯一 reader 与编码后唯一拼接器；拒绝错序、非有限值和非二值可用性
│   │   │   ├── __init__.py                           轻量包入口
│   │   │   ├── collator.py                           按 `history_bank_id` 合并历史引用，补齐历史和场景，预计算可见场景宽度、历史动作数、死亡标记数和有效 token 总数，堆叠当前状态和固定动作监督
│   │   │   ├── dataset.py                            训练数据集，负责 cache schema 校验、skill vocab 映射、分片批量读取、相同场景窗口终点复用、历史窗口裁剪和 structured tensor 输出
│   │   │   ├── oversampling.py                       按职业过采样规则匹配动作序列并计算样本权重
│   │   │   └── sampler.py                            shard-aware batch sampler，按已编译缓存 shard 组织训练/验证 batch
│   │   └── tests/                                    选择、缓存、编码、数据集、合批与采样测试
│   ├── ccg-fflogs-action-quality/                    uv 工作区成员，负责 FFLogs 离线动作质量标注、增量预检和 Node 分析线程池管理
│   ├── ccg-fflogs-convert/                           uv 工作区成员，负责 FFLogs 日志转换、回放和训练缓存编译
│   ├── ccg-fflogs-download/                          uv 工作区成员，负责 FFLogs API 查询、报告解析和单场及批量下载
│   ├── ccg-fight-engine/                             Rust 状态机核心和共享基线测试工具
│   ├── ccg-fight-engine-black-mage/                  黑魔职业库与黑魔回放基线
│   ├── ccg-fight-engine-machinist/                   机工职业库与机工回放基线
│   ├── ccg-fight-engine-python/                      装配核心及两个职业库的 PyO3 原生扩展
│   ├── ccg-kernels/                                  uv 工作区的 PyTorch 和 Triton 算子包，按技术分类
│   │   ├── pyproject.toml                            声明 PyTorch CUDA 构建、Triton 和配置、契约依赖
│   │   ├── src/
│   │   │   ├── __init__.py                           轻量包入口，不初始化 PyTorch 或 CUDA
│   │   │   ├── adamw/
│   │   │   │   ├── __init__.py                       子包入口
│   │   │   │   └── optimizer.py                      AdamW 构造与低精度参数的主权重选择
│   │   │   ├── attention/
│   │   │   │   ├── __init__.py                       子包入口
│   │   │   │   ├── attention_masks.py                因果可见性、补齐、KV 后缀和分段掩码
│   │   │   │   ├── attention_utils.py                Q/K/V 投影、训练合并投影与头维度拆合
│   │   │   │   ├── attention_variants.py             变长 FlashAttention、SDPA、显式权重与重算
│   │   │   │   └── grouped_attention.py              MQA/GQA 投影、按 KV 分组计算与掩码适配
│   │   │   ├── attnres/
│   │   │   │   ├── __init__.py                       子包入口
│   │   │   │   └── attention_residual.py             Full AttnRes 的深度聚合与梯度重算
│   │   │   ├── causal/
│   │   │   │   ├── __init__.py                       子包入口
│   │   │   │   ├── encoder.py                        因果层和整序列编码、残差流、压紧训练与 CUDA 图入口
│   │   │   │   └── trace.py                          逐层隐藏状态和可选的逐头注意力矩阵
│   │   │   ├── cuda_graph/
│   │   │   │   ├── __init__.py                       子包入口
│   │   │   │   └── training.py                       按有效 token 数分档捕获与重放 CUDA 前反向图，复用显存池
│   │   │   ├── kv_cache/
│   │   │   │   ├── __init__.py                       子包入口
│   │   │   │   └── prefix.py                         前缀匹配、逐层 K/V 创建与追加、当前状态单独读出
│   │   │   ├── losses/
│   │   │   │   ├── __init__.py                       子包入口
│   │   │   │   ├── action_quality.py                 按质量标注和排名计算交叉熵及辅助损失的逐样本权重
│   │   │   │   ├── grpo.py                           相对贪心基线的组内优势、裁剪策略损失、KL 和熵
│   │   │   │   ├── primary.py                        FP32 逐样本交叉熵与加权归约
│   │   │   │   └── value_preference.py               高价值目标相对低价值合法动作的排序损失
│   │   │   ├── master_weights/
│   │   │   │   ├── __init__.py                       子包入口
│   │   │   │   └── optimizer.py                      低精度模型的 FP32 主权重、梯度传递和优化器状态恢复
│   │   │   ├── mhc/
│   │   │   │   ├── __init__.py                       子包入口
│   │   │   │   ├── hyper_connections_cuda.py         Triton 系数与 Sinkhorn 前反向、首层广播、投影、读流与混合梯度归约
│   │   │   │   └── residual_mix.py                   多路残差的动态混合、训练融合路径选择与局部重算
│   │   │   ├── muon/
│   │   │   │   ├── __init__.py                       子包入口
│   │   │   │   ├── muon_cuda.py                      Triton 动量打包、权重衰减和矩阵更新写回
│   │   │   │   └── optimizer.py                      同形矩阵批量 Newton-Schulz 更新及 Muon 与 AdamW 的组合状态
│   │   │   ├── normalization/
│   │   │   │   ├── __init__.py                       子包入口
│   │   │   │   ├── features.py                       技能、状态和场景特征的 FP32 截断和缩放
│   │   │   │   ├── qk.py                             RoPE 后逐头 Q/K 归一化和变长训练的融合编译路径
│   │   │   │   ├── rms.py                            常规和压紧输入共用的无参数 RMSNorm
│   │   │   │   └── state.py                          FP32 状态差分、空值与缺失前驱的重置掩码
│   │   │   ├── onnx/
│   │   │   │   ├── __init__.py                       子包入口
│   │   │   │   └── tensors.py                        通过 DLPack 和 I/O Binding 执行 ORT 推理，保持张量精度
│   │   │   ├── packing/
│   │   │   │   ├── __init__.py                       子包入口
│   │   │   │   └── sequence.py                       逻辑位置编号、死亡标记布局、样本边界和序列压紧
│   │   │   ├── preln/
│   │   │   │   ├── __init__.py                       子包入口
│   │   │   │   └── transformer.py                    Transformer 子层、无参数 RMSNorm、FFN 重算开关和残差收尾
│   │   │   ├── pytorch/
│   │   │   │   ├── __init__.py                       子包入口
│   │   │   │   ├── backend.py                        供业务模块直接导入的原生 torch、nn、函数、重算与数据加载对象
│   │   │   │   ├── execution.py                      批次设备迁移和按精度选择 autocast 上下文
│   │   │   │   ├── fields.py                         按字段契约解析 dtype 并检查张量形状与类型
│   │   │   │   ├── precision.py                      将配置精度解析成张量类型，读取 checkpoint 的参数精度
│   │   │   │   ├── serialization.py                  以 weights_only 和类型允许列表读取缓存与 checkpoint，处理跨平台路径
│   │   │   │   └── tensorboard.py                    按需加载 PyTorch 的 SummaryWriter
│   │   │   ├── relu/
│   │   │   │   ├── __init__.py                       子包入口
│   │   │   │   └── activation.py                     非门控前馈层选用的原生 ReLU 和 GELU
│   │   │   ├── rope/
│   │   │   │   ├── __init__.py                       子包入口
│   │   │   │   └── position_encoding.py              旋转位置编码与层间共享的 FP32 三角函数表
│   │   │   ├── sampling/
│   │   │   │   ├── __init__.py                       子包入口
│   │   │   │   ├── logits.py                         动作分数的 FP32 softcap、合法性过滤、排序与采样
│   │   │   │   └── top_p.py                          回放与策略更新共用的概率截断和归一化，更新时保留已采样动作
│   │   │   └── swiglu/
│   │   │       ├── __init__.py                       子包入口
│   │   │       ├── activation.py                     FP32 门控裁剪、双投影合并、编译激活与 dropout 自动求导
│   │   │       └── swiglu_cuda.py                    BF16 训练复用原生 dropout 掩码，融合两路投影的梯度写回
│   │   └── tests/                                    对应各算子目录的数值、梯度和执行路径回归
│   ├── ccg-models/                                   uv 工作区成员，管理策略模型的 checkpoint 输入契约
│   │   ├── pyproject.toml                            将 ccg_models 映射到 src/，声明配置、契约和数据包依赖
│   │   ├── src/
│   │   │   ├── __init__.py                           轻量包入口
│   │   │   └── input_contract.py                     checkpoint 输入契约、独立 token 编码描述、schema 与归一化规则的序列化/恢复
│   │   └── tests/                                    模型输入契约的序列化、恢复和一致性测试
│   ├── ccg-models-analysis/                          uv 工作区成员，负责模型分析、缓存补编译与分析图输出
│   ├── ccg-models-export/                            uv 工作区成员，负责 ONNX 导出、部署契约、ORT 运行时验证与发布状态校验
│   ├── ccg-models-replay/                            uv 工作区成员，负责模型自回归回放、并行轨迹调度、PPG 评估和 PT/ORT 一致性验证
│   ├── ccg-runtime/                                  uv 工作区成员，提供数据文件处理、战斗引擎适配、ONNX Runtime 会话及场景调度
│   └── ccg-tensorboard/                              uv 工作区成员，负责 BC 和 GRPO 的 TensorBoard 服务、就绪检查和进程回收
├── preview/                                          README 和项目展示使用的预览资源目录，不承载业务代码
├── target/                                           Cargo 工作区共享构建产物，不提交
├── third_party/                                      外部项目源码目录，子模块版本由主仓库固定，我们的适配代码放在子模块外
│   └── xivanalysis/                                  MIT 许可的外部日志分析器 Git 子模块，用于后续离线动作质量标注；保留上游结构与 LICENSE
├── .env                                              本机环境变量覆盖文件，维护 FFLogs 路由、职业与模型变体、TensorBoard Web 端口、raw 数据根目录、compiled cache、模型 checkpoint、训练设备和回放解码参数等本地默认值，默认不提交
├── .env.example                                      项目根目录环境变量示例，统一约定转换与标注并发数、训练、TensorBoard、回放、ONNX 导出与 parity 门禁参数；导出与回放共用模型路径和 Provider
├── .gitattributes                                    Git 文本属性配置，约束仓库里的换行和文本处理规则
├── .gitignore                                        Git 忽略规则，过滤缓存、临时文件和不应提交的本地内容
├── .gitmodules                                       Git 子模块路径和上游地址声明，记录 third_party/ 下的外部依赖
├── .node-version                                     项目要求的 Node 主版本，setup.sh 首次安装时选择最新 22.x
├── AGENTS.md                                         本地协作规范文件，记录开发约束、发布约定和项目架构说明
├── Cargo.toml                                        Cargo 工作区成员、共享依赖与检查规则
├── Cargo.lock                                        工作区所有 Rust 包共用的依赖锁文件
├── CHANGELOG.md                                      项目变更说明文件，记录当前重构后的里程碑和后续变更
├── clippy.toml                                       Clippy 对测试中 expect 和 unwrap 的检查设置
├── deny.toml                                         cargo-deny 的依赖安全公告、许可证、版本与来源检查规则
├── package-lock.json                                 离线动作质量桥接的 DOM 依赖锁文件，Node 依赖统一安装在项目根目录
├── package.json                                      离线动作质量桥接的独立 DOM 依赖声明（jsdom），Node 依赖统一安装在项目根目录
├── pyproject.toml                                    uv 工作区成员、Python 依赖、Rust 绑定路径、PyTorch CUDA 源、开发工具和互斥的 ONNX Runtime 依赖组
├── README.md                                         项目命令说明文件
├── rust-toolchain.toml                               固定 Rust 1.100.1 工具链及 rustfmt、Clippy 组件
├── rustfmt.toml                                      工作区 Rust 代码格式设置
├── THIRD_PARTY_NOTICES.md                            第三方组件来源、使用范围及原始版权和许可文本
└── uv.lock                                           uv 工作区共用的 Python 依赖锁文件
```

## 上下文与缓存契约

内部推进与公开 `AdvanceTo` 共用同一个事件内核。阶段 3 的历史和最新状态统一为上一动作后与当前请求快照，按请求身份关联并冻结；wait 的动作后状态来自决策落实时，历史裁剪不丢失已知前序快照。真实动作前后统计与模型状态独立保存。阶段 4 已删除技能绝对时间 `time_seconds`，技能数值特征为 16 维，两段基础状态继续保留时间，移除两段累计威力及冗余 mp_ratio 后共 80 维；独立技能状态注册表按两段快照、固定动作顺序、可用性／当前层数／恢复时间展开，使当前黑魔 25 个动作的状态值为 80 + 25 × 2 × 3 = 230 维，null/reset 为 80 维；在线历史身份从当前请求状态获取时间，并逐字段确认复用。阶段 5 编码顺序为场景、状态、技能交错、最新状态，所有有效场景、历史状态/动作、死亡事件及最新状态共用 model.context_capacity token 总预算，默认 1024；每条死亡标记占一个 token，各样本有效前缀压紧后统一补齐，物理序列也不超过预算。窗口重置和额外裁剪保留所选动作窗口首尾边界的死亡标记，同边界多次死亡保持原顺序，零动作历史也可包含死亡 token；历史游标仍只统计动作。当前 canonical 17、桥接 20、checkpoint 输入 26、样本 schema 12、cache v26/转换 v29、部署 29/manifest 17、GRPO rollout 7；字段归一化契约为 4。

完整历史 bank 保存原始 FP32 ABS、相邻 DELTA、null 和 reset；当前状态也保存 raw ABS/DELTA，场景保存完整绝对时间。ContextEncoder 在模型外统一进行窗口 gather、ABS 重锚、场景裁剪排序及有符号归一化，数值输入保持 FP32。基础状态只有 time_seconds 以首个可见 request_state.time_seconds 为原点，首条使用偏移、后续使用 DELTA，缺失恢复和重锚仅为时间列设置 ABS reset；MP、布尔、层数、量谱和有上限的剩余时长逐步使用归一化绝对值，技能三元组也保持绝对值。战斗时间和场景起止坐标使用保存的 normalizer 契约 time_scale，GCD、冷却、Buff/DoT 剩余时间、明确声明秒单位的量谱及场景持续时长使用 duration_scale，两者默认均为 270 秒；时间坐标和场景持续时长不 clipping。MP/耗蓝除以 10000，计数资源和已注册 Buff 层数除以各自上限；场景目标数截断到 0～5 后除以 5，单次威力截断到 0～2000 后除以 2000。状态中的当前层数除以保存的技能注册上限，可用性保持 0/1，下一层恢复秒数除以 duration_scale；历史技能移除充能与恢复时间两列，保留的 max_charges 仍除以冻结记录中的自身原值，累计威力不进入模型，只在真实执行 metadata 中用于 PPG。模型新增零初始化的 state_reset_proj；超过共享 token 预算时保留 K=8 条完整状态/动作记录并重新累积；每次重置按新历史锚点重新计算有效场景，离线随机读取和实时回放共用确定性的分块窗口规则，真实引擎时间、伤害与 PPG 分母不重置。ONNX 宿主执行同一编码，图接收已编码的 14 个输入，包含独立的 `history_dead_positions`／`history_dead_mask`；重锚后 KV prefix 必须重建。

上下文字段声明集中于 context_fields.py；raw batch 的场景使用 scene_abs_values，编码后只保留 scene_vectors。dataset 在读取边界显式映射现有 cache 磁盘场景字段，本次模型字段、技能归一化和绝望 MP 门槛变化必须一次性重建旧产物，后续读取参数调整仍复用同一 raw cache。Normalizer 只提供正式状态编码元数据与技能归一化，不再保留旧状态 normalize/inverse 接口。LiveBatchBuilder 的 history_cursor 通过独立 context_metadata 保存，窗口长度由 history_mask 得出，起点由 cursor−length 得出；GRPO rollout 7 同样独立序列化元数据，并在文件头/manifest 保存唯一输入契约、校验内外动作顺序；死亡位置与 mask 随 prepared batch 保存，旧输入契约的 rollout 需重新生成。此次技能状态表、历史特征、mp_ratio 移除及绝对状态/双时间尺度变化必须从 raw 重新转换旧 PT；checkpoint、GRPO 轨迹和部署包也需按新契约重新生成。历史消融先按模型 context_capacity/history_reset_keep 选择正式窗口，再按 max_history 保留最近 N 条，消融长度不改变正式重置周期。

## 模型结构与产物兼容性

输入编码取消各类独立 LayerNorm，在 content 与 role 相加后统一执行一次无参数 RMSNorm，epsilon 为 1e-5；Transformer 主干统一要求 PreNorm，两处子层归一化及最终读出也采用无参数 RMSNorm，epsilon 为 1e-5。`full_attention_residuals=false` 使用 Hyper-Connections：初始 token 复制成 `hc_mult` 路（当前 4 路），每层 attention 与 FFN 各有一组 `fn/base/scale`，在 FP32 中由展平残差流动态计算 pre、post 与残差混合矩阵；混合投影的 RMS 统计固定使用 1e-20，pre 为 sigmoid 加 `hc_eps`，post 为两倍 sigmoid，矩阵先逐行 softmax 再按列及交替行列做 Sinkhorn 归一化，当前 `hc_sinkhorn_iters=20`、`hc_eps=1e-6`。首个 attention 选择第一路，之后每个子层使用前一子层给出的 pre，末端按最后 FFN 的 pre 加权求和后执行最终 RMSNorm；四个旧 `residual_mix_*` 配置已删除。新训练的 fn 使用 Xavier 随机初始化，scale 为 0.01，pre base 为 logit(1/hc_mult)，post base 为 0，残差混合 base 对角为 4、其余为 0；这些是本项目从头训练的初始化选择。Full AttnRes 使用独立深度聚合路径，不创建 HC 参数。Q/K 在 RoPE 后逐 head 执行无参数 RMSNorm（`eps=None`），各自乘以保存的 `model.qk_norm_scale`（黑魔 Artzip 当前为 1.2）；KV-cache 只对新 K 归一化一次，缓存仍为单组 MQA K/V。

SwiGLU 的 up 与 gate 投影在 FP32 中裁剪：up 限制在 `[-swiglu_limit, swiglu_limit]`，gate 在 SiLU 前仅限制上界 `swiglu_limit`，再执行 `SiLU(gate)*up` 并恢复投影精度进入 down；当前阈值为 10.0。`ff_dim=1536` 仍按三投影参数预算折算为实际 1024 维隐藏层，GELU/ReLU 不执行该裁剪。SwiGLU 阈值、HC 路数、Sinkhorn 迭代数及 epsilon 均保存在模型配置与 checkpoint 中，不从本机 YAML 覆盖已保存的执行契约。checkpoint 输入契约本次仅由 25 升至 26，部署 schema 同步拒绝旧描述；旧 checkpoint 需重新训练，部署包与 GRPO 轨迹需重新生成。本次主干变化不改变输入数值、raw bank 或 compiled cache，既有数据缓存可继续复用。

CUDA 训练且启用梯度时，HC 的系数生成、读流及残差合成使用独立的 `torch.compile` 入口，将局部 checkpoint 与反向一起编译；系数与 Sinkhorn 使用延迟导入的 Triton 核，在片上迭代小矩阵，前向不保存逐轮中间量，反向临时重算后解析求导。编译入口显式关闭 autocast，保证 HC 投影及反向矩阵乘仍为 FP32。加权读流与紧随的 RMSNorm 合并编译，保留读流转回原 dtype 的舍入及 CUDA AMP 的归一化精度。残差合成融合乘加、归约与精度转换，不物化五维广播乘积。RoPE 每次编码只计算一份 FP32 cos/sin，供 Q/K、所有层及重算共用；KV-cache 只计算本次新增位置的三角函数。SwiGLU 使用融合前后向，只保存原始 up/gate，不再叠加 CUDA 门控局部 checkpoint；CPU 保留 HC 与 SwiGLU 局部 checkpoint，整 FFN 重算启用时不再嵌套 CPU 门控重算。局部重算均使用 `use_reentrant=False`、`preserve_rng_state=False`，确定性计算内部没有 dropout；dropout 保留在外层，验证、推理与 ONNX 导出直接执行原公式。编译对象不替换模型模块，参数名称、身份、state_dict、YAML 和契约版本保持不变。

动作读出使用独立无 bias 输出头，初始化按 `action_to_vocab_id` 顺序复制技能 embedding 的动作行，后续独立训练；以 FP32 执行 `s*tanh(logits/s)`，s 由保存的 `model.logit_softcap` 提供，黑魔 Artzip 当前为 15.0。训练、trace、KV-cache、Full AttnRes 与 ONNX 共用动作头和 softcap；ONNX 适配层在 softcap 后将输出恢复为部署目标精度，图内不包含宿主重复惩罚和合法性过滤。checkpoint 恢复已学习的独立头与保存的两种尺度，不从本机 YAML 补默认值。黑魔 Artzip 主线为 6 层、d_model 384、6 个 Q head、1 个 KV head、ff_dim 1536。此次输入归一化与状态字段修改需一次性重建 raw 双 bank cache；后续容量、保留数及随机裁剪变化复用同一 cache；time_scale 或 duration_scale 变化进入缓存签名，需重新编译 cache。旧共享头、未归一化 Q/K、旧普通相加残差、旧 LayerNorm 主干或旧输入编码的 checkpoint 和部署包拒绝复用，需重新训练、导出；旧技能时间字段或旧状态语义产物仍须重建。
