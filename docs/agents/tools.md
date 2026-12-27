# 命令行与工具

路径相对仓库根目录。返回[项目目录](./index.md)。

本文件记录根目录命令入口、数据下载、转换编译、模型分析和 TensorBoard 服务。共享模型与数据契约见[公共](./common.md)，底层引擎规则见[状态机](./fight-engine.md)。

## 目录与职责

```text
FFXIV_CCG/
├── packages/ccg-cli/                                 统一命令行入口与交互菜单
│   ├── pyproject.toml                                uv 工作区成员 ccg-cli 的包配置，setuptools 将 ccg_cli 映射到 src/
│   ├── src/
│   │   ├── __init__.py                               ccg_cli 包入口
│   │   ├── __main__.py                               python3 -m ccg_cli 入口，调用 menu.main
│   │   ├── menu.py                                   解析命令和训练选项，扫描并选择 checkpoint，在进程内分发五项菜单操作，管理 BC 的 TensorBoard 监控
│   │   ├── convert.py                                解析输入路径、数据配额与分片参数，按配额或指定文件调用转换器
│   │   ├── download.py                               校验 single、batch、encounters 参数，展示副本列表，管理认证、请求中断和连接释放，调用下载包的业务接口
│   │   └── training.py                               应用 BC 参数覆盖，选择已编译的训练数据，启动训练或续训
│   └── tests/                                        菜单、BC 训练和续训、TensorBoard 启停、Bash 入口、下载、转换和分析参数测试
├── packages/ccg-fflogs-convert/                      FFLogs 日志转换与训练缓存编译包
│   ├── pyproject.toml                                uv 工作区成员 ccg-fflogs-convert 的包配置，setuptools 将 ccg_fflogs_convert 映射到 src/
│   ├── src/                                          提取动作、构建场景上下文、驱动状态机回放并编译最终训练 cache
│   │   ├── cache/                                    训练缓存预检、编译和发布
│   │   │   ├── __init__.py                           转换缓存子包入口
│   │   │   ├── compiler.py                           按训练配额复用或补编译缓存。转换前记录源文件身份，写入后复核有效性，单路直接执行，多路共享父进程的多队列引擎
│   │   │   ├── config_dependencies.py                转换缓存配置依赖声明，收集实际移动/GCD、状态机、当前职业、schema 和转换选项 map；训练窗口与本机并发不参与
│   │   │   ├── inventory.py                          保存转换配置和文件预检结果，按模型契约读取时沿用独立的只读流程
│   │   │   ├── process_pool.py                       管理转换进程池与有界请求通道。父进程管理引擎队列并直接转发原生帧包，子进程负责解析、编码和写缓存
│   │   │   └── writer.py                             按同目录文件名记录分片，写入 FP32 特征和 FP64 时间线，发布清单并回收旧尾片
│   │   ├── extraction/                               日志提取子包：动作与请求时刻提取、停手窗口检测和战斗载荷装帧
│   │   │   ├── __init__.py                           日志提取子包入口
│   │   │   ├── downtime.py                           按本场全队玩家对敌方的施法事件推导 Boss 停手窗口；左界取最后 `cast`，右界取恢复段最早请求（优先配对 `begincast`，无有效配对时取 `cast`），不依赖伤害落地
│   │   │   ├── actions.py                            配对起读、施放和爆发药事件，处理改读，估算基础 GCD，提取请求时刻和实际读条区间
│   │   │   ├── fight_payload.py                      以最早请求为 0 平移动作与场景事实，保留请求、起读与生效时刻，按技能和相对时刻统计不同命中目标数
│   │   │   ├── movement.py                           从玩家来源和目标坐标的贝塞尔连续速度曲线按阈值截取窗口；按实测 1 GCD 间隔合并，扣真实读条，再剔除短于 GCD 减滑步时间的片段
│   │   │   └── movement_curve.py                     转换模块内部的三次贝塞尔连续速度曲线与水平阈值交点；控制点限制相邻速度范围，避免负值与额外峰值
│   │   ├── scene/                                    scene window 子包：窗口构造、输入规范化与绝对时间查询
│   │   │   ├── __init__.py                           场景窗口子包入口
│   │   │   ├── builders.py                           按 ccg_contracts.scene 构造并规范化窗口。按多目标命中观测生成标记，间隔超过 2 秒则分段，末次命中后保留 1.5 秒并裁到战斗终点
│   │   │   └── queries.py                            查询绝对时间场景窗口中的动作锚点与停手总时长
│   │   ├── source/                                   raw source 子包：raw JSON 只读解析与内存训练源读取
│   │   │   ├── __init__.py                           原始数据和内存训练源子包入口
│   │   │   ├── ranking.py                            compiled PT 编译时校验历史排名百分位与目录区间
│   │   │   ├── raw_file.py                           只读解析 raw JSON，提取报告、玩家和副本信息，交给转换流水线
│   │   │   ├── reader.py                             按决策顺序读取场景与冻结状态，核对完整历史前缀，提供技能、状态和执行统计
│   │   │   └── skill_features.py                     按职业资源构建技能特征列和矩阵，读取真实执行指标
│   │   ├── training/                                 训练样本子包：决策回放、样本编码与历史 bank 构建
│   │   │   ├── __init__.py                           训练样本子包入口
│   │   │   ├── history_bank.py                       从完整历史生成技能特征、执行统计和状态差分，首行保留空前驱
│   │   │   ├── replay_samples.py                     按日志生效顺序预览并修正排队冲突，按整场真实插入间隔规划等待，按请求序号关联决策、历史增量和死亡标记
│   │   │   └── sample_builder.py                     把内存 training source 编码为最终 compiled cache 样本；历史只写完整 bank 的 end/length 引用；编译侧按分片批量编码当前状态、固定动作监督与 scene，样本行互不重叠
│   │   ├── __init__.py                               转换包入口
│   │   ├── config.py                                 从 config/ccg-fflogs-convert/ 加载全局与职业转换配置
│   │   └── pipeline.py                               从日志还原请求、读条和基础 GCD，将最早请求对齐到 0。有可回放动作时按实测 GCD 和战斗时长创建完整历史队列，导出样本后释放队列
│   └── tests/                                        日志提取、场景、训练样本和缓存读写测试
├── packages/ccg-fflogs-download/                     FFLogs 报告、事件下载和副本查询包
│   ├── pyproject.toml                                uv 工作区成员 ccg-fflogs-download 的包配置，setuptools 将 ccg_fflogs_download 映射到 src/
│   ├── src/                                          查询 FFLogs V2 API，解析并保存整场报告与事件，供离线分析及转换
│   │   ├── api/                                      FFLogs V2 API 访问
│   │   │   ├── __init__.py                           API 子包入口
│   │   │   ├── client.py                             OAuth、按地区绑定 GraphQL 端点、事件分页、玩家解析、API 默认/指定分区与角色历史排名查询
│   │   │   └── validation.py                         GraphQL 标量、排行指标和报告编号校验
│   │   ├── contracts/                                报告、战斗和事件格式契约
│   │   │   ├── __init__.py                           契约子包入口
│   │   │   ├── events.py                             嵌套技能适配、友好关系与事件完整性标记
│   │   │   ├── rankings.py                           历史击杀记录、匿名筛选与 ranking 元数据契约，百分位分档复用 ccg_runtime.data.layout
│   │   │   └── report.py                             FightInfo 与 ReportMeta 定义、V2 报告适配、真实 fight ID 选择和训练索引包装
│   │   ├── download/                                 批量和单报告下载
│   │   │   ├── __init__.py                           下载子包入口
│   │   │   ├── batch.py                              按百分位配额并行下载 10 份并补位，从战斗元数据定位玩家，查询条件变化时复用同一战斗与职业的完整文件
│   │   │   ├── sampling.py                           总量均分、按页发现公开角色，同时预取最多 10 名角色的历史击杀，按榜单顺序去重并提供候选
│   │   │   └── single.py                             下载单报告，默认模式并行读取事件和伤害表，批量下载复用该逻辑
│   │   ├── io/                                       下载链接解析与文件名构造
│   │   │   ├── __init__.py                           I/O 子包入口
│   │   │   ├── filenames.py                          单场与批量文件名构造及路径字符隔离
│   │   │   └── urls.py                               FFLogs URL 的 report、fight 和 source 解析
│   │   ├── __init__.py                               FFLogs 下载包入口
│   │   └── config.py                                 从 config/ccg-fflogs-download/ 加载按代号或 Zone ID 解析的副本
│   └── tests/                                        与 src/ 对应的下载、配置、格式契约及 I/O 测试
├── packages/ccg-models-analysis/                     模型分析与图表输出包
│   ├── pyproject.toml                                uv 工作区成员 ccg-models-analysis 的包配置，setuptools 将 ccg_models_analysis 映射到 src/
│   ├── src/                                          按 YAML 精度加载 checkpoint 和原始 JSON 对应的编译缓存，补齐缺失或过期的缓存，各输出模块独立生成分析图
│   │   ├── job_labels/                               模型分析使用的职业状态标签
│   │   │   ├── __init__.py                           职业标签子包入口
│   │   │   └── black_mage.py                         按特征名从批量原始绝对状态提取黑魔 AF/UI 和 MP
│   │   ├── outputs/                                  分析图输出模块目录
│   │   │   ├── __init__.py                           分析输出子包入口
│   │   │   ├── attention.py                          基于显式最新状态 query 对上下文的注意力热图、逐层完整 query-key 矩阵、最后一层逐 head 矩阵和 scene/state/skill 类型块汇总；mask 区域灰显，矩阵热图使用线性色阶与逐 query 行最大有效权重归一化，类型块汇总保留原始权重语义
│   │   │   ├── hidden_statistics.py                  hidden 分布和按 token role 的范数统计图，历史状态与最新请求状态分别统计
│   │   │   ├── history_embedding.py                  正式输入编码后历史技能与状态 token 的 PCA 图，使用显式位置和有效历史过滤 padding，支持空历史与单条历史
│   │   │   ├── loss_landscape.py                     逐 Transformer 层 filter-normalized 正交参数方向的高精度交叉熵曲面/等高线、float64 数值网格与方法元数据导出
│   │   │   ├── pca_layers.py                         每层 hidden 的 2D/3D PCA 在原图中将历史状态与最新请求状态列为独立显示组，沿用普通 token 样式
│   │   │   └── skill_embedding.py                    原始技能 ID embedding PCA 图
│   │   ├── __init__.py                               分析包入口
│   │   ├── analysis.py                               生成基础图、损失地形和元数据。同次分析只加载一次模型和数据，绘制损失地形前释放基础图的各层表征
│   │   ├── context.py                                通过 ccg-models 恢复分析模型和参数精度，装配调用方明确指定的数据源，按需补编译并提供顺序批次
│   │   ├── features.py                               提取逐层特征和技能标签，按 token 预算采样并计算 PCA 投影
│   │   ├── plotting.py                               统一分析图表的配色、网格布局与文件输出
│   │   └── token_metadata.py                         每个决策记录一次动作索引、预测、威力、GCD 类型、职业状态和标签分数
│   └── tests/                                        分析流程、缓存补编译、职业标签、token 元数据和图表测试
├── packages/ccg-models-inference/                    调用方驱动的模型张量推理包
│   ├── pyproject.toml                                将 ccg_models_inference 映射到 src/
│   ├── src/
│   │   ├── __init__.py                               轻量包入口
│   │   └── policy.py                                 加载 PyTorch checkpoint 或复用训练中的策略模型，提供批量张量前向
│   └── tests/                                        checkpoint 加载、设备回退、张量前向和输入结构校验
├── packages/ccg-benchmark/                           在合成场景中统一评估策略模型
│   ├── pyproject.toml                                声明评估依赖及随包发布的场景文件
│   ├── src/
│   │   ├── cases/                                    YAML 记录测试目录、用途和权重，各目录内保存 JSON 场景
│   │   ├── suite.py                                  读取清单、时间窗口和基础 GCD
│   │   ├── inputs.py                                 共享模型输入契约，按场景维护增量历史并合批编码
│   │   ├── rollout.py                                推进单场原生队列并统计已结算威力与 PPCD
│   │   └── evaluation.py                             统一调度场景、合批选择合法动作并汇总综合分
│   └── tests/                                        张量输入、场景执行和权重汇总
├── packages/ccg-runtime/                             数据处理、训练和分析共享的运行工具
│   ├── pyproject.toml                                声明配置、契约和原生引擎依赖
│   ├── src/
│   │   ├── __init__.py                               轻量包入口，不隐式导入可选依赖
│   │   ├── data/                                     数据文件与字段处理
│   │   │   ├── __init__.py                           数据工具包入口
│   │   │   ├── file_inventory.py                     按索引相对路径和文件元数据复用校验结果，整份索引共用一次配置
│   │   │   ├── layout.py                             定位数据阶段与副本、百分位目录，按组均分配额，查找压缩 JSON 并映射输出路径
│   │   │   └── numeric.py                            技能类型校验与数值特征提取
│   │   ├── engine/                                   进程内 Rust 战斗引擎接口
│   │   │   ├── __init__.py                           引擎适配包入口
│   │   │   ├── backend.py                            InProcessEngine 共享职业规则，InProcessBackend 持有队列句柄，observe_vector_delta_at 按游标读取新增历史，replay_policy_sequence 处理本地与跨进程的窗口预览、显式动作回放和帧包解码
│   │   │   ├── scheduler.py                          同步场景、提交动作，并按 ccg-gcd-ogcd 返回的绝对时刻观测
│   │   │   └── types.py                              状态机的不可变返回类型和外部事件回执的历史标记
│   │   └── scene/                                    场景状态与事实调度
│   │       ├── __init__.py                           场景工具包入口
│   │       └── state.py                              合并场景时间区间，按时间排列场景事件，实时同步与批量回放共用事件、起始状态和冻结状态字段
│   └── tests/                                        按 data、engine 和 scene 分类的运行工具测试
├── packages/ccg-tensorboard/                         BC 事件写入、训练监控与 TensorBoard 服务
│   ├── pyproject.toml                                uv 工作区成员 ccg-tensorboard 的包配置，setuptools 将 ccg_tensorboard 映射到 src/
│   ├── src/
│   │   ├── __init__.py                               ccg_tensorboard 包入口
│   │   ├── labels.py                                 映射中文指标标签与模型参数路径，标记 GCD、oGCD 和 MTP 各级准确率、损失与权重
│   │   ├── monitor.py                                记录计算图、梯度分布和 Embedding
│   │   ├── writer.py                                 管理事件写入器、运行目录和标量日志
│   │   └── server.py                                 按 BC 配置启动 TensorBoard，检查事件目录和就绪状态。托管进程通过管道感知训练入口退出并回收服务
│   └── tests/                                        服务配置、就绪检查和进程回收测试
├── ffxiv_ccg.sh                                      Bash 入口，定位项目环境并将交互菜单和 --action 命令交给 ccg_cli
├── main.py                                           命令行入口，提供 `validate`、`list-skills`、`list-actions`、`smoke` 等最小手动验证命令；`list-actions` 和 `smoke` 共用原生多队列接口，`--queues` 可并发运行多个独立自检
└── setup.sh                                          检查 Python 开发头文件，用 uv 同步 `.venv` 并重建 Rust release 扩展，输出 CUDA 环境信息，保留 `.env`
```

## 张量推理与转换

用 `ccg_models_inference.policy.PolicyInference` 加载 checkpoint，并反复调用 `raw_logits(batch)`。模型按 checkpoint 的 `data_spec.action_keys` 排列输出列，调用方也用相同顺序编码输入中的技能状态。输出是模型设备上的 FP32 `[batch, action]` 张量。调用方负责场景 token、上下文裁剪、合法动作掩码、Top-K、采样和停止条件。

连续推理时，每条轨迹用 `policy.new_trajectory()` 建立标识。调用 `raw_logits(batch, trajectories=...)` 时，标识顺序与张量行对齐。推理包按轨迹持有 KV，负责批次重排、前缀变化和权重更新时的缓存处理。

训练后的 Benchmark 通过 `PolicyInference.from_model` 复用当前模型的权重和设备，训练编排负责切换并恢复模型模式。

显式日志回放属于 FFLogs 转换。转换入口以序列提交输入，按 `CONVERT_FFLOGS_WORKERS` 或 `--workers` 分配引擎队列，已有有效缓存时复用。
