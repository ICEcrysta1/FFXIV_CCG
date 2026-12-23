# 命令行与工具

路径相对仓库根目录。返回[项目目录](./index.md)。

本文件记录根目录命令入口、数据下载、离线标注、转换编译、模型回放、分析、ONNX 导出和 TensorBoard 服务。共享模型与数据契约见[公共](./common.md)，底层引擎规则见[状态机](./fight-engine.md)。

## 目录与职责

```text
FFXIV_CCG/
├── packages/ccg-cli/                                 统一命令行入口与交互菜单
│   ├── pyproject.toml                                uv 工作区成员 ccg-cli 的包配置，setuptools 将 ccg_cli 映射到 src/
│   ├── src/
│   │   ├── __init__.py                               ccg_cli 包入口
│   │   ├── __main__.py                               python3 -m ccg_cli 入口，调用 menu.main
│   │   ├── menu.py                                   解析 --action 和公共参数，交互选择 checkpoint、确认续训并分发命令，训练期间直接使用 ccg_tensorboard 的监控上下文
│   │   ├── annotate.py                               发现批量输入，调用 ccg_fflogs_action_quality 预检并调度缺失或过期的标注，报告进度、失败和退出状态
│   │   ├── convert.py                                解析输入路径和模型配置，调用 ccg_fflogs_convert 按训练配额或指定文件编译缓存
│   │   ├── download.py                               校验 single、batch、encounters 参数，展示副本列表，管理认证、请求中断和连接释放，调用下载包的业务接口
│   │   ├── export.py                                 一次解析导出配置，编排 ONNX 环境检查、图导出、双场景验收与发布审计。所有子命令共用 checkpoint 解析规则
│   │   └── replay.py                                 按交互选择的 checkpoint 或 --action replay 子参数调用 ccg_models_replay，编排多场景回放、历史消融和 PT/ORT 轨迹对比，输出 Markdown 或 parity JSON
│   └── tests/                                        菜单、续训确认、TensorBoard 启停、Bash 入口、下载、标注、转换、ONNX 导出和回放命令测试
├── packages/ccg-fflogs-action-quality/               FFLogs 离线动作质量标注包
│   ├── pyproject.toml                                uv 工作区成员 ccg-fflogs-action-quality 的包配置，setuptools 将 ccg_fflogs_action_quality 映射到 src/ 并打包 Node 运行时的 .cjs 文件
│   ├── src/                                          按职业和副本选择分析模块，在原始 JSON 中加入 analysis，保存到 annotated 对应层级
│   │   ├── runtime/                                  Node 无界面分析运行层，不修改上游代码
│   │   │   ├── extract/                              通用与职业专属结构化证据提取器
│   │   │   │   ├── black_mage.cjs                    黑魔循环、Proc、DoT 和资源证据；展示优先级不当作严重度
│   │   │   │   ├── common.cjs                        通用读条中断、插入和连击问题定位
│   │   │   │   └── machinist.cjs                     机工野火/超荷/整备/机器人窗口、冷却偏移和量谱历史
│   │   │   ├── analyze.cjs                           执行上游分析器并生成分析契约，分析器版本由 Python 批次写入
│   │   │   ├── attribution.cjs                       捕获规则实际命中的动作，在错误类别下保存事件引用并沿用整场等级
│   │   │   ├── bootstrap.cjs                         复用上游 Babel 变换，补齐 DOM 与样式加载环境；禁用 jiti 共享磁盘缓存以避免权限和并发写入故障
│   │   │   ├── pool.cjs                              单份和批量标注共用的 Node 入口，分发请求、管理超时、回收线程并按 RSS 软预算收缩
│   │   │   ├── pool_worker.cjs                       常驻分析线程：只初始化一次模块，每份日志独立分析，完成后回收临时对象
│   │   │   ├── references.cjs                        原始事件精确索引匹配，保留 actor 实例、重复和未匹配语义
│   │   │   ├── routing.cjs                           根据日志职业和副本选择模块，未知职业拒绝降级
│   │   │   ├── serialize.cjs                         消息、Map 和证据数据序列化，不执行网页组件
│   │   │   └── time.cjs                              标注统一使用战斗起点相对毫秒，事件、窗口和已声明证据时刻共用换算
│   │   ├── __init__.py                               ccg_fflogs_action_quality 包入口
│   │   ├── config.py                                 从配置和 .env 解析分析器、Node、超时、模型输入和并发上限，按批次确认分析器工作树和提交版本
│   │   ├── node_pool.py                              常驻 Node 宿主客户端：有界并行请求、按身份分发响应、超时取消与进程/管道回收
│   │   ├── runner.py                                 单份与批量标注共用 NodePool，复用检查和写入共用源文件与分析结果校验，原子保存合并 JSON
│   │   └── scan.py                                   标注索引预检与有界进程校验，未变化文件只查元数据，定期保存进度并支持取消后续扫描
│   └── tests/                                        标注配置、增量预检、输出校验、Node 客户端和运行时测试
├── packages/ccg-fflogs-convert/                      FFLogs 日志转换与训练缓存编译包
│   ├── pyproject.toml                                uv 工作区成员 ccg-fflogs-convert 的包配置，setuptools 将 ccg_fflogs_convert 映射到 src/
│   ├── src/                                          提取动作、构建场景上下文、驱动状态机回放并编译最终训练 cache
│   │   ├── cache/                                    compiled cache 子包：编译编排、加载与 shard 写入；路径选择位于共用数据层
│   │   │   ├── __init__.py                           转换缓存子包入口
│   │   │   ├── cache_compile.py                      按训练与验证配额复用或补编译缓存。转换前记录源文件身份，写入后复核有效性，单路直接执行，多路共享父进程的多队列引擎
│   │   │   ├── cache_config.py                       转换缓存配置依赖声明，收集实际移动/GCD、标签准入、状态机、当前职业、schema 和转换选项 map；训练窗口与本机并发不参与
│   │   │   ├── cache_load.py                         raw JSON 对应 compiled cache 的签名校验与加载，以及转换预检索引；索引绑定源文件、manifest、分片和正式配置契约，只读取最终 cache，不触发 raw 转换；支持由 replay session 注入共享 shard cache
│   │   │   ├── cache_writer.py                       将 history bank、样本引用和列式 PT 分片暂存于缓存目录，源文件身份复核后发布分片及清单
│   │   │   └── process_compile.py                    管理转换进程池与有界请求通道。父进程管理引擎队列并直接转发原生帧包，子进程负责解析、编码和写缓存
│   │   ├── config/                                   转换配置子包，复用 ccg_config.project 读取 YAML 和根目录 `.env`，校验 GCD 参数并提供共享常量
│   │   │   ├── __init__.py                           转换配置子包入口
│   │   │   ├── config.py                             读取 config/convert_fflogs/ 下的配置，校验 GCD、移动窗口和职业动作质量参数
│   │   │   └── constants.py                          共享常量与时间精度工具
│   │   ├── extraction/                               日志提取子包：动作与请求时刻提取、停手窗口检测和战斗载荷装帧
│   │   │   ├── __init__.py                           日志提取子包入口
│   │   │   ├── action_quality.py                     按原始事件索引将准入的评估建议关联到目标动作，拒绝身份、技能和时间错配
│   │   │   ├── downtime.py                           按本场全队玩家对敌方的施法事件推导 Boss 停手窗口；左界取最后 `cast`，右界取恢复段最早请求（优先配对 `begincast`，无有效配对时取 `cast`），不依赖伤害落地
│   │   │   ├── extraction.py                         FFLogs 事件提取、请求时刻解析、动作移动标注与 GCD 检测；硬读条请求取配对的 `begincast`，读条时长优先使用 `begincast.duration` 并结合技能表基础 GCD 校准，样本不足时回退间隔检测；无 begincast 的瞬发取 `cast`，首个硬读条按 schema 滑步窗口处理，读条来源与顺序校正量均保留供审计
│   │   │   ├── fight_payload.py                      战斗载荷装配：以最早请求为 0 同步平移动作与场景事实、保留 request/cast/effect 审计字段，并把 AoE 命中事件交给 scene builder 推导双目标辅助标记；不承载状态机目标倍率逻辑
│   │   │   ├── movement.py                           从玩家来源和目标坐标的贝塞尔连续速度曲线按阈值截取窗口；按实测 1 GCD 间隔合并，扣真实读条，再剔除短于 GCD 减滑步时间的片段
│   │   │   └── movement_curve.py                     转换模块内部的三次贝塞尔连续速度曲线与水平阈值交点；控制点限制相邻速度范围，避免负值与额外峰值
│   │   ├── scene/                                    scene window 子包：窗口构造、输入规范化与绝对时间查询
│   │   │   ├── __init__.py                           场景窗口子包入口
│   │   │   ├── scene_builders.py                     按 ccg_contracts.scene 构造窗口、规范化场景输入并生成 token。build_scene_context() 默认创建空场景。仅在实际命中多个目标时生成 target_count >= 2 的标记，按 2s 观测超时切段，在最后事件后保留 1.5s
│   │   │   └── scene_queries.py                      查询绝对时间场景窗口中的动作锚点与停手总时长
│   │   ├── source/                                   raw source 子包：raw JSON 只读解析与内存训练源读取
│   │   │   ├── __init__.py                           原始数据和内存训练源子包入口
│   │   │   ├── raw_source.py                         raw JSON 只读解析入口，从批次共享引擎创建完整历史队列，成功或失败均释放队列；独立调用也使用同一转换路径，结果在内存中交给 cache 编译
│   │   │   ├── source_helpers.py                     raw source 的技能特征、数值 kind 校验及独立真实执行指标读取
│   │   │   └── source_reader.py                      读取内存 training source，生成 schema、冻结模型状态与效果历史增量；批量校验当前状态并按分片读取，执行指标独立读取，scene 从完整 fight_scene_context 取得
│   │   ├── training/                                 训练样本子包：决策回放、样本编码与历史 bank 构建
│   │   │   ├── __init__.py                           训练样本子包入口
│   │   │   ├── history_bank.py                       完整历史 bank：校验技能、状态和执行统计前缀及增量游标，保存稳定逐行引用且不受模型读取窗口影响
│   │   │   ├── quality_supervision.py                compiled PT 编译时校验历史排名百分位与目录区间
│   │   │   ├── sample_builder.py                     把内存 training source 编码为最终 compiled cache 样本；历史只写完整 bank 的 end/length 引用，动作质量标签只存等级代码 1/2/3；编译侧按分片批量编码当前状态、固定动作监督与 scene，样本行互不重叠
│   │   │   └── training.py                           统一按日志请求时间执行 Rust 批量回放，合成场景字段和监督标签，逐帧校验新增历史和死亡边界。同场样本只读共享场景与已冻结的历史行
│   │   ├── __init__.py                               转换包入口，按需从对应子包加载配置、转换和缓存功能
│   │   └── pipeline.py                               报告→训练两级转换流水线；报告阶段从日志解析请求/读条，结合技能表与职业配置检测基础 GCD，再把整场时间线归一到最早请求为 0，训练阶段以 0 初始化后端并导出训练样本
│   └── tests/                                        与 src/ 对应的 pytest 测试和非状态字段回归基线
├── packages/ccg-fflogs-download/                     FFLogs 报告、事件下载和副本查询包
│   ├── pyproject.toml                                uv 工作区成员 ccg-fflogs-download 的包配置，setuptools 将 ccg_fflogs_download 映射到 src/
│   ├── src/                                          查询 FFLogs V2 API，解析并保存整场报告与事件，供离线分析及转换
│   │   ├── api/                                      FFLogs V2 API 访问
│   │   │   ├── __init__.py                           API 子包入口
│   │   │   └── client.py                             OAuth、按地区绑定 GraphQL 端点、事件分页、玩家解析、API 默认/指定分区与角色历史排名查询
│   │   ├── config/                                   下载常量、副本配置与输入校验
│   │   │   ├── __init__.py                           配置子包入口
│   │   │   ├── batch.py                              加载并校验批量下载的验证集比例配置
│   │   │   ├── constants.py                          请求指纹、事件上限和下载格式版本
│   │   │   ├── encounters.py                         加载并校验下载目标 YAML；副本代号或单战斗 Zone ID 解析
│   │   │   └── validation.py                         GraphQL 标量、排行指标和报告编号校验
│   │   ├── contracts/                                报告、战斗和事件格式契约
│   │   │   ├── __init__.py                           契约子包入口
│   │   │   ├── events.py                             嵌套技能适配、友好关系与事件完整性标记
│   │   │   ├── models.py                             FightInfo 和 ReportMeta 元数据容器
│   │   │   ├── rankings.py                           历史击杀记录、匿名筛选与 ranking 元数据契约，百分位分档复用 ccg_runtime.data.layout
│   │   │   └── report.py                             V2 报告适配、真实 fight ID 选择和训练索引包装
│   │   ├── download/                                 批量和单报告下载
│   │   │   ├── __init__.py                           下载子包入口
│   │   │   ├── batch.py                              解析批量目标，按百分位下载和同档补位，按职业、副本、地区、分区和排名条件核验本地配额
│   │   │   ├── sampling.py                           总量均分、API 默认/指定分区角色发现、匿名排除与历史记录去重；不负责文件下载
│   │   │   └── single.py                             下载单报告，提供单报告与批量共用的事件和伤害表读取逻辑
│   │   ├── io/                                       下载链接解析与文件名构造
│   │   │   ├── __init__.py                           I/O 子包入口
│   │   │   ├── filenames.py                          单场与批量文件名构造及路径字符隔离
│   │   │   └── urls.py                               FFLogs URL 的 report、fight 和 source 解析
│   │   └── __init__.py                               FFLogs 下载包入口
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
│   │   ├── common.py                                 加载 checkpoint 和缓存，直接调用转换包补编译。统一批量读取、精度与绘图布局，按 token 预算抽取逐层 hidden，各层共享角色和决策元数据
│   │   └── token_metadata.py                         每个决策记录一次动作索引、预测、威力、GCD 类型、职业状态和标签分数
│   └── tests/                                        分析流程、缓存补编译、职业标签、token 元数据和图表测试
├── packages/ccg-models-export/                       ONNX 模型导出、部署契约和运行时验收包
│   ├── pyproject.toml                                声明 ccg-runtime 等工作区依赖，将 ccg_models_export 映射到 src/，打包 manifest schema 和职业 profile
│   ├── src/                                          从 checkpoint 导出固定容量的纯 Tensor 策略，复用已有模型权重并输出宿主后处理前的 logits
│   │   ├── io/                                       ONNX 部署产物公共 I/O
│   │   │   ├── __init__.py                           产物处理子包入口
│   │   │   └── artifact_io.py                        文件/确定性 JSON SHA-256、原子 JSON、确定性 golden NPZ 和 PyTorch 导出报告归一化
│   │   ├── config/                                   ONNX 导出与 parity 的根目录 `.env` 配置
│   │   │   ├── __init__.py                           配置子包入口
│   │   │   └── config.py                             从模型配置和显式参数解析 checkpoint、部署目录、Provider、导出与 parity 参数
│   │   ├── contracts/                                固定容量、部署契约和职业 profile
│   │   │   ├── __init__.py                           契约子包入口
│   │   │   ├── contract.py                           固定 batch 与场景、历史和当前状态共享的 token 总容量、padding 和 golden 输入契约
│   │   │   ├── deployment_contract.py                从 checkpoint、模型结构和职业 profile 派生完整部署契约并校验 manifest
│   │   │   └── deployment_profile.py                 读取固化的职业 vocab 与 scene 容量语料统计证据
│   │   ├── export/                                   ONNX 导出执行层，文件按阶段平铺
│   │   │   ├── __init__.py                           导出执行子包入口
│   │   │   ├── api.py                                export_package 接收 OnnxExportConfig，依次执行环境检查、契约加载、图导出、运行时验收、文档生成和目录发布，统一清理临时文件
│   │   │   ├── checkpoint.py                         checkpoint 加载、部署 profile 读取和部署契约装配
│   │   │   ├── context.py                            各导出阶段之间传递的契约、ONNX 产物和运行时验收结果
│   │   │   ├── documents.py                          golden、容量报告、导出报告和 manifest 落盘与自校验
│   │   │   ├── environment.py                        导入 ONNX 依赖并检查精度、设备和 ORT provider
│   │   │   ├── graph.py                              ONNX 导出、metadata 盖章、checker/shape inference 和体量审计
│   │   │   ├── publish.py                            负责部署目录的首次发布、备份、替换和回滚，统一处理文件占用重试
│   │   │   └── runtime.py                            ORT 会话、运行时契约和 PyTorch/ORT 精度矩阵验收
│   │   ├── policy/                                   纯 Tensor ONNX policy adapter
│   │   │   ├── __init__.py                           policy 子包入口
│   │   │   └── policy.py                             复用因果 attention/FFN 和共享技能 embedding，输出宿主后处理前 raw_logits
│   │   ├── profiles/                                 首次语料分析后固化的职业部署画像目录
│   │   │   └── black_mage.json                       黑魔部署画像、技能 vocab 映射与 scene 容量统计证据
│   │   ├── release/                                  ONNX parity 证据与发布状态门禁
│   │   │   ├── __init__.py                           发布子包入口
│   │   │   ├── policy.py                             正式发布场景与动作预算策略
│   │   │   └── release.py                            校验部署清单与发布证据，登记 parity 并审计状态，允许 ORT 后端复用已核验的清单
│   │   ├── runtime/                                  ORT provider、精度、Tensor I/O 和矩阵验收
│   │   │   ├── __init__.py                           运行时子包入口
│   │   │   ├── ort_runtime.py                        ORT provider 与 session 策略
│   │   │   ├── precision.py                          复用 ccg_config.precision 的模型精度，映射 ORT 与 TensorProto 类型并定义一致性门槛
│   │   │   ├── runtime_targets.py                    按导出时的 ORT 版本生成 Python 和 .NET 部署目标
│   │   │   ├── tensor_runtime.py                     PyTorch/ORT 共用的 Tensor 执行与 BF16 golden 编码
│   │   │   └── validation.py                         动态长度与固定容量的 CPU/CUDA/ORT padding 矩阵验收
│   │   ├── __init__.py                               ONNX 模型导出包入口
│   │   └── manifest.schema.json                      ONNX 部署 manifest 的 JSON Schema
│   └── tests/                                        导出配置、部署契约、产物发布、纯 Tensor 策略与 ORT 运行时验证
├── packages/ccg-models-replay/                       状态机驱动的模型自回归回放包
│   ├── pyproject.toml                                uv 工作区成员 ccg-models-replay 依赖 ccg-models-export 的部署契约与 ORT 运行时，setuptools 将 ccg_models_replay 映射到 src/
│   ├── src/                                          PyTorch 与 ONNX Runtime 通过 PolicyBackend 共用输入、合法动作掩码、重复惩罚、采样和轨迹推进。并行轨迹各自持有可重置的 AutoregressiveReplaySession，共用进程内 Rust 多队列引擎和有界 ReplayCacheStore
│   │   ├── outputs/                                  回放结果输出模块目录
│   │   │   ├── __init__.py                           回放输出子包入口
│   │   │   └── markdown.py                           输出 backend、实际 Execution Provider、模型来源、PPG、性能指标及逐步动作/合法 Top-K，宿主控制动作 `ogcd_wait` 简写为 `-`；历史消融结果额外输出完整轨迹动作对照列
│   │   ├── __init__.py                               模型回放包入口
│   │   ├── backends.py                               PyTorch/ORT 共用 policy backend 契约；ORT 在创建 session 前严格校验部署包和已有发布证明，PT 与 ORT 共用一次固定容量补位，比较 raw logits、Top-3、宿主动作选择并统计延迟与内存峰值
│   │   ├── batch_replay.py                           多场景回放与历史消融入口 run_replays：单模型、共享引擎和有界缓存；每批先用同一引擎并行补编译，再按输入顺序输出结果
│   │   ├── config.py                                 回放配置加载，按 `.env` / CLI 选择 PyTorch checkpoint 或 ONNX 部署包；ORT 从 manifest 自动恢复职业和正式 history 容量，同时读取 scene、解码和时间轴参数；PyTorch 可显式覆盖分析精度，ORT 精度始终以 manifest 为准
│   │   ├── context.py                                从缓存恢复场景张量和场景事实，读取决策观测，按历史窗口对齐死亡标记并构建模型输入，支持从冻结快照重算历史消融
│   │   ├── parallel.py                               有界多队列调度：工作线程并行推进 Rust，调用线程合批模型输入；按场景、动作和死亡事件各自的轴补齐变长 mask，处理批次 KV 生命周期、任务顺序与失败唤醒；PPG、GRPO、普通回放及 parity 共用；支持批次准备、独立验收记录器和单轨迹推理失败隔离
│   │   ├── parity.py                                 共用 PT/ORT 模型和引擎，按部署契约校验正式验收的精度和容差。每条轨迹独立输出对齐报告，由调用线程串行登记发布证据
│   │   ├── ppg.py                                    木桩和验证副本共用回放循环及合法动作选择。木桩按 GCD 数终止，副本按战斗时长终止并按副本平均，失败计零
│   │   ├── replay.py                                 管理状态机队列与有界缓存，按源文件和清单身份复用读取器。普通回放和 GRPO 共用动作采样，历史消融从同一次决策观测保存快照
│   │   └── scheduler.py                              直接调度引擎队列和场景事实，按绝对时间处理动作占用、场景边界和无合法动作时的下一事件
│   └── tests/                                        回放配置、场景上下文、轨迹调度、历史消融、PPG 与 PT/ORT 一致性测试
├── packages/ccg-runtime/                             数据处理、训练、分析、导出和回放共享的运行工具
│   ├── pyproject.toml                                将 ccg_runtime 映射到 src/，声明工作区依赖与可选的 PyTorch 依赖
│   ├── src/
│   │   ├── __init__.py                               轻量包入口，不隐式导入可选依赖
│   │   ├── context/                                  上下文字段索引
│   │   │   ├── __init__.py                           上下文工具包入口
│   │   │   └── window.py                             缓存字段名到列索引的映射，校验并定位窗口的起始、结束与持续时间字段
│   │   ├── data/                                     数据文件与字段处理
│   │   │   ├── __init__.py                           数据工具包入口
│   │   │   ├── file_inventory.py                     持久化文件校验结果，未变化文件只检查元数据，索引损坏时自动重建
│   │   │   ├── json_io.py                            读取 Brotli 压缩的 JSON 数据，原子写入普通和压缩 JSON
│   │   │   ├── layout.py                             定位数据阶段与副本、百分位目录，查找压缩 JSON 并映射输出路径
│   │   │   └── numeric.py                            按调用方指定的过滤规则展开嵌套数值映射
│   │   ├── engine/                                   进程内 Rust 战斗引擎接口
│   │   │   ├── __init__.py                           引擎适配包入口
│   │   │   ├── backend.py                            InProcessEngine 共享职业规则，InProcessBackend 持有队列句柄，replay_policy_sequence 处理本地与跨进程的批量请求和帧包解码
│   │   │   └── types.py                              状态机的不可变返回类型和外部事件回执的历史标记
│   │   ├── pytorch/                                  PyTorch 依赖、执行与序列化
│   │   │   ├── __init__.py                           轻量包入口，不提前加载 PyTorch
│   │   │   ├── dependencies.py                       延迟导入 PyTorch 并报告缺失依赖
│   │   │   ├── execution.py                          将批次中的张量移到目标设备，按计算精度创建 autocast 上下文
│   │   │   └── serialization.py                      通过 weights_only 和路径类型允许列表读取 checkpoint 与缓存，支持按需读取元数据和保存前将路径转为字符串
│   │   └── scene/                                    参考场景选择与状态调度
│   │       ├── __init__.py                           场景工具包入口
│   │       ├── source.py                             只读校验已有编译缓存，优先从 90-100 百分位区间选择分析与回放的参考场景
│   │       └── state.py                              按时间排列场景事件，实时同步与批量回放共用事件和起始状态，按冻结时间合成状态字段
│   └── tests/                                        按 data、engine、pytorch 和 scene 分类的运行工具测试
├── packages/ccg-tensorboard/                         BC 与 GRPO 共用的 TensorBoard 服务
│   ├── pyproject.toml                                uv 工作区成员 ccg-tensorboard 的包配置，setuptools 将 ccg_tensorboard 映射到 src/
│   ├── src/
│   │   ├── __init__.py                               ccg_tensorboard 包入口
│   │   └── server.py                                 按 BC 或 GRPO 配置启动 TensorBoard，检查事件目录和就绪状态。托管进程通过管道感知训练入口退出并回收服务
│   └── tests/                                        服务配置、就绪检查和进程回收测试
├── ffxiv_ccg.sh                                      Bash 入口，定位项目环境并将交互菜单和 --action 命令交给 ccg_cli
├── main.py                                           命令行入口，提供 `validate`、`list-skills`、`list-actions`、`smoke` 等最小手动验证命令；`list-actions` 和 `smoke` 共用原生多队列接口，`--queues` 可并发运行多个独立自检
└── setup.sh                                          Linux 环境准备入口，检查 Python 开发头文件，用 uv 同步 `.venv` 并重建 Rust release 扩展，安装本地 Node 与锁定依赖，输出 CUDA 和 ORT provider 信息，保留 `.env`
```

## 回放评估与调度

训练的 `val_ppg` 仍从所选验证 source 的首个样本初始时刻运行到最后一个 Boss 可选中窗口结束；`context_capacity` 只限制模型输入，不截断战斗；回放记录保留完整历史以重建场景变化时的窗口边界。`none_ppg` 则按配置的 GCD 数运行。转换 CLI 和训练、验证缓存补编译共用调度。每批共享一个引擎，`CONVERT_FFLOGS_WORKERS` 或 `--workers` 限制并发量。单路在本进程执行，多路由子进程编译并共用父进程的引擎队列。已有有效缓存时跳过引擎初始化。验证 PPG、GRPO、普通回放、历史消融和 ONNX 验收共用有界回放调度；模型推理由调用线程执行，PyTorch 可合批，固定 batch=1 的 ONNX 部署契约保持不变。

## 批量入口与资源归属

单条兼容入口已移除：`InProcessBackend` 必须接收已有引擎，`AutoregressiveReplaySession` 必须接收共享引擎和模型后端，`AutoregressiveReplay` 必须接收已有会话。队列/会话只关闭自身资源，不关闭宿主引擎。业务入口统一调用 `ccg_models_replay.batch_replay.run_replays`、`ccg_models_replay.parity.run_rollout_parities` 或 `ccg_fflogs_convert.cache.cache_compile.precompile_raw_training_caches`；单条任务也以单元素序列提交。

## 回放与 parity 报告

回放与 parity 报告的动作、逐决策差异和 PPG 按轨迹记录；`backend_metrics`、`reference_metrics` 与 `compared_metrics` 则是生成报告时共享后端的累计快照（`scope=backend_lifetime`）。调用数和最大延迟覆盖后端生命周期，延迟分位数只取最近 4096 次；内存为进程工作集与 PyTorch 设备分配峰值，不能当作单条轨迹的独立用量。
