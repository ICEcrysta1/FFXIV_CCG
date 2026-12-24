# tests

路径相对仓库根目录。返回[项目目录](./index.md)。

本文件记录 `packages/` 下各包的测试、`packages/ccg-fixtures/` 提供的跨包测试夹具、根目录的回归测试、pytest 配置和测试产物。Rust 测试消费真实 C# 生成的 JSON 基线，不包含或调用 C#；临时差分探针仅放在忽略目录 `.tmp/rust-migration/`。

## 目录与覆盖职责

```text
FFXIV_CCG/
├── packages/
│   ├── ccg-cli/tests/
│   │   ├── menu_test.py                              菜单分发、checkpoint 选择、交互续训确认、TensorBoard 启停和 Bash 入口帮助
│   │   ├── annotate_test.py                          标注命令的清单预检、增量跳过、强制重跑、并发限制、缺省模型变体和中断处理
│   │   ├── convert_test.py                           转换命令的输入路径与选项、默认训练配额、并发上限和空编译结果处理
│   │   ├── download_test.py                          下载命令帮助、参数校验与分发、认证和中断后的客户端回收
│   │   ├── export_test.py                            ONNX 导图参数、checkpoint 转发、批量回放、双场景验收与发布状态及退出码
│   │   ├── grpo_test.py                              后训练命令的场景配额、参数覆盖和起始 checkpoint 转发
│   │   ├── replay_test.py                            回放命令的历史消融、多场景报告隔离及 PT/ORT 一致性参数
│   │   └── training_test.py                          BC 与续训命令帮助、配置覆盖、数据配额和设备参数
│   ├── ccg-config/tests/                             文件读写和项目环境测试
│   │   ├── json_br_test.py                           Brotli 数据集往返、字节前缀、扩展名与写入失败保护
│   │   ├── json_test.py                              普通 JSON 读写、UTF-8 换行和写入失败保护
│   │   ├── project_test.py                           根目录 .env、职业与模型变体的显式空值校验、并发数解析
│   │   └── yaml_test.py                              YAML 空文档归一化与非映射类型拒绝
│   ├── ccg-contracts/tests/                          共享配置与数据契约测试
│   │   ├── action_space_test.py                      固定动作顺序、词表行和 GCD 类型
│   │   ├── context_fields_test.py                    模型输入字段、类型与逻辑维度
│   │   ├── data_spec_test.py                         输入规格恢复、动作映射和维度差异
│   │   ├── game_test.py                              黑魔技能字段一致性及显式耗蓝、DoT、Buff、充能配置回归
│   │   ├── optimizer_test.py                         Muon 动量与 Newton-Schulz 迭代次数边界
│   │   ├── policy_actions_test.py                    职业技能和策略动作的价值读取
│   │   ├── policy_test.py                            策略清单合并、模型参数与保存的残差字段校验、职业与变体选择、设备、checkpoint、缓存和 GRPO 路径解析
│   │   ├── repetition_test.py                        重复动作惩罚模式、技能列表与惩罚值校验
│   │   ├── schema_test.py                            场景时间列与状态特征布局
│   │   ├── skill_vocab_test.py                       词表编号、元数据与完整映射比较
│   │   └── tensorboard_test.py                       TensorBoard 开关、日志与诊断间隔、采样数量限制校验
│   ├── ccg-data/tests/                               训练数据与输入编码测试
│   │   ├── cache/
│   │   │   ├── compiled_cache_test.py                缓存身份、签名、清单损坏、历史数据及分片读取
│   │   │   ├── prepared_sources_test.py              训练和验证缓存的只读选择、补位与配额校验
│   │   │   ├── scene_source_test.py                  参考场景选择、百分位顺序、无效清单和损坏分片的回退
│   │   │   └── source_selection_test.py              副本分配、百分位区间均衡、验证集隔离与候选排序
│   │   ├── encoding/
│   │   │   ├── context_encoding_test.py              绝对状态、时间重锚、场景裁剪与 FP32 精度
│   │   │   ├── history_window_test.py                历史重置、场景和死亡事件的共享预算
│   │   │   ├── normalization_test.py                 归一化共享尺度的 YAML 默认值与 FP32 正规数范围
│   │   │   ├── normalizer_test.py                    时间、威力、资源、技能与状态的归一化上限
│   │   │   └── state_features_test.py                状态特征读取、顺序校验与冻结技能表组装
│   │   ├── collator_test.py                          密集窗口与单决策输入对齐、裁剪保护、填充和跨片 MTP 标签
│   │   ├── dataset_test.py                           分片读取、缓存复用、密集窗口切分边界，验证 MTP 标签跨片保留等待动作并在死亡或战斗结束时截断
│   │   ├── oversampling_test.py                      职业动作模式、序列边界与样本权重
│   │   └── sampler_test.py                           分片采样、窗口合批、续训洗牌顺序、按决策过采样和加载器集成
│   ├── ccg-fflogs-action-quality/tests/              离线标注的 Python 和 Node 测试，与包内 src/ 的目录和模块对应
│   │   ├── runtime/
│   │   │   ├── extract/
│   │   │   │   ├── black_mage_test.cjs               黑魔窗口、资源错误和循环时间
│   │   │   │   └── machinist_test.cjs                机工量谱和循环引用处理
│   │   │   ├── attribution_test.cjs                  命中动作归因和整场错误等级
│   │   │   ├── references_test.cjs                   packetID、实例、未知目标和重复事件匹配
│   │   │   ├── routing_test.cjs                      按职业和副本选择分析模块
│   │   │   ├── serialize_test.cjs                    消息参数、Map 和严重程度序列化
│   │   │   └── time_test.cjs                         战斗时间原点、预读负值和持续时间
│   │   ├── annotation_test.py                        默认数据目录、标注结果、原始数据保留、失败保护、复用校验及 Node 分析测试
│   │   ├── config_test.py                            分析器工作树与版本、桥接配置、并发和内存预算
│   │   ├── inventory_test.py                         标注索引预检、进度保存和扫描恢复
│   │   └── node_pool_test.py                         并发预算、Node 客户端复用、超时、取消与资源回收
│   ├── ccg-fflogs-convert/tests/                     FFLogs 转换测试，按包内 src/ 的目录和模块名组织 *_test.py
│   │   ├── cache/
│   │   │   ├── compiler_test.py                      训练与验证配额联合编译、失败补位、缓存签名与复用、共享引擎和串并行编译一致性
│   │   │   ├── config_dependencies_test.py           转换配置依赖的增删、字段顺序及无关配置排除
│   │   │   ├── inventory_test.py                     转换预检索引复用，以及源文件、清单和分片变化后的重新校验
│   │   │   └── process_pool_test.py                  编译子进程与父进程共享引擎的请求通道、异常传递和资源回收
│   │   ├── extraction/
│   │   │   ├── action_quality_test.py                评估标签准入、原始事件精确匹配和 PT 监督字段
│   │   │   ├── downtime_test.py                      按全队施法推导停手窗口，区分玩家死亡与副本停手
│   │   │   ├── actions_test.py                       技能和药品提取、读条请求时刻还原、加速排除及 GCD 校准
│   │   │   ├── fight_payload_test.py                 全场时间归零、场景装配、死亡、普通复活与 LB3 复活识别
│   │   │   ├── movement_curve_test.py                贝塞尔速度曲线的非负性和峰值边界
│   │   │   └── movement_test.py                      二维速度、阈值交点、按 GCD 合并窗口、读条扣除和最短时长
│   │   ├── scene/
│   │   │   └── builders_test.py                      团辅窗口合并和多目标命中窗口标记
│   │   ├── source/
│   │   │   ├── ranking_test.py                       排名百分位与目录的一致性及缺失排名处理
│   │   │   ├── raw_file_test.py                      Brotli 日志读取、完整历史保留和共享引擎队列释放
│   │   │   └── reader_test.py                        历史增量复制与借用、仅读取历史长度的行为
│   │   ├── training/
│   │   │   ├── history_bank_test.py                  增量前缀与完整观测逐行对照、历史行共享与后续引擎观测隔离
│   │   │   ├── sample_builder_test.py                死亡标记、变长场景、跨分片批量编码与列损坏校验
│   │   │   └── replay_samples_test.py                动作排队、策略等待、死亡重置、场景同步、停手边界和标签泄漏检测
│   │   ├── config_test.py                            职业配置、GCD 探针与移动阈值
│   │   └── pipeline_test.py                          转换时保留完整战斗与长停手区间，依据真实施法时长标注移动
│   ├── ccg-fflogs-download/tests/                    FFLogs 下载测试，目录和 *_test.py 文件名对应包内 src/
│   │   ├── config_test.py                            下载目标、单战斗 Zone、M12s 上下场和验证集比例
│   │   ├── conftest.py                              analysis_meta 夹具，共用报告、玩家、宠物和敌人实例元数据
│   │   ├── api/
│   │   │   └── client_test.py                       GraphQL 参数校验、分区与地区路由、事件完整分页、历史排名查询和 HTTP 会话回收
│   │   ├── contracts/
│   │   │   ├── events_test.py                       技能字段结构、外部增益与目标可选中状态
│   │   │   ├── rankings_test.py                     百分位分档和历史排名记录
│   │   │   └── report_test.py                       报告元数据、地区、玩家归属及训练字段兼容性
│   │   ├── download/
│   │   │   ├── batch_test.py                        分档保存、同档补位、下载条件与本地配额核验
│   │   │   ├── sampling_test.py                     十档配额、历史记录发现、匿名排除和记录去重
│   │   │   └── single_test.py                       单场战斗选择、事件完整性和无效输出拒绝
│   │   └── io/
│   │       ├── filenames_test.py                    下载文件名构造及路径字符隔离
│   │       └── urls_test.py                         FFLogs 报告 URL 解析
│   ├── ccg-fight-engine/tests/                      核心集成测试，目录与 src/ 对应，JSON 基线与读取它的测试同目录
│   │   ├── mod.rs                                   Cargo 的 lib_test 入口，只声明模块和重导出
│   │   ├── lib_test.rs                              从包清单目录定位仓库根目录，逐字段比较基线
│   │   ├── contracts_test.rs                        职业注册、计时器和到期回调
│   │   ├── job_contracts.json                       职业契约基线
│   │   ├── config/
│   │   │   ├── mod.rs                               声明配置测试模块
│   │   │   ├── project_test.rs                      读取 foundation.json，验证配置装配和技能查询
│   │   │   ├── foundation.json                      配置和战斗状态共用基线
│   │   │   ├── yaml_test.rs                         YAML 标量、别名和多文档解析
│   │   │   └── yaml.json                            YAML 解析基线
│   │   ├── engine/
│   │   │   ├── mod.rs                               声明核心模拟器、队列和回放测试模块
│   │   │   ├── simulator_test.rs                    构造模拟职业、引擎规则和初始状态，验证动作与快照
│   │   │   ├── engine.json                          模拟器基线
│   │   │   ├── sessions_test.rs                     队列隔离、同戳增量观测、空增量、游标回读、重置、关闭与并发执行
│   │   │   ├── replay_test.rs                       顺序回放、随机回放和缓存快照隔离
│   │   │   ├── replays.json                         回放基线
│   │   │   └── rules_test.rs                        仅由职业包加载，注册职业并执行回放，复用核心 tests/lib_test.rs 比较基线
│   │   ├── outputs/
│   │   │   ├── mod.rs                               声明输出测试模块
│   │   │   ├── context_test.rs                      观测缓存、上下文快照及旧基线字段投影
│   │   │   ├── observations.json                    观测和模型输入基线
│   │   │   └── format_test.rs                       输出布局、场景和数值精度
│   │   ├── policy/
│   │   │   ├── mod.rs                               声明策略测试模块
│   │   │   ├── session_test.rs                      构造策略注册表与会话摘要，验证等待和历史增量
│   │   │   ├── policy_sessions.json                 策略和队列测试共用基线
│   │   │   └── replay_test.rs                       批量回放的外部事件、等待顺序及恢复快照后的首次增量校验
│   │   ├── state/
│   │   │   ├── mod.rs                               声明状态测试模块
│   │   │   ├── combat_test.rs                       战斗状态截止时刻和克隆隔离
│   │   │   ├── resources_test.rs                    资源类型、限值、快照和消耗
│   │   │   ├── resources.json                       职业资源基线
│   │   │   └── skills_test.rs                       技能状态注册、充能恢复及快照隔离
│   │   └── system/
│   │       ├── mod.rs                               声明公共规则和时间线测试模块
│   │       ├── rules_test.rs                        公共动作校验、冷却、外部事件与死亡复活
│   │       ├── shared_system.json                   公共规则基线
│   │       ├── timeline_test.rs                     事件顺序、取消、同刻刷新和到期结算
│   │       └── system.json                          时间线基线
│   ├── ccg-fight-engine-black-mage/tests/
│   │   ├── lib_test.rs                              通过 #[path] 加载核心 tests/engine/rules_test.rs 验证黑魔回放
│   │   └── jobs_black_mage.json                     黑魔回放基线
│   ├── ccg-fight-engine-machinist/tests/
│   │   ├── lib_test.rs                              通过 #[path] 加载核心 tests/engine/rules_test.rs 验证机工回放
│   │   └── jobs_machinist.json                      机工回放基线
│   ├── ccg-fight-engine-python/src/packet.rs        私有编码单测，覆盖整数位宽、IEEE 浮点及可变容器不复用
│   ├── ccg-fixtures/                                 跨包测试夹具，作为 uv 开发依赖安装
│   │   ├── pyproject.toml                            将 ccg_fixtures 映射到 src/，声明测试夹具依赖
│   │   └── src/
│   │       ├── __init__.py                           夹具包入口
│   │       ├── action_quality.py                     标注命令和标注包共用的原始报告、桥接配置及 Node 进程模拟与清理
│   │       ├── grpo.py                               GRPO 决策、输入契约和微型策略模型
│   │       ├── model.py                              微型因果模型、输入契约、批次和权重
│   │       ├── onnx_export.py                        导出、回放和模型分析共用的真实 checkpoint 路径、契约检查、小模型与部署配置构造
│   │       ├── replay_baseline.py                    采集引擎输出、转换与回放的非状态输入基线，拒绝覆盖已有文件
│   │       ├── scene.py                              场景窗口与历史上下文构造、历史向量取值和原生扩展可用性检查
│   │       ├── scene_cache.py                        转换与回放测试共用的场景缓存、最小样本和分片
│   │       └── training_cache.py                     跨包共用的战斗样本、训练数据集和缓存
│   ├── ccg-kernels/tests/                            算子、精度与设备执行测试
│   │   ├── attention/
│   │   │   ├── attention_masks_test.py               非法 token 长度校验
│   │   │   └── grouped_attention_test.py             MQA/GQA 投影、分组 SDPA、掩码、梯度和 trace
│   │   ├── attnres/
│   │   │   └── attention_residual_test.py            Full AttnRes 初始化和深度聚合梯度
│   │   ├── causal/
│   │   │   └── encoder_test.py                       因果层、紧凑输入、变长注意力与等价梯度
│   │   ├── cuda_graph/
│   │   │   ├── training_test.py                      单点与密集读出、变长、尾批和权重更新后的 CUDA 图重放及回退
│   │   │   └── warmup_test.py                        预热成功或失败均保持随机状态、权重及梯度
│   │   ├── kv_cache/
│   │   │   └── prefix_test.py                        缓存追加、当前状态变化、上下文重建、残差与分组注意力、训练模式和参数稳定性
│   │   ├── losses/
│   │   │   ├── action_quality_test.py                多标签降权、缺失排名与设备端计算
│   │   │   ├── grpo_test.py                          贪心基线与低方差组的优势缩放
│   │   │   ├── primary_test.py                       FP32 交叉熵与梯度
│   │   │   └── value_preference_test.py              价值排序的合法动作边界与缺失字段
│   │   ├── master_weights/
│   │   │   └── optimizer_test.py                     BF16 小更新累积、梯度生命周期与主权重恢复
│   │   ├── mhc/
│   │   │   └── residual_mix_test.py                  多路残差、Sinkhorn、CUDA 首层和非对齐投影梯度、重算与 KV 一致性
│   │   ├── mtp/
│   │   │   └── prediction_test.py                    密集预测与独立因果前缀对照、历史 K/V 读取、未来标签隔离、分级权重与梯度
│   │   ├── muon/
│   │   │   └── optimizer_test.py                     Muon 和 AdamW 分组、批量 CUDA 更新与原生实现对照、优化器状态及 BC 集成
│   │   ├── normalization/
│   │   │   ├── qk_test.py                            逐头 RMSNorm 与极小输入的数值和梯度
│   │   │   └── state_test.py                         有符号差分、缺失前驱与字段重置
│   │   ├── onnx/
│   │   │   └── tensors_test.py                       ORT 张量绑定、布尔张量的 NumPy 转换及其他类型的 DLPack 传输
│   │   ├── packing/
│   │   │   └── sequence_test.py                      逻辑位置编号与按样本跳过补齐项
│   │   ├── preln/
│   │   │   └── transformer_test.py                   RMSNorm 的 epsilon 和无仿射参数约束，阻止 LayerNorm 融合路径
│   │   ├── pytorch/
│   │   │   ├── execution_test.py                     批次设备迁移和 autocast 精度
│   │   │   ├── precision_test.py                     缓存及索引类型映射和非法配置拒绝
│   │   │   └── serialization_test.py                 不安全反序列化拒绝、跨平台路径及元数据读取
│   │   ├── relu/
│   │   │   └── activation_test.py                    非门控前馈网络与原生实现的初始化、输出和梯度对照
│   │   ├── rope/
│   │   │   └── position_encoding_test.py             旋转公式、位置编号和多设备精度
│   │   ├── sampling/
│   │   │   └── top_p_test.py                         单行和批量截断、已采样动作保留与梯度
│   │   └── swiglu/
│   │       └── activation_test.py                    门控、合并投影、非对齐宽度的融合反向、重算和参数预算
│   ├── ccg-models/tests/
│   │   ├── checkpoint_test.py                        拒绝缺少输入契约的模型权重
│   │   ├── input_contract_test.py                    输入与归一化契约的序列化、恢复、残差结构和字段漂移校验
│   │   ├── input_encoder_test.py                     状态和技能交错、死亡标记、容量、FP32 归一化、梯度和初始化随机状态
│   │   ├── model_test.py                             因果执行、注意力与 trace、独立动作头、FP32 softcap、低精度权重恢复
│   │   └── repetition_test.py                        密集窗口逐决策重复惩罚、等待动作、缓存失效与梯度
│   ├── ccg-models-analysis/tests/                    模型分析测试
│   │   ├── job_labels/
│   │   │   └── black_mage_test.py                    黑魔 AF/UI 状态和 MP 标签
│   │   ├── outputs/
│   │   │   ├── attention_test.py                     token 计数、历史分组和注意力矩阵双轴去除 padding
│   │   │   ├── hidden_statistics_test.py             隐藏层统计和多种分析图的 PNG 输出
│   │   │   ├── history_embedding_test.py             历史向量与有效位置筛选
│   │   │   ├── loss_landscape_test.py                损失曲面计算和输出
│   │   │   ├── pca_layers_test.py                    各层 PCA 主轴
│   │   │   └── skill_embedding_test.py               技能标签拒绝空数据集
│   │   ├── analysis_test.py                          统一命令行、注意力文件及分析元数据
│   │   ├── context_test.py                           分析场景选择、缺失缓存补编译、checkpoint 恢复与设备精度
│   │   ├── features_test.py                          技能名、PCA 投影、逐层特征及跨批次 token 预算
│   │   ├── plotting_test.py                          图表网格和空白区域处理
│   │   ├── conftest.py                               分析 schema、绘图上下文和历史编码夹具
│   │   └── token_metadata_test.py                    决策标签、原始绝对状态与历史图所用技能身份
│   ├── ccg-models-export/tests/                      ONNX 导出测试
│   │   ├── config_test.py                            导出与回放验收环境变量、部署路径、动作预算和精度容差
│   │   ├── contracts/
│   │   │   ├── capacity_test.py                      固定容量、字段顺序变化下的动态切片及各 dtype 的零填充
│   │   │   ├── deployment_contract_test.py           manifest schema、输入与模型结构、词表签名、死亡事件和浮点输出范围
│   │   │   └── deployment_profile_test.py            职业标识与部署 profile 路径
│   │   ├── export/
│   │   │   ├── api_test.py                           小模型导出、checker、PT/ORT 对比、低精度 CUDA 和失败保护。设置 RUN_REAL_ONNX_EXPORT=1 可验证真实 BF16 checkpoint 导出及 ORT 验收
│   │   │   ├── checkpoint_test.py                    保存的词表和模型参数、历史重置容量及旧契约拒绝
│   │   │   ├── environment_test.py                   低精度导出的设备与 Provider 限制
│   │   │   ├── graph_test.py                         低精度导出保留 FP32 输入值和权重
│   │   │   └── publish_test.py                       Windows 暂时拒绝访问时重试目录发布
│   │   ├── io/
│   │   │   ├── artifacts_test.py                     golden NPZ 字节确定性和 PyTorch 报告合并
│   │   │   └── golden_test.py                        BF16 位模式与部署验收样本的 NPZ 字节可复现性
│   │   ├── policy/
│   │   │   └── onnx_policy_test.py                   纯 Tensor 策略、逐层 padding 矩阵、raw logits、trace 和 torch.export 图捕获
│   │   └── runtime/
│   │       └── validation_test.py                    真实 BF16 checkpoint 的职业 profile、词表、容量和 CUDA padding 矩阵
│   ├── ccg-models-replay/tests/                      自回归回放测试
│   │   ├── outputs/
│   │   │   └── markdown_test.py                      回放报告中的技能名、执行后端和历史消融对照
│   │   ├── backends_test.py                          后端精度、性能统计、PT/ORT logits 对比及两端在 CPU、CUDA 上复用固定输入
│   │   ├── batch_replay_test.py                      冷缓存并行补编译、历史消融和 GRPO 并发采样一致性
│   │   ├── cache_test.py                             场景缓存补编译、动作与词表变更、读取器淘汰后同名分片的替换
│   │   ├── config_test.py                            .env 加载与覆盖、checkpoint 和 ONNX manifest 路由、模式及上限校验
│   │   ├── conftest.py                               环境隔离、最小 checkpoint 与场景、数据集、策略及共享引擎跟踪夹具
│   │   ├── context_test.py                           场景模板、窗口同步、增量与完整观测跨历史重置的输入一致性及非状态字段的冻结基线比对
│   │   ├── parallel_test.py                          多队列顺序和容量、变长 mask、故障唤醒、共享引擎与真实模型串并行合批等价性
│   │   ├── parity_test.py                            PT/ORT 逐决策验收、失败轨迹审计、容差校验和多场景报告登记
│   │   ├── pps_test.py                               模拟时长、逐场 PPS、直接与 DoT 威力累计、当前状态 GCD 恢复和固定动作顺序校验
│   │   ├── replay_test.py                            解码、KV cache、历史消融、事件推进和共享会话生命周期
│   │   ├── scheduler_test.py                         绝对时间推进、场景边界同步、读条及 GCD 与 oGCD 调度
│   │   └── state_refactor_non_state_baseline.json.br 重构前的引擎输出、历史数据和模型非状态输入及对应源码哈希
│   ├── ccg-runtime/tests/                            共享运行工具测试
│   │   ├── data/                                     数据文件与目录测试
│   │   │   ├── file_inventory_test.py                持久校验复用、依赖变化、索引损坏回退和增量校验
│   │   │   └── layout_test.py                        数据阶段路径映射、文件发现和百分位区间校验
│   │   ├── engine/                                   进程内引擎接口测试
│   │   │   └── backend_test.py                       动作校验、读条覆盖、全量与增量观测一致性、批量回放包隔离、多线程共享引擎和队列生命周期
│   │   ├── onnx/                                     ONNX Runtime 推理接口测试
│   │   │   └── session_test.py                       执行提供程序选择、回退限制、TF32 配置及会话启动错误
│   │   └── scene/                                    场景事实与状态调度测试
│   │       └── state_test.py                         场景事实流端点、分段时间、特征键重排、原始时间精度和非法时间拒绝
│   ├── ccg-tensorboard/tests/
│   │   ├── labels_test.py                            动作标识、未知字段和任意层号的显示标签
│   │   ├── monitor_test.py                           事件、计算图追踪、中文标签、投影和验证图表
│   │   ├── writer_test.py                            事件目录、依赖加载、标量写入与关闭
│   │   └── server_test.py                            进程生命周期、监控配置和浏览器启动
│   └── ccg-training/tests/
│       ├── bc/
│       │   ├── checkpoint_test.py                    续训监督方式校验、策略与 MTP 权重分离、优化器、数据配额、指标和随机状态恢复
│       │   ├── config_test.py                        BC 参数、MTP 默认值和校验、动作质量权重、优化器与 GRPO 隔离、训练精度、验证配额和 PPS 配置
│       │   ├── dataloaders_test.py                   缓存装配、训练和验证 MTP 标签、采样和职业动作价值校验
│       │   ├── epochs_test.py                        样本加权、梯度监控、训练与验证的 GCD、oGCD、MTP 各级准确率及续训时的 MTP 权重和原始损失
│       │   ├── loss_test.py                          动作质量和价值偏好损失组合
│       │   └── trainer_test.py                       训练与续训编排、MTP 权重调度端点、监控清理和 PPS 评估
│       ├── grpo/
│       │   ├── checkpoint_test.py                    输入词表与模型变体、CPU 快照与磁盘回滚、FP32 主权重、优化器和调度器恢复
│       │   ├── config_test.py                        GRPO 参数、共享训练文件上限、采样温度与时长校验
│       │   ├── rollout_test.py                       采样决策的 CPU 副本可供训练前向使用
│       │   ├── storage_test.py                       轨迹持久化与流式读取、输入契约、死亡边界、窗口元数据和动作顺序
│       │   ├── trainer_test.py                       热启动输出目录、独立优化器、回放会话与监控资源回收
│       │   └── update_test.py                        变长决策合批、策略损失与梯度、KL、样本加权和监控
│       ├── diagnostics_test.py                       显存、耗时与批次诊断
│       └── metrics_test.py                           设备端累积、集中读取和计算图释放
├── .tmp/pytest_cache/                                根目录与工作区包共用的 pytest 缓存目录
├── .coverage                                         coverage 本地产物文件，属于测试副产物，不参与项目实现
├── conftest.py                                       pytest 公共引导、独立临时目录、默认职业与模型变体，以及黑魔 cs_backend 与 cs_skill_book 共享夹具
├── main_test.py                                      根目录 CLI 回归测试，锁定共享引擎与绝对时间自检命令
├── pyproject_test.py                                 检查基础模块按需加载和依赖方向，验证算子与文件读写两组 Ruff 规则独立生效，补查动态导入和直接文件操作
├── pytest.ini                                        指定根目录测试文件、各包测试目录及缓存目录，采用 importlib 区分同名测试模块
└── setup_test.py                                     验证 uv 锁定同步、解释器复用、Python 开发头文件检查与 Node 运行时恢复
```
