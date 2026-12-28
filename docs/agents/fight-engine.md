# 状态机

路径相对仓库根目录。返回[项目目录](./index.md)。

本文件记录 `packages/` 下Rust 决策时钟和四个状态机包的目录和运行边界。Python 适配器见[命令行与工具](./tools.md)，测试工程见[tests](./tests.md)，模型输入与缓存契约见[公共](./common.md)。

## 目录与职责

### Rust 状态机

仓库根目录的 `Cargo.toml` 将决策时钟、核心、两个职业库和 PyO3 扩展列为同一工作区的五个平级成员，共用根目录的 `Cargo.lock` 和 `target/`。核心包名为 `fight-engine`，Rust 导入名为 `fight_engine`，使用 Rust 2024 edition。两个职业库分别依赖核心，核心不依赖职业库。Python 通过 `ccg-fight-engine-python` 的 PyO3 扩展接入 Rust。旧 C# 工程已移除，冻结 JSON 基线保留来源记录。核心、黑魔和机工库源码及其编译代码部分适用根目录 `LICENSE-FightEngine-Linking-Exception` 的 `1.1` 版附加许可，Python 绑定不自动适用，具体边界以许可正文为准。

```text
packages/ccg-gcd-ogcd/
├── Cargo.toml                                       GCD 和 oGCD 窗口与调度库，使用工作区 serde 保存快照
├── src/
│   ├── lib.rs                                       导出动作窗口、生死事件、死亡标记和决策时钟
│   ├── life.rs                                      校验生死转换与同刻事件顺序，按游标返回新增死亡标记
│   ├── timing.rs                                    统一决策时钟、窗口起止、插入余量、空闲推进和 GCD 请求对齐
│   └── window.rs                                    ActionWindow 持有生死状态和死亡记录，统一处理读条、GCD、排队、插入上限和动作阶段
└── tests/
    ├── timing_test.rs                               决策延迟、窗口边界与读条锁回归
    └── window_test.rs                               队列占用、插入上限、读条和死亡重置

packages/ccg-fight-engine/
├── Cargo.toml                                       核心库 fight-engine 的包元数据、依赖和 lib_test 集成测试目标
├── LICENSE                                          指向根目录 GPL 正文的相对符号链接
├── LICENSE-FightEngine-Linking-Exception            指向根目录链接例外正文的相对符号链接
├── src/
│   ├── lib.rs                                       核心库模块入口
│   ├── config/
│   │   ├── mod.rs                                   声明配置子模块，导出配置类型
│   │   ├── project.rs                               配置装配、通用定义、技能索引、策略配置与输出 schema
│   │   └── yaml.rs                                  保留标量样式和锚点引用的单文档 YAML 读取
│   ├── contracts.rs                                 职业接口、惰性注册、职业状态装配与死亡清理、计时回调与资源投影
│   ├── engine/
│   │   ├── mod.rs                                   声明引擎子模块，导出规则和动作请求
│   │   ├── rules.rs                                 装配职业和资源规则，向共用窗口提供充能、速度和技能数据，结算效果与历史
│   │   ├── simulator.rs                             统一提交日志和在线动作，派发窗口事件，管理外部事实与快照
│   │   ├── sessions.rs                              共享引擎、容量、独立队列锁、重置关闭、队列增量游标和原子观测回执
│   │   └── replay.rs                                绝对动作序列、SplitMix64 固定种子随机回放与完整快照缓存
│   ├── outputs/
│   │   ├── mod.rs                                   声明输出子模块，导出上下文、格式和 token 接口
│   │   ├── context.rs                               状态上下文、冻结历史、canonical 装配及按 Arc 身份复用缓存
│   │   ├── tokens.rs                                动态 schema 的状态与技能 token
│   │   └── format.rs                                秒/GCD 快照、canonical/tensor、场景与 schema 元数据
│   ├── policy/
│   │   ├── mod.rs                                   声明策略子模块，导出决策和会话类型
│   │   ├── session.rs                               缓存合并后的动作顺序和类型，按窗口校验策略动作，冻结掩码与死亡标记，合并真实动作和等待的历史增量
│   │   └── replay.rs                                在独立分支预览动作窗口，按显式请求执行技能和策略动作，返回观测及历史增量
│   ├── state/
│   │   ├── mod.rs                                   声明状态子模块，导出状态、事件和快照类型
│   │   ├── combat.rs                                公共与职业状态，每条轨迹持有一个 ActionWindow 和不可变历史快照
│   │   ├── resources.rs                             职业资源注册、初始化、限值、归一化及前后转换
│   │   ├── skills.rs                                独立技能状态注册，复用合法性与冷却查询冻结可用性、当前充能及恢复时间
│   │   └── status.rs                                系统和职业各自复用的 Buff 定义、层数与删除前到期钩子
│   └── system/
│       ├── mod.rs                                   声明系统子模块，导出系统规则和零值容差
│       ├── rules.rs                                 目标与移动校验、充能、MP、DoT、外部事实及威力规则
│       └── timeline.rs                              唯一时钟、稳定事件排序、到期待结算事实和 snapshot/fork
└── tests/                                           纯 Rust 行为测试；不编译或执行 C#
    ├── mod.rs                                       核心 lib_test 集成测试入口，声明模块并按需重导出
    ├── lib_test.rs                                  核心和职业测试共用的仓库根目录定位与基线比较
    ├── contracts_test.rs                            职业注册、计时器、到期顺序及回调排程
    ├── job_contracts.json                           职业契约基线
    ├── config/                                      配置、技能查询及 YAML 解析
    ├── engine/                                      模拟职业、队列和回放快照，含两个职业包共用的回放驱动
    ├── outputs/                                     上下文、旧基线字段投影、输出格式和数值精度
    ├── policy/                                      策略会话、历史增量、策略构造和批量回放
    ├── state/                                       战斗状态、资源和技能状态
    └── system/                                      公共规则和时间线

packages/ccg-fight-engine-black-mage/
├── Cargo.toml                                       fight-engine-black-mage 的核心库依赖及测试依赖
├── LICENSE                                          指向根目录 GPL 正文的相对符号链接
├── LICENSE-FightEngine-Linking-Exception            指向根目录链接例外正文的相对符号链接
├── src/lib.rs                                       BlackMage 工厂、元素、瞬发、MP 和通晓规则
├── tests/lib_test.rs                                用共享驱动验证黑魔回放
└── tests/jobs_black_mage.json                       黑魔回放基线

packages/ccg-fight-engine-machinist/
├── Cargo.toml                                       fight-engine-machinist 的核心库依赖及测试依赖
├── LICENSE                                          指向根目录 GPL 正文的相对符号链接
├── LICENSE-FightEngine-Linking-Exception            指向根目录链接例外正文的相对符号链接
├── src/lib.rs                                       Machinist 工厂、连击、整备、过热、野火和冷却规则
├── tests/lib_test.rs                                用共享驱动验证机工回放
└── tests/jobs_machinist.json                        机工回放基线

packages/ccg-fight-engine-python/
├── Cargo.toml                                       fight-engine-python 的 PyO3、核心库与职业库依赖
├── pyproject.toml                                   Maturin 构建入口，默认以 release 模式构建 fight-engine-native
└── src/
    ├── lib.rs                                       原生引擎与队列句柄、职业注册、完整观测、增量观测、契约 22 的决策时钟绑定与批量回放帧编码
    └── packet.rs                                    私有 pickle 2 基础值编码，不复用可变容器
```

目录模块的 `mod.rs` 只声明子模块并导出必要接口，具体实现按职责放在同目录的 `snake_case` 源文件中。核心包的 `lib_test` 测试目标从 `tests/mod.rs` 加载各模块。测试目录与 `src/` 对应，JSON 基线放在读取它的 `*_test.rs` 旁。

只有两个职业包的 `tests/lib_test.rs` 通过 `#[path]` 加载核心包的 `tests/engine/rules_test.rs`。该文件负责注册职业和执行回放，并复用核心包的 `tests/lib_test.rs` 定位仓库根目录和比较基线。

核心不得引用或写死具体职业，职业通过接口和注册机制接入。内部时间、计算及 canonical 输出保留 `f64`；通用 `format_tensors`／`pack_tensor_payload` 显式接收已从 `config/precision.yaml` 加载的 `PrecisionConfig`，在输出末端按 `float_dtype` 量化为 FP32／FP16／BF16，整数与缺失掩码保持原布局。模型输入与 raw bank 仍固定 FP32；事件序号和索引保留所需位宽。行为比较严格检查离散结果、事件与动作顺序，浮点按误差验证，不要求旧舍入结果逐字节一致。

`EngineRules::from_project` 先注册启用技能的目标 DoT，再经注入的 `JobRegistry` 构造职业；核心注册表没有内置职业。`Simulator` 为每个队列独立持有时间线，排队动作冻结请求时的校验和时序；Buff 的事件顺序按授予顺序，上下文输出顺序按定义注册顺序。职业计时回调的状态、取消和排程统一转换进该时间线，不反向依赖动作载荷。历史条目与模型 frame 通过不可变 `Arc` 共享，列表写入使用写时复制隔离 fork。

宿主显式 `registry.register::<BlackMage>()` 或 `registry.register::<Machinist>()` 接入职业。职业 YAML 继续使用根目录 `config/skills/`，野火时长与量谱上限的一致性校验归机工工厂。黑魔与机工共用职业资源、增益和计时器的死亡清理。通用资源值类型转换由核心 `ResourceValue` 实现，注册器与职业复用相同截断语义。

`serde_json` 启用 `float_roundtrip`，避免解析绝对时间戳时额外舍入改变临界事件派发；不能用放宽时间线边界代替输入精度。职业对照同时覆盖定向边界和固定输入长序列，原输出四位小数的精度差只在测试投影中处理。

Rust `SimulationEngine` 注入共享的 `EngineRules`、`PolicyActionRegistry` 和 `DecisionTiming`，容量为 1–100，按 `SessionOptions` 创建队列。基础 GCD、历史上限、战斗状态、策略历史和输出缓存均属于队列；`None` 保留完整历史，`Some(0)` 关闭记录，不限制累计战斗指标。执行只取得本队列锁，响应连同时间游标原子返回。注册和关闭采用注册锁到队列锁的顺序；关闭引擎会使旧队列句柄永久失效，重置先构造再替换。

策略等待冻结当前观测、领取共享历史序号并由动作窗口关闭本轮插入。实际技能生效后领取自己的序号。完整输出按序号合并，增量输出只向量化新冻结行，并要求真实和策略历史都完整保留。输出缓存持有源 `Arc` 并按身份匹配，恢复同一序号的新历史后不会沿用旧内容；动作布局切换时重建对应 token 缓存。

`engine::replay` 的绝对序列与随机回放都在同一队列锁内执行整段操作。序列只在最后推进到已接受动作的最晚效果时刻，返回真实动作词表的 canonical；随机回放复用既有合法动作排序，SplitMix64 使用溢出回绕算术，仅选择动作时推进随机数，没有合法动作时显式推进下一内部事件。`ReplayStateCache` 从独立 fork 开始，保存完整快照并返回独立副本；缓存不拥有第二套时钟或推进规则。

基线生成与实时 C# 差分工具只用于迁移，放在不入库的 `.tmp/rust-migration/`；Rust 源码和测试目录只包含 Rust 与 JSON 数据。从仓库根目录运行以下命令验证工作区。

```bash
cargo test --locked --offline --workspace
cargo fmt --all --check
cargo clippy --locked --offline --workspace --all-targets
```

单独验证核心时运行 `cargo test --locked --offline -p fight-engine`。验证职业库或原生绑定时，将包名换成 `fight-engine-black-mage`、`fight-engine-machinist` 或 `fight-engine-python`。Cargo 解析工作区时仍需所有成员的清单。

## 多队列入口与生命周期

多队列入口是 `engine::sessions::SimulationEngine`，Python 对应 `InProcessEngine`。一个引擎装载一份职业规则、技能表和配置，多个队列分别持有基础 GCD、战斗状态、事件时间线、策略历史及输出缓存。执行请求只获取所在队列的锁；注册锁只管理创建和释放。同队列事件必须由调用方按时间顺序提交，不同队列可以由不同 Python 线程驱动。该共享关系位于同一进程中。

```python
from ccg_runtime.engine.backend import InProcessEngine

with InProcessEngine("black_mage", capacity=16) as engine:
    # 转换与回放保留完整记录；模型读取时按 context_capacity 选择输入窗口。
    with engine.create_backend(max_history=None, actual_base_gcd=2.46) as queue:
        queue.submit_action(0.0, "fire_iii")
        observation = queue.observe_at(4.0, format="vector")
        counts = queue.statistics()
```

引擎容量耗尽时立即报错，由宿主负责调度待执行任务，不在引擎内部积压请求。`queue.init()` 仅重置该队列，`queue.close()` 释放队列容量，`engine.close()` 关闭全部队列；关闭的句柄永久失效。请求结果在队列锁内连同时间游标一起生成，单队列错误不关闭其他队列。职业规则装配完成后只读，运行数据必须写入传入的 `CombatState`。

## 死亡、复活与历史标记

死亡重置通过 `queue.apply_external_events([{"timestamp": t, "event_kind": "player_death"}])` 提交，成功结果的 `token` 为 `<dead/>`，普通外部事实为 `None`。独立包 `ccg-gcd-ogcd` 处理生死转换、动作中断和死亡标记时序。引擎结算 MP 并清除公共 Buff，黑魔与机工共用职业增益、量谱和计时器的重置逻辑。重置取消尚未结算的旧动作，保留 DoT、GCD、冷却、已有充能和历史，冷却与充能继续倒计时。死亡期间停止自然回蓝；`player_revived` 表示普通复活，可携带 `mp` 指定复活时 MP，未指定则按 `config/system.yaml` 的 `mp_recovery.revival_ratio` 乘最大 MP 后取整，默认比例 0.2；`player_revived_lb3` 表示治疗 LB3 复活，恢复完整最大 MP，不接受 `mp` 覆盖。同刻不能同时提交两种复活事实。两者均重新开启自然回蓝，不恢复死亡已清掉的状态，也不产生额外历史 token。转换器以目标复活保护出现为复活时刻；只有对应死亡区间内存在已完成的治疗 LB3，且该保护时长为 6000ms 时，才提交 LB3 复活，其余保留普通路径。缺少保护时退回死亡后首次自身动作请求；普通复活只在复活同刻有可靠 MP 记录时传入覆盖值。取消未完成请求后，最新状态的前半段保留最后已落实动作的冻结快照，后半段为当前请求状态。宿主同刻先提交外部事件，再提交新动作。转换回放中，同刻且没有复活的死亡在该刻日志旧请求全部提交后执行，场景事实仍先于请求；同刻已有复活时先执行死亡和复活。完整与增量向量观测通过 `context.get("history_markers", ())` 读取该时刻可见的标记。每个标记保存死亡时间和已落实的历史长度。`DeathCursor` 只返回新增标记，转换器按首次看到标记的样本填写步号。末尾没有后续监督时只重置状态。队列初始化清空标记，历史消融直接复用原观测。`<dead/>` 通过独立可训练的 FP32 embedding 和死亡角色进入模型，按已落实动作边界插入状态／技能对之间；不占用技能 ID，不改变状态维度或可选动作集合。历史消融快照保留当时可见的标记。

## 历史保留

队列的 `history_limit` 是统一的记录保留策略：`None` 保留完整记录，整数保留最近 N 条，0 关闭记录；它不控制模拟时长和累计威力。动作与策略记录分别受上限约束，输出时再合并并保留最新 N 条。完整转换仍保存完整 history bank，既不读取模型窗口，也不改变 cache signature。完整历史占用随记录数线性增长，不能承诺无限运行时固定内存；有限窗口模式的常驻记录量有界。

## Python 桥接

`packages/ccg-fight-engine-python/` 只装配职业并转换边界值，所有核心执行、锁等待和观测编码均在 PyO3 `detach` 中释放 GIL；独立队列可以并行准备数据。决策调度直接读取原生时间、占用及总威力。完整观测由原生扩展返回 `bytes`，Python 通过标准库 `pickle.loads` 批量还原现有 dict/list 契约。编码器只产生基础值指令，输入仅来自当前扩展生成的观测，不读取外部 pickle 文件。Python 容器还原及后续 Python 逻辑仍受 GIL 约束，不能把多线程等同于整条转换流程完全并行。不同原生观测包各自持有独立容器。批量回放的 `windows_only=True` 在独立分支返回每次请求的执行结果和窗口边界。正式回放逐条执行输入的动作并返回增量帧。

原生扩展在编译时嵌入 `config/schema.yaml` 的运行时契约版本；Python 首次使用时惰性导入并核对该版本，拒绝旧构建产物。修改 Rust 或 schema 后运行 `uv sync --locked --reinstall-package fight-engine-native` 并重启已加载扩展的进程。转换的 spawn worker 只导入适配器，通过父进程 RPC 使用共享引擎，不加载原生扩展。

Python 接入的真实差分覆盖双职业接口与黑魔 M5s／FRU 共 1,367 个样本的完整缓存。离散值、形状、dtype 和 metadata 一致；正式 FP32 状态张量因移除旧四位小数输出而有差异。仅在忽略目录副本恢复原舍入后，通过同一正式 CLI 重编的全部张量逐字节一致，生产实现不保留该舍入路径。`queue_entry_count` 统计 Rust 当前事件表大小，旧 C# 堆可能包含已取消的残留节点，因此该诊断值不要求一致。
