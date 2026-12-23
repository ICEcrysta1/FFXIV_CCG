"""项目操作菜单：配置与业务规则由所属模块提供，入口只负责分发和生命周期。"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ccg_config.training import RunConfig
    from ccg_models.checkpoint import CheckpointCandidate

MENU_ENTRIES = (
    ("fflogs", "FFLogs 数据下载"),
    ("annotate", "XIVanalysis 数据标记"),
    ("convert", "训练文件转换"),
    ("train", "训练（BC 预训练）"),
    ("resume", "恢复训练（选择 BC checkpoint）"),
    ("grpo", "GRPO 后训练"),
    ("export", "ONNX 导出（导出、PT/ORT parity 门禁、发布校验）"),
    ("analysis", "模型分析图生成（不含损失地形图）"),
    ("replay", "模型自回归回放"),
)
ACTIONS = ("menu", *(action for action, _ in MENU_ENTRIES), "tensorboard")
CHECKPOINT_HELP = "可用 --checkpoint PATH 指定模型，省略时读取配置默认值。"


def resolve_action(value: str, *, allow_number: bool = False) -> str:
    value = value.strip().lower()
    if value in ACTIONS:
        return value
    if allow_number and value == "10":
        return "exit"
    for number, (action, _label) in enumerate(MENU_ENTRIES, 1):
        if allow_number and value == str(number):
            return action
    raise ValueError(f"未知操作：{value}，可用值：{', '.join(ACTIONS)}")


def show_menu() -> str:
    print("\nFFXIV_CCG 常用工具菜单\n所有命令使用项目 .venv，参数读取 config/ 与根目录 .env。\n")
    for number, (_action, label) in enumerate(MENU_ENTRIES, 1):
        print(f"  {number}. {label}")
    print("  10. 退出\n")
    return resolve_action(input("请输入选项编号："), allow_number=True)


@dataclass(frozen=True)
class SkippedCheckpoint:
    """目录内无法读取的 `.pt`：记录路径与原因，供清单提示而不是中断扫描。"""

    path: Path
    error: str


def collect_checkpoint_candidates(
    output_dir: Path,
    *,
    max_epochs: int,
) -> tuple[
    tuple[CheckpointCandidate, ...],
    tuple[CheckpointCandidate, ...],
    tuple[SkippedCheckpoint, ...],
]:
    """按载荷真实 epoch 分组 `.pt`；无法读取的文件单列，不中断目录扫描。"""
    from ccg_kernels.pytorch.serialization import read_checkpoint_metadata
    from ccg_models.checkpoint import (
        CheckpointCandidate,
        checkpoint_data_counts,
        checkpoint_epoch,
    )

    if max_epochs < 1:
        raise ValueError("max_epochs must be >= 1")
    resumable: list[CheckpointCandidate] = []
    rejected: list[CheckpointCandidate] = []
    skipped: list[SkippedCheckpoint] = []
    for path in sorted(Path(output_dir).glob("*.pt")):
        try:
            payload = read_checkpoint_metadata(path)
            candidate = CheckpointCandidate(
                path, checkpoint_epoch(payload), *checkpoint_data_counts(payload),
                is_grpo=bool(payload.get("grpo_checkpoint")),
            )
        except Exception as exc:  # noqa: BLE001 -- 单个损坏的文件不应中断扫描
            skipped.append(SkippedCheckpoint(path=path, error=str(exc)))
            continue
        target = rejected if candidate.epoch >= max_epochs else resumable
        target.append(candidate)
    return tuple(resumable), tuple(rejected), tuple(skipped)


def interactive_checkpoint(*, resumable_only: bool) -> tuple[CheckpointCandidate | None, RunConfig]:
    from ccg_config.policy import (
        resolve_policy_model_config_path,
        resolve_policy_model_identity,
    )
    from ccg_config.training import load_run_config

    config_path = resolve_policy_model_config_path()
    config = load_run_config(config_path)
    job_tag, model_variant = resolve_policy_model_identity(config_path)
    print(f"\n当前配置：FFXIV_JOB_TAG={job_tag}，FFXIV_MODEL_VARIANT={model_variant}")
    print(f"模型配置：{config_path}\nBC checkpoint 目录：{config.output_dir}")
    print(f"训练数据上限为 {config.max_files}，验证数据份数为 {config.validation_files}（来自模型 YAML）")

    directories = [config.output_dir]
    if not resumable_only:
        for directory in sorted(config.output_dir.parent.glob(f"{config.output_dir.name}_grpo*")):
            if directory.is_dir():
                print(f"GRPO checkpoint 目录：{directory}")
                directories.append(directory)
    candidates = []
    for directory in directories:
        allowed, completed, invalid = collect_checkpoint_candidates(directory, max_epochs=config.max_epochs)
        for item in invalid:
            print(f"跳过无法读取的 checkpoint：{item.path.name}（{item.error}）", file=sys.stderr)
        if resumable_only:
            candidates.extend(item for item in allowed if not item.is_grpo)
            for item in completed:
                if not item.is_grpo:
                    print(f"已跳过不可续训的 checkpoint：{item.path.name}（epoch {item.epoch} 已达 training.max_epochs）")
        else:
            candidates.extend(allowed)
            candidates.extend(completed)
    if resumable_only and not candidates:
        raise ValueError(f"没有可恢复的 BC checkpoint，需检查文件或提高 training.max_epochs={config.max_epochs}。")
    return select_checkpoint(candidates), config


def select_checkpoint(candidates: list[CheckpointCandidate]) -> CheckpointCandidate | None:
    if not candidates:
        raise ValueError("checkpoint 目录中没有可选择的 .pt 文件")
    entries = {}
    print("\n可用 checkpoint：")
    for is_grpo, source, prefix, progress in ((False, "BC", "", "epoch"), (True, "GRPO", "a", "iteration")):
        ordered = sorted((item for item in candidates if item.is_grpo == is_grpo),
                         key=lambda item: (item.path.name == "best.pt", item.path.name))
        for index, item in enumerate(ordered, 1):
            key = f"{prefix}{index}"
            entries[key] = item
            print(f"  {key:>3}. {item.path.name}（{source}，{progress} {item.epoch}，目录 {item.path.parent.name}）")
    choice = input("请输入 checkpoint 编号（如 1 或 a1，直接回车取消）：").strip().lower()
    if not choice:
        return None
    if choice not in entries:
        raise ValueError(f"无效的 checkpoint 编号：{choice}（BC 使用 1、2、3，GRPO 使用 a1、a2、a3）")
    return entries[choice]


def configured_checkpoint(requested: Path | None, *, config: Path | None = None) -> Path:
    from ccg_config.policy import resolve_policy_checkpoint_path
    from ccg_config.project import resolve_project_path
    from ccg_kernels.pytorch.serialization import read_checkpoint_metadata

    if requested is not None:
        path = resolve_project_path(requested)
    elif config is not None:
        from ccg_config.policy import load_policy_config, resolve_policy_output_dir

        path = resolve_policy_checkpoint_path(resolve_policy_output_dir(load_policy_config(resolve_project_path(config))))
    else:
        path = resolve_policy_checkpoint_path()
    if not path.is_file():
        raise ValueError(f"checkpoint 不存在：{path}")
    if read_checkpoint_metadata(path).get("grpo_checkpoint"):
        raise ValueError("恢复训练仅支持 BC checkpoint，GRPO checkpoint 可作为新的 GRPO 权重起点。")
    return path


def confirm_resume(selected: CheckpointCandidate, config: RunConfig) -> bool:
    mismatches = [key for key in ("max_files", "validation_files") if getattr(selected, key) != getattr(config, key)]
    if not mismatches:
        return False
    for key in mismatches:
        print(f"checkpoint {selected.path.name} 保存时的 training.{key}={getattr(selected, key)}，"
              f"当前 YAML 为 {getattr(config, key)}，数据选择可能变化。")
    if input("仍要强制继续吗？输入 Y 确认，直接回车或输入 N 取消：").strip().lower() != "y":
        raise OperationCancelled("已取消恢复训练。")
    return True


class OperationCancelled(Exception):
    """用户取消菜单操作。"""


def _training_parser(action: str, description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=f"./ffxiv_ccg.sh --action {action}", description=description, allow_abbrev=False,
    )
    parser.add_argument("--config", type=Path, help="职业 YAML 配置，默认按根目录 .env 选择")
    parser.add_argument("--raw-data-dir", type=Path, help="覆盖 YAML 中的输入 JSON 目录")
    parser.add_argument("--output-dir", type=Path, help="覆盖训练输出目录")
    parser.add_argument("--lr", type=float, dest="learning_rate", help="覆盖学习率")
    parser.add_argument("--max-files", type=int, help="覆盖 training.max_files，按副本目录比例最多使用 N 个输入 JSON 文件")
    parser.add_argument("--device", help="覆盖根目录 .env 中的训练设备，可选 cuda 或 cpu")
    return parser


def run_bc(
    argv: list[str], *, resume: bool, checkpoint: Path | None, force_resume_data_mismatch: bool, interactive: bool,
) -> None:
    parser = _training_parser("resume" if resume else "train", "训练职业行为克隆模型")
    parser.add_argument("--epochs", type=int, help="覆盖训练轮数")
    parser.add_argument("--batch-size", type=int, help="覆盖 batch size")
    if resume:
        parser.epilog = CHECKPOINT_HELP + " --force-resume-data-mismatch 允许训练或验证数据份数变化。"
    args = parser.parse_args(argv)

    from ccg_tensorboard.server import training_monitor

    from . import training

    args.resume = None
    if resume:
        args.resume = checkpoint if interactive else configured_checkpoint(checkpoint, config=args.config)
    args.force_resume_data_mismatch = force_resume_data_mismatch
    with training_monitor("bc", config=args.config):
        training.run(args)


def run_grpo(argv: list[str], *, checkpoint: Path | None = None) -> None:
    parser = _training_parser("grpo", "使用真实战斗场景和贪心基准进行 GRPO 后训练")
    parser.epilog = CHECKPOINT_HELP + " 可从 BC 或 GRPO 权重开始新一轮训练。"
    parser.add_argument("--precision", choices=("float32", "float16", "bf16"), help="回放和训练的前向精度")
    parser.add_argument("--samples-per-scene", "--group-size", dest="group_size", type=int,
                        help="每个场景采样的轨迹数，不含贪心基准")
    parser.add_argument("--prompt-batch-size", type=int, help="每轮战斗场景数")
    parser.add_argument("--iterations", dest="max_iterations", type=int, help="后训练迭代轮数")
    parser.add_argument("--max-duration-seconds", type=float, help="每条轨迹的时间上限，单位为秒")
    parser.add_argument("--temperature", type=float, help="采样温度")
    parser.add_argument("--top-p", type=float, help="核采样累计概率阈值")
    parser.add_argument("--inner-updates", type=int, help="每轮采样后遍历全部决策的次数")
    parser.add_argument("--minibatch-size", type=int, help="每次更新使用的决策数")
    parser.add_argument("--warmup-steps", type=int, help="学习率预热步数")
    parser.add_argument("--clip-low", type=float, help="策略概率比的下界裁剪幅度")
    parser.add_argument("--clip-high", type=float, help="策略概率比的上界裁剪幅度")
    parser.add_argument("--kl-coefficient", type=float, help="KL 惩罚系数")
    parser.add_argument("--greedy-guard-tolerance", type=float, help="回滚前允许的平均贪心 PPG 降幅")
    parser.add_argument("--advantage-scale-floor-ratio", type=float, help="优势缩放的相对下限")
    parser.add_argument("--advantage-clip", type=float, help="优势的对称裁剪上限")
    args = parser.parse_args(argv)

    from ccg_tensorboard.server import training_monitor

    from . import grpo

    with training_monitor("grpo", config=args.config):
        grpo.run(checkpoint=checkpoint, **vars(args))


def run_download(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(
        prog="./ffxiv_ccg.sh --action fflogs",
        description="FFLogs 战斗数据拉取工具 (V2 GraphQL API)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
常用命令
  %(prog)s single "https://www.fflogs.com/reports/JFLCXcQjBd9zgWR1?fight=6&type=damage-done&source=10"
  %(prog)s single --report JFLCXcQjBd9zgWR1 --fight 6 --source 10
  %(prog)s batch FRU --count 200
  %(prog)s batch 65 --count 200
  %(prog)s batch -e 1079 --spec-name BlackMage --count 200 --output data/human/job/black_mage/raw/FRU
  %(prog)s encounters -z 39

认证设置
  在 FFLogs -> 我的 -> API 获取 V2 Client ID 和 Client Secret，写入根目录 .env。
    FFLOGS_V2_CLIENT_ID=your_client_id
    FFLOGS_V2_CLIENT_SECRET=your_client_secret
        """,
    )

    parser.add_argument("--verbose", "-v", action="store_true", help="详细日志")

    sub = parser.add_subparsers(dest="command", required=True, help="子命令")

    single = sub.add_parser("single", help="单报告下载")
    source = single.add_mutually_exclusive_group(required=True)
    source.add_argument("url", nargs="?", help="FFLogs 报告 URL")
    source.add_argument("--report", "-r", help="报告码")
    single.add_argument("--fight", "-f", type=int, default=0,
                        help="Fight ID (0=全部, -1=最后一场)")
    single.add_argument("--source", "-s", type=int, help="玩家 source ID")
    destination = single.add_mutually_exclusive_group()
    destination.add_argument("--output", "-o", help="输出文件路径")
    destination.add_argument("--output-dir", default="data", help="输出目录 (默认 data/)")

    batch_cmd = sub.add_parser("batch", help="国服十档训练下载，并自动补充美服高分验证数据")
    target = batch_cmd.add_mutually_exclusive_group(required=True)
    target.add_argument("target", nargs="?", help="配置中的副本代号，单战斗 Zone 也可输入 Zone ID")
    target.add_argument("--encounter", "-e", type=int, help="Encounter ID，需指定 --output")
    batch_cmd.add_argument("--spec-name", help="职业名，默认采用当前项目职业")
    batch_cmd.add_argument("--count", type=int, default=200,
                            help="国服训练目标份数，自动均分十档；美服验证目标按 config/fflogs_scraper/batch.yaml 比例计算")
    batch_cmd.add_argument("--partition", type=int, default=None,
                           help="API 排名分区 ID；不指定时使用 API 默认分区")
    batch_cmd.add_argument("--bracket", "-b", type=int, default=0,
                           help="角色发现使用的补丁分组 ID；0=不限制，非百分位档位")
    batch_cmd.add_argument("--metric", default="rdps",
                            choices=["dps", "rdps", "ndps", "adps"],
                            help="排行指标 (默认 rdps)")
    batch_cmd.add_argument("--max-pages", type=int, default=10,
                           help="所选分区最多查询的角色榜单页数 (默认 10)")
    batch_cmd.add_argument("--output", "-o", type=Path,
                            help="训练副本目录，必须指向 raw/<副本>；验证写入 raw/VAL/<副本>")

    for command in (single, batch_cmd):
        command.add_argument("--mode", "-m", choices=["default", "events-only", "damage-only"],
                             default="default", help="下载模式，默认拉取事件及可用的伤害表")

    enc_cmd = sub.add_parser("encounters", help="列出 zones 或 zone 下的 encounters")
    enc_cmd.add_argument("--zone", "-z", type=int, help="Zone ID (列出其 encounters)")
    args = parser.parse_args(argv)

    from . import download

    download.run(args, parser)


def run_annotation(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="./ffxiv_ccg.sh --action annotate", description="raw JSON -> annotated JSON 离线动作质量标注")
    parser.add_argument("inputs", nargs="*", type=Path, help="raw JSON 文件或目录，默认从模型输入阶段定位同级 raw")
    parser.add_argument("--output-root", type=Path, help="评估输出根目录，默认 raw 同级 annotated")
    parser.add_argument("--source-root", type=Path, help="自定义输入阶段根目录，保留其下相对层级")
    parser.add_argument("--limit", type=int, help="只处理前 N 份，便于验证")
    parser.add_argument("--force", action="store_true", help="忽略已有标注，重新分析所选文件")
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")

    from . import annotate

    return annotate.run(args, parser)


def run_conversion(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(
        prog="./ffxiv_ccg.sh --action convert",
        description="编译 FFLogs JSON 缓存。省略输入时按训练和验证配额选取文件。",
    )
    parser.add_argument("inputs", nargs="*", help="FFLogs JSON 文件或目录，省略时读取模型 YAML 的 raw_data_dir")
    parser.add_argument("--job-tag", help="用于解析动作的职业标签")
    parser.add_argument("--source", type=int, help="覆盖 JSON 中的 source_id")
    parser.add_argument("--encounter", help="覆盖 JSON 中的副本名称")
    parser.add_argument("--cache-root", type=Path, help="compiled cache 根目录")
    parser.add_argument("--shard-size", type=int, help="覆盖模型配置的缓存分片大小")
    parser.add_argument("--workers", type=int, help="转换并发数，省略时读取 .env 的 CONVERT_FFLOGS_WORKERS")
    parser.add_argument("--max-files", type=int, help="按配额转换时覆盖 training.max_files")
    parser.add_argument("--downtime-gap", type=float, help="判定停手窗口的全队对敌施法间隔阈值（秒）")
    args = parser.parse_args(argv)

    from . import convert

    convert.run(args, parser)


def run_graph_export(argv: list[str], *, checkpoint: Path | None = None) -> int:
    parser = argparse.ArgumentParser(prog="./ffxiv_ccg.sh --action export graph", description="导出并验证固定容量 ONNX policy", epilog=CHECKPOINT_HELP)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--deployment-profile", type=Path, help="默认按 checkpoint 职业读取内置部署画像")
    parser.add_argument("--opset", type=int)
    parser.add_argument("--precision", help="导出精度（bf16、float32、float16）")
    parser.add_argument("--ort-provider", help="临时覆盖根目录 .env 中的共用 ORT Provider")
    parser.add_argument("--validation-devices", help="临时覆盖根目录 .env，例如 cpu,cuda")
    parser.add_argument("--overwrite", action=argparse.BooleanOptionalAction)
    args = parser.parse_args(argv)

    from . import export

    return export.run("graph", checkpoint=checkpoint, **vars(args))


def run_export(argv: list[str], *, checkpoint: Path | None = None) -> int:
    if argv and argv[0] == "graph":
        return run_graph_export(argv[1:], checkpoint=checkpoint)
    parser = argparse.ArgumentParser(
        prog="./ffxiv_ccg.sh --action export", description="执行 ONNX 导出和发布校验",
        epilog=CHECKPOINT_HELP + "单独导出 ONNX 图可运行 %(prog)s graph --help 查看参数。",
    )
    parser.add_argument("action", choices=("all", "env", "empty-parity", "scene-parity", "verify", "run"))
    args = parser.parse_args(argv)

    from . import export

    return export.run(args.action, checkpoint=checkpoint)


def run_analysis(argv: list[str], *, checkpoint: Path | None = None) -> None:
    parser = argparse.ArgumentParser(prog="./ffxiv_ccg.sh --action analysis", description="生成模型科研分析 PNG", epilog=CHECKPOINT_HELP)
    parser.add_argument("--model-config", type=Path, default=None, help="模型 YAML，默认读取根目录 .env")
    parser.add_argument("--raw-json", type=Path, default=None, help="参考 JSON，优先读取 MODEL_ANALYSIS_SCENE_JSON，否则选择已有有效缓存（优先 90-100）")
    parser.add_argument("--output", type=Path, default=Path("artifacts/model_analysis"))
    parser.add_argument("--max-samples", type=int, default=256, help="用于分析的样本数，<=0 表示整份 compiled cache")
    parser.add_argument("--max-tokens", type=int, default=20000, help="每层最多保留的有效 token 数")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--loss-landscape",
        action="store_true",
        help="导出逐 Transformer 层损失地图，计算量与层数和分辨率平方成正比",
    )
    parser.add_argument("--loss-landscape-only", action="store_true", help="仅导出损失地图，跳过其他分析图")
    parser.add_argument(
        "--loss-landscape-resolution",
        type=int,
        default=31,
        help="逐层损失地图单轴采样点数，必须是 >=3 的奇数，默认 31",
    )
    parser.add_argument(
        "--loss-landscape-radius",
        type=float,
        default=0.5,
        help="filter-normalized 参数方向的正负扰动半径，默认 0.5",
    )
    parser.add_argument(
        "--loss-landscape-max-samples",
        type=int,
        default=None,
        help="损失地图固定样本数，默认复用 --max-samples，0 表示完整数据集",
    )
    parser.add_argument(
        "--loss-landscape-seed",
        type=int,
        default=3407,
        help="逐层正交参数方向的可复现随机种子",
    )
    parser.add_argument(
        "--attention-steps",
        type=int,
        default=28,
        help="从 compiled cache 前 N 个真实决策中选取最长上下文绘制注意力矩阵，默认 28",
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args(argv)

    from ccg_config.project import resolve_project_path
    from ccg_models_analysis.analysis import generate_analysis

    args.output = resolve_project_path(args.output)

    for path in generate_analysis(checkpoint=checkpoint, **vars(args)):
        print(path)


def run_replay(argv: list[str], *, checkpoint: Path | None = None) -> None:
    parser = argparse.ArgumentParser(prog="./ffxiv_ccg.sh --action replay", description="使用状态机和 checkpoint 执行模型自回归回放", epilog=CHECKPOINT_HELP)
    parser.add_argument("--backend", choices=("pytorch", "onnxruntime"))
    parser.add_argument("--onnx-package", type=Path)
    parser.add_argument("--ort-provider")
    parser.add_argument(
        "--parity-onnx-package",
        type=Path,
        help="用同一状态机轨迹双跑 PyTorch/ORT，并输出 parity JSON",
    )
    parser.add_argument("--parity-output", type=Path)
    parser.add_argument(
        "--parity-tolerance",
        type=float,
        help="raw logits 最大绝对误差，默认按 manifest 精度选择",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--scene-json", type=Path)
    parser.add_argument("--scenes", type=Path, nargs="+", help="多个场景共用状态机引擎和模型，按输入顺序生成报告")
    parser.add_argument("--workers", type=int, help="最大同时回放队列数，默认读取 .env")
    parser.add_argument("--scene-mode", choices=("cache", "empty"))
    parser.add_argument("--scene-sample", type=int)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--max-gcds", type=int)
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--top-p", type=float)
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--max-history", type=int)
    parser.add_argument(
        "--history-ablation",
        type=int,
        nargs="+",
        metavar="N",
        help="先生成完整轨迹，再在相同决策点分别只保留最近 N 条历史",
    )
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument(
        "--precision",
        help=(
            "PyTorch 回放权重精度（bf16、float32、float16），可用 --device cpu --precision float32 "
            "显式分析 BF16 checkpoint，ONNX 精度仍以 manifest 为准"
        ),
    )
    parser.add_argument(
        "--use-kv-cache",
        action=argparse.BooleanOptionalAction,
        help="PyTorch 可开启模型内部 KV cache，ONNX Runtime v1 必须关闭",
    )
    args = parser.parse_args(argv)
    if args.workers is not None and args.workers < 1:
        parser.error("--workers 必须是正整数")
    if args.scenes and args.scene_json:
        parser.error("--scenes 不能与 --scene-json 一起使用")
    if args.history_ablation and args.parity_onnx_package:
        parser.error("parity 不能与历史消融一起使用")

    from . import replay

    replay.run(args, checkpoint=checkpoint)


def run_tensorboard(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="./ffxiv_ccg.sh --action tensorboard",
        description="启动本机 TensorBoard，端口由根目录 .env 的 TENSORBOARD_PORT 设置。",
    )
    parser.add_argument("--config", type=Path, help="模型配置清单，默认按职业和模型变体选择")
    parser.add_argument("--logdir", type=Path, help="覆盖当前模型的事件目录")
    parser.add_argument("--background", action="store_true", help="后台启动并等待网页就绪")
    parser.add_argument("--open-browser", action="store_true", help="后台启动就绪后打开浏览器")
    parser.add_argument("--if-enabled", action="store_true", help="仅在训练配置启用 TensorBoard 时启动")
    parser.add_argument("--scope", choices=("bc", "grpo"), default="bc", help="选择 BC 或 GRPO 训练配置")
    args = parser.parse_args(argv)

    from ccg_tensorboard import server

    return server.start(**vars(args))


def invoke_tool(action: str, *, checkpoint: Path | None = None, interactive: bool = False,
                force_resume_data_mismatch: bool = False, action_args: list[str] | None = None) -> int:
    if action == "tensorboard":
        return run_tensorboard(action_args or [])
    if action == "fflogs":
        if not action_args:
            target = input("请输入副本代号（如 FRU、M1s）或 Zone ID（直接回车取消）：").strip()
            if not target:
                return 0
            value = input("请输入训练集目标份数（验证集按下载器配置计算，直接回车取消）：").strip()
            if not value:
                return 0
            count = int(value)
            if count < 1:
                raise ValueError("训练集目标份数必须是正整数。")
            action_args = ["batch", target, "--count", str(count)]
        run_download(action_args)
        return 0
    if action == "annotate":
        return run_annotation(action_args or [])
    if action == "convert":
        run_conversion(action_args or [])
        return 0
    if interactive and action != "train":
        selected, config = interactive_checkpoint(resumable_only=action == "resume")
        if selected is None:
            print("已取消操作。")
            return 0
        checkpoint = selected.path
        if action == "resume" and not force_resume_data_mismatch:
            force_resume_data_mismatch = confirm_resume(selected, config)
    if action == "export":
        status = run_export(action_args or ["all"], checkpoint=checkpoint)
        if status == 2:
            raise RuntimeError("ONNX 图已导出，但 PT/ORT parity 门禁未通过，请检查 parity JSON 和 release_report.json。")
        return status
    if action in {"analysis", "replay"}:
        run = run_analysis if action == "analysis" else run_replay
        run(action_args or [], checkpoint=checkpoint)
        return 0

    if action in {"train", "resume"}:
        run_bc(
            action_args or [], resume=action == "resume", checkpoint=checkpoint, interactive=interactive,
            force_resume_data_mismatch=force_resume_data_mismatch,
        )
        return 0
    if action == "grpo":
        run_grpo(action_args or [], checkpoint=checkpoint)
        return 0
    raise ValueError(f"未知操作：{action}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="./ffxiv_ccg.sh", description="FFXIV_CCG 项目操作入口", allow_abbrev=False, add_help=False,
        epilog="运行 ./ffxiv_ccg.sh --action <操作名> --help 查看 fflogs、annotate、convert、train、resume、grpo、export、analysis、replay 或 tensorboard 的参数。",
    )
    parser.add_argument("--action", default="menu", help=", ".join(ACTIONS))
    parser.add_argument("--checkpoint", type=Path, help="非交互操作的 checkpoint；省略时读取模型配置默认值")
    parser.add_argument("--force-resume-data-mismatch", action="store_true", help="明确允许续训数据份数变化")
    args, extra = parser.parse_known_args(argv)
    if args.action.strip().lower() == "menu":
        if "-h" in extra or "--help" in extra:
            parser.print_help()
            return 0
        if extra:
            parser.error(f"无法识别的参数 {' '.join(extra)}")
    try:
        action = resolve_action(args.action)
        interactive = action == "menu"
        if interactive:
            action = show_menu()
        if action == "exit":
            return 0
        return invoke_tool(action, checkpoint=args.checkpoint, interactive=interactive,
                           force_resume_data_mismatch=args.force_resume_data_mismatch, action_args=extra)
    except OperationCancelled as error:
        print(str(error))
        return 0
    except Exception as error:  # noqa: BLE001 -- 各命令失败时统一返回非零退出码
        print(f"执行失败：{error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\n操作已中断。", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
