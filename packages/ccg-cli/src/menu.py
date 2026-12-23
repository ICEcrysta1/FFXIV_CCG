"""项目操作菜单：配置与业务规则由所属模块提供，入口只负责分发和生命周期。"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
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
CHECKPOINT_ACTIONS = {"resume", "grpo", "export", "analysis", "replay"}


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


def checkpoint_target() -> dict:
    # 延迟导入，使帮助和菜单展示不依赖 GPU 或 checkpoint 加载。
    from common.policy.config import (
        resolve_policy_model_config_path,
        resolve_policy_model_job_tag,
        resolve_policy_model_variant,
    )
    from training.config import load_run_config
    from training.loop.checkpoint import (
        UNKNOWN_MAX_FILES,
        collect_checkpoint_candidates,
    )

    config_path = resolve_policy_model_config_path()
    config = load_run_config(config_path)

    def serialize(items, source):
        return [{"path": str(item.path), "name": item.path.name, "epoch": item.epoch,
                 "source": source, "output_dir": str(item.path.parent),
                 "max_files": "unknown" if item.max_files is UNKNOWN_MAX_FILES else item.max_files,
                 "validation_files": item.validation_files} for item in items]

    resumable, rejected, skipped = collect_checkpoint_candidates(config.output_dir, max_epochs=config.max_epochs)
    grpo = []
    directories = sorted(path for path in config.output_dir.parent.glob(f"{config.output_dir.name}_grpo*") if path.is_dir())
    skipped = list(skipped)
    for directory in directories:
        allowed, completed, invalid = collect_checkpoint_candidates(directory, max_epochs=config.max_epochs)
        grpo.extend(serialize((*allowed, *completed), "grpo"))
        skipped.extend(invalid)
    return {"job_tag": resolve_policy_model_job_tag(config_path),
            "model_variant": resolve_policy_model_variant(config_path), "config_path": str(config_path),
            "output_dir": str(config.output_dir), "grpo_output_dir": [str(path) for path in directories],
            "max_files": config.max_files, "validation_files": config.validation_files, "max_epochs": config.max_epochs,
            "resumable": serialize(resumable, "bc"), "rejected": serialize(rejected, "bc"), "grpo": grpo,
            "skipped": [{"name": item.path.name, "error": item.error} for item in skipped]}


def show_checkpoint_target(target: dict) -> None:
    print(f"\n当前配置：FFXIV_JOB_TAG={target['job_tag']}，FFXIV_MODEL_VARIANT={target['model_variant']}")
    print(f"模型配置：{target['config_path']}\nBC checkpoint 目录：{target['output_dir']}")
    for directory in target["grpo_output_dir"]:
        print(f"GRPO checkpoint 目录：{directory}")
    print(f"训练数据上限：{target['max_files']}；验证数据份数：{target['validation_files']}（来自模型 YAML）")
    for item in target["skipped"]:
        print(f"跳过无法读取的 checkpoint：{item['name']}：{item['error']}", file=sys.stderr)


def select_checkpoint(candidates: list[dict]) -> dict | None:
    if not candidates:
        raise ValueError("checkpoint 目录中没有可选择的 .pt 文件")
    entries = {}
    print("\n可用 checkpoint：")
    for source, prefix, progress in (("bc", "", "epoch"), ("grpo", "a", "iteration")):
        ordered = sorted((item for item in candidates if item["source"] == source),
                         key=lambda item: (item["name"] == "best.pt", item["name"]))
        for index, item in enumerate(ordered, 1):
            key = f"{prefix}{index}"
            entries[key] = item
            print(f"  {key:>3}. {item['name']}（{source.upper()}，{progress} {item['epoch']}，目录 {Path(item['output_dir']).name}）")
    choice = input("请输入 checkpoint 编号（如 1 或 a1，直接回车取消）：").strip().lower()
    if not choice:
        return None
    if choice not in entries:
        raise ValueError(f"无效的 checkpoint 编号：{choice}（BC 使用 1、2、3；GRPO 使用 a1、a2、a3）")
    return entries[choice]


def interactive_checkpoint(target: dict, *, resumable_only: bool) -> dict | None:
    if resumable_only:
        if not target["resumable"]:
            raise ValueError(f"没有可恢复的 BC checkpoint；需检查文件或提高 training.max_epochs={target['max_epochs']}。")
        for item in target["rejected"]:
            print(f"已跳过不可续训的 checkpoint：{item['name']}（epoch {item['epoch']} 已达 training.max_epochs）")
        candidates = target["resumable"]
    else:
        candidates = target["resumable"] + target["rejected"] + target["grpo"]
    return select_checkpoint(candidates)


def configured_checkpoint(requested: Path | None) -> dict:
    from common.policy.config import (
        resolve_policy_checkpoint_path,
        resolve_policy_model_config_path,
    )
    from common.pytorch.serialization import safe_torch_load

    path = requested or resolve_policy_checkpoint_path(resolve_policy_model_config_path())
    path = Path(path)
    path = (PROJECT_ROOT / path).resolve() if not path.is_absolute() else path.resolve()
    if not path.is_file():
        raise ValueError(f"checkpoint 不存在：{path}")
    payload = safe_torch_load(path, mmap=True, map_location="meta")
    if not isinstance(payload, Mapping):
        raise TypeError(f"checkpoint 必须为 mapping：{path}")
    return {"path": str(path), "name": path.name, "source": "grpo" if payload.get("grpo_checkpoint") else "bc"}


def confirm_resume(selected: dict, target: dict) -> bool:
    mismatches = [key for key in ("max_files", "validation_files")
                  if key not in selected or selected[key] == "unknown" or selected[key] != target[key]]
    if not mismatches:
        return False
    for key in mismatches:
        print(f"checkpoint {selected['name']} 保存时的 training.{key}={selected.get(key, '未知')}，当前 YAML 为 {target[key]}；数据选择可能变化。")
    if input("仍要强制继续吗？输入 Y 确认，直接回车或输入 N 取消：").strip().lower() != "y":
        raise OperationCancelled("已取消恢复训练。")
    return True


class OperationCancelled(Exception):
    """用户取消菜单操作。"""


def run_module(module: str, *arguments: str) -> int:
    return subprocess.run([sys.executable, "-m", module, *arguments], cwd=PROJECT_ROOT, check=False).returncode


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
    single.add_argument("url", nargs="?", help="FFLogs 报告 URL")
    single.add_argument("--report", "-r", help="报告码")
    single.add_argument("--fight", "-f", type=int, default=0,
                        help="Fight ID (0=全部, -1=最后一场)")
    single.add_argument("--source", "-s", type=int, help="玩家 source ID")
    single.add_argument("--output", "-o", help="输出文件路径")
    single.add_argument("--output-dir", default="data", help="输出目录 (默认 data/)")
    single.add_argument("--events-only", action="store_true", help="只拉事件")
    single.add_argument("--damage-only", action="store_true", help="只拉伤害表")

    batch_cmd = sub.add_parser("batch", help="国服十档训练下载，并自动补充美服高分验证数据")
    batch_cmd.add_argument("target", nargs="?", help="配置中的副本代号，单战斗 Zone 也可输入 Zone ID")
    batch_cmd.add_argument("--encounter", "-e", type=int, default=None,
                           help="Encounter ID")
    batch_cmd.add_argument("--zone", "-z", type=int, help="Zone ID (用于列出 encounters)")
    batch_cmd.add_argument("--spec-name", default=None,
                           help="职业名；副本代号模式默认采用当前模型职业，旧 -e 模式默认 BlackMage")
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
    batch_cmd.add_argument("--mode", "-m",
                           choices=["default", "events-only", "damage-only"],
                           default="default", help="下载模式")
    batch_cmd.add_argument("--output", "-o",
                            help="训练副本目录，必须指向 raw/<副本>；验证写入 raw/VAL/<副本>")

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
    parser.add_argument("--training-selection", action="store_true", help="按训练和验证配额选择文件")
    parser.add_argument("--max-files", type=int, help="按配额转换时覆盖 training.max_files")
    parser.add_argument("--downtime-gap", type=float, help="判定停手窗口的全队对敌施法间隔阈值（秒）")
    args = parser.parse_args(argv)
    explicit_inputs = bool(args.inputs) or args.source is not None or args.encounter is not None
    if args.training_selection and explicit_inputs:
        parser.error("--training-selection 不能与输入路径、--source 或 --encounter 一起使用")
    args.training_selection = not explicit_inputs
    if args.max_files is not None:
        if args.max_files < 1:
            parser.error("--max-files 必须为正整数")
        if not args.training_selection:
            parser.error("--max-files 仅适用于按训练配额转换")

    from . import convert

    convert.run(args, parser)


def _policy_precision(value: str) -> str:
    from ccg_models_export.runtime.precision import SUPPORTED_PRECISIONS

    if value not in SUPPORTED_PRECISIONS:
        raise argparse.ArgumentTypeError(f"必须是 {', '.join(SUPPORTED_PRECISIONS)} 之一")
    return value


def run_graph_export(argv: list[str], *, checkpoint: Path | None = None) -> int:
    parser = argparse.ArgumentParser(prog="./ffxiv_ccg.sh --action export graph", description="导出并验证固定容量 ONNX policy")
    parser.add_argument("--checkpoint", type=Path, default=checkpoint)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--deployment-profile", type=Path, help="默认按 checkpoint 职业读取内置部署画像")
    parser.add_argument("--opset", type=int)
    parser.add_argument("--precision", type=_policy_precision, help="导出精度（bf16、float32、float16）")
    parser.add_argument("--ort-provider", help="临时覆盖根目录 .env 中的共用 ORT Provider")
    parser.add_argument("--validation-devices", help="临时覆盖根目录 .env，例如 cpu,cuda")
    parser.add_argument("--overwrite", action=argparse.BooleanOptionalAction)
    args = parser.parse_args(argv)

    from . import export

    output = export.run_export(**vars(args))
    print(f"ONNX graph package validated; rollout parity is still required: {output}")
    return 0


def run_export(argv: list[str], *, checkpoint: Path | None = None) -> int:
    if argv and argv[0] == "graph":
        return run_graph_export(argv[1:], checkpoint=checkpoint)
    parser = argparse.ArgumentParser(
        prog="./ffxiv_ccg.sh --action export", description="执行 ONNX 导出和发布校验",
        epilog="单独导出 ONNX 图可运行 %(prog)s graph --help 查看参数。",
    )
    parser.add_argument("action", choices=("all", "env", "empty-parity", "scene-parity", "verify", "run"))
    parser.add_argument("--checkpoint", type=Path, default=checkpoint, help="显式选择导出与验收使用的 checkpoint")
    args = parser.parse_args(argv)

    from . import export

    return export.run(args.action, checkpoint=args.checkpoint)


def run_analysis(argv: list[str], *, checkpoint: Path | None = None) -> None:
    parser = argparse.ArgumentParser(prog="./ffxiv_ccg.sh --action analysis", description="生成模型科研分析 PNG")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=checkpoint,
        help="模型 checkpoint，默认使用模型配置下的权重路径",
    )
    parser.add_argument("--model-config", type=Path, default=None, help="模型 YAML，默认读取根目录 .env")
    parser.add_argument("--raw-json", type=Path, default=None, help="参考 JSON，优先读取 MODEL_ANALYSIS_SCENE_JSON，否则选择已有有效缓存（优先 90-100）")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "artifacts/model_analysis")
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

    from ccg_models_analysis.analysis import generate_analysis

    for path in generate_analysis(**vars(args)):
        print(path)


def run_replay(argv: list[str], *, checkpoint: Path | None = None) -> None:
    parser = argparse.ArgumentParser(prog="./ffxiv_ccg.sh --action replay", description="使用状态机和 checkpoint 执行模型自回归回放")
    parser.add_argument("--backend", choices=("pytorch", "onnxruntime"))
    parser.add_argument("--checkpoint", type=Path, default=checkpoint)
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
        type=_policy_precision,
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

    replay.run(args)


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
    parser.add_argument("--owner-pid", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--stop-owned", action="store_true", help=argparse.SUPPRESS)
    options = vars(parser.parse_args(argv))
    stop = options.pop("stop_owned")
    owner = options["owner_pid"]
    if stop and not owner:
        parser.error("--stop-owned 需要 --owner-pid")
    if owner is not None and not (stop or options["background"]):
        parser.error("--owner-pid 需要 --background")

    from ccg_tensorboard import server

    if stop:
        server.stop_owned(owner)
        return 0
    return server.start(**options)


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
    selected = None
    selection = None
    if action in CHECKPOINT_ACTIONS:
        if interactive:
            selection = checkpoint_target()
            show_checkpoint_target(selection)
            selected = interactive_checkpoint(selection, resumable_only=action == "resume")
            if selected is None:
                print("已取消操作。")
                return 0
        elif action in {"resume", "grpo"}:
            selected = configured_checkpoint(checkpoint)
    if action == "export":
        arguments = action_args or ["all"]
        if arguments == ["all"] and selected is None:
            selected = configured_checkpoint(checkpoint)
        status = run_export(
            arguments, checkpoint=Path(selected["path"]) if selected else checkpoint,
        )
        if status == 2:
            raise RuntimeError("ONNX 图已导出，但 PT/ORT parity 门禁未通过，请检查 parity JSON 和 release_report.json。")
        return status
    if action in {"analysis", "replay"}:
        run = run_analysis if action == "analysis" else run_replay
        run(
            action_args or [],
            checkpoint=Path(selected["path"]) if selected else checkpoint,
        )
        return 0
    if action == "resume":
        if selected["source"] == "grpo":
            raise ValueError("恢复训练仅支持 BC checkpoint；GRPO checkpoint 可作为新的 GRPO 权重起点。")
        if interactive and not force_resume_data_mismatch:
            force_resume_data_mismatch = confirm_resume(selected, selection)
    modules = {
        "train": ("training.train", []),
        "resume": ("training.train", ["--resume", selected["path"]] if selected else []),
        "grpo": ("grpo", ["--checkpoint", selected["path"]] if selected else []),
    }
    module, arguments = modules[action]
    if action == "resume" and force_resume_data_mismatch:
        arguments.append("--force-resume-data-mismatch")
    owner = str(os.getpid())
    monitor = ("ccg_cli", "--action", "tensorboard")
    try:
        scope = "grpo" if action == "grpo" else "bc"
        if run_module(*monitor, "--background", "--open-browser", "--if-enabled", "--scope", scope, "--owner-pid", owner):
            print("TensorBoard Web 监控启动失败；训练仍会继续。", file=sys.stderr)
        status = run_module(module, *arguments)
        if status != 0:
            raise RuntimeError(f"工具执行失败，Python 退出码：{status}")
        return 0
    finally:
        try:
            if run_module(*monitor, "--stop-owned", "--owner-pid", owner):
                print("TensorBoard Web 监控关闭失败，请检查占用端口的进程。", file=sys.stderr)
        except OSError as error:
            print(f"TensorBoard Web 监控关闭失败：{error}", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="./ffxiv_ccg.sh", description="FFXIV_CCG 项目操作入口", allow_abbrev=False, add_help=False,
        epilog="运行 ./ffxiv_ccg.sh --action <操作名> --help 查看 fflogs、annotate、convert、export、analysis、replay 或 tensorboard 的参数。",
    )
    parser.add_argument("-h", "--help", action="store_true", help="显示帮助并退出")
    parser.add_argument("--action", default="menu", help=", ".join(ACTIONS))
    parser.add_argument("--checkpoint", type=Path, help="非交互操作的 checkpoint；省略时读取模型配置默认值")
    parser.add_argument("--force-resume-data-mismatch", action="store_true", help="明确允许续训数据份数变化")
    args, extra = parser.parse_known_args(argv)
    if args.action.strip().lower() in {"fflogs", "annotate", "convert", "export", "analysis", "replay", "tensorboard"}:
        if args.help:
            extra.append("--help")
    elif args.help:
        parser.print_help()
        return 0
    elif extra:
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
