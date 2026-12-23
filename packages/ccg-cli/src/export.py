"""编排 ONNX 导出、回放验收和发布校验。"""

from __future__ import annotations

import json

from ccg_models_export.config import (
    OnnxExportConfig,
    load_export_config,
    load_parity_config,
)
from ccg_models_export.export.api import export_package
from ccg_models_export.export.environment import validate_export_environment
from ccg_models_export.release.evidence import verify_release
from ccg_models_export.release.policy import validate_release_scenario_request
from ccg_models_replay.batch_replay import run_replays
from ccg_models_replay.config import load_replay_config
from ccg_models_replay.outputs.markdown import write_markdown
from ccg_models_replay.parity import run_rollout_parities


def run(action: str, **options) -> int:
    config = load_export_config(**options)
    if action in {"all", "graph"}:
        try:
            output = export_package(config)
        except Exception as exc:  # noqa: BLE001 -- 导出失败时不能继续验收旧包
            print(f"ONNX 导出失败，已停止发布流程：{exc}")
            return 1
        print(f"ONNX 图验证完成，仍需执行 rollout parity。部署包位于 {output}")
        if action == "all":
            return _validate_release(config)
    elif action == "env":
        check_environment(config)
    elif action in {"empty-parity", "scene-parity"}:
        run_parities(config, (action.removesuffix("-parity"),))
    elif action == "verify":
        print_release_status(config)
    elif action == "run":
        run_onnx_replay(config)
    return 0


def check_environment(config: OnnxExportConfig) -> None:
    """按实际导出的精度、设备与执行提供程序验证环境。"""
    from ccg_kernels.pytorch.backend import torch

    onnx, ort, onnxscript = validate_export_environment(
        precision=config.precision,
        ort_provider=config.ort_provider,
        validation_devices=config.validation_devices,
    )
    providers = ort.get_available_providers()
    print(f"torch={torch.__version__}")
    print(f"torch_cuda={torch.version.cuda}")
    print(f"onnx={onnx.__version__}")
    print(f"onnxscript={onnxscript.__version__}")
    print(f"onnxruntime={ort.__version__}")
    print(f"providers={providers}")
    print(f"cuda_available={torch.cuda.is_available()}")
    print(
        "bf16_supported="
        f"{torch.cuda.is_available() and torch.cuda.is_bf16_supported()}"
    )


def run_parities(config: OnnxExportConfig, scenarios: tuple[str, ...]) -> None:
    """两个场景共用部署配置和模型，单独汇总每个场景的失败。"""
    parity = load_parity_config()
    configs, paths, failures = [], [], []
    for scenario in scenarios:
        if scenario == "empty":
            mode, steps, gcds = "empty", parity.empty_max_steps, parity.empty_max_gcds
            output = parity.empty_report_path
        elif scenario == "scene":
            mode, steps, gcds = "cache", parity.scene_max_steps, None
            output = parity.scene_report_path
        else:
            raise ValueError(f"unsupported parity scenario: {scenario}")
        try:
            validate_release_scenario_request(scene_mode=mode, max_steps=steps, max_gcds=gcds)
            replay = load_replay_config(
                checkpoint=config.checkpoint_path,
                backend="pytorch",
                policy_precision=config.precision,
                ort_provider=config.ort_provider,
                scene_mode=mode,
                max_steps=steps,
                max_gcds=gcds,
                temperature=0.0,
                top_p=1.0,
                use_kv_cache=False,
            )
        except Exception as exc:  # noqa: BLE001 -- 单个场景准备失败时仍验收其余场景
            failures.append(f"{scenario}: {exc}")
            continue
        configs.append(replay)
        paths.append(output)
    if configs:
        try:
            for path in run_rollout_parities(
                configs, output_paths=paths, onnx_package_path=config.output_dir,
                provider=config.ort_provider, tolerance=parity.tolerance, release_gate=True,
            ):
                print(path)
        except Exception as exc:  # noqa: BLE001 -- 与场景准备错误合并上报
            failures.append(str(exc))
    if failures:
        raise AssertionError("; ".join(failures))


def print_release_status(config: OnnxExportConfig, *, require_validated: bool = False) -> None:
    """校验当前包并显示发布状态，失败的 parity 仍允许审计。"""
    report = verify_release(
        config.output_dir,
        require_validated=require_validated,
        audit_history=True,
    )
    print(
        json.dumps(
            {
                "status": report["status"],
                "requirements": report["requirements"],
                "runtime_targets": report["runtime_targets"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def run_onnx_replay(export_config: OnnxExportConfig) -> None:
    """使用共享 `.env` 参数执行普通 ONNX Runtime 回放。"""
    replay_config = load_replay_config(
        backend="onnxruntime",
        onnx_package=export_config.output_dir,
        ort_provider=export_config.ort_provider,
    )
    for result in run_replays([replay_config]):
        print(write_markdown(result, replay_config.output_path))


def _validate_release(config: OnnxExportConfig) -> int:
    failures: list[str] = []
    try:
        run_parities(config, ("empty", "scene"))
    except Exception as exc:  # noqa: BLE001 -- 回放失败后仍需审计发布状态
        failures.append(str(exc))
        print(f"parity 未通过，各场景验收结果已汇总：{exc}")
    try:
        print_release_status(config, require_validated=not failures)
    except Exception as exc:  # noqa: BLE001 -- 审计异常不能覆盖之前的验收错误
        failures.append(f"发布状态校验失败：{exc}")
    if failures:
        print()
        print("ONNX 图已经导出并保留，但发布门禁未通过。")
        print("部署包尚未通过完整发布验收，不能声明与 PyTorch 逐决策等价。")
        for failure in failures:
            print(f"- {failure}")
        return 2
    print("完整流程通过，部署包已经 release_validated。")
    return 0
