"""按回放命令选择场景，生成回放、历史消融或一致性验收报告。"""

from __future__ import annotations

import argparse
from dataclasses import replace

from ccg_models_replay import load_replay_config, run_replays, run_rollout_parities
from ccg_models_replay.outputs import write_markdown

from scripts.onnx_export.runtime.precision import SUPPORTED_PRECISIONS


def run(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    if args.precision is not None and args.precision not in SUPPORTED_PRECISIONS:
        parser.error(f"--precision 必须是 {', '.join(SUPPORTED_PRECISIONS)} 之一")
    config = load_replay_config(
        checkpoint=args.checkpoint,
        backend=args.backend,
        onnx_package=args.onnx_package,
        ort_provider=args.ort_provider,
        output=args.output,
        scene_json=args.scenes[0] if args.scenes else args.scene_json,
        scene_mode=args.scene_mode,
        scene_sample_index=args.scene_sample,
        max_steps=args.max_steps,
        max_gcds=args.max_gcds,
        top_k=args.top_k,
        top_p=args.top_p,
        temperature=args.temperature,
        max_history=args.max_history,
        device=args.device,
        use_kv_cache=args.use_kv_cache,
        policy_precision=args.precision,
    )
    configs = [config] if not args.scenes else [
        replace(config, scene_json_path=path, scene_duration_seconds=None,
                output_path=config.output_path.with_name(
                    f"{config.output_path.stem}_{index:03d}_{path.stem}{config.output_path.suffix}"
                ))
        for index, path in enumerate(args.scenes)
    ]
    if args.parity_onnx_package is not None:
        kwargs = {
            "onnx_package_path": args.parity_onnx_package,
            "provider": config.ort_provider,
            "tolerance": args.parity_tolerance,
        }
        base = args.parity_output or config.output_path.with_suffix(".parity.json")
        if args.scenes:
            paths = [base.with_name(f"{base.stem}_{index:03d}_{path.stem}{base.suffix}")
                     for index, path in enumerate(args.scenes)]
        else:
            paths = [base]
        for path in run_rollout_parities(configs, output_paths=paths, workers=args.workers, **kwargs):
            print(path)
        return
    limits = None if not args.history_ablation else tuple(args.history_ablation)
    for item, result in zip(configs, run_replays(configs, workers=args.workers, history_limits=limits), strict=True):
        results = (result,) if limits is None else result
        for index, row in enumerate(results):
            output_path = item.output_path if index == 0 else item.output_path.with_name(
                f"{item.output_path.stem}_history_{row.history_limit}{item.output_path.suffix}"
            )
            print(write_markdown(row, output_path))
