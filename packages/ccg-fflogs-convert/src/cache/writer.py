"""把内存训练样本写成最终 compiled cache。"""

from __future__ import annotations

from collections.abc import Iterable
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

from ccg_config.versions import CACHE_FORMAT
from ccg_data.cache.compiled_cache import (
    CompiledCacheReader,
    CompiledShardCache,
    pack_compiled_shard,
)
from ccg_kernels.pytorch.backend import torch
from ccg_kernels.pytorch.serialization import write_pt
from ccg_runtime.data.file_inventory import FileInventory


def write_compiled_cache_stream(
    cache_path: Path,
    source_path: Path,
    *,
    source_stamp: dict[str, list[int] | None],
    signature: dict[str, object],
    config_dependencies: dict[str, object],
    reader,
    sample_batches: Iterable[list[dict[str, object]]],
    num_samples: int,
    vocab_signature: tuple[tuple[int, int], ...],
    shard_size: int,
    history_bank: dict[str, object],
    shard_cache: CompiledShardCache | None = None,
) -> CompiledCacheReader:
    """流式写入最终 compiled cache，避免保留整场样本列表。"""
    if shard_size < 1:
        raise ValueError("compiled cache shard_size must be >= 1")
    if num_samples < 0:
        raise ValueError("compiled cache num_samples must be >= 0")

    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    shard_files: list[str] = []
    written_samples = 0

    def shard_name(index: int) -> str:
        return f"{cache_path.stem}.shard-{index:05d}.pt"

    with TemporaryDirectory(dir=cache_path.parent) as temporary:
        staging = Path(temporary)
        for shard_index, shard_samples in enumerate(sample_batches):
            if len(shard_samples) > shard_size:
                raise ValueError("compiled cache sample batch exceeds shard_size")
            name = shard_name(shard_index)
            write_pt(staging / name, pack_compiled_shard(shard_samples, shard_index=shard_index))
            shard_files.append(name)
            written_samples += len(shard_samples)

        if written_samples != num_samples:
            raise ValueError(
                f"compiled cache sample count mismatch: wrote {written_samples}, expected {num_samples}"
            )

        payload = {
            "cache_format": CACHE_FORMAT,
            "source_path": str(Path(source_path).resolve()),
            "cache_signature": signature,
            "config_dependencies": config_dependencies,
            "schema": asdict(reader.schema),
            "job_tag": reader.job_tag,
            "fight_id": reader.fight_id,
            "num_samples": written_samples,
            "history_only_before": reader.history_only_before,
            # 回放使用原始场景时间线，分片中的 FP32 特征只供模型输入。
            "timeline": {
                "base_gcd": reader.base_gcd,
                "scene": reader.scene_tokens(0, float_dtype=torch.float64, int_dtype=torch.int32)[0],
            },
            "num_actions": reader.num_actions,
            "skill_feature_names": reader.skill_feature_names,
            "action_keys": tuple(reader.action_keys),
            "action_to_vocab_id": tuple(reader.action_to_vocab_id),
            "action_is_gcd": tuple(reader.action_is_gcd),
            "vocab_signature": vocab_signature,
            "shard_size": int(shard_size),
            "history_bank_id": str(cache_path.resolve()),
            "shard_files": shard_files,
            # 历史 bank 按 source 只保存一份；样本自身只保留 end/length 引用。
            "history_bank": history_bank,
            # 离散事件按首次可见样本索引，不扩宽技能词表和状态矩阵。
            "history_markers": reader.history_marker_bank,
        }
        compiled = CompiledCacheReader(
            payload,
            cache_path=cache_path,
            shard_cache=shard_cache if shard_cache is not None else CompiledShardCache(),
        )
        manifest = staging / "manifest.tmp"
        write_pt(manifest, payload)

        def verify_source():
            if source_stamp != FileInventory.snapshot([source_path]):
                raise ValueError(f"转换期间源文件发生变化：{source_path}")

        verify_source()
        # 旧分片用同文件系统的硬链接保留到清单发布成功，避免复制整份缓存。
        with ExitStack() as rollback:
            for shard in compiled.shard_paths:
                if shard.exists():
                    backup = staging / f"{shard.name}.old"
                    backup.hardlink_to(shard)
                    rollback.callback(backup.replace, shard)
                else:
                    rollback.callback(shard.unlink, missing_ok=True)
                (staging / shard.name).replace(shard)
            # 重编后分片可能变少，旧尾片与清单一起提交或回滚。
            index = len(shard_files)
            while (shard := cache_path.with_name(shard_name(index))).is_file():
                backup = shard.replace(staging / shard.name)
                rollback.callback(backup.replace, shard)
                index += 1
            verify_source()
            manifest.replace(cache_path)
            rollback.pop_all()
    return compiled
