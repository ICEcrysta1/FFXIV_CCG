"""分析与回放共用的只读参考场景选择。"""

from pathlib import Path

from ccg_contracts.action_space import ActionSpace
from ccg_contracts.skill_vocab import SkillVocab
from ccg_kernels.pytorch.precision import load_tensor_dtypes
from ccg_runtime.data.layout import PERCENTILE_BUCKETS, find_dataset_json_files

from ..encoding.normalizer import Normalizer
from .compiled_cache import CompiledShardCache, load_compiled_cache_for_source


def find_prepared_scene_source(
    raw_root: Path,
    *,
    cache_dir: Path,
    job_tag: str,
    cache_shard_size: int,
    expected_action_space: ActionSpace,
    normalizer: Normalizer | None = None,
    expected_skill_vocab: SkillVocab | None = None,
) -> Path:
    """优先从高百分位选择有效缓存对应的源文件，不触发编译。"""
    bucket_order = {bucket: index for index, bucket in enumerate(PERCENTILE_BUCKETS)}
    candidates = sorted(
        find_dataset_json_files(raw_root),
        key=lambda path: (bucket_order.get(path.parent.name, len(bucket_order)), str(path)),
    )
    if normalizer is None:
        normalizer = Normalizer()
    normalizer.ensure_job_resources(job_tag)
    precision = load_tensor_dtypes()
    int_dtype = precision.int_dtype
    float_dtype = precision.float_dtype
    shard_cache = CompiledShardCache(1)
    for source in candidates:
        reader = load_compiled_cache_for_source(
            source, cache_dir=cache_dir, normalizer=normalizer,
            int_dtype=int_dtype,
            float_dtype=float_dtype,
            shard_size=cache_shard_size,
            shard_cache=shard_cache,
            expected_action_space=expected_action_space,
            expected_skill_vocab=expected_skill_vocab,
        )
        if reader is not None and reader.num_samples > 0 and reader.job_tag == job_tag and reader.has_readable_shards():
            return source
    raise FileNotFoundError(
        f"没有可用的已编译参考场景：{raw_root}（缓存目录：{cache_dir}）；"
        "请先运行训练文件转换：./ffxiv_ccg.sh --action convert，"
        "或显式指定场景 JSON"
    )
