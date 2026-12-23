"""验证分析缓存的批量编译。"""

from __future__ import annotations

from ccg_models_analysis import cache_compilation


def test_model_analysis_cache_compilation_uses_inprocess_batch_api(monkeypatch, tmp_path):
    calls = []
    def compile(paths, **kwargs):
        calls.append((paths, kwargs))
        return paths
    monkeypatch.setattr("ccg_fflogs_convert.cache.precompile_raw_training_caches", compile)
    source = tmp_path / "source.json"
    cache_compilation.compile_raw_training_caches(
        source_paths=[source], cache_dir=tmp_path / "cache", cache_shard_size=768, job_tag="black_mage",
    )
    shared = object()
    cache_compilation.compile_raw_training_caches(
        source_paths=[source, tmp_path / "second.json", source], cache_dir=tmp_path / "cache",
        cache_shard_size=768, job_tag="black_mage", engine=shared, workers=2,
    )
    assert calls[0][0] == [source.resolve()]
    assert calls[0][1]["shard_size"] == 768
    assert len(calls[1][0]) == 2
    assert calls[1][1]["engine"] is shared
    assert calls[1][1]["max_workers"] == 2
