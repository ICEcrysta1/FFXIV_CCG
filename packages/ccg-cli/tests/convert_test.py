"""统一入口的转换配额、并发限制和失败处理。"""

from types import SimpleNamespace

import pytest
from ccg_cli import convert as convert_cli
from ccg_cli import menu


@pytest.mark.parametrize("workers", [2, 4, 17, 100])
def test_cli_training_selection_uses_model_quota(tmp_path, monkeypatch, workers):
    """统一入口按训练配置选择文件，训练入口不参与编译。"""
    run_config = SimpleNamespace(
        raw_data_dir=tmp_path / "annotated",
        max_files=8,
        validation_files=4,
        compiled_cache_shard_size=16,
        compiled_cache_max_shards=4,
    )
    calls = {}
    monkeypatch.setattr(convert_cli, "load_convert_fflogs_dotenv", lambda: None)
    monkeypatch.setenv("CONVERT_FFLOGS_WORKERS", str(workers))
    monkeypatch.setattr(convert_cli, "resolve_policy_model_config_path", lambda: tmp_path / "config.yaml")
    monkeypatch.setattr(convert_cli, "load_run_config", lambda _path: run_config)
    monkeypatch.setattr(convert_cli, "resolve_policy_model_job_tag", lambda _path: "black_mage")
    monkeypatch.setattr(convert_cli, "resolve_policy_model_variant", lambda _path: "artzip")
    monkeypatch.setattr(convert_cli, "resolve_convert_fflogs_job_tag", lambda _tag: "black_mage")
    monkeypatch.setattr(convert_cli, "resolve_policy_cache_dir", lambda _tag: tmp_path / ".cache")

    def prepare_both(path, **kwargs):
        calls.update(path=path, **kwargs)
        return [tmp_path / "done.json.br"], [tmp_path / "VAL" / "FRU" / "val.json.br"]

    monkeypatch.setattr(convert_cli, "prepare_training_and_validation_caches", prepare_both)
    assert menu.main(["--action", "convert"]) == 0
    assert calls["path"] == run_config.raw_data_dir
    assert calls["max_files"] == 8
    assert calls["max_workers"] == workers
    assert calls["validation_files"] == 4


@pytest.mark.parametrize("worker_source", ["env", "cli"])
@pytest.mark.parametrize("training_selection", [False, True])
def test_cli_rejects_workers_above_engine_capacity_before_compilation(
    tmp_path, monkeypatch, capsys, worker_source, training_selection,
):
    """环境和命令行的越界值均在选择文件或启动编译前失败。"""
    run_config = SimpleNamespace(
        raw_data_dir=tmp_path / "annotated", max_files=8, validation_files=4,
        compiled_cache_shard_size=16, compiled_cache_max_shards=4,
    )
    argv = ["--action", "convert"]
    if not training_selection:
        argv.append(str(tmp_path / "input.json.br"))
    if worker_source == "cli":
        argv.extend(["--workers", "101"])
    monkeypatch.setattr(convert_cli, "load_convert_fflogs_dotenv", lambda: None)
    monkeypatch.setenv("CONVERT_FFLOGS_WORKERS", "101" if worker_source == "env" else "4")
    monkeypatch.setattr(convert_cli, "resolve_policy_model_config_path", lambda: tmp_path / "config.yaml")
    monkeypatch.setattr(convert_cli, "load_run_config", lambda _path: run_config)
    monkeypatch.setattr(convert_cli, "resolve_policy_model_job_tag", lambda _path: "black_mage")
    monkeypatch.setattr(convert_cli, "resolve_policy_model_variant", lambda _path: "artzip")
    monkeypatch.setattr(convert_cli, "resolve_convert_fflogs_job_tag", lambda _tag: "black_mage")
    monkeypatch.setattr(convert_cli, "resolve_policy_cache_dir", lambda _tag: tmp_path / ".cache")

    def reject_work(*_args, **_kwargs):
        pytest.fail("越界并发数不得进入文件选择或缓存编译")

    for name in ("_resolve_input_files", "load_precision_config", "precompile_raw_training_caches",
                 "prepare_training_and_validation_caches"):
        monkeypatch.setattr(convert_cli, name, reject_work)
    with pytest.raises(SystemExit) as error:
        menu.main(argv)
    assert error.value.code == 2
    message = capsys.readouterr().err
    assert "workers" in message.lower()
    assert "100" in message


def test_cli_fails_when_annotated_inputs_produce_no_compiled_cache(tmp_path, monkeypatch):
    source = tmp_path / "annotated" / "FRU" / "00-10" / "old_schema.json.br"
    source.parent.mkdir(parents=True)
    source.write_text("{}", encoding="utf-8")
    run_config = SimpleNamespace(
        raw_data_dir=source.parent.parent.parent,
        compiled_cache_shard_size=16,
        compiled_cache_max_shards=16,
    )
    argv = [str(run_config.raw_data_dir), "--cache-root", str(tmp_path / ".cache")]
    monkeypatch.setattr(convert_cli, "load_convert_fflogs_dotenv", lambda: None)
    monkeypatch.setenv("CONVERT_FFLOGS_WORKERS", "3")
    monkeypatch.setattr(convert_cli, "resolve_policy_model_config_path", lambda: tmp_path / "config.yaml")
    monkeypatch.setattr(convert_cli, "load_run_config", lambda _path: run_config)
    monkeypatch.setattr(convert_cli, "resolve_policy_model_job_tag", lambda _path: "black_mage")
    monkeypatch.setattr(convert_cli, "resolve_policy_model_variant", lambda _path: "artzip")
    monkeypatch.setattr(convert_cli, "resolve_convert_fflogs_job_tag", lambda _tag: "black_mage")
    calls = {}
    monkeypatch.setattr(
        convert_cli, "precompile_raw_training_caches",
        lambda *_args, **kwargs: calls.update(kwargs) or [],
    )

    with pytest.raises(RuntimeError, match="均未编译成功"):
        menu.run_conversion(argv, default_training_selection=True)
    assert calls["max_workers"] == 3
    source.unlink()
    with pytest.raises(FileNotFoundError, match="没有找到 FFLogs JSON"):
        menu.run_conversion(argv, default_training_selection=True)
