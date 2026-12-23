"""验证增量标注、强制重跑、并发调度和中断处理。"""

import signal
import time
from threading import Barrier

import pytest
from ccg_cli import annotate as cli
from ccg_cli import menu
from ccg_fflogs_action_quality import config, runner
from ccg_runtime.json_io import atomic_write_json, read_json

from tests import _action_quality_fixtures as fixtures

raw_file = fixtures.raw_file
bridge_config = fixtures.bridge_config
lifecycle_node = fixtures.lifecycle_node
launched_nodes = fixtures.launched_nodes


def test_incremental_skip_requires_matching_source_and_engine(raw_file, bridge_config, monkeypatch):
    fixtures.fake_process(monkeypatch)
    output = runner.annotate_file(raw_file, config=bridge_config)
    assert runner.annotation_is_current(raw_file, output, commit="test-commit")
    assert not runner.annotation_is_current(raw_file, output, commit="other-commit")
    legacy = read_json(output)
    legacy["analysis"]["bridge_version"] = 2
    legacy["analysis"]["severity_weights"] = {"medium": 0.5}
    legacy["analysis"]["fight_labels"][0]["severity_weight"] = 0.5
    atomic_write_json(output, legacy)
    assert not runner.annotation_is_current(raw_file, output, commit="test-commit")
    atomic_write_json(output, {**read_json(raw_file),
                              "analysis": {**legacy["analysis"], "bridge_version": 4}})
    assert not runner.annotation_is_current(raw_file, output, commit="test-commit")
    output = runner.annotate_file(raw_file, config=bridge_config)
    assert runner.annotation_is_current(raw_file, output, commit="test-commit")

    monkeypatch.setattr(cli, "load_bridge_config", lambda: bridge_config)
    monkeypatch.setattr(cli, "analyzer_commit", lambda _config: "test-commit")
    monkeypatch.setattr(cli, "annotate_file", lambda *_args, **_kwargs: pytest.fail("valid output must skip Node"))
    assert menu.main(["--action", "annotate", str(raw_file)]) == 0

    raw = read_json(raw_file)
    raw["ranking"]["percentile"] = 4.0
    atomic_write_json(raw_file, raw)
    assert not runner.annotation_is_current(raw_file, output, commit="test-commit")
    reruns = []
    monkeypatch.setattr(cli, "annotate_file", lambda source, **_kwargs: reruns.append(source) or output)
    assert menu.main(["--action", "annotate", str(raw_file)]) == 0
    assert reruns == [raw_file]


def test_cli_inventory_only_queues_stale_and_new_files(raw_file, bridge_config, monkeypatch, caplog):
    """全部预检完成后才启动分析；未变化的产物不再解压比对。"""
    fixtures.fake_process(monkeypatch)
    sources = [raw_file, raw_file.with_name("b.json.br"), raw_file.with_name("z.json.br")]
    for source in sources:
        source.write_bytes(raw_file.read_bytes())
        runner.annotate_file(source, config=bridge_config)
    monkeypatch.setattr(cli, "load_bridge_config", lambda: bridge_config)
    monkeypatch.setattr(cli, "analyzer_commit", lambda _config: "test-commit")
    assert menu.main(["--action", "annotate", str(raw_file.parent)]) == 0

    changed = read_json(sources[1])
    changed["ranking"]["percentile"] = 4.0
    atomic_write_json(sources[1], changed)
    new = raw_file.with_name("zz-new.json.br")
    new.write_bytes(raw_file.read_bytes())
    expected = {sources[1], new}
    prechecked, analyzed = set(), []
    original_check, original_annotate = cli.annotation_is_current, cli.annotate_file

    def check(source, destination, **kwargs):
        assert source in expected, "未变化的旧文件应直接使用索引"
        prechecked.add(source)
        return original_check(source, destination, **kwargs)

    def annotate(source, **kwargs):
        assert sources[1] in prechecked, "执行前应完成已有产物的完整预检；缺失产物直接进入队列"
        analyzed.append(source)
        return original_annotate(source, **kwargs)

    monkeypatch.setattr(cli, "annotation_is_current", check)
    monkeypatch.setattr(cli, "annotate_file", annotate)
    with caplog.at_level("INFO"):
        assert menu.main(["--action", "annotate", str(raw_file.parent)]) == 0
    assert set(analyzed) == expected
    assert "已有有效=2 待标注=2" in caplog.text
    monkeypatch.setattr(cli, "annotation_is_current", lambda *_a, **_kw: pytest.fail("全部索引命中"))
    monkeypatch.setattr(cli, "annotate_file", lambda *_a, **_kw: pytest.fail("没有待标注文件"))
    assert menu.main(["--action", "annotate", str(raw_file.parent)]) == 0


def test_cli_force_and_bounded_parallel_workers(raw_file, bridge_config, monkeypatch):
    monkeypatch.setattr(config.os, "sched_getaffinity", lambda _pid: {0, 1})
    second = raw_file.with_name("second.json.br")
    second.write_bytes(raw_file.read_bytes())
    barrier = Barrier(2, timeout=5)
    called = []

    def annotate(source, **_kwargs):
        called.append(source)
        barrier.wait()
        return source.with_name(source.name + ".annotated")

    monkeypatch.setattr(cli, "load_bridge_config", lambda: bridge_config)
    monkeypatch.setattr(cli, "analyzer_commit", lambda _config: pytest.fail("--force must bypass reuse lookup"))
    monkeypatch.setattr(cli, "annotate_file", annotate)
    assert menu.main(["--action", "annotate", str(raw_file.parent), "--force"]) == 0
    assert set(called) == {raw_file, second}


def test_cli_accepts_unset_model_variant(raw_file, bridge_config, monkeypatch, caplog):
    monkeypatch.delenv("FFXIV_MODEL_VARIANT", raising=False)
    monkeypatch.setattr(cli, "load_bridge_config", lambda: bridge_config)
    monkeypatch.setattr(cli, "annotate_file", lambda *args, **kwargs: raw_file.with_name("done.json"))
    assert menu.main(["--action", "annotate", str(raw_file)]) == 0
    assert "未设置 FFXIV_MODEL_VARIANT" not in caplog.text


@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGTERM])
def test_cli_repeated_interrupt_stops_running_nodes_and_pending_files(
    raw_file, bridge_config, lifecycle_node, launched_nodes, monkeypatch, tmp_path, signum,
):
    from dataclasses import replace

    for index in range(5):
        raw_file.with_name(f"pending-{index}.json.br").write_bytes(raw_file.read_bytes())
    output = runner.output_path_for_source(raw_file, None, None)
    atomic_write_json(output, {"existing": True})
    before = output.read_bytes()
    runtime = tmp_path / "blocked.cjs"
    runtime.write_text("setInterval(() => {}, 1000);", encoding="utf-8", newline="\n")
    monkeypatch.setattr(runner, "RUNTIME", runtime)
    bridge_config.analyzer_root.mkdir()
    real_pool = cli.NodePool
    monkeypatch.setattr(cli, "NodePool", lambda settings, **kwargs: real_pool(settings, runtime=runtime, **kwargs))
    monkeypatch.setattr(cli, "load_bridge_config", lambda: replace(bridge_config, node=lifecycle_node))
    original_wait = cli.wait
    previous_handler = signal.getsignal(signum)

    def interrupt(futures, **kwargs):
        deadline = time.monotonic() + 5
        while not launched_nodes and time.monotonic() < deadline:
            original_wait(futures, timeout=0.05)
        assert len(launched_nodes) == 1
        signal.raise_signal(signum)
        signal.raise_signal(signum)
        return original_wait(futures, **kwargs)

    monkeypatch.setattr(cli, "wait", interrupt)
    started = time.monotonic()
    assert menu.main(["--action", "annotate", str(raw_file.parent), "--force"]) == 130
    assert time.monotonic() - started < 8
    assert len(launched_nodes) == 1
    assert all(process.poll() is not None for process in launched_nodes)
    assert signal.getsignal(signum) == previous_handler
    assert output.read_bytes() == before
    assert list(output.parent.glob("*.json.br")) == [output]
