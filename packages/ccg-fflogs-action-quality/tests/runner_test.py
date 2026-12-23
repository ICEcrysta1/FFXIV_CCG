"""验证标注合并、失败保护和 Node 进程生命周期。"""

import json
import os
import shutil
import signal
import subprocess
import sys
import time
from concurrent.futures import CancelledError
from pathlib import Path
from threading import Event, Thread, Timer
from types import SimpleNamespace

import pytest
from ccg_fflogs_action_quality import config, runner
from ccg_fflogs_action_quality.node_pool import NodePool
from ccg_fflogs_convert import (
    build_skill_book,
    convert_report_payload,
    load_job_project_config,
)
from ccg_fflogs_convert.extraction.extraction import _get_ability_id
from ccg_runtime.json_io import atomic_write_json, read_json

from tests import _action_quality_fixtures as fixtures

raw_file = fixtures.raw_file
bridge_config = fixtures.bridge_config
lifecycle_node = fixtures.lifecycle_node
launched_nodes = fixtures.launched_nodes


def test_merge_preserves_raw_and_uses_shared_stage_layout(raw_file, bridge_config, monkeypatch):
    original = raw_file.read_bytes()
    monkeypatch.setenv("FFLOGS_V2_CLIENT_SECRET", "not-forwarded")
    fixtures.fake_process(monkeypatch)
    output = runner.annotate_file(raw_file, config=bridge_config)
    assert output == raw_file.parents[3] / "annotated/FRU/00-10/fight.json.br"
    payload = read_json(output)
    analysis = payload.pop("analysis")
    assert "sha256" not in analysis["source"]
    assert analysis["fight_labels"][0]["severity"] == "medium"
    assert "severity_weight" not in analysis["fight_labels"][0]
    assert "severity_weights" not in analysis
    assert payload == read_json(raw_file)
    assert raw_file.read_bytes() == original
    assert output.read_bytes() != original


def test_dirty_analyzer_does_not_reuse_old_annotation(bridge_config, monkeypatch):
    replies = iter([
        SimpleNamespace(returncode=0, stdout="test-commit\n"),
        SimpleNamespace(returncode=0, stdout=" M src/parser/core/Parser.ts\n"),
    ])
    monkeypatch.setattr(runner.subprocess, "run", lambda *_args, **_kwargs: next(replies))
    assert runner.analyzer_commit(bridge_config) is None


@pytest.mark.parametrize("layout", ["canonical", "pretty", "reordered"])
def test_annotation_reuse_preserves_semantics_for_json_layouts(raw_file, bridge_config, monkeypatch, layout):
    import brotli

    fixtures.fake_process(monkeypatch)
    output = runner.annotate_file(raw_file, config=bridge_config)
    payload = read_json(output)
    if layout == "pretty":
        output.write_bytes(brotli.compress(json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")))
    elif layout == "reordered":
        atomic_write_json(output, dict(reversed(list(payload.items()))))
    else:
        original_loads = runner.json.loads
        decoded_event_lists = []

        def loads(content, *args, **kwargs):
            value = original_loads(content, *args, **kwargs)
            if isinstance(value, dict) and "events" in value:
                decoded_event_lists.append(value["events"])
            return value

        monkeypatch.setattr(runner.json, "loads", loads)
    assert runner.annotation_is_current(raw_file, output, commit="test-commit")
    if layout == "canonical":
        assert len(decoded_event_lists) == 1, "规范产物不得再创建第二份事件对象"
    payload["events"][0]["timestamp"] += 1
    atomic_write_json(output, payload)
    assert not runner.annotation_is_current(raw_file, output, commit="test-commit")


@pytest.mark.parametrize("error,wrong_source", [(True, False), (False, True)])
@pytest.mark.parametrize("use_pool", [False, True])
def test_invalid_analysis_preserves_existing_output(raw_file, bridge_config, monkeypatch, error, wrong_source, use_pool):
    output = runner.output_path_for_source(raw_file, None, None)
    atomic_write_json(output, {"existing": True})
    before = output.read_bytes()
    fixtures.fake_process(monkeypatch, error=error, wrong_source=wrong_source)
    with NodePool(bridge_config) as pool, pytest.raises(ValueError):
        runner.annotate_file(raw_file, config=bridge_config, pool=pool if use_pool else None)
    assert output.read_bytes() == before


def test_process_failure_does_not_publish(raw_file, bridge_config, monkeypatch):
    monkeypatch.setattr(runner, "_run_node", lambda *args, **kwargs: SimpleNamespace(returncode=1, stderr="broken module"))
    with pytest.raises(RuntimeError, match="broken module"):
        runner.annotate_file(raw_file, config=bridge_config)
    assert not runner.output_path_for_source(raw_file, None, None).exists()


@pytest.mark.parametrize("mutate", [
    lambda analysis: analysis.pop("fight_labels"),
    lambda analysis: analysis.update(fight_labels={}),
    lambda analysis: analysis["fight_labels"][0].pop("severity"),
    lambda analysis: analysis["fight_labels"].append(None),
    lambda analysis: analysis.update(source=None),
])
def test_malformed_node_result_fails_without_publishing(raw_file, bridge_config, monkeypatch, mutate):
    fixtures.fake_process(monkeypatch, mutate=mutate)
    with pytest.raises((TypeError, ValueError)):
        runner.annotate_file(raw_file, config=bridge_config)
    assert not runner.output_path_for_source(raw_file, None, None).exists()


@pytest.mark.parametrize("schema,origin", [(1, "pull_start"), (2, "report_start")])
def test_old_schema_or_wrong_time_origin_is_rejected(raw_file, bridge_config, monkeypatch, schema, origin):
    fixtures.fake_process(monkeypatch, schema=schema, origin=origin)
    with pytest.raises(ValueError):
        runner.annotate_file(raw_file, config=bridge_config)
    assert not runner.output_path_for_source(raw_file, None, None).exists()


@pytest.mark.parametrize("field,value", [("events_complete", False), ("source_id", True), ("source_id", 99)])
def test_invalid_raw_fails_before_starting_node(raw_file, bridge_config, monkeypatch, field, value):
    raw = read_json(raw_file)
    raw[field] = value
    atomic_write_json(raw_file, raw)
    def unexpected(*args, **kwargs):
        pytest.fail("invalid raw must not start Node")
    monkeypatch.setattr(runner, "_run_node", unexpected)
    with pytest.raises(ValueError):
        runner.annotate_file(raw_file, config=bridge_config)


def test_custom_root_keeps_encounter_and_bucket(tmp_path):
    source = tmp_path / "custom/FRU/00-10/a.json.br"
    assert runner.output_path_for_source(source, tmp_path / "evaluated", tmp_path / "custom") == tmp_path / "evaluated/FRU/00-10/a.json.br"
    with pytest.raises(ValueError, match="replace"):
        runner.output_path_for_source(source, tmp_path / "custom", tmp_path / "custom")


def test_validation_annotation_keeps_val_encounter_layout(tmp_path):
    source = tmp_path / "raw" / "VAL" / "FRU" / "a.json.br"
    assert runner.output_path_for_source(source, None, None) == (
        tmp_path / "annotated" / "VAL" / "FRU" / "a.json.br"
    )


def test_real_node_output_can_attach_exact_cast_labels(tmp_path):
    """显式提供本机 raw 路径时，贯通真实 Node 分析和转换。"""
    source_name = os.environ.get("ACTION_QUALITY_E2E_SOURCE")
    if not source_name:
        pytest.skip("set ACTION_QUALITY_E2E_SOURCE to a complete raw report for this integration test")
    source = Path(source_name)
    output = runner.annotate_file(source, config=config.load_bridge_config(), output_root=tmp_path / "annotated")
    report = read_json(output)
    analysis = report["analysis"]
    project = load_job_project_config(analysis["job_tag"])
    fight, _ = convert_report_payload(
        report,
        job_tag=analysis["job_tag"], project_config=project,
        skill_book=build_skill_book(project), source_id=report["source_id"],
        encounter_name="Integration", report_code=report["report_code"],
        player_name=report["player_name"], generated_at="2026-09-28T00:00:00Z",
    )
    assert fight is not None
    labelled = [action for action in fight["actions"] if action["quality_labels"]]
    assert labelled, "integration source must contain at least one enabled exact cast label"
    for action in labelled:
        event = report["events"][action["raw_event_index"]]
        assert event["type"] == "cast"
        assert action["skill_id"] == _get_ability_id(event)


def test_node_runtime_contracts():
    node = config.load_bridge_config().node
    if shutil.which(node) is None:
        pytest.skip(f"Node executable unavailable: {node}")
    cases = sorted((Path(__file__).parent / "runtime").rglob("*_test.cjs"))
    assert cases, "未找到 Node 运行时测试"
    result = subprocess.run(
        [node, "--test", *cases],
        capture_output=True, text=True, encoding="utf-8", timeout=15, check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_node_bootstrap_loads_lingui_without_writing_shared_jiti_cache(monkeypatch):
    settings = config.load_bridge_config()
    if (shutil.which(settings.node) is None or not settings.node_modules.is_dir()
            or not (settings.analyzer_root / "src/data/JOBS.ts").is_file()):
        pytest.skip("requires installed Node and analyzer dependencies")
    monkeypatch.setenv("JITI_CACHE", "true")
    script = r"""
const fs = require('fs');
const path = require('path');
const request = JSON.parse(fs.readFileSync(0, 'utf8'));
const blocked = path.join(require('os').tmpdir(), 'node-jiti');
const write = fs.writeFileSync;
fs.writeFileSync = function(filename, ...args) {
  if (typeof filename === 'string' && path.resolve(filename).startsWith(blocked + path.sep)) {
    const error = new Error('shared jiti cache is not writable');
    error.code = 'EPERM';
    throw error;
  }
  return write.call(this, filename, ...args);
};
require(request.bootstrap).bootstrap(request.analyzer_root, request.node_modules);
const {JOBS} = require(path.join(request.analyzer_root, 'src/data/JOBS.ts'));
process.stdout.write(JSON.stringify({cache: process.env.JITI_CACHE, jobs: Object.keys(JOBS).length}));
"""
    result = subprocess.run(
        [settings.node, "-e", script], input=json.dumps({
            "bootstrap": str(runner.RUNTIME.with_name("bootstrap.cjs")),
            "analyzer_root": str(settings.analyzer_root), "node_modules": str(settings.node_modules),
        }), capture_output=True, text=True, encoding="utf-8", timeout=30, check=False,
    )
    assert result.returncode == 0, result.stderr
    loaded = json.loads(result.stdout)
    assert loaded["cache"] == "false" and loaded["jobs"] > 0


@pytest.mark.parametrize("cancel", [False, True])
def test_node_timeout_or_cancel_reaps_process(lifecycle_node, launched_nodes, cancel):
    stop = Event()
    timer = Timer(0.4, stop.set)
    if cancel:
        timer.start()
    started = time.monotonic()
    try:
        with pytest.raises(CancelledError if cancel else subprocess.TimeoutExpired):
            runner._run_node(
                [lifecycle_node, "-e", "setInterval(() => {}, 1000)"],
                input="{}", timeout=30 if cancel else 0.4, stop=stop,
                text=True, encoding="utf-8",
            )
    finally:
        timer.cancel()
        if cancel:
            timer.join()
    assert time.monotonic() - started < 5
    assert len(launched_nodes) == 1
    assert launched_nodes[0].poll() is not None
    assert all(pipe.closed for pipe in (launched_nodes[0].stdin, launched_nodes[0].stdout, launched_nodes[0].stderr))


def test_node_polling_preserves_large_input_and_output(lifecycle_node, launched_nodes):
    code = """
      let input = '';
      process.stdin.setEncoding('utf8');
      process.stdin.on('data', chunk => input += chunk);
      process.stdin.on('data', () => { if (!input.endsWith('\\n')) return; setTimeout(() => {
        process.stderr.write('diagnostic'.repeat(20000));
        process.stdout.write(input.replace(/\\r?\\n$/, ''));
        process.exitCode = 0;
        process.stdin.destroy();
      }, 450); });
    """
    payload = "中文测试" * 100000
    result = runner._run_node(
        [lifecycle_node, "-e", code], input=payload, timeout=10,
        text=True, encoding="utf-8",
    )
    assert result.returncode == 0
    assert result.stdout == payload
    assert result.stderr == "diagnostic" * 20000
    assert launched_nodes[0].poll() == 0


def test_cancelled_annotation_does_not_start_node(raw_file, bridge_config, monkeypatch):
    stop = Event()
    stop.set()
    monkeypatch.setattr(runner, "_run_node", lambda *_args, **_kwargs: pytest.fail("取消后不得启动 Node"))
    with pytest.raises(CancelledError):
        runner.annotate_file(raw_file, config=bridge_config, stop=stop)
    assert not runner.output_path_for_source(raw_file, None, None).exists()


def test_cancellation_before_publish_preserves_output(raw_file, bridge_config, monkeypatch):
    output = runner.output_path_for_source(raw_file, None, None)
    atomic_write_json(output, {"existing": True})
    before = output.read_bytes()
    stop = Event()
    fixtures.fake_process(monkeypatch, mutate=lambda _analysis: stop.set())
    with pytest.raises(CancelledError):
        runner.annotate_file(raw_file, config=bridge_config, stop=stop)
    assert output.read_bytes() == before


@pytest.fixture
def isolated_runtime(tmp_path):
    runtime = tmp_path / "run.cjs"
    runtime.write_bytes(runner.RUNTIME.read_bytes())
    (tmp_path / "bootstrap.cjs").write_text(
        "exports.bootstrap = () => {};", encoding="utf-8", newline="\n",
    )
    (tmp_path / "analyze.cjs").write_text(
        "exports.analyze = async request => request;", encoding="utf-8", newline="\n",
    )
    return runtime


def test_runtime_pipe_protocol_returns_result(lifecycle_node, isolated_runtime):
    result = runner._run_node(
        [lifecycle_node, str(isolated_runtime)], input='{"source_id": 2}',
        timeout=5, text=True, encoding="utf-8",
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {"source_id": 2}


@pytest.mark.parametrize("busy", [False, True])
def test_node_exits_when_owner_is_killed(lifecycle_node, isolated_runtime, busy):
    if busy:
        isolated_runtime.with_name("analyze.cjs").write_text(
            "exports.analyze = async () => { require('fs').writeSync(1, 'ready\\n'); while (true) {} };",
            encoding="utf-8", newline="\n",
        )
    code = """
import subprocess, sys, time
node = subprocess.Popen(sys.argv[1:3], stdin=subprocess.PIPE, stdout=sys.stdout, stderr=sys.stderr)
print(node.pid, flush=True)
if sys.argv[3] == 'busy':
    node.stdin.write(b'{}\\n')
    node.stdin.flush()
time.sleep(60)
"""
    owner = subprocess.Popen(
        [sys.executable, "-c", code, lifecycle_node, str(isolated_runtime), "busy" if busy else "waiting"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8",
    )
    node_pid = None
    cleaned = False
    try:
        node_pid = int(owner.stdout.readline())
        if busy:
            ready = Event()
            lines = []
            def read_ready():
                lines.append(owner.stdout.readline())
                ready.set()
            reader = Thread(target=read_ready, daemon=True)
            reader.start()
            assert ready.wait(timeout=5)
            reader.join(timeout=1)
            assert lines == ["ready\n"]
        assert owner.poll() is None
        owner.kill()
        # Node 继承输出管道，只有它也退出后 communicate 才会返回。
        _, stderr = owner.communicate(timeout=5)
        cleaned = True
        assert not stderr
    finally:
        if owner.poll() is None:
            owner.kill()
        if not cleaned and node_pid is not None:
            try:
                os.kill(node_pid, signal.SIGTERM)
            except OSError:
                pass
        owner.communicate(timeout=5)
