"""验证标注合并、复用校验、失败保护与 Node 实际分析。"""

import json
import os
import shutil
import subprocess
from concurrent.futures import CancelledError
from pathlib import Path
from threading import Event

import pytest
from ccg_config.json_br import read_json_br, write_json_br
from ccg_config.project import PROJECT_ROOT
from ccg_contracts.game import SkillBook, load_project_config
from ccg_fflogs_action_quality import annotation, config, node_pool
from ccg_fflogs_action_quality.node_pool import NodePool
from ccg_fflogs_convert.extraction.actions import _get_ability_id
from ccg_fflogs_convert.pipeline import convert_report_payload
from ccg_fixtures import action_quality as fixtures
from ccg_training.bc.config import load_run_config

raw_file = fixtures.raw_file
bridge_config = fixtures.bridge_config


def test_merge_preserves_raw_and_uses_shared_stage_layout(raw_file, bridge_config, monkeypatch):
    original = raw_file.read_bytes()
    monkeypatch.setenv("FFLOGS_V2_CLIENT_SECRET", "not-forwarded")
    fixtures.fake_process(monkeypatch)
    output = annotation.annotate_file(raw_file, config=bridge_config)
    assert output == raw_file.parents[3] / "annotated/FRU/00-10/fight.json.br"
    payload = read_json_br(output)
    analysis = payload.pop("analysis")
    assert "sha256" not in analysis["source"]
    assert analysis["fight_labels"][0]["severity"] == "medium"
    assert "severity_weight" not in analysis["fight_labels"][0]
    assert "severity_weights" not in analysis
    assert payload == read_json_br(raw_file)
    assert raw_file.read_bytes() == original
    assert output.read_bytes() != original


def test_dirty_analyzer_cannot_stamp_a_clean_commit(raw_file, bridge_config, monkeypatch):
    from dataclasses import replace

    fixtures.fake_process(monkeypatch, mutate=lambda analysis: analysis["engine"].update(commit="test-commit"))
    output = annotation.annotate_file(raw_file, config=replace(bridge_config, analyzer_commit=None))
    assert read_json_br(output)["analysis"]["engine"]["commit"] is None
    assert not annotation.annotation_is_current(raw_file, output, commit="test-commit")


@pytest.mark.parametrize("layout", ["canonical", "pretty", "reordered"])
def test_annotation_reuse_preserves_semantics_for_json_layouts(raw_file, bridge_config, monkeypatch, layout):
    fixtures.fake_process(monkeypatch)
    output = annotation.annotate_file(raw_file, config=bridge_config)
    payload = read_json_br(output)
    if layout == "pretty":
        write_json_br(output, json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8"))
    elif layout == "reordered":
        write_json_br(output, dict(reversed(list(payload.items()))))
    else:
        original_loads = annotation.json.loads
        decoded_event_lists = []

        def loads(content, *args, **kwargs):
            value = original_loads(content, *args, **kwargs)
            if isinstance(value, dict) and "events" in value:
                decoded_event_lists.append(value["events"])
            return value

        monkeypatch.setattr(annotation.json, "loads", loads)
    assert annotation.annotation_is_current(raw_file, output, commit="test-commit")
    if layout == "canonical":
        assert len(decoded_event_lists) == 1, "规范产物不得再创建第二份事件对象"
    payload["events"][0]["timestamp"] += 1
    write_json_br(output, payload)
    assert not annotation.annotation_is_current(raw_file, output, commit="test-commit")


@pytest.mark.parametrize("error,wrong_source", [(True, False), (False, True)])
@pytest.mark.parametrize("use_pool", [False, True])
def test_invalid_analysis_preserves_existing_output(raw_file, bridge_config, monkeypatch, error, wrong_source, use_pool):
    output = annotation.output_path_for_source(raw_file, None, None)
    write_json_br(output, {"existing": True})
    before = output.read_bytes()
    fixtures.fake_process(monkeypatch, error=error, wrong_source=wrong_source)
    with NodePool(bridge_config) as pool, pytest.raises(ValueError):
        annotation.annotate_file(raw_file, config=bridge_config, pool=pool if use_pool else None)
    assert output.read_bytes() == before


def test_process_failure_does_not_publish(raw_file, bridge_config, monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("broken module")

    monkeypatch.setattr(NodePool, "annotate", fail)
    with pytest.raises(RuntimeError, match="broken module"):
        annotation.annotate_file(raw_file, config=bridge_config)
    assert not annotation.output_path_for_source(raw_file, None, None).exists()


def test_source_changed_during_analysis_does_not_publish(raw_file, bridge_config, monkeypatch):
    changed = read_json_br(raw_file)
    changed["events"][0]["timestamp"] += 1
    fixtures.fake_process(monkeypatch, mutate=lambda _: write_json_br(raw_file, changed))
    with pytest.raises(ValueError, match="raw input changed"):
        annotation.annotate_file(raw_file, config=bridge_config)
    assert not annotation.output_path_for_source(raw_file, None, None).exists()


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
        annotation.annotate_file(raw_file, config=bridge_config)
    assert not annotation.output_path_for_source(raw_file, None, None).exists()


@pytest.mark.parametrize("schema,origin", [(1, "pull_start"), (2, "report_start")])
def test_old_schema_or_wrong_time_origin_is_rejected(raw_file, bridge_config, monkeypatch, schema, origin):
    fixtures.fake_process(monkeypatch, schema=schema, origin=origin)
    with pytest.raises(ValueError):
        annotation.annotate_file(raw_file, config=bridge_config)
    assert not annotation.output_path_for_source(raw_file, None, None).exists()


@pytest.mark.parametrize("field,value", [("events_complete", False), ("source_id", True), ("source_id", 99)])
def test_invalid_raw_fails_before_starting_node(raw_file, bridge_config, monkeypatch, field, value):
    raw = read_json_br(raw_file)
    raw[field] = value
    write_json_br(raw_file, raw)
    def unexpected(*args, **kwargs):
        pytest.fail("invalid raw must not start Node")
    monkeypatch.setattr(NodePool, "annotate", unexpected)
    with pytest.raises(ValueError):
        annotation.annotate_file(raw_file, config=bridge_config)


def test_custom_root_keeps_encounter_and_bucket(tmp_path):
    source = tmp_path / "custom/FRU/00-10/a.json.br"
    assert annotation.output_path_for_source(source, tmp_path / "evaluated", tmp_path / "custom") == tmp_path / "evaluated/FRU/00-10/a.json.br"
    with pytest.raises(ValueError, match="replace"):
        annotation.output_path_for_source(source, tmp_path / "custom", tmp_path / "custom")


def test_validation_annotation_keeps_val_encounter_layout(tmp_path):
    source = tmp_path / "raw" / "VAL" / "FRU" / "a.json.br"
    assert annotation.output_path_for_source(source, None, None) == (
        tmp_path / "annotated" / "VAL" / "FRU" / "a.json.br"
    )


def test_real_node_output_can_attach_exact_cast_labels(tmp_path):
    """显式提供本机 raw 路径时，贯通真实 Node 分析和转换。"""
    source_name = os.environ.get("ACTION_QUALITY_E2E_SOURCE")
    if not source_name:
        pytest.skip("set ACTION_QUALITY_E2E_SOURCE to a complete raw report for this integration test")
    source = Path(source_name)
    output = annotation.annotate_file(source, config=config.load_bridge_config(), output_root=tmp_path / "annotated")
    report = read_json_br(output)
    analysis = report["analysis"]
    project = load_project_config(job_tag=analysis["job_tag"])
    fight, _ = convert_report_payload(
        report,
        job_tag=analysis["job_tag"], project_config=project,
        skill_book=SkillBook.from_project_config(project), source_id=report["source_id"],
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
        [settings.node, "-e", script], cwd=settings.analyzer_root, input=json.dumps({
            "bootstrap": str(node_pool.RUNTIME.with_name("bootstrap.cjs")),
            "analyzer_root": str(settings.analyzer_root), "node_modules": str(settings.node_modules),
        }), capture_output=True, text=True, encoding="utf-8", timeout=30, check=False,
    )
    assert result.returncode == 0, result.stderr
    loaded = json.loads(result.stdout)
    assert loaded["cache"] == "false" and loaded["jobs"] > 0


def test_cancelled_annotation_does_not_start_node(raw_file, bridge_config, monkeypatch):
    stop = Event()
    stop.set()
    monkeypatch.setattr(NodePool, "annotate", lambda *_args, **_kwargs: pytest.fail("取消后不得启动 Node"))
    with pytest.raises(CancelledError):
        annotation.annotate_file(raw_file, config=bridge_config, stop=stop)
    assert not annotation.output_path_for_source(raw_file, None, None).exists()


def test_cancellation_before_publish_preserves_output(raw_file, bridge_config, monkeypatch):
    output = annotation.output_path_for_source(raw_file, None, None)
    write_json_br(output, {"existing": True})
    before = output.read_bytes()
    stop = Event()
    fixtures.fake_process(monkeypatch, mutate=lambda _analysis: stop.set())
    with pytest.raises(CancelledError):
        annotation.annotate_file(raw_file, config=bridge_config, stop=stop)
    assert output.read_bytes() == before


@pytest.mark.parametrize("input_stage,expected", [
    ("raw", "raw"),
    ("annotated", "raw"),
    ("annotated/FRU/00-10", "raw/FRU/00-10"),
])
def test_default_analysis_input_uses_raw_stage(tmp_path, monkeypatch, input_stage, expected):
    monkeypatch.setattr("ccg_config.project.PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(annotation, "load_policy_config", lambda: {
        "raw_data_dir": f"data/human/job/black_mage/{input_stage}",
    })
    assert annotation.default_raw_root() == tmp_path / "data/human/job/black_mage" / expected


def test_artzip_model_defaults_to_annotated_for_conversion_and_training(monkeypatch):
    manifest = PROJECT_ROOT / "config/models/black_mage/artzip/config.yaml"
    run = load_run_config(manifest)
    assert run.raw_data_dir == PROJECT_ROOT / "data/human/job/black_mage/annotated"
    monkeypatch.setenv("FFXIV_JOB_TAG", "black_mage")
    monkeypatch.setenv("FFXIV_MODEL_VARIANT", "artzip")
    assert annotation.default_raw_root() == PROJECT_ROOT / "data/human/job/black_mage/raw"
