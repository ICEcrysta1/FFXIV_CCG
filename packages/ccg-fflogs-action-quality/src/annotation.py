"""调用 Node 分析器，验证结果并原子保存完整标注 JSON。"""

from __future__ import annotations

import json
import re
from concurrent.futures import CancelledError
from contextlib import nullcontext
from pathlib import Path
from threading import Event

from ccg_config.json_br import read_json_br, write_json_br
from ccg_config.project import resolve_project_path
from ccg_config.versions import require_action_quality_version
from ccg_contracts.policy import load_policy_config
from ccg_fflogs_action_quality.config import BridgeConfig
from ccg_runtime.data.layout import find_source_stage, map_dataset_output_path

from .node_pool import NodePool


def default_raw_root() -> Path:
    """从模型输入阶段定位同级 raw，避免重复评估 annotated 文件。"""
    source = resolve_project_path(load_policy_config()["raw_data_dir"])
    stage = find_source_stage(source)
    if stage is None or stage.name == "raw":
        return source
    return stage.with_name("raw") / source.relative_to(stage)


def _check_cancelled(stop: Event | None) -> None:
    if stop is not None and stop.is_set():
        raise CancelledError("标注已取消")


def _report_code(raw: dict) -> object:
    """与 Node 的 nullish fallback 保持相同的报告身份语义。"""
    code = raw.get("report_code")
    return code if code is not None else raw.get("code")


def annotation_is_current(source: Path, output: Path, *, commit: str | None) -> bool:
    """仅当原始内容与分析器版本一致时复用已有产物。"""
    if commit is None or not output.is_file():
        return False
    try:
        raw_bytes = read_json_br(source, raw=True)
        annotated_bytes = read_json_br(output, raw=True).rstrip()
        raw = json.loads(raw_bytes)
        selected, job_tag = _validate_source(raw)
        # 正式 writer 仅在 raw 对象末尾追加 analysis；字节前缀相同即可证明
        # 全部原始字段一致，避免再创建一整份事件对象并逐字段比较。
        prefix = raw_bytes.rstrip()[:-1] + b',"analysis":'
        if annotated_bytes.startswith(prefix) and annotated_bytes.endswith(b"}"):
            analysis = json.loads(annotated_bytes[len(prefix):-1])
        else:
            # 非规范排版、字段重排及旧产物仍沿用原有语义相等校验。
            annotated = json.loads(annotated_bytes)
            if not isinstance(annotated, dict):
                return False
            analysis = annotated.pop("analysis", None)
            if annotated != raw:
                return False
        _validate_analysis(analysis, raw, selected)
        return analysis.get("job_tag") == job_tag and analysis["engine"].get("commit") == commit
    except (OSError, TypeError, ValueError, UnicodeError, KeyError):
        return False


def _validate_analysis(analysis: dict, raw: dict, selected: int) -> None:
    if not isinstance(analysis, dict):
        raise TypeError("analysis result must be a JSON object")
    for field in ("source", "time_basis", "actor", "engine"):
        if not isinstance(analysis.get(field), dict):
            raise TypeError(f"analysis {field} must be a JSON object")
    suggestions = analysis.get("fight_labels")
    if not isinstance(suggestions, list):
        raise TypeError("analysis fight_labels must be a list")
    for suggestion in suggestions:
        if not isinstance(suggestion, dict):
            raise TypeError("analysis fight label must be a JSON object")
        if "severity" not in suggestion:
            raise ValueError("analysis fight label lacks severity")
    require_action_quality_version(analysis)
    if (
        analysis["source"].get("fight_id") != raw.get("fight_id")
        or analysis["source"].get("report_code") != _report_code(raw)
    ):
        raise ValueError("analysis source or schema mismatch")
    if "severity_weights" in analysis or any("severity_weight" in label for label in suggestions):
        raise ValueError("analysis contains obsolete model quality weights")
    basis = analysis["time_basis"]
    if basis.get("unit") != "ms" or basis.get("origin") != "pull_start":
        raise ValueError("analysis time basis mismatch")
    if analysis["actor"].get("id") != str(selected) or analysis.get("module_errors") != []:
        raise ValueError("analysis actor mismatch or failed modules")
    if analysis.get("status") != "annotated" or analysis.get("training_ready") is not False:
        raise ValueError("analysis status mismatch")


def _validate_source(raw: dict) -> tuple[int, str]:
    if not isinstance(raw, dict) or not raw.get("events") or raw.get("events_complete") is not True:
        raise ValueError("analysis requires a complete raw report with events")
    if "analysis" in raw:
        raise ValueError("input already contains analysis; select the original raw JSON")
    selected = raw.get("source_id")
    if isinstance(selected, bool) or not isinstance(selected, int) or selected <= 0:
        raise ValueError("source_id must be a positive integer")
    return selected, _selected_job(raw, selected)


def _selected_job(raw: dict, source_id: int) -> str:
    actors = [actor for actor in raw.get("friendlies", []) if actor.get("id") == source_id]
    if len(actors) != 1 or not isinstance(actors[0].get("type"), str):
        raise ValueError(f"expected one friendly player with source ID {source_id}")
    job_tag = re.sub(r"(?<!^)(?=[A-Z])", "_", actors[0]["type"]).lower()
    if re.fullmatch(r"[a-z]+(?:_[a-z]+)*", job_tag) is None:
        raise ValueError("invalid player job type")
    return job_tag


def output_path_for_source(source: Path, output_root: Path | None, source_root: Path | None) -> Path:
    """仅决定评估阶段根目录，目录层级交由公共映射方法。"""
    if output_root is None:
        stage = find_source_stage(source.resolve())
        if stage is None or stage.name != "raw":
            raise ValueError("input outside raw requires --output-root")
        output_root = stage.parent / "annotated"
    output = map_dataset_output_path(source, output_root=output_root, source_root=source_root)
    if output == source.resolve():
        raise ValueError("analysis output must not replace its raw input")
    return output


def annotate_file(
    source: Path, *, config: BridgeConfig, output_root: Path | None = None,
    source_root: Path | None = None,
    stop: Event | None = None,
    pool: NodePool | None = None,
) -> Path:
    """成功后新增 analysis，原始字段与 events 保持不变；失败不覆盖旧结果。"""
    _check_cancelled(stop)
    source = source.resolve()
    output = output_path_for_source(source, output_root, source_root)
    content = read_json_br(source, raw=True)
    raw = json.loads(content)
    selected, job_tag = _validate_source(raw)
    with NodePool(config, workers=1) if pool is None else nullcontext(pool) as client:
        analysis = client.annotate({"source_json": content.decode("utf-8"), "source_id": selected}, stop=stop)
    _validate_analysis(analysis, raw, selected)
    if read_json_br(source, raw=True) != content:
        raise ValueError("raw input changed during analysis")
    analysis["engine"]["commit"] = client.config.analyzer_commit
    analysis["job_tag"] = job_tag
    _check_cancelled(stop)
    write_json_br(output, {**raw, "analysis": analysis})
    return output
