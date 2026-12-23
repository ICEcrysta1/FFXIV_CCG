"""raw FFLogs JSON 到训练 payload 的唯一入口。"""

from __future__ import annotations

from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from ccg_runtime.inprocess_backend import InProcessEngine
from ccg_runtime.json_io import JSON_BROTLI_SUFFIX, read_json

from ..config.constants import DEFAULT_DOWNTIME_GAP_SECONDS
from ..pipeline import convert_report_to_training_payload
from ..utils import build_skill_book, load_job_project_config


def convert_raw_file(
    input_path: Path,
    *,
    job_tag: str,
    source: int | None = None,
    encounter: str | None = None,
    downtime_gap: float = DEFAULT_DOWNTIME_GAP_SECONDS,
    engine: InProcessEngine,
    deduplicate_history: bool = False,
) -> tuple[dict[str, object] | None, Counter[tuple[int, str]]]:
    """读取一份 raw JSON，并直接返回内存训练 payload。"""
    if engine is None or engine.job_tag != job_tag:
        raise ValueError("raw conversion requires a matching shared engine")
    input_path = Path(input_path)
    payload = read_json(input_path)
    if not isinstance(payload, dict):
        raise TypeError(f"raw FFLogs payload must be a mapping: {input_path}")

    source_id = int(source or payload.get("source_id") or 10)
    fights_meta = payload.get("fights", [])
    encounter_name = encounter
    if encounter_name is None and isinstance(fights_meta, list) and fights_meta:
        first_fight = fights_meta[0]
        if isinstance(first_fight, dict):
            encounter_name = first_fight.get("name")

    report_code = str(payload.get("report_code", input_path.name.removesuffix(JSON_BROTLI_SUFFIX)))
    player_name = str(payload.get("player_name", "?"))
    project_config = load_job_project_config(job_tag)
    # 转换始终保留完整历史；只释放本文件的队列，共享引擎由批次持有。
    backend = engine.create_backend(max_history=None)
    try:
        return convert_report_to_training_payload(
            payload,
            backend=backend,
            project_config=project_config,
            skill_book=build_skill_book(project_config),
            source_id=source_id,
            encounter_name=encounter_name,
            report_code=report_code,
            player_name=player_name,
            generated_at=datetime.now(UTC).isoformat(),
            downtime_gap_seconds=float(downtime_gap),
            deduplicate_history=deduplicate_history,
        )
    finally:
        backend.close()
