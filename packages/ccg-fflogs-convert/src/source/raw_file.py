"""raw FFLogs JSON 到训练 payload 的唯一入口。"""

from __future__ import annotations

from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from ccg_config.json_br import JSON_BROTLI_SUFFIX, read_json_br
from ccg_fflogs_convert.config import DEFAULT_DOWNTIME_GAP_SECONDS
from ccg_runtime.engine.backend import InProcessEngine

from ..pipeline import convert_report_to_training_payload


def convert_raw_file(
    input_path: Path,
    *,
    job_tag: str,
    source: int | None = None,
    encounter: str | None = None,
    downtime_gap: float = DEFAULT_DOWNTIME_GAP_SECONDS,
    engine: InProcessEngine,
) -> tuple[dict[str, object] | None, Counter[tuple[int, str]]]:
    """读取一份 raw JSON，并直接返回内存训练 payload。"""
    if engine is None or engine.job_tag != job_tag:
        raise ValueError("raw conversion requires a matching shared engine")
    input_path = Path(input_path)
    payload = read_json_br(input_path)
    if not isinstance(payload, dict):
        raise TypeError(f"raw FFLogs payload must be a mapping: {input_path}")

    source_id = int(source or payload.get("source_id") or 10)
    fights_meta = payload.get("fights", [])
    encounter_name = encounter
    if encounter_name is None and isinstance(fights_meta, list) and fights_meta:
        first_fight = fights_meta[0]
        if isinstance(first_fight, dict):
            encounter_name = first_fight.get("name")

    return convert_report_to_training_payload(
        payload,
        engine=engine,
        source_id=source_id,
        encounter_name=encounter_name,
        report_code=str(payload.get("report_code", input_path.name.removesuffix(JSON_BROTLI_SUFFIX))),
        player_name=str(payload.get("player_name", "?")),
        generated_at=datetime.now(UTC).isoformat(),
        downtime_gap_seconds=downtime_gap,
    )
