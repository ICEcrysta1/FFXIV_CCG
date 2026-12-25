"""单报告下载编排。"""

import logging
import os
from concurrent.futures import ThreadPoolExecutor

from ccg_config.json_br import JSON_BROTLI_SUFFIX, is_brotli_json, write_json_br

from ..api.client import FFLogsV2Client
from ..api.validation import _validate_report_code
from ..contracts.events import _attach_analysis_events
from ..contracts.report import (
    FightInfo,
    ReportMeta,
    _build_download_payload,
    _find_fight,
)
from ..io.filenames import _build_output_filename
from ..io.urls import parse_fflogs_url

logger = logging.getLogger(__name__)


def download_single(
    client: FFLogsV2Client, *, url: str | None, report: str | None, fight_id: int, source_id: int | None,
    output: str | None, output_dir: str, mode: str,
) -> str:
    """单报告下载。"""
    if output and not is_brotli_json(output):
        raise ValueError(f"FFLogs 输出文件必须以 {JSON_BROTLI_SUFFIX} 结尾")
    if url:
        parsed = parse_fflogs_url(url)
        report_code = parsed["report_code"]
        fight_id = parsed.get("fight_id", fight_id)
        source_id = parsed.get("source_id", source_id)
    elif report:
        report_code = _validate_report_code(report)
    else:
        raise ValueError("需要 report URL 或 --report 参数")

    logger.info("目标: report=%s fight=%s source=%s", report_code, fight_id, source_id)

    logger.info("拉取战斗列表...")
    meta = client.get_report_fights(report_code)
    fight = _find_fight(meta, fight_id) if fight_id else None
    if fight_id and fight is None:
        raise ValueError(f"报告中不存在 fight={fight_id}")
    result = _build_download_payload(meta, fight, source_id)

    if fight:
        logger.info("选定战斗: [%d] %s", fight.id, fight.name)
    else:
        logger.info("共 %d 场战斗, 全部保留", len(meta.fights))

    with ThreadPoolExecutor(max_workers=1) as damage_pool:
        _fetch_contents(client, meta, fight, source_id, mode, result, damage_pool=damage_pool)
    output_path = output or os.path.join(
        output_dir, _build_output_filename(report_code, result["fight_id"], source_id),
    )
    write_json_br(output_path, result)
    logger.info("已写入 -> %s", output_path)
    return output_path


def _fetch_contents(
    client: FFLogsV2Client, meta: ReportMeta, fight: FightInfo | None,
    source_id: int | None, mode: str, result: dict, *, damage_pool: ThreadPoolExecutor,
) -> None:
    if mode == "damage-only":
        if not fight or not source_id:
            raise ValueError("拉取伤害表需要 --fight 和 --source")
        result["damage_table"] = client.get_damage_table(meta.code, fight, source_id)
        return
    damage = (
        damage_pool.submit(client.get_damage_table, meta.code, fight, source_id)
        if mode != "events-only" and source_id and fight else None
    )
    try:
        # 分析器需要整场事实，选定玩家只用于训练索引与伤害表。
        if fight:
            events = client.get_fight_events(meta.code, fight, require_complete=True)
        else:
            events = client.get_report_events(
                meta.code, end_time=meta.report["end"] - meta.report["start"], require_complete=True,
            )
    finally:
        if damage is not None:
            try:
                result["damage_table"] = damage.result()
            except Exception as error:  # noqa: BLE001 -- 伤害表失败时仍保留完整事件
                logger.warning("伤害表获取失败: %s", error)
    _attach_analysis_events(result, events)
