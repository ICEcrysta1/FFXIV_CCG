"""按历史百分位配额编排批量下载，复用单份报告保存流程。"""

import logging
import math
from pathlib import Path

from ccg_runtime.file_inventory import FileInventory
from ccg_runtime.json_io import JSON_BROTLI_SUFFIX, atomic_write_json, read_json

from common.configuration.environment import resolve_project_path
from common.data.layout import find_source_stage, percentile_directory
from common.policy.config import (
    PROJECT_ROOT,
    load_policy_config,
    resolve_policy_model_config_path,
    resolve_policy_model_job_tag,
)

from ..api.client import FFLogsV2Client
from ..config.batch import load_validation_ratio
from ..config.constants import DOWNLOAD_SCHEMA_VERSION
from ..config.encounters import resolve_download_encounter
from ..contracts.rankings import (
    HistoricalReport,
    _is_anonymous_name,
    _is_anonymous_report,
)
from ..contracts.report import _build_download_payload, _find_fight
from ..io.filenames import _build_batch_output_filename
from .sampling import _allocate_percentile_quotas, _iter_historical_reports
from .single import _fetch_contents

logger = logging.getLogger(__name__)


def resolve_batch_target(alias: str, spec_name: str | None) -> tuple[int, Path, str]:
    """按副本代号和当前模型定位下载目录及职业。"""
    target = resolve_download_encounter(alias)
    model_path = resolve_policy_model_config_path()
    configured_source = resolve_project_path(
        load_policy_config(model_path)["raw_data_dir"], project_root=PROJECT_ROOT,
    )
    stage = find_source_stage(configured_source)
    if stage is None:
        raise ValueError(f"模型输入目录不属于 raw/annotated 阶段：{configured_source}")
    if spec_name is None:
        job_tag = resolve_policy_model_job_tag(model_path)
        spec_name = "".join(part.capitalize() for part in job_tag.split("_"))
    logger.info("副本 %s：Zone %d / Encounter %d / %s，职业 %s",
                target.alias, target.zone_id, target.encounter_id, target.group, spec_name)
    return target.encounter_id, stage.with_name("raw") / target.alias, spec_name


def download_batch(
    training_client: FFLogsV2Client, validation_client: FFLogsV2Client, *,
    encounter: int, output: Path, spec_name: str, count: int, metric: str,
    partition: int | None, bracket: int, max_pages: int, mode: str,
) -> None:
    """国服训练均分十档，另取美服高分验证数据；失败只在同档补位。"""
    if training_client.server_region != "CN" or validation_client.server_region != "NA":
        raise ValueError("批量下载需要分别绑定 CN 训练与 NA 验证数据源")
    if output.parent.name != "raw" or output.name == "VAL":
        raise ValueError("--output 必须指向 raw/<副本> 目录")
    quotas = _allocate_percentile_quotas(count)
    validation_count = math.ceil(count * load_validation_ratio())
    validation_dir = output.parent / "VAL" / output.name
    details = training_client.get_encounter_details(encounter)
    print(f"\n{details['name']}：国服训练目标 {count} 份，按历史百分位分配：")
    for bucket, target in quotas.items():
        print(f"  {bucket}: {target}")
    selection = {
        "encounter_id": encounter, "spec_name": spec_name, "metric": metric,
        "partition": partition, "bracket": bracket,
    }
    for client, targets, directory in (
        (training_client, quotas, output),
        (validation_client, {"90-100": validation_count}, validation_dir),
    ):
        if training_client._cancelled or validation_client._cancelled:
            break
        if client is validation_client:
            print(f"\n美服验证目标 {validation_count} 份，仅取 90-100，保存到 {validation_dir}")
        reports = _iter_historical_reports(client, **selection, max_pages=max_pages)
        _stratified_batch_download(
            client, reports, targets, directory, mode, selection=selection,
            bucket_directories=client is training_client,
        )


def _download_identity(path, mode, selection):
    """本地预检和候选复用使用同一份查询条件和完整性判断。"""
    try:
        payload = read_json(path)
    except (OSError, ValueError, TypeError) as error:
        logger.warning("跳过无法复用的本地报告 %s: %s", path, error)
        return None
    if not isinstance(payload, dict):
        return None
    ranking = payload.get("ranking")
    code, fight_id, name = (payload.get(key) for key in ("report_code", "fight_id", "player_name"))
    if (payload.get("download_schema_version") != DOWNLOAD_SCHEMA_VERSION
            or not isinstance(ranking, dict)
            or any(key not in ranking or ranking[key] != value for key, value in selection.items())
            or payload.get("report_region") != selection["server_region"]
            or not isinstance(code, str) or not code or _is_anonymous_report(code)
            or type(fight_id) is not int or fight_id < 1
            or _is_anonymous_name(name)
            or type(payload.get("source_id")) is not int or payload["source_id"] < 1):
        return None
    if mode == "damage-only":
        complete = isinstance(payload.get("damage_table"), dict)
    else:
        events = payload.get("events")
        complete = (payload.get("events_complete") is True and payload.get("event_scope") == "fight"
                    and isinstance(events, list) and payload.get("event_count") == len(events))
    return [code, fight_id, name] if complete else None


def _download_report(
    client: FFLogsV2Client, record: HistoricalReport, output_path: Path, mode: str, selection: dict,
) -> str:
    code, fid, name = record.code, record.fight_id, record.player_name
    ranking = {**record.ranking_metadata(), **selection}
    if output_path.exists():
        if _download_identity(output_path, mode, ranking) == [code, fid, name]:
            logger.info("  -> 已存在，计入配额")
            return "existing"
        logger.warning("  旧文件不符合本次分档或完整性要求，重新下载: %s", output_path)

    meta = client.get_report_fights(code, player_fight_id=fid)
    expected_region = client.server_region
    if expected_region is not None and meta.region != expected_region:
        raise ValueError(f"报告地区 {meta.region!r} 与目标 {expected_region!r} 不符")
    sid = next((player.get("id") for player in meta.players if player.get("name") == name), None)
    if not sid:
        raise ValueError(f"未找到玩家 {name} 的 source ID")
    fight = _find_fight(meta, fid)
    if not fight:
        raise ValueError(f"未找到 fight={fid}")
    result = _build_download_payload(meta, fight, sid)
    result.update(player_name=name, player_dps=record.amount, ranking=ranking)
    if expected_region is not None:
        result["report_region"] = meta.region
    _fetch_contents(client, meta, fight, sid, mode, result)
    atomic_write_json(output_path, result)
    logger.info("  -> %s", output_path)
    return "success"


def _existing_local_inventory(
    output_dir: Path, quotas: dict[str, int], *, mode: str, selection: dict, bucket_directories: bool,
    inventory: FileInventory,
) -> tuple[dict[str, int], set[tuple[str, int, str]]]:
    """只把身份、地区、分档及下载完整性可信的本地文件计入配额。"""
    counts = dict.fromkeys(quotas, 0)
    seen: set[tuple[str, int, str]] = set()
    for bucket, quota in quotas.items():
        directory = percentile_directory(output_dir, bucket) if bucket_directories else output_dir
        for path in sorted(directory.glob(f"*{JSON_BROTLI_SUFFIX}")):
            identity = _indexed_download_identity(
                inventory, path, bucket=bucket, mode=mode, selection=selection,
            )
            if identity is None:
                continue
            key = tuple(identity)
            if key in seen:
                logger.warning("本地已有跨档重复报告，忽略额外副本：%s", path)
                continue
            seen.add(key)
            counts[bucket] = min(quota, counts[bucket] + 1)
    return counts, seen


def _indexed_download_identity(inventory, path, *, bucket, mode, selection):
    criteria = {**selection, "percentile_bucket": bucket}
    return inventory.check(
        path, context={"schema": DOWNLOAD_SCHEMA_VERSION, "mode": mode, "ranking": criteria},
        paths=[path], validate=lambda: (_download_identity(path, mode, criteria), ()),
    )


def _stratified_batch_download(
    client, reports, quotas, output_dir, mode="default", *, selection,
    bucket_directories=True,
):
    """分档下载；失败不占配额，不挪用其他区间填补缺额。"""
    selection = {**selection, "server_region": client.server_region}
    statistics = {"success": 0, "existing": 0, "failed": 0, "anonymous": 0}
    output_dir = Path(output_dir)
    for bucket in quotas:
        (percentile_directory(output_dir, bucket) if bucket_directories else output_dir).mkdir(
            parents=True, exist_ok=True,
        )
    with FileInventory(output_dir / ".download-inventory.json") as inventory:
        counts, seen = _existing_local_inventory(
            output_dir, quotas, mode=mode, selection=selection, bucket_directories=bucket_directories,
            inventory=inventory,
        )
        inventory.save()
        statistics["existing"] = sum(counts.values())
        logger.info("下载预检: 已有有效=%d 待补=%d", statistics["existing"], sum(quotas.values()) - statistics["existing"])
        if counts == quotas:
            reports = ()
        for record in reports:
            if client._cancelled:
                break
            bucket = record.bucket
            key = (record.code, record.fight_id, record.player_name)
            if bucket not in quotas or counts[bucket] >= quotas[bucket] or key in seen:
                continue
            seen.add(key)
            logger.info("[%s %d/%d] %s f=%d name=%s historical=%.2f",
                        bucket, counts[bucket] + 1, quotas[bucket], record.code,
                        record.fight_id, record.player_name, record.percentile)
            if _is_anonymous_name(record.player_name) or _is_anonymous_report(record.code):
                statistics["anonymous"] += 1
                continue
            try:
                directory = percentile_directory(output_dir, bucket) if bucket_directories else output_dir
                path = directory / _build_batch_output_filename(*key)
                status = _download_report(client, record, path, mode, selection)
                identity = _indexed_download_identity(inventory, path, bucket=bucket, mode=mode, selection=selection)
                if identity != list(key):
                    raise ValueError(f"下载后的报告未通过复核：{path}")
                statistics[status] += 1
                counts[bucket] += 1
            except Exception as error:  # noqa: BLE001 -- 单份失败后继续同档补位
                statistics["failed"] += 1
                logger.warning("  下载失败，继续同档补位: %s", error)
            if counts == quotas:
                break
    print("\n历史分档下载结果：" if bucket_directories else "\n验证集下载结果：")
    for bucket, target in quotas.items():
        missing = target - counts[bucket]
        print(f"  {bucket}: {counts[bucket]}/{target}" + (f"，缺 {missing} 份" if missing else ""))
    print(f"新下载={statistics['success']} 已有={statistics['existing']} 失败={statistics['failed']}")
    if counts != quotas:
        logger.warning("分档配额未完成；公开历史记录不足、分页上限、下载失败或中断均可能导致缺额")
    return {"counts": counts, **statistics}
