"""历史记录发现与十档百分位配额，不负责报告文件下载。"""

import logging
from collections import deque
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from functools import partial

from ccg_runtime.data.layout import PERCENTILE_BUCKETS

from ..api.client import FFLogsV2Client
from ..api.validation import validate_integer
from ..contracts.rankings import (
    HistoricalReport,
    _historical_report_from_rank,
    _is_anonymous_name,
    _is_anonymous_report,
)

logger = logging.getLogger(__name__)

CHARACTER_WORKERS = 10


def _allocate_percentile_quotas(total: int) -> dict[str, int]:
    """均分总量；不能整除十时，余数按高档到低档每档加一。"""
    total = validate_integer(total, "count", minimum=1)
    base, remainder = divmod(total, 10)
    return {
        bucket: base + (index < remainder)
        for index, bucket in enumerate(PERCENTILE_BUCKETS)
    }


def _ranking_character_seeds(entries):
    for entry in entries:
        if not isinstance(entry, dict) or entry.get("hidden") or entry.get("anonymous"):
            continue
        name = entry.get("name")
        code = (entry.get("report") or {}).get("code", "")
        if _is_anonymous_name(name) or _is_anonymous_report(code):
            continue
        try:
            lodestone_id = validate_integer(entry.get("lodestoneID", 0), "lodestone_id", minimum=0)
        except (TypeError, ValueError):
            continue
        server_id = (entry.get("server") or {}).get("id")
        if not lodestone_id and (not code or not server_id):
            continue
        identity = ("lodestone", lodestone_id) if lodestone_id else ("server", server_id, name)
        yield identity, (name, lodestone_id, server_id, code)


def _fetch_character_history(client, encounter_id, seed, seen_ids, *, spec_name, metric, partition):
    if client._cancelled:
        return None
    name, lodestone_id, server_id, code = seed
    try:
        character_id = None
        if not lodestone_id:
            character_id = client.resolve_ranking_character_id(code, name, server_id)
            if not character_id or character_id in seen_ids:
                return name, lodestone_id, character_id, {}
            if client._cancelled:
                return None
        character = client.get_character_history(
            lodestone_id or None, encounter_id, spec_name=spec_name, metric=metric,
            partition=partition, **({"character_id": character_id} if character_id else {}),
        )
        return name, lodestone_id, character.get("id") or character_id, character
    except Exception as error:  # noqa: BLE001 -- 一个角色失败不应阻止发现其他历史记录
        logger.warning("角色 %s 历史查询失败: %s", name, error)
        return None


def _iter_ranking_pages(client, encounter_id, *, spec_name, metric, partition, bracket, max_pages):
    for page in range(1, max_pages + 1):
        if client._cancelled:
            return
        logger.info("发现历史角色: encounter=%d partition=%s page=%d", encounter_id, partition, page)
        try:
            result = client.get_encounter_rankings(
                encounter_id, spec_name=spec_name, metric=metric,
                bracket=bracket, partition=partition, page=page,
            )
        except Exception as error:
            # 榜单失败必须暴露真实错误，不能伪装成配额不足。
            raise RuntimeError(
                f"地区 {client.server_region or '全部'}、分区 {partition} 的榜单查询失败: {error}"
            ) from error
        entries = result.get("rankings", [])
        has_more = bool(entries) and (
            result.get("hasMorePages") is True
            or ("hasMorePages" not in result and len(entries) >= 100)
        )
        yield entries
        if not has_more:
            break
    else:
        logger.warning("角色发现达到 %d 页上限；不足档位可提高 --max-pages", max_pages)


def _prefetch_character_histories(pool, fetch_history, seeds, seen_ids):
    pending = deque()
    submitted = set()
    for identity, seed in seeds:
        future = None
        # 重复角色等前一次结果；失败时仍可按榜单顺序尝试后续条目。
        if identity not in submitted:
            future = pool.submit(fetch_history, seed, frozenset(seen_ids))
            submitted.add(identity)
        pending.append((identity, seed, future))
        if len(pending) == CHARACTER_WORKERS:
            yield pending.popleft()
    yield from pending


def _iter_historical_reports(
    client: FFLogsV2Client,
    encounter_id: int,
    *,
    spec_name: str,
    metric: str,
    partition: int | None = None,
    bracket: int = 0,
    max_pages: int = 10,
) -> Iterator[HistoricalReport]:
    """在 API 默认或指定分区发现公开角色，再读取同分区的历史击杀。

    页数上限作用于角色发现榜单，不限制某个角色的历史记录数量。
    每名角色每档先提供一份；同角色的其余历史记录留到跨角色候选用尽后补位。
    严格按榜单顺序使用结果，只并行预取当前页的少量角色。
    """
    max_pages = validate_integer(max_pages, "max_pages", minimum=1)
    seen_characters = set()
    seen_ids = set()
    seen_reports = set()
    deferred_by_character: deque[deque[HistoricalReport]] = deque()
    fetch_history = partial(
        _fetch_character_history, client, encounter_id, spec_name=spec_name, metric=metric, partition=partition,
    )
    pages = _iter_ranking_pages(
        client, encounter_id, spec_name=spec_name, metric=metric, partition=partition,
        bracket=bracket, max_pages=max_pages,
    )
    with ThreadPoolExecutor(max_workers=CHARACTER_WORKERS) as pool:
        for entries in pages:
            seeds = (
                (identity, seed) for identity, seed in _ranking_character_seeds(entries)
                if identity not in seen_characters
            )
            for identity, seed, future in _prefetch_character_histories(pool, fetch_history, seeds, seen_ids):
                if client._cancelled:
                    return
                if identity in seen_characters:
                    continue
                history = future.result() if future is not None else fetch_history(seed, seen_ids)
                if client._cancelled:
                    return
                if history is None:
                    continue
                seen_characters.add(identity)
                ranked_name, lodestone_id, canonical_id, character = history
                if canonical_id:
                    if canonical_id in seen_ids:
                        continue
                    seen_ids.add(canonical_id)
                name = character.get("name") or ranked_name
                if character.get("hidden") or _is_anonymous_name(name):
                    continue
                used_buckets: set[str] = set()
                deferred_records: deque[HistoricalReport] = deque()
                for rank in character.get("encounterRankings", {}).get("ranks", []):
                    record = _historical_report_from_rank(
                        rank, player_name=name, lodestone_id=lodestone_id, spec_name=spec_name,
                        character_id=canonical_id,
                    )
                    if record is None:
                        continue
                    key = (record.code, record.fight_id, record.player_name)
                    if key in seen_reports:
                        continue
                    seen_reports.add(key)
                    if record.bucket in used_buckets:
                        deferred_records.append(record)
                    else:
                        used_buckets.add(record.bucket)
                        yield record
                if deferred_records:
                    deferred_by_character.append(deferred_records)

    # 公开角色不足时再轮流取同角色的剩余记录，避免某个人独占缺额。
    while deferred_by_character:
        if client._cancelled:
            return
        records = deferred_by_character.popleft()
        yield records.popleft()
        if records:
            deferred_by_character.append(records)
