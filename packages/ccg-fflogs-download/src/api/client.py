"""FFLogs V2 OAuth、GraphQL 查询、事件分页与排行 API。"""

import logging
from threading import Lock

from curl_cffi import requests as cf_requests

from ..contracts.report import FightInfo, ReportMeta, _adapt_report_metadata
from .validation import (
    _validate_alphanumeric,
    _validate_integer_list,
    _validate_ranking_metric,
    _validate_report_code,
    validate_integer,
)

DEFAULT_REQUEST_TIMEOUT = 30
BROWSER_FINGERPRINT = "chrome124"
MAX_EVENTS = 100_000

logger = logging.getLogger(__name__)


def _extract_report_players(details: object) -> list[dict]:
    """兼容 FFLogs playerDetails 的角色分组与列表两种结构。"""
    if not isinstance(details, dict):
        return []
    inner = details.get("data", details)
    if not isinstance(inner, dict):
        return []
    players_by_role = inner.get("playerDetails", inner)
    if isinstance(players_by_role, list):
        return players_by_role
    if not isinstance(players_by_role, dict):
        return []
    return [
        player
        for role in ("dps", "tanks", "healers", "tank", "healer")
        for player in players_by_role.get(role, [])
    ]


class FFLogsV2Client:
    """FFLogs V2 GraphQL API 客户端 (OAuth Client Credentials)。"""

    TOKEN_URL = "https://www.fflogs.com/oauth/token"
    GQL_URL = "https://www.fflogs.com/api/v2/client"
    CN_GQL_URL = "https://cn.fflogs.com/api/v2/client"

    def __init__(self, client_id: str, client_secret: str, *, server_region: str | None = None):
        if server_region not in (None, "CN", "NA"):
            raise ValueError(f"不支持的 FFLogs 数据源地区: {server_region!r}")
        self._client_id = client_id
        self._client_secret = client_secret
        self._server_region = server_region
        self._gql_url = self.CN_GQL_URL if server_region == "CN" else self.GQL_URL
        self._token: str | None = None
        self._token_lock = Lock()
        self._cancelled = False
        self._session: cf_requests.Session | None = None

    @property
    def server_region(self) -> str | None:
        """当前客户端固定的数据源地区。"""
        return self._server_region

    def _http_session(self) -> cf_requests.Session:
        """复用 curl_cffi 会话，各线程使用独立的 curl 连接。"""
        if self._session is None:
            self._session = cf_requests.Session()
        return self._session

    def close(self) -> None:
        """释放下载期间复用的 HTTP 连接。"""
        if self._session is not None:
            self._session.close()
            self._session = None

    def cancel(self):
        self._cancelled = True

    def _ensure_token(self) -> str:
        with self._token_lock:
            if self._token:
                return self._token
            resp = self._http_session().post(
                self.TOKEN_URL,
                json={
                    "grant_type": "client_credentials",
                    "client_id": self._client_id,
                    "client_secret": self._client_secret,
                },
                impersonate=BROWSER_FINGERPRINT,
                timeout=DEFAULT_REQUEST_TIMEOUT,
            )
            resp.raise_for_status()
            data = resp.json()
            self._token = data["access_token"]
            logger.info("V2 token 已获取，有效期 %ds", data.get("expires_in", 0))
            return self._token

    def query(self, gql: str, variables: dict | None = None) -> dict:
        """向当前数据源地区的固定端点执行 GraphQL 查询。"""
        token = self._ensure_token()
        payload: dict = {"query": gql}
        if variables:
            payload["variables"] = variables
        resp = self._http_session().post(
            self._gql_url,
            json=payload,
            headers={"Authorization": f"Bearer {token}"},
            impersonate=BROWSER_FINGERPRINT,
            timeout=DEFAULT_REQUEST_TIMEOUT,
        )
        resp.raise_for_status()
        data = resp.json()
        if "errors" in data:
            msgs = [e.get("message", "") for e in data["errors"]]
            logger.error("GQL 查询失败:\n%s", gql[:800])
            logger.error("GQL 错误详情: %s", data["errors"])
            raise RuntimeError(f"GQL errors: {msgs}")
        return data.get("data", {})

    # ---- 报告查询 ----

    def get_report_fights(
        self, report_code: str, *, player_fight_id: int | None = None,
    ) -> ReportMeta:
        """获取报告、战斗及角色元数据，生成离线分析报告上下文。"""
        report_code = _validate_report_code(report_code)
        if player_fight_id is not None:
            player_fight_id = validate_integer(player_fight_id, "player_fight_id", minimum=1)
        player_details_field = (
            f"playerDetails(fightIDs: [{player_fight_id}])"
            if player_fight_id is not None else ""
        )
        gql = f"""
        query {{
          reportData {{
            report(code: "{report_code}") {{
              title startTime endTime owner {{ name }} zone {{ id name }} region {{ compactName }}
              masterData(translate: true) {{
                lang actors {{ id gameID name type subType petOwner }}
              }}
              {player_details_field}
              fights {{
                id name encounterID startTime endTime combatTime difficulty kill size
                bossPercentage fightPercentage standardComposition gameZone {{ id name }}
                friendlyPlayers enemyPlayers
                friendlyNPCs {{ id instanceCount groupCount }}
                enemyNPCs {{ id instanceCount groupCount }}
                friendlyPets {{ id instanceCount groupCount }}
                enemyPets {{ id instanceCount groupCount }}
              }}
            }}
          }}
        }}
        """
        data = self.query(gql)
        report = data.get("reportData", {}).get("report", {})
        if not report:
            raise ValueError(f"报告不存在或无权读取: {report_code}")
        meta = _adapt_report_metadata(report_code, report)
        if player_fight_id is not None:
            meta.players = _extract_report_players(report.get("playerDetails"))
        return meta

    def _get_fight_players(self, report_code: str, fight_id: int) -> list[dict]:
        report_code = _validate_report_code(report_code)
        fight_id = validate_integer(fight_id, "fight_id", minimum=1)
        data = self.query(f"""query {{ reportData {{ report(code: "{report_code}") {{
            playerDetails(fightIDs: [{fight_id}])
        }} }} }}""")
        report = data.get("reportData", {}).get("report") or {}
        return _extract_report_players(report.get("playerDetails"))

    def get_report_events(
        self,
        report_code: str,
        fight_ids: list[int] | None = None,
        source_id: int | None = None,
        start_time: int = 0,
        end_time: int = 999999999999,
        max_pages: int = 50,
        *,
        require_complete: bool = False,
    ) -> list[dict]:
        """拉取报告事件（V2 分页）。"""
        report_code = _validate_report_code(report_code)
        max_pages = validate_integer(max_pages, "max_pages", minimum=1)
        filters = [f"endTime: {end_time}"]
        if source_id is not None:
            source_id = validate_integer(source_id, "source_id", minimum=1)
            filters.append(f"sourceID: {source_id}")
        if fight_ids:
            ids = _validate_integer_list(fight_ids, "fight_ids", minimum=1)
            filters.append(f"fightIDs: [{','.join(map(str, ids))}]")
        fixed_args = ", ".join(filters)
        all_events: list[dict] = []
        next_ts: int | None = start_time

        for _ in range(max_pages):
            if self._cancelled:
                raise RuntimeError("下载已取消，未保存不完整事件")
            requested_ts = next_ts
            gql = f"""
            query {{
              reportData {{
                report(code: "{report_code}") {{
                  events(startTime: {requested_ts}, {fixed_args} limit: 10000 includeResources: true
                         useAbilityIDs: false useActorIDs: true translate: true) {{
                    data
                    nextPageTimestamp
                  }}
                }}
              }}
            }}
            """
            data = self.query(gql)
            report = data.get("reportData", {}).get("report", {})
            events_wrapper = report.get("events") if report else None
            if not isinstance(events_wrapper, dict) or not isinstance(events_wrapper.get("data"), list):
                raise RuntimeError("FFLogs 未返回有效 events.data，不能视为完整空日志")  # noqa: TRY004 -- 上游响应不完整
            events = events_wrapper["data"]
            next_ts = events_wrapper.get("nextPageTimestamp")

            remaining_events = MAX_EVENTS - len(all_events)
            more = next_ts is not None and next_ts < end_time
            if len(events) > remaining_events or (len(events) == remaining_events and more):
                if require_complete:
                    raise RuntimeError(f"事件超过上限 {MAX_EVENTS}，未保存不完整分析输入")
                logger.warning("事件累计达到上限 %d，提前停止", MAX_EVENTS)
                events = events[:remaining_events]
                more = False
            all_events.extend(events)
            logger.info("获取到 %d 条事件 (累计 %d)", len(events), len(all_events))

            if not more:
                return all_events
            if next_ts <= requested_ts:
                raise RuntimeError("FFLogs 事件分页时间未前进")

        if require_complete:
            raise RuntimeError(f"事件分页超过上限 {max_pages}，未保存不完整分析输入")
        return all_events

    def get_fight_events(
        self, report_code: str, fight: FightInfo, source_id: int | None = None,
        *, require_complete: bool = False,
    ) -> list[dict]:
        """拉取一场战斗的全部事件。"""
        return self.get_report_events(
            report_code,
            fight_ids=[fight.id],
            source_id=source_id,
            start_time=fight.start_time,
            end_time=fight.end_time,
            require_complete=require_complete,
        )

    def get_damage_table(
        self, report_code: str, fight: FightInfo, source_id: int,
    ) -> dict:
        """拉取伤害表。"""
        gql = f"""
        query {{
          reportData {{
            report(code: "{report_code}") {{
              table(startTime: {fight.start_time}, endTime: {fight.end_time}, sourceID: {source_id}, fightIDs: [{fight.id}])
            }}
          }}
        }}
        """
        data = self.query(gql)
        report = data.get("reportData", {}).get("report", {})
        return report.get("table", {}) if report else {}

    # ---- 排名查询 ----

    def get_zone_encounters(self, zone_id: int) -> list[dict]:
        """获取 zone 下所有 encounter。"""
        gql = f"""
        query {{
          worldData {{ zone(id: {zone_id}) {{ encounters {{ id name }} }} }}
        }}
        """
        data = self.query(gql)
        zone = data.get("worldData", {}).get("zone", {})
        return (zone or {}).get("encounters", [])

    def get_zones(self) -> list[dict]:
        """获取所有可用副本区域列表。"""
        gql = """
        query {
          worldData { zones { id name } }
        }
        """
        data = self.query(gql)
        zones = data.get("worldData", {}).get("zones", [])
        return zones if isinstance(zones, list) else []

    def get_encounter_rankings(
        self,
        encounter_id: int,
        spec_name: str | None = None,
        class_name: str | None = None,
        bracket: int = 0,
        page: int = 1,
        metric: str = "dps",
        *,
        partition: int | None = None,
    ) -> dict:
        """获取 encounter 排行。"""
        encounter_id = validate_integer(encounter_id, "encounter_id", minimum=1)
        bracket = validate_integer(bracket, "bracket", minimum=0)
        page = validate_integer(page, "page", minimum=1)
        metric = _validate_ranking_metric(metric)
        if spec_name is not None:
            spec_name = _validate_alphanumeric(spec_name, "spec_name")
        if class_name is not None:
            class_name = _validate_alphanumeric(class_name, "class_name")
        if partition is not None:
            partition = validate_integer(partition, "partition", minimum=1)
        filters = []
        if spec_name:
            filters.append(f'specName: "{spec_name}"')
        if class_name:
            filters.append(f'className: "{class_name}"')
        if partition is not None:
            filters.append(f'partition: {partition}')
        if self.server_region is not None:
            filters.append(f'serverRegion: "{self.server_region}"')
        filter_str = ", ".join(filters)
        gql = f"""
        query {{
          worldData {{
            encounter(id: {encounter_id}) {{
              characterRankings(
                metric: {metric}
                bracket: {bracket}
                page: {page}
                {filter_str}
              )
            }}
          }}
        }}
        """
        data = self.query(gql)
        enc = data.get("worldData", {}).get("encounter", {})
        rankings = enc.get("characterRankings", {}) if enc else {}
        if isinstance(rankings, dict) and rankings.get("error"):
            raise RuntimeError(f"FFLogs rankings: {rankings['error']}")
        return rankings if isinstance(rankings, dict) else {}

    def get_encounter_details(self, encounter_id: int) -> dict:
        """获取副本的基础信息。"""
        encounter_id = validate_integer(encounter_id, "encounter_id", minimum=1)
        data = self.query(f"""query {{ worldData {{ encounter(id: {encounter_id}) {{
            id name
        }} }} }}""")
        encounter = data.get("worldData", {}).get("encounter")
        if not encounter:
            raise ValueError(f"副本不存在: {encounter_id}")
        return encounter

    def resolve_ranking_character_id(self, report_code: str, player_name: str, server_id: int) -> int | None:
        """无 Lodestone ID 的公开角色按姓名与服务器定位，避免同名角色混淆。"""
        report_code = _validate_report_code(report_code)
        server_id = validate_integer(server_id, "server_id", minimum=1)
        data = self.query(f"""query {{ reportData {{ report(code: "{report_code}") {{
            rankedCharacters {{ id name hidden server {{ id }} }}
        }} }} }}""")
        report = data.get("reportData", {}).get("report") or {}
        matches = [
            character["id"] for character in report.get("rankedCharacters", [])
            if character.get("name") == player_name and not character.get("hidden")
            and (character.get("server") or {}).get("id") == server_id
        ]
        return matches[0] if len(matches) == 1 else None

    def get_character_history(
        self, lodestone_id: int | None, encounter_id: int, *, spec_name: str,
        metric: str = "rdps", partition: int | None = None, character_id: int | None = None,
    ) -> dict:
        """读取 API 默认或指定分区的角色历史击杀，使用历史排名百分位。"""
        if lodestone_id is not None:
            lodestone_id = validate_integer(lodestone_id, "lodestone_id", minimum=1)
            selector = f"lodestoneID: {lodestone_id}"
        else:
            character_id = validate_integer(character_id, "character_id", minimum=1)
            selector = f"id: {character_id}"
        encounter_id = validate_integer(encounter_id, "encounter_id", minimum=1)
        partition_filter = ""
        if partition is not None:
            partition = validate_integer(partition, "partition", minimum=1)
            partition_filter = f"partition: {partition},"
        spec_name = _validate_alphanumeric(spec_name, "spec_name")
        metric = _validate_ranking_metric(metric)
        data = self.query(f"""query {{ characterData {{ character({selector}) {{
            id name hidden encounterRankings(encounterID: {encounter_id},
                specName: "{spec_name}", metric: {metric}, {partition_filter}
                timeframe: Historical)
        }} }} }}""")
        character = data.get("characterData", {}).get("character") or {}
        history = character.get("encounterRankings") or {}
        if history.get("error"):
            raise RuntimeError(f"FFLogs character history: {history['error']}")
        return {**character, "encounterRankings": history}
