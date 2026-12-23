"""校验 FFLogs 下载参数，管理认证、请求中断与连接释放。"""

import argparse
import logging
import os
import signal
import sys
from pathlib import Path

from ccg_fflogs_download import FFLogsV2Client
from ccg_fflogs_download.config.validation import validate_integer
from ccg_fflogs_download.download.batch import download_batch, resolve_batch_target
from ccg_fflogs_download.download.single import download_single

from common.configuration.environment import load_root_dotenv
from common.game.config import PROJECT_ROOT

logger = logging.getLogger(__name__)


def _show_encounters(client: FFLogsV2Client, *, zone: int | None) -> None:
    if zone is not None:
        entries = client.get_zone_encounters(zone)
        print(f"Zone {zone} encounters:")
    else:
        entries = client.get_zones()
        if not entries:
            print("无法获取区域列表")
            return
    print(f"{'ID':<6} 名称")
    print("-" * 40)
    for entry in entries:
        print(f"{entry['id']:<6} {entry['name']}")


def run(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    batch = args.command == "batch"
    if batch:
        try:
            for field, minimum in (("count", 1), ("max_pages", 1), ("bracket", 0)):
                validate_integer(getattr(args, field), field, minimum=minimum)
            if args.partition is not None:
                validate_integer(args.partition, "partition", minimum=1)
            if args.target is not None:
                if args.encounter is not None or args.output is not None or args.zone is not None:
                    parser.error("副本代号不能与 --encounter、--zone 或 --output 同时使用")
                encounter, output, spec_name = resolve_batch_target(args.target, args.spec_name)
            elif args.encounter is not None:
                if args.output is None:
                    parser.error("batch 下载需要 --output raw/<副本>")
                encounter, output, spec_name = args.encounter, Path(args.output), args.spec_name or "BlackMage"
            elif args.zone is not None:
                batch = False
            else:
                parser.error("需要副本代号、--encounter 或 --zone 参数")
        except (TypeError, ValueError) as error:
            parser.error(str(error))

    load_root_dotenv(PROJECT_ROOT)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    client_id = os.environ.get("FFLOGS_V2_CLIENT_ID")
    client_secret = os.environ.get("FFLOGS_V2_CLIENT_SECRET")
    if not client_id or not client_secret:
        print(
            "错误: 缺少 FFLogs V2 API 凭证.\n"
            "  设置环境变量 FFLOGS_V2_CLIENT_ID 和 FFLOGS_V2_CLIENT_SECRET.\n"
            "  在 FFLogs -> 我的 -> API 获取 V2 Client ID 和 Client Secret.",
            file=sys.stderr,
        )
        sys.exit(1)

    clients = (
        (FFLogsV2Client(client_id, client_secret, server_region="CN"),
         FFLogsV2Client(client_id, client_secret, server_region="NA"))
        if batch else (FFLogsV2Client(client_id, client_secret),)
    )

    def _on_interrupt(signum, frame):
        logger.info("收到 Ctrl+C，正在停止...")
        for client in clients:
            client.cancel()

    previous_handler = signal.signal(signal.SIGINT, _on_interrupt)
    try:
        if batch:
            download_batch(
                *clients, encounter=encounter, output=output, spec_name=spec_name, count=args.count,
                metric=args.metric, partition=args.partition, bracket=args.bracket,
                max_pages=args.max_pages, mode=args.mode,
            )
        elif args.command == "single":
            path = download_single(
                clients[0], url=args.url, report=args.report, fight_id=args.fight, source_id=args.source,
                output=args.output, output_dir=args.output_dir,
                mode="damage-only" if args.damage_only else "events-only" if args.events_only else "default",
            )
            print(f"输出文件: {path}")
        else:
            _show_encounters(clients[0], zone=args.zone)
    finally:
        signal.signal(signal.SIGINT, previous_handler)
        for client in clients:
            client.close()
