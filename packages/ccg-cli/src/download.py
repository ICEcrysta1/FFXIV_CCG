"""校验 FFLogs 下载参数，管理认证、请求中断与连接释放。"""

import argparse
import logging
import os
import signal
import sys

from ccg_fflogs_download.api.client import FFLogsV2Client
from ccg_fflogs_download.config.encounters import resolve_download_encounter
from ccg_fflogs_download.config.environment import _load_dotenv
from ccg_fflogs_download.config.validation import _validate_integer
from ccg_fflogs_download.download.batch import _cmd_batch
from ccg_fflogs_download.download.encounters import _cmd_encounters
from ccg_fflogs_download.download.single import _cmd_single

logger = logging.getLogger(__name__)


def run(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    if args.command == "batch":
        try:
            for field, minimum in (("count", 1), ("max_pages", 1), ("bracket", 0)):
                _validate_integer(getattr(args, field), field, minimum=minimum)
            if args.partition is not None:
                _validate_integer(args.partition, "partition", minimum=1)
        except (TypeError, ValueError) as error:
            parser.error(str(error))
        if args.target is not None:
            if args.encounter is not None or args.output is not None or args.zone is not None:
                parser.error("副本代号不能与 --encounter、--zone 或 --output 同时使用")
            try:
                resolve_download_encounter(args.target)
            except (TypeError, ValueError) as error:
                parser.error(str(error))
        elif args.encounter is not None and args.output is None:
            parser.error("batch 下载需要 --output raw/<副本>")

    _load_dotenv()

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
        if args.command == "batch" else (FFLogsV2Client(client_id, client_secret),)
    )

    def _on_interrupt(signum, frame):
        logger.info("收到 Ctrl+C，正在停止...")
        for client in clients:
            client.cancel()

    previous_handler = signal.signal(signal.SIGINT, _on_interrupt)
    try:
        if args.command == "batch":
            _cmd_batch(clients[0], clients[1], args)
        elif args.command == "encounters":
            _cmd_encounters(clients[0], args)
        else:
            _cmd_single(clients[0], args)
    finally:
        signal.signal(signal.SIGINT, previous_handler)
        for client in clients:
            client.close()
