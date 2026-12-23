"""按标注参数预检输入，调度分析并回收工作进程。"""

import argparse
import logging
import signal
import subprocess
from concurrent.futures import FIRST_COMPLETED, CancelledError, ThreadPoolExecutor, wait
from pathlib import Path
from threading import Event

from ccg_fflogs_action_quality.config import (
    annotation_worker_count,
    default_raw_root,
    load_bridge_config,
)
from ccg_fflogs_action_quality.node_pool import NodePool
from ccg_fflogs_action_quality.runner import (
    analyzer_commit,
    annotate_file,
    annotation_is_current,
    output_path_for_source,
)
from ccg_fflogs_action_quality.scan import AnnotationInventory
from ccg_runtime.json_io import is_json_file

from common.data.layout import find_dataset_json_files

logger = logging.getLogger(__name__)


def run(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    config = load_bridge_config()
    inputs = args.inputs or [default_raw_root()]
    files = set()
    for path in inputs:
        if path.is_dir():
            files.update(find_dataset_json_files(path))
        elif path.is_file() and is_json_file(path):
            files.add(path.resolve())
        else:
            parser.error(f"JSON input not found: {path}")
    selected = sorted(files, key=lambda path: str(path).casefold())
    if args.limit is not None:
        selected = selected[:args.limit]
    if not selected:
        logger.error("没有找到 JSON 文件")
        return 1
    destinations = [output_path_for_source(path, args.output_root, args.source_root) for path in selected]
    if len(set(destinations)) != len(destinations):
        parser.error("multiple inputs map to the same output; use separate output roots")
    commit = None if args.force else analyzer_commit(config)
    if commit is None and not args.force:
        logger.warning("无法确认分析器 commit，本次不跳过已有标注")

    stop = Event()
    inventory = AnnotationInventory(commit=commit, validator=annotation_is_current)
    pool = None

    def process(source: Path):
        try:
            if stop.is_set():
                raise CancelledError("标注已取消")
            output = annotate_file(
                source, config=config, output_root=args.output_root,
                source_root=args.source_root, stop=stop, pool=pool,
            )
        except (OSError, TypeError, ValueError, RuntimeError, UnicodeError, subprocess.TimeoutExpired) as error:
            return "failed", None, error
        return "saved", output, None

    counts = {"saved": 0, "skipped": 0, "failed": 0}
    previous_handlers = {}

    def cancel(signum, frame):
        # 重复 Ctrl+C 只设置取消状态，不打断子进程回收和线程退出。
        stop.set()

    executor = None
    try:
        signals = [signal.SIGINT, signal.SIGTERM]
        for signum in signals:
            previous_handlers[signum] = signal.signal(signum, cancel)
        logger.info("标注预检: 扫描 %d 份文件", len(selected))
        pending, counts["skipped"] = inventory.partition(
            list(zip(selected, destinations, strict=True)),
            max_workers=annotation_worker_count(config, len(selected)), stop=stop,
        )
        logger.info("标注预检完成: 已有有效=%d 待标注=%d", counts["skipped"], len(pending))
        worker_count = annotation_worker_count(config, len(pending))
        if pending:
            logger.info("标注分析: 单个常驻 Node 宿主, %d 个工作线程, 内存软预算 %d MiB",
                        worker_count, config.memory_budget_mb)
            pool = NodePool(config, workers=worker_count)
            executor = ThreadPoolExecutor(max_workers=worker_count)
        remaining = iter(pending)
        futures = {}
        index = 0
        while not stop.is_set():
            # Python 与 Node 两侧都只保留当前并发所需任务，避免排队持有整批 raw。
            while len(futures) < worker_count and not stop.is_set():
                item = next(remaining, None)
                if item is None:
                    break
                source, _destination = item
                futures[executor.submit(process, source)] = source
            if not futures:
                break
            completed, _ = wait(futures, timeout=0.2, return_when=FIRST_COMPLETED)
            for future in completed:
                source = futures.pop(future)
                status, output, error = future.result()
                index += 1
                counts[status] += 1
                if error is not None:
                    logger.error("分析失败 %s: %s", source, error)
                else:
                    inventory.is_current(source, output)
                    logger.info("%d/%d 已保存: %s", index, len(pending), output)
    except (KeyboardInterrupt, CancelledError):
        stop.set()
    finally:
        cancelled = stop.is_set()
        stop.set()
        try:
            if executor is not None:
                executor.shutdown(wait=True, cancel_futures=True)
        finally:
            try:
                if pool is not None:
                    pool.close()
            finally:
                inventory.save()
                for signum, handler in previous_handlers.items():
                    signal.signal(signum, handler)
    if cancelled:
        logger.warning("标注已取消，已回收分析进程；已保存的结果保留，下次运行可继续。")
        return 130
    logger.info("完成: 新标注=%d 跳过=%d 失败=%d", counts["saved"], counts["skipped"], counts["failed"])
    return int(counts["failed"] > 0)
