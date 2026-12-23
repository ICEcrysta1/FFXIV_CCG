"""保留 python3 -m scripts.action_quality 离线标注命令。"""

import sys

from ccg_cli.menu import run_annotation

if __name__ == "__main__":
    raise SystemExit(run_annotation(sys.argv[1:]))
