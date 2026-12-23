"""保留 python3 -m scripts.autoregressive_replay 回放命令。"""

import sys

from ccg_cli.menu import run_replay

if __name__ == "__main__":
    run_replay(sys.argv[1:])
