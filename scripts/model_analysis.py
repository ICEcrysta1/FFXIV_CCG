"""保留 python3 -m scripts.model_analysis 模型分析命令。"""

import sys

from ccg_cli.menu import run_analysis

if __name__ == "__main__":
    run_analysis(sys.argv[1:])
