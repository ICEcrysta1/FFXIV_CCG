"""原模块命令在未指定训练配额时转换全部输入。"""

import sys

from ccg_cli.menu import run_conversion

if __name__ == "__main__":
    run_conversion(sys.argv[1:], default_training_selection=False)
