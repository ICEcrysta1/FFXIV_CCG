"""保留 python3 -m scripts.onnx_export.workflow 发布命令。"""

import sys

from ccg_cli.menu import run_export

if __name__ == "__main__":
    raise SystemExit(run_export(sys.argv[1:]))
