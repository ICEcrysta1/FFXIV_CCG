"""保留 python3 -m scripts.onnx_export 单独导图命令。"""

import sys

from ccg_cli.menu import run_graph_export

if __name__ == "__main__":
    raise SystemExit(run_graph_export(sys.argv[1:]))
