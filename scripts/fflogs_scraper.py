"""保留 python3 -m scripts.fflogs_scraper 下载命令。"""

import sys

from ccg_cli.menu import run_download

if __name__ == "__main__":
    run_download(sys.argv[1:])
