"""保留原有的 python -m scripts.ffxiv_ccg 命令。"""

from ccg_cli.menu import main

if __name__ == "__main__":
    raise SystemExit(main())
