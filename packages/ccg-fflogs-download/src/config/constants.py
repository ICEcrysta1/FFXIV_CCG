"""下载请求、输入校验和格式版本常量。"""

import re

DEFAULT_REQUEST_TIMEOUT = 30
BROWSER_FINGERPRINT = "chrome124"
REPORT_CODE_PATTERN = re.compile(r"^[A-Za-z0-9]+$")
INTEGER_PATTERN = re.compile(r"^-?\d+$")
RANKING_METRICS = frozenset({"dps", "rdps", "ndps", "adps"})
MAX_EVENTS = 100_000
DOWNLOAD_SCHEMA_VERSION = 2
