"""项目根目录环境变量加载。"""

import logging

from common.configuration.environment import load_root_dotenv
from common.game.config import PROJECT_ROOT

logger = logging.getLogger(__name__)


def _load_dotenv() -> None:
    """只加载项目根目录 `.env`（环境变量优先）。"""
    env_path = load_root_dotenv(PROJECT_ROOT, override=False)
    if env_path is not None:
        logger.debug("已加载项目根目录 .env: %s", env_path)
