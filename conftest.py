"""为根目录和工作区包共用的 pytest 配置与状态机夹具。"""

from __future__ import annotations

import atexit
import os
import shutil
import uuid
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent


@pytest.hookimpl(tryfirst=True)
def pytest_configure(config):
    """为每个 pytest 进程分配独立临时目录，避免 Windows 共享目录权限冲突。"""
    if config.option.basetemp is not None:
        return
    temp_parent = PROJECT_ROOT / ".tmp" / "pytest_runs"
    temp_parent.mkdir(parents=True, exist_ok=True)
    temp_base = temp_parent / f"pytest-{os.getpid()}-{uuid.uuid4().hex}"
    config.option.basetemp = str(temp_base)
    atexit.register(shutil.rmtree, temp_base, ignore_errors=True)


@pytest.fixture(autouse=True)
def project_job_tag(monkeypatch):
    """为测试显式提供项目统一职业标签。"""
    monkeypatch.setenv("FFXIV_JOB_TAG", "black_mage")
    monkeypatch.setenv("FFXIV_MODEL_VARIANT", "artzip")


@pytest.fixture
def cs_backend():
    """黑魔状态机后端（每个测试独立会话，结束后释放）。"""
    from ccg_runtime.inprocess_backend import InProcessEngine

    from tests.helpers import require_inprocess_backend

    require_inprocess_backend()
    with InProcessEngine("black_mage") as engine, engine.create_backend(max_history=None) as backend:
        yield backend


@pytest.fixture
def cs_skill_book():
    """黑魔技能索引（静态配置数据）。"""
    from common.game.config import load_project_config
    from common.game.skills import SkillBook

    return SkillBook.from_project_config(load_project_config(job_tag="black_mage"))
