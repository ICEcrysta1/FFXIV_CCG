"""根目录 .env 与职业和模型变体解析测试。"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from ccg_config import project
from ccg_config.project import load_root_dotenv, resolve_env_int


def test_load_root_dotenv_uses_python_dotenv_parser(monkeypatch, tmp_path: Path):
    quoted_key = "CODEX_TEST_DOTENV_QUOTED"
    exported_key = "CODEX_TEST_DOTENV_EXPORTED"
    monkeypatch.delenv(quoted_key, raising=False)
    monkeypatch.delenv(exported_key, raising=False)
    (tmp_path / ".env").write_text(
        f'{quoted_key}="hello world"\n'
        f'export {exported_key}=exported\n',
        encoding="utf-8",
    )

    monkeypatch.setattr(project, "PROJECT_ROOT", tmp_path)
    assert load_root_dotenv() == tmp_path / ".env"
    assert os.environ[quoted_key] == "hello world"
    assert os.environ[exported_key] == "exported"


@pytest.mark.parametrize("resolver_name", ["resolve_project_job_tag", "resolve_project_model_variant"])
def test_project_resolvers_reject_explicit_blank_instead_of_falling_back(
    monkeypatch,
    resolver_name,
):
    monkeypatch.setenv("FFXIV_JOB_TAG", "black_mage")
    monkeypatch.setenv("FFXIV_MODEL_VARIANT", "artzip")

    resolver = getattr(project, resolver_name)
    with pytest.raises(ValueError, match="missing"):
        resolver(explicit="  ")


@pytest.mark.parametrize("value", ["0", "-2", "1.5", "many", ""])
def test_convert_worker_env_rejects_invalid_values(monkeypatch, value):
    monkeypatch.setenv("CONVERT_FFLOGS_WORKERS", value)
    with pytest.raises(ValueError, match="CONVERT_FFLOGS_WORKERS"):
        resolve_env_int("CONVERT_FFLOGS_WORKERS", default=1)


def test_convert_worker_env_falls_back_to_serial(monkeypatch):
    monkeypatch.delenv("CONVERT_FFLOGS_WORKERS", raising=False)
    assert resolve_env_int("CONVERT_FFLOGS_WORKERS", default=1) == 1
