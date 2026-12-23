"""部署画像的职业标签与默认路径测试。"""

from __future__ import annotations

from pathlib import Path

import ccg_models_export
import pytest
from ccg_models_export.contracts.deployment_profile import DeploymentProfile


def test_default_deployment_profile_rejects_unsafe_job_tag():
    with pytest.raises(ValueError, match="unsafe"):
        DeploymentProfile.default_path("../black_mage")
    with pytest.raises(ValueError, match="unsafe"):
        DeploymentProfile.default_path(r"..\black_mage")


def test_default_deployment_profile_path_targets_profile_directory():
    path = DeploymentProfile.default_path("black_mage")

    assert path == Path(ccg_models_export.__file__).resolve().parent / "profiles" / "black_mage.json"
    assert path.is_file()
