"""根目录环境变量定位与优先级。"""

import os

from ccg_fflogs_download.config import environment


def test_dotenv_resolves_project_root_after_move_and_preserves_environment(monkeypatch, tmp_path):
    project_root = tmp_path / "project"
    project_root.mkdir()
    (project_root / ".env").write_text(
        "FFLOGS_V2_CLIENT_ID=root-id\nFFLOGS_V2_CLIENT_SECRET=root-secret\n",
        encoding="utf-8",
        newline="\n",
    )
    (tmp_path / ".env").write_text(
        "FFLOGS_V2_CLIENT_ID=wrong-id\n", encoding="utf-8", newline="\n",
    )
    monkeypatch.setattr(environment, "PROJECT_ROOT", project_root)
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("FFLOGS_V2_CLIENT_ID", raising=False)
    monkeypatch.setenv("FFLOGS_V2_CLIENT_SECRET", "existing-secret")
    environment._load_dotenv()
    assert os.environ["FFLOGS_V2_CLIENT_ID"] == "root-id"
    assert os.environ["FFLOGS_V2_CLIENT_SECRET"] == "existing-secret"
