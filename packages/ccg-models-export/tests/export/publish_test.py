"""发布目录重命名重试测试。"""

from __future__ import annotations

from ccg_models_export.export import publish as publish_module


def test_publish_directory_retries_transient_windows_access_denied(monkeypatch):
    attempts = {"count": 0}

    class FlakyPath:
        def rename(self, _destination):
            attempts["count"] += 1
            if attempts["count"] < 3:
                raise PermissionError(5, "access denied")

    monkeypatch.setattr(publish_module.time, "sleep", lambda _seconds: None)
    publish_module.rename_with_retry(
        FlakyPath(),
        object(),
        operation="test rename",
    )

    assert attempts["count"] == 3
