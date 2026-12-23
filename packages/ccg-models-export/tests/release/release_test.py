"""发布清理失败时的异常附注测试。"""

from __future__ import annotations

from ccg_models_export.release import release as release_module


def test_exception_note_falls_back_to_stderr(capsys):
    class LegacyException:
        pass

    release_module._attach_exception_note(
        LegacyException(),
        "cleanup evidence failed",
    )

    assert "cleanup evidence failed" in capsys.readouterr().err


def test_exception_note_uses_supported_add_note(capsys):
    class ModernException:
        def __init__(self):
            self.notes: list[str] = []

        def add_note(self, note: str) -> None:
            self.notes.append(note)

    error = ModernException()
    release_module._attach_exception_note(error, "cleanup evidence failed")

    assert error.notes == ["cleanup evidence failed"]
    assert capsys.readouterr().err == ""
