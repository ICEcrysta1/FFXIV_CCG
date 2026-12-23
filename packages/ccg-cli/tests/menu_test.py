"""Linux 操作入口的菜单选择、续训确认和监控生命周期回归测试。"""

from __future__ import annotations

import pickle
import subprocess
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
from ccg_cli import grpo, menu, training
from ccg_kernels.pytorch.backend import torch
from ccg_models.checkpoint import (
    UNKNOWN_MAX_FILES,
    CheckpointCandidate,
    checkpoint_epoch,
)
from ccg_tensorboard import server


def prepare_resume(monkeypatch, *, validation_files=20):
    selected = CheckpointCandidate(Path("unused.pt"), 2, 1280, validation_files, is_grpo=False)
    config = SimpleNamespace(max_files=1280, validation_files=20)
    monkeypatch.setattr(menu, "interactive_checkpoint", lambda **_kwargs: (selected, config))


@pytest.mark.parametrize("saved_validation_files", [None, 15])
def test_resume_menu_prompts_for_validation_count_mismatch(monkeypatch, capsys, saved_validation_files):
    prepare_resume(monkeypatch, validation_files=saved_validation_files)
    monkeypatch.setattr("builtins.input", lambda _prompt: "N")
    monkeypatch.setattr(training, "run", lambda *_args, **_kwargs: pytest.fail("取消后不得启动训练或监控"))
    with pytest.raises(menu.OperationCancelled):
        menu.invoke_tool("resume", interactive=True)
    assert "training.validation_files" in capsys.readouterr().out


@pytest.fixture
def monitor(monkeypatch):
    calls = []

    @contextmanager
    def watch(scope, *, config=None):
        calls.append(("start", scope))
        try:
            yield
        finally:
            calls.append(("stop", scope))

    monkeypatch.setattr(server, "training_monitor", watch)
    return calls


def test_resume_confirm_passes_force_and_reaps_monitor_on_training_error(monkeypatch, monitor):
    prepare_resume(monkeypatch, validation_files=15)
    monkeypatch.setattr("builtins.input", lambda _prompt: "Y")

    def run(args):
        monitor.append((args.resume, args.force_resume_data_mismatch))
        raise RuntimeError("训练失败")

    monkeypatch.setattr(training, "run", run)
    with pytest.raises(RuntimeError, match="训练失败"):
        menu.invoke_tool("resume", interactive=True)
    assert monitor == [("start", "bc"), (Path("unused.pt"), True), ("stop", "bc")]


@pytest.mark.parametrize("action, scope", [("train", "bc"), ("grpo", "grpo")])
def test_training_menu_uses_tensorboard_with_selected_scope(monkeypatch, monitor, action, scope):
    monkeypatch.setattr(training, "run", lambda args: monitor.append("train"))
    monkeypatch.setattr(grpo, "run", lambda **_kwargs: monitor.append("grpo"))
    assert menu.invoke_tool(action) == 0
    assert monitor == [("start", scope), action, ("stop", scope)]


def test_resume_unchanged_data_does_not_prompt_or_force(monkeypatch, monitor):
    prepare_resume(monkeypatch)
    monkeypatch.setattr("builtins.input", lambda _prompt: pytest.fail("份数一致时不应询问"))
    calls = []
    monkeypatch.setattr(training, "run", calls.append)
    assert menu.invoke_tool("resume", interactive=True) == 0
    assert calls[0].resume == Path("unused.pt")
    assert not calls[0].force_resume_data_mismatch


def test_noninteractive_resume_never_reads_stdin(monkeypatch, monitor, tmp_path):
    saved = tmp_path / "saved.pt"
    torch.save({"epoch": 2}, saved)
    monkeypatch.setattr("builtins.input", lambda _prompt: pytest.fail("非交互 action 禁止读取 stdin"))
    calls = []
    monkeypatch.setattr(training, "run", calls.append)
    assert menu.main(["--action", "resume", "--checkpoint", str(saved), "--force-resume-data-mismatch"]) == 0
    assert calls[0].resume == saved
    assert calls[0].force_resume_data_mismatch


@pytest.mark.parametrize("action, message", [("grpo", "后训练失败"),
                                            ("export", "ONNX 图已导出，但 PT/ORT parity 门禁未通过")])
def test_tool_failure_returns_one_and_reports_error(monkeypatch, capsys, action, message, monitor):
    monkeypatch.setattr(menu, "run_export", lambda *_args, **_kwargs: 2)
    def fail_grpo(**_kwargs):
        raise RuntimeError("后训练失败")

    monkeypatch.setattr(grpo, "run", fail_grpo)
    assert menu.main(["--action", action]) == 1
    assert f"执行失败：{message}" in capsys.readouterr().err


def test_checkpoint_unpickling_error_uses_unified_error_message(monkeypatch, capsys):
    def load(_path, **kwargs):
        raise pickle.UnpicklingError("损坏的 checkpoint")

    monkeypatch.setattr(menu, "configured_checkpoint", load)
    assert menu.main(["--action", "resume"]) == 1
    assert capsys.readouterr().err == "执行失败：损坏的 checkpoint\n"


def test_checkpoint_selection_sorts_best_last_and_keeps_grpo_namespace(monkeypatch, capsys):
    candidates = [
        CheckpointCandidate(Path(name), 2, 1280, 20, is_grpo=name == "grpo.pt")
        for name in ("best.pt", "epoch_002.pt", "grpo.pt")
    ]
    monkeypatch.setattr("builtins.input", lambda _prompt: "A1")
    assert menu.select_checkpoint(candidates) is candidates[2]
    output = capsys.readouterr().out
    assert output.index("epoch_002.pt") < output.index("best.pt") < output.index("grpo.pt")
    assert "a1." in output


def test_grpo_checkpoint_is_rejected_for_bc_resume(monkeypatch, tmp_path):
    saved = tmp_path / "grpo.pt"
    torch.save({"grpo_checkpoint": True}, saved)
    monkeypatch.setattr(training, "run", lambda *_args, **_kwargs: pytest.fail("检查来源应早于监控和训练"))
    with pytest.raises(ValueError, match="仅支持 BC"):
        menu.invoke_tool("resume", checkpoint=saved)


def test_linux_shell_entrypoints_syntax_help_and_permissions(tmp_path):
    root = Path(__file__).resolve().parents[3]
    # 仅复制帮助所需的标准库模块，证明未创建 .venv 时也能查看帮助。
    entry = Path("packages/ccg-cli/src/menu.py")
    (tmp_path / entry.parent).mkdir(parents=True)
    (tmp_path / entry).write_bytes((root / entry).read_bytes())
    for name in ("setup.sh", "ffxiv_ccg.sh"):
        path = root / name
        assert path.stat().st_mode & 0o111
        assert path.read_bytes().startswith(b"#!/usr/bin/env bash\n")
        subprocess.run(["bash", "-n", str(path)], check=True)
        isolated = tmp_path / name
        isolated.write_bytes(path.read_bytes())
        isolated.chmod(path.stat().st_mode)
        result = subprocess.run([str(isolated), "--help"], capture_output=True, text=True, check=False)
        assert result.returncode == 0, result.stderr
        assert ("./setup.sh [--help]" if name == "setup.sh" else "--action") in result.stdout

    for command in (["replay", "--precision", "float32"], ["export", "graph", "--precision", "bf16"], ["grpo"]):
        result = subprocess.run(
            [str(tmp_path / "ffxiv_ccg.sh"), "--action", *command, "--help"],
            capture_output=True, text=True, check=True,
        )
        assert "--precision" in result.stdout and "--checkpoint" in result.stdout


def test_collect_checkpoint_candidates_uses_payload_epoch(tmp_path):
    """续训候选项按 checkpoint 载荷里的真实 epoch 判定，而不是文件名或命名约定。"""
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    # best.pt 恰好在当前 max_epochs 生成时不可续训。
    torch.save({"epoch": 12}, output_dir / "best.pt")
    # final.pt 的 epoch 是 8，把 max_epochs 提高到 12 后即可合法续训。
    torch.save({"epoch": 8}, output_dir / "final.pt")
    # 文件名看起来是第 5 轮，载荷却是 20 轮，应按载荷判定。
    torch.save({"epoch": 20}, output_dir / "epoch_005_val_ppg_500.00.pt")
    # 正常中间 checkpoint 仍然可续训。
    torch.save({"epoch": 3}, output_dir / "epoch_003_val_ppg_480.00.pt")

    resumable, rejected, skipped = menu.collect_checkpoint_candidates(
        output_dir,
        max_epochs=12,
    )

    assert skipped == ()
    assert {item.path.name: item.epoch for item in resumable} == {
        "epoch_003_val_ppg_480.00.pt": 3,
        "final.pt": 8,
    }
    assert {item.path.name: item.epoch for item in rejected} == {
        "best.pt": 12,
        "epoch_005_val_ppg_500.00.pt": 20,
    }
    assert all(
        item.max_files is UNKNOWN_MAX_FILES
        for item in (*resumable, *rejected)
    )
    assert all(item.validation_files is None for item in (*resumable, *rejected))


def test_collect_checkpoint_candidates_exposes_saved_data_counts(tmp_path):
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    torch.save(
        {"epoch": 2, "run_config": {"max_files": 1280, "validation_files": 100}},
        output_dir / "epoch_002.pt",
    )

    resumable, rejected, skipped = menu.collect_checkpoint_candidates(
        output_dir,
        max_epochs=3,
    )

    assert skipped == ()
    assert len(rejected) == 0
    assert resumable[0].max_files == 1280
    assert resumable[0].validation_files == 100


def test_collect_checkpoint_candidates_distinguishes_unknown_and_explicit_unlimited(
    tmp_path,
):
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    torch.save({"epoch": 1}, output_dir / "legacy.pt")
    torch.save(
        {"epoch": 2, "run_config": {"max_files": None}},
        output_dir / "unlimited.pt",
    )

    resumable, rejected, skipped = menu.collect_checkpoint_candidates(
        output_dir,
        max_epochs=3,
    )

    assert skipped == ()
    assert len(rejected) == 0
    assert resumable[0].max_files is UNKNOWN_MAX_FILES
    assert resumable[1].max_files is None
    assert resumable[0].validation_files is None
    assert resumable[1].validation_files is None


def test_read_checkpoint_epoch_uses_mmap_without_loading_storages(tmp_path, monkeypatch):
    calls = {}

    def fake_safe_torch_load(path, **kwargs):
        calls["path"] = path
        calls.update(kwargs)
        return {"epoch": 4}

    monkeypatch.setattr("ccg_kernels.pytorch.serialization.safe_torch_load", fake_safe_torch_load)

    checkpoint_path = tmp_path / "epoch_004.pt"
    checkpoint_path.touch()
    candidates, _, _ = menu.collect_checkpoint_candidates(tmp_path, max_epochs=5)
    assert candidates[0].epoch == 4
    assert calls["path"] == checkpoint_path
    assert calls["mmap"] is True
    assert calls["map_location"] == "meta"


def test_collect_checkpoint_candidates_rejects_invalid_inputs(tmp_path):
    """非法 checkpoint 载荷不中断扫描，非法轮数上限要直接报错。"""
    broken = tmp_path / "broken.pt"
    torch.save({"epoch": 0}, broken)

    with pytest.raises(ValueError, match="epoch must be >= 1"):
        checkpoint_epoch({"epoch": 0})

    resumable, rejected, skipped = menu.collect_checkpoint_candidates(
        tmp_path,
        max_epochs=2,
    )

    # 单个不可读 `.pt` 只登记为跳过，菜单仍可继续列出其余候选项。
    assert resumable == ()
    assert rejected == ()
    assert [item.path.name for item in skipped] == ["broken.pt"]
    assert "epoch must be >= 1" in skipped[0].error

    with pytest.raises(ValueError, match="max_epochs must be >= 1"):
        menu.collect_checkpoint_candidates(tmp_path, max_epochs=0)
