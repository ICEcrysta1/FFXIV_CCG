"""Linux 操作入口的菜单选择和续训分发回归测试。"""

from __future__ import annotations

import pickle
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
from ccg_cli import menu, training
from ccg_config.yaml import write_yaml
from ccg_kernels.pytorch.serialization import write_pt
from ccg_models.checkpoint import checkpoint_epoch


def test_resume_menu_accepts_changed_data_counts_without_confirmation(monkeypatch, tmp_path, capsys):
    saved = tmp_path / "saved.pt"
    write_pt(saved, {"epoch": 2, "run_config": {"max_files": 100}})
    write_pt(tmp_path / "final.pt", {"epoch": 3})
    config = SimpleNamespace(output_dir=tmp_path, max_files=200, max_epochs=3)
    monkeypatch.setattr(
        "ccg_contracts.policy.resolve_policy_model", lambda: (tmp_path / "config.yaml", "black_mage", "artzip"),
    )
    monkeypatch.setattr("ccg_training.bc.config.load_run_config", lambda _path: config)
    choices = iter(("4", "1"))
    monkeypatch.setattr("builtins.input", lambda _prompt: next(choices))
    calls = []
    monkeypatch.setattr(training, "run", lambda args, *, resume: calls.append((args.checkpoint, resume)))
    assert menu.main([]) == 0
    assert calls == [(saved, True)]
    assert "已跳过不可续训的 checkpoint：final.pt" in capsys.readouterr().out


def test_noninteractive_resume_never_reads_stdin(monkeypatch, tmp_path):
    saved = tmp_path / "saved.pt"
    write_pt(saved, {"epoch": 2})
    monkeypatch.setattr("builtins.input", lambda _prompt: pytest.fail("非交互 action 禁止读取 stdin"))
    calls = []
    monkeypatch.setattr(training, "run", lambda args, *, resume: calls.append((args.checkpoint, resume)))
    assert menu.main(["--action", "resume", "--checkpoint", str(saved)]) == 0
    assert calls == [(saved, True)]


def test_training_rejects_checkpoint_without_resume(monkeypatch):
    monkeypatch.setattr(training, "run", lambda _args: pytest.fail("拒绝参数应早于训练"))
    with pytest.raises(SystemExit) as error:
        menu.main(["--action", "train", "--checkpoint", "saved.pt"])
    assert error.value.code == 2


def test_fflogs_requires_a_subcommand_in_noninteractive_mode(monkeypatch):
    monkeypatch.setattr("builtins.input", lambda _prompt: pytest.fail("非交互 action 禁止读取 stdin"))
    with pytest.raises(SystemExit) as error:
        menu.main(["--action", "fflogs"])
    assert error.value.code == 2


def test_interactive_analysis_uses_model_directory_without_validating_training(monkeypatch, tmp_path):
    config_path = tmp_path / "config.yaml"
    write_yaml(config_path, {"output_dir": str(tmp_path), "training": {"max_files": 0, "max_epochs": 2}})
    checkpoint = tmp_path / "epoch_002.pt"
    write_pt(checkpoint, {"epoch": 2})
    monkeypatch.setattr("ccg_contracts.policy.resolve_policy_model", lambda: (config_path, "black_mage", "artzip"))
    choices = iter(("5", "1"))
    monkeypatch.setattr("builtins.input", lambda _prompt: next(choices))
    calls = []
    monkeypatch.setattr(menu, "run_analysis", calls.append)

    assert menu.main([]) == 0
    assert calls == [["--checkpoint", str(checkpoint)]]


def test_checkpoint_unpickling_error_uses_unified_error_message(monkeypatch, capsys):
    def load(_args, *, resume):
        raise pickle.UnpicklingError("损坏的 checkpoint")

    monkeypatch.setattr(training, "run", load)
    assert menu.main(["--action", "resume"]) == 1
    assert capsys.readouterr().err == "执行失败：损坏的 checkpoint\n"


def test_checkpoint_selection_sorts_best_last(monkeypatch, capsys):
    candidates = tuple(menu.CheckpointCandidate(Path(name), 2) for name in ("best.pt", "epoch_002.pt"))
    monkeypatch.setattr("builtins.input", lambda _prompt: "1")
    assert menu.select_checkpoint(candidates) is candidates[1]
    output = capsys.readouterr().out
    assert output.index("epoch_002.pt") < output.index("best.pt")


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

    result = subprocess.run(
        [str(tmp_path / "ffxiv_ccg.sh"), "--action", "analysis", "--help"],
        capture_output=True, text=True, check=True,
    )
    assert "--raw-json" not in result.stdout
    assert "Benchmark 混合场景" in result.stdout


def test_collect_checkpoint_candidates_uses_payload_epoch(tmp_path):
    """checkpoint 轮次由载荷确定。"""
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    write_pt(output_dir / "best.pt", {"epoch": 12})
    write_pt(output_dir / "final.pt", {"epoch": 8})
    write_pt(output_dir / "epoch_005.pt", {"epoch": 20})
    write_pt(output_dir / "epoch_003.pt", {"epoch": 3})

    candidates, skipped = menu.collect_checkpoint_candidates(output_dir)

    assert skipped == ()
    assert {item.path.name: item.epoch for item in candidates} == {
        "epoch_003.pt": 3,
        "final.pt": 8,
        "best.pt": 12,
        "epoch_005.pt": 20,
    }


def test_read_checkpoint_epoch_uses_mmap_without_loading_storages(tmp_path, monkeypatch):
    calls = {}

    def fake_safe_torch_load(path, **kwargs):
        calls["path"] = path
        calls.update(kwargs)
        return {"epoch": 4}

    monkeypatch.setattr("ccg_kernels.pytorch.serialization.safe_torch_load", fake_safe_torch_load)

    checkpoint_path = tmp_path / "epoch_004.pt"
    checkpoint_path.touch()
    candidates, _ = menu.collect_checkpoint_candidates(tmp_path)
    assert candidates[0].epoch == 4
    assert calls["path"] == checkpoint_path
    assert calls["mmap"] is True
    assert calls["map_location"] == "meta"


def test_collect_checkpoint_candidates_rejects_invalid_inputs(tmp_path):
    """非法 checkpoint 载荷不中断扫描。"""
    broken = tmp_path / "broken.pt"
    write_pt(broken, {"epoch": 0})

    with pytest.raises(ValueError, match="epoch must be >= 1"):
        checkpoint_epoch({"epoch": 0})

    candidates, skipped = menu.collect_checkpoint_candidates(tmp_path)

    # 单个不可读 `.pt` 只登记为跳过，菜单仍可继续列出其余候选项。
    assert candidates == ()
    assert [item.path.name for item in skipped] == ["broken.pt"]
    assert "epoch must be >= 1" in skipped[0].error
