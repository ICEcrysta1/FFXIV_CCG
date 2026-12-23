"""回放报告中的技能、执行后端和历史消融对照。"""

from pathlib import Path

from ccg_models_replay.outputs.markdown import SKILL_NAMES, write_markdown
from ccg_models_replay.replay import ReplayResult, ReplayRow


def test_markdown_output(tmp_path):
    assert SKILL_NAMES["ogcd_wait"] == "-"
    rows = (
        ReplayRow(0, "fire_iii", 1.0, (("fire_iii", 0.0, 1.0, True),), forced=True),
        ReplayRow(
            1,
            "fire_iv",
            0.7,
            (("fire_iv", 1.0, 0.7, True), ("blizzard_iii", -1.0, 0.2, False)),
            reference_action_key="fire_iii",
        ),
    )
    output = tmp_path / "nested" / "rollout.md"
    path = write_markdown(
        ReplayResult(
            rows, Path("checkpoint.pt"), Path("scene.pt"), "cpu",
            backend_metrics={"scope": "backend_lifetime"},
            duration_seconds=2.5, pps=120.0,
        ),
        output,
    )
    text = path.read_text(encoding="utf-8")
    assert "爆炎（强制）" in text
    assert "炽炎 0.700" in text
    assert "冰封 0.200" in text
    assert "共享后端累计；内存为进程/PyTorch 设备峰值" in text
    assert "模拟时长（秒） `2.5`" in text
    assert "PPS（直伤与持续伤害总威力 / 模拟秒数） `120.0`" in text

    ort_output = tmp_path / "ort.md"
    write_markdown(
        ReplayResult(
            rows,
            None,
            Path("scene.pt"),
            "cpu",
            backend_name="onnxruntime",
            model_source_path=Path("model.onnx"),
        ),
        ort_output,
    )
    assert "checkpoint: `None`" not in ort_output.read_text(encoding="utf-8")

    ablation_path = tmp_path / "ablation.md"
    write_markdown(
        ReplayResult(
            rows,
            Path("checkpoint.pt"),
            Path("scene.pt"),
            "cpu",
            history_limit=2,
            is_history_ablation=True,
        ),
        ablation_path,
    )
    assert "截断历史后的技能" in ablation_path.read_text(encoding="utf-8")
