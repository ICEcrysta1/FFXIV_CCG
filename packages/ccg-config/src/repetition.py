"""训练和回放共享的重复动作惩罚配置。"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class RepetitionConfig:
    """控制连续重复输出动作的 logits 软惩罚。"""

    mode: str = "none"
    skills: tuple[str, ...] = ()
    penalty: float = 0.0

    @property
    def enabled(self) -> bool:
        return self.mode in {"whitelist", "blacklist"} and self.penalty > 0.0


def parse_repetition_config(raw: object) -> RepetitionConfig:
    """从 YAML 或 checkpoint 的 mapping 解析重复动作策略。"""
    if raw is None:
        raw = {}
    if not isinstance(raw, Mapping):
        raise TypeError("training.repetition must be a mapping")
    mode = str(raw.get("mode", "none")).strip().lower()
    if mode not in {"none", "whitelist", "blacklist"}:
        raise ValueError("training.repetition.mode must be none, whitelist, or blacklist")
    skills_raw = raw.get("skills", ()) or ()
    if not isinstance(skills_raw, (list, tuple)):
        raise TypeError("training.repetition.skills must be a list")
    skills = tuple(str(skill).strip() for skill in skills_raw if str(skill).strip())
    penalty = float(raw.get("penalty", 0.0))
    if penalty < 0.0:
        raise ValueError("training.repetition.penalty must be >= 0")
    if mode in {"whitelist", "blacklist"} and not skills:
        raise ValueError(
            "training.repetition.skills must not be empty for whitelist or blacklist mode"
        )
    return RepetitionConfig(mode=mode, skills=skills, penalty=penalty)


def repetition_config_from_checkpoint(checkpoint: Mapping[str, object]) -> RepetitionConfig:
    """从 checkpoint 的运行配置恢复重复动作策略；旧 checkpoint 默认关闭。"""
    run_config = checkpoint.get("run_config", {})
    if not isinstance(run_config, Mapping):
        return RepetitionConfig()
    return parse_repetition_config(run_config.get("repetition", {}))
