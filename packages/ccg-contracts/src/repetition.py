"""训练和分析共用的重复动作惩罚配置。"""

from __future__ import annotations

from dataclasses import dataclass

from ccg_config.yaml import reject_unknown_keys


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
    reject_unknown_keys(raw, RepetitionConfig.__dataclass_fields__.keys(), section="training.repetition")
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
