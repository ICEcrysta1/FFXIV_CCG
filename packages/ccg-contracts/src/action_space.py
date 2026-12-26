"""配置驱动的固定动作输出空间，与技能输入词表显式对齐。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from ccg_contracts.game import ActionKind, load_project_config

from .skill_vocab import SkillVocab

if TYPE_CHECKING:
    from .data_spec import DataSpec


@dataclass(frozen=True)
class ActionSpace:
    """只包含启用的真实技能和已注册控制动作，不含 padding。"""

    action_keys: tuple[str, ...]
    action_to_vocab_id: tuple[int, ...]
    action_is_gcd: tuple[bool, ...]

    @classmethod
    def from_data_spec(cls, data_spec: DataSpec) -> ActionSpace:
        """恢复模型保存的动作契约，不读取当前职业 YAML。"""
        return cls(data_spec.action_keys, data_spec.action_to_vocab_id, data_spec.action_is_gcd)

    @classmethod
    def from_job_tag(cls, job_tag: str) -> ActionSpace:
        return cls.from_job_tag_with_vocab(job_tag)[0]

    @classmethod
    def from_job_tag_with_vocab(cls, job_tag: str) -> tuple[ActionSpace, SkillVocab]:
        """从同一份职业配置构建输入词表和对应的输出动作。"""
        project = load_project_config(job_tag=job_tag)
        vocab = SkillVocab.build_from_config(project)
        return cls.from_config(project, skill_vocab=vocab), vocab

    @classmethod
    def from_config(cls, project_config, *, skill_vocab: SkillVocab | None = None) -> ActionSpace:
        vocab = skill_vocab or SkillVocab.build_from_config(project_config)
        raw_ids: dict[str, int] = {}
        gcd_flags: dict[str, bool] = {}
        for skill in (*project_config.system.skills, *project_config.job.skills):
            if skill.enabled:
                if skill.key in raw_ids:
                    raise ValueError(f"duplicate output action key: {skill.key}")
                raw_ids[skill.key] = skill.game_id
                gcd_flags[skill.key] = skill.kind == ActionKind.GCD
        for action in project_config.policy_actions:
            if action.key in raw_ids:
                raise ValueError(f"duplicate output action key: {action.key}")
            raw_ids[action.key] = action.raw_id
            gcd_flags[action.key] = action.kind == "gcd"
        # 按 UTF-16 编码排序；现行技能 key 均为 ASCII，与 Rust 引擎的顺序一致。
        keys = tuple(sorted(raw_ids, key=lambda value: value.encode("utf-16-be")))
        rows = tuple(vocab.require_lookup(raw_ids[key], context=f"output action {key}") for key in keys)
        if not keys or len(set(rows)) != len(rows):
            raise ValueError("output actions must be nonempty and map to distinct vocabulary rows")
        return cls(keys, rows, tuple(gcd_flags[key] for key in keys))
