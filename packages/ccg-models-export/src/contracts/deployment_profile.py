"""读取一次性固化的职业 scene 容量证据。"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from ccg_config.json import read_json
from ccg_config.versions import (
    CAPACITY_REPORT_VERSION,
    DEPLOYMENT_PROFILE_VERSION,
    require_version,
)


@dataclass(frozen=True)
class DeploymentProfile:
    """首次数据分析后固化的部署侧画像，不在日常导出时重扫语料。

    scene 容量不在此维护：它以职业模型配置为权威来源（随 checkpoint
    的 model_config 进入部署契约）。旧 profile 中的 vocab 仅是历史记录，
    部署词表和容量报告中的词表都必须使用 checkpoint 保存的完整映射。
    """

    job_tag: str
    vocab_entries: tuple[tuple[int, int], ...]
    evidence: dict[str, object]

    @classmethod
    def load(cls, path: Path) -> DeploymentProfile:
        payload = read_json(path)
        if not isinstance(payload, Mapping):
            raise TypeError("deployment profile must be an object")
        expected = {
            "profile_version",
            "job_tag",
            "vocab_entries",
            "evidence",
        }
        if set(payload) != expected:
            raise ValueError("deployment profile fields are incomplete or unsupported")
        require_version(payload["profile_version"], DEPLOYMENT_PROFILE_VERSION, "deployment profile")
        entries = payload["vocab_entries"]
        if not isinstance(entries, list) or not entries:
            raise ValueError("deployment profile vocab_entries must be a non-empty list")
        evidence = payload["evidence"]
        if not isinstance(evidence, Mapping):
            raise TypeError("deployment profile evidence must be an object")
        profile = cls(
            job_tag=str(payload["job_tag"]),
            vocab_entries=tuple(
                (int(item["raw_skill_id"]), int(item["vocab_id"]))
                for item in entries
            ),
            evidence=dict(evidence),
        )
        if not profile.job_tag:
            raise ValueError("deployment profile job_tag must not be empty")
        return profile

    @classmethod
    def default_path(cls, job_tag: str) -> Path:
        normalized = str(job_tag)
        if re.fullmatch(r"[a-z][a-z0-9_]*", normalized) is None:
            raise ValueError(f"unsafe deployment profile job_tag: {job_tag!r}")
        return (
            Path(__file__).resolve().parents[1]
            / "profiles"
            / f"{normalized}.json"
        )

    def to_capacity_report(
        self,
        *,
        context_capacity: int,
        vocab_entries: Sequence[tuple[int, int]],
    ) -> dict[str, object]:
        core = {
            "report_version": CAPACITY_REPORT_VERSION,
            "job_tag": self.job_tag,
            "context_capacity": int(context_capacity),
            "vocab_entries": [
                {"raw_skill_id": raw_skill_id, "vocab_id": vocab_id}
                for raw_skill_id, vocab_id in vocab_entries
            ],
            "evidence": self.evidence,
        }
        return {**core, "semantic_sha256": stable_sha256(core)}


def stable_sha256(value: object) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
