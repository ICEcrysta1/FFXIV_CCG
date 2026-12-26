"""转换缓存的唯一配置依赖清单，只收集会改变转换结果的生效配置。

模型、训练、优化器、GRPO、损失权重、下载及评估桥接配置不参与检测。
精度和归一化已经进入 cache_signature；读取侧不重新加载本清单。
"""

from __future__ import annotations

from dataclasses import asdict

from ccg_config.project import SCHEMA_CONFIG_PATH
from ccg_config.yaml import read_yaml
from ccg_contracts.game import JobConfig, SystemConfig, load_project_config
from ccg_fflogs_convert.config import load_convert_fflogs_job_config


def build_conversion_config_dependencies(
    job_tag: str, *, source: int | None = None, encounter: str | None = None,
    downtime_gap_seconds: float,
) -> dict[str, object]:
    """集中收集当前职业的转换依赖；不遍历配置目录或记录 YAML 文本。"""
    project = load_project_config(job_tag=job_tag)
    convert = load_convert_fflogs_job_config(job_tag)
    return {
        "convert_fflogs.movement_detection": asdict(convert.movement_detection),
        "convert_fflogs.gcd_detection": asdict(convert.gcd_detection),
        "engine": {
            "timing": asdict(project.engine_timing),
            "resources": asdict(project.engine_resources),
        },
        "system": _skill_dependencies(project.system),
        f"job.{job_tag}": _skill_dependencies(project.job),
        "schema": _schema_dependencies(),
        # 控制动作的声明顺序参与词表行号分配，必须保留为有序列表。
        "policy_actions": [
            {key: value for key, value in asdict(action).items() if key != "name"}
            for action in project.policy_actions
        ],
        "conversion_options": {
            "source": source, "encounter": encounter,
            "downtime_gap_seconds": float(downtime_gap_seconds),
        },
    }


def _skill_dependencies(config: SystemConfig | JobConfig) -> dict[str, object]:
    """职业和技能名称只用于展示，技能以稳定的 key 参与比较。"""
    values = asdict(config)
    values.pop("name", None)
    values["skills"] = {
        skill["key"]: {
            key: value.value if key == "kind" else value
            for key, value in skill.items() if key not in {"key", "name"}
        }
        for skill in values["skills"]
    }
    return values


def _schema_dependencies() -> dict[str, object]:
    """只记录正式 schema 分区；状态分组的声明顺序属于向量布局契约。"""
    schema = read_yaml(SCHEMA_CONFIG_PATH)
    output = dict(schema["canonical_output"])
    output["state_vector_groups"] = list(output["state_vector_groups"].items())
    return {
        "contracts": schema["contracts"],
        "scene_context": schema["scene_context"],
        "canonical_output": output,
        "state_vector_fields": schema["state_vector_fields"],
    }
