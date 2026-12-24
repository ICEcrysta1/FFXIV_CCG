// Copyright (C) 2026 ICE_crystal
// SPDX-License-Identifier: GPL-3.0-only

use std::path::Path;

use fight_engine::config::{
    ActionKind, PolicyActionRegistry, PrecisionConfig, ProjectConfig, SchemaConfig, SkillBook,
    SystemConfig,
};
use serde_json::{Value, json};

use crate::outputs::legacy_model_state;
use crate::{assert_equivalent, project_root};

pub(crate) fn foundation() -> Value {
    serde_json::from_str(include_str!("foundation.json")).expect("C# 基线 fixture 应为有效 JSON")
}

#[test]
fn configuration_and_skill_lookup_match_csharp() {
    let baseline = foundation();
    assert_eq!(
        baseline["source_commit"],
        "815e71b439cc1820fbaa9aca07a110b4a155d0e9"
    );
    let root = project_root();
    assert_equivalent(
        &baseline["jobs"]["black_mage"]["project"]["system"],
        &serde_json::to_value(SystemConfig::load(root.join("config/system.yaml")).unwrap())
            .unwrap(),
        "independent_system_config",
    );
    let mut schema = serde_json::to_value(SchemaConfig::load(root).unwrap()).unwrap();
    assert_eq!(schema["sidecar_contract_version"], 21);
    assert_eq!(schema["canonical_schema_version"], 17);
    assert_eq!(
        schema["state_vector_fields"]["skill_state"],
        json!(["available", "current_charges", "next_cooldown_seconds"])
    );
    schema["sidecar_contract_version"] = baseline["schema"]["sidecar_contract_version"].clone();
    schema["canonical_schema_version"] = baseline["schema"]["canonical_schema_version"].clone();
    schema["state_vector_fields"]
        .as_object_mut()
        .unwrap()
        .remove("skill_state");
    for group in schema["state_vector_groups"].as_array_mut().unwrap() {
        if group["group_key"] == "skill_state" {
            assert_eq!(group["encoding"], "absolute_numeric");
            assert_eq!(group["feature_keys_field"], "skill_state_feature_keys");
            group["group_key"] = json!("skill_availability");
            group["encoding"] = json!("absolute_binary");
            group["feature_keys_field"] = json!("skill_availability_feature_keys");
        }
    }
    assert_equivalent(
        &legacy_model_state(baseline["schema"].clone()),
        &schema,
        "schema",
    );
    assert_equivalent(
        &baseline["precision"],
        &serde_json::to_value(PrecisionConfig::load(root).unwrap()).unwrap(),
        "precision",
    );
    for job in ["black_mage", "machinist"] {
        let config = ProjectConfig::load(root, job).expect("正式职业配置应加载成功");
        let skills = SkillBook::from_project_config(&config).expect("技能表应构建成功");
        let policy = PolicyActionRegistry::load(root, &skills).expect("策略动作索引应加载成功");
        let mut project = serde_json::to_value(&config).expect("配置应可序列化");
        // 基线不携带机器目录；同时比较两边从正式配置解析出的路径。
        for key in ["system_config_path", "job_config_path"] {
            let path = Path::new(project["runtime"][key].as_str().unwrap());
            project["runtime"][key] = json!(path.strip_prefix(root).unwrap());
        }
        project["job"]["default_fight_remaining"] =
            project["job"]["timing"]["default_fight_remaining"].clone();
        let enabled = |kind| {
            skills
                .enabled_skills(kind)
                .into_iter()
                .map(|skill| skill.key.as_str())
                .collect::<Vec<_>>()
        };
        let actual = json!({
            "project": project,
            "keys": skills.keys(),
            "enabled": enabled(None),
            "gcd": enabled(Some(ActionKind::Gcd)),
            "ogcd": enabled(Some(ActionKind::Ogcd)),
            "by_game_id": skills.keys().into_iter().map(|key| {
                let skill = skills.get(key).expect("按 key 查询应命中");
                &skills.by_game_id(skill.game_id).expect("按游戏 id 查询应命中").key
            }).collect::<Vec<_>>(),
            "contains": [skills.contains("missing_skill"), skills.contains_game_id(-1)],
            "policy": policy.actions(),
        });
        assert_equivalent(&baseline["jobs"][job], &actual, job);
    }
}
