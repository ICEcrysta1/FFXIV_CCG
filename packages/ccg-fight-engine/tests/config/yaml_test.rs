// Copyright (C) 2026 ICE_crystal
// SPDX-License-Identifier: GPL-3.0-only

use fight_engine::config::ProjectConfig;
use serde_json::{Value, json};

use crate::{assert_equivalent, project_root};

#[test]
fn yaml_values_and_configuration_fields_follow_current_contract() {
    let baseline: Value = serde_json::from_str(include_str!("yaml.json")).unwrap();
    let root = project_root();
    let unique = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let scratch =
        std::env::temp_dir().join(format!("fight-engine-yaml-{}-{unique}", std::process::id()));
    let originals: Vec<_> = [
        "config/default.yaml",
        "config/gcd-ogcd.yaml",
        "config/system.yaml",
        "config/skills/black_mage.yaml",
        "config/skills/machinist.yaml",
    ]
    .into_iter()
    .map(|path| (path, std::fs::read_to_string(root.join(path)).unwrap()))
    .collect();
    for case in baseline["cases"].as_array().unwrap() {
        for (path, original) in &originals {
            let destination = scratch.join(path);
            std::fs::create_dir_all(destination.parent().unwrap()).unwrap();
            let contents = if *path == case["path"].as_str().unwrap() {
                format!(
                    "{}{}{}",
                    case["prefix"].as_str().unwrap(),
                    original.replace(
                        case["search"].as_str().unwrap(),
                        case["replacement"].as_str().unwrap()
                    ),
                    case["suffix"].as_str().unwrap()
                )
            } else {
                original.clone()
            };
            std::fs::write(destination, contents).unwrap();
        }
        let actual = match ProjectConfig::load(&scratch, "black_mage") {
            Ok(project) => json!({
                "accepted": true,
                "max_mp": project.engine_resources.max_mp,
                "base_gcd": project.system.base_gcd,
                "potion_enabled": project.system.skills.iter().find(|skill| skill.key == "potion").unwrap().enabled,
            }),
            Err(_) => json!({"accepted": false}),
        };
        assert_equivalent(&case["result"], &actual, case["name"].as_str().unwrap());
    }
    std::fs::remove_dir_all(scratch).unwrap();
}
