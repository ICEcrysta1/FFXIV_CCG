// Copyright (C) 2026 ICE_crystal
// SPDX-License-Identifier: GPL-3.0-only

//! 实际基线重放：输出不推进队列，冻结历史、缓存恢复和模型列式载荷共用同一状态。

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use fight_engine::config::{PrecisionConfig, SchemaConfig};
use fight_engine::engine::ActionRequest;
use fight_engine::engine::simulator::{EnginePayload, Simulator};
use fight_engine::outputs::{OutputFormatter, output_schema_metadata, pack_tensor_payload};
use fight_engine::state::ExternalCombatEvent;
use fight_engine::system::timeline::SimulationSnapshot;
use serde_json::{Value, json};

use crate::engine::{initial_state, rules};
use crate::{assert_equivalent, project_root};

pub(crate) fn observations() -> Value {
    legacy_model_state(serde_json::from_str(include_str!("observations.json")).unwrap())
}

/// 新技能列单独验收，旧基线移除 MP 比例列；继续比较所有未变字段，不重写历史 fixture。
pub(crate) fn legacy_model_state(mut output: Value) -> Value {
    fn column(values: Value) -> Value {
        let values = values.as_array().expect("技能状态必须是向量");
        assert_eq!(values.len() % 3, 0);
        json!(
            values
                .as_chunks::<3>()
                .0
                .iter()
                .map(|fields| {
                    if let Some(key) = fields[0].as_str() {
                        let prefix = key.strip_suffix(".available").unwrap();
                        assert_eq!(fields[1], format!("{prefix}.current_charges"));
                        assert_eq!(fields[2], format!("{prefix}.next_cooldown_seconds"));
                        json!(prefix)
                    } else {
                        let available = fields[0].as_f64().unwrap();
                        let charges = fields[1].as_f64().unwrap();
                        let seconds = fields[2].as_f64().unwrap();
                        assert!(matches!(available, 0.0 | 1.0));
                        assert!(charges.is_finite() && charges >= 0.0 && charges.fract() == 0.0);
                        assert!(seconds.is_finite() && seconds >= 0.0);
                        fields[0].clone()
                    }
                })
                .collect::<Vec<_>>()
        )
    }
    match &mut output {
        Value::Object(object) => {
            if let Some(keys) = object.get("player_state_feature_keys") {
                let removed = keys
                    .as_array()
                    .unwrap()
                    .iter()
                    .enumerate()
                    .filter_map(|(index, key)| {
                        key.as_str()
                            .unwrap()
                            .ends_with(".mp_ratio")
                            .then_some(index)
                    })
                    .collect::<Vec<_>>();
                let remove_columns = |values: &mut Value| {
                    let values = values.as_array_mut().unwrap();
                    for &index in removed.iter().rev() {
                        values.remove(index);
                    }
                };
                if let Some(tokens) = object.get_mut("tokens") {
                    if let Some(tokens) = tokens.as_array_mut() {
                        for token in tokens {
                            remove_columns(&mut token["player_state"]);
                        }
                    } else {
                        for field in ["values", "is_null"] {
                            for row in tokens["player_state"][field].as_array_mut().unwrap() {
                                remove_columns(row);
                            }
                        }
                    }
                }
            }
            if let Some(fields) = object.remove("skill_state_feature_keys") {
                object.insert("skill_availability_feature_keys".into(), column(fields));
            }
            if let Some(fields) = object.remove("skill_state") {
                let projected = if fields == "skill_state_feature_keys" {
                    json!("skill_availability_feature_keys")
                } else {
                    column(fields)
                };
                object.insert("skill_availability".into(), projected);
            }
            if object.get("schema_version") == Some(&json!(17))
                && (object.contains_key("action_keys") || object.contains_key("top_level_keys"))
            {
                object.insert("schema_version".into(), json!(16));
            }
            for (key, value) in object.iter_mut() {
                if key == "state_vector_group_keys" {
                    for group in value.as_array_mut().unwrap() {
                        if group == "skill_state" {
                            *group = json!("skill_availability");
                        }
                    }
                } else {
                    *value = legacy_model_state(std::mem::take(value));
                }
            }
        }
        Value::Array(values) => {
            values.retain(|value| {
                !value
                    .as_str()
                    .is_some_and(|key| key == "mp_ratio" || key.ends_with(".mp_ratio"))
            });
            for value in values {
                *value = legacy_model_state(std::mem::take(value));
            }
        }
        _ => {}
    }
    output
}

fn round_legacy(value: &mut Value) {
    if let Some(number) = value.as_f64() {
        *value = json!((number * 10_000.0).round_ties_even() / 10_000.0);
    }
}

fn round_metrics(metrics: &mut Value) {
    for key in ["cumulative_potency", "cumulative_dot_potency"] {
        round_legacy(&mut metrics[key]);
    }
}

// 只对旧实现明确舍入过的字段投影四位小数；生产输出与内部计算仍保持 F64。
fn legacy_vector(mut output: Value, float_resources: &BTreeSet<String>) -> Value {
    output = legacy_model_state(output);
    for key in ["state_history_context", "current_state_context"] {
        let context = &mut output[key];
        let mut rounded_indices = BTreeMap::new();
        for group in ["buff_state", "target_buff_state", "resource_state"] {
            let indices = context[format!("{group}_feature_keys")]
                .as_array()
                .unwrap()
                .iter()
                .enumerate()
                .filter_map(|(index, feature)| {
                    let feature = feature.as_str().unwrap();
                    let resource = feature.split_once('.').unwrap().1;
                    let rounded = feature.ends_with(".remaining_seconds")
                        || feature.ends_with(".current_potency")
                        || feature.ends_with(".current_gcd_dot_potency")
                        || (group == "resource_state" && float_resources.contains(resource))
                        || (group == "buff_state"
                            && resource
                                .strip_prefix("resource.")
                                .is_some_and(|key| float_resources.contains(key)));
                    rounded.then_some(index)
                })
                .collect::<Vec<_>>();
            rounded_indices.insert(group, indices);
        }
        for token in context["tokens"].as_array_mut().unwrap() {
            for (group, indices) in &rounded_indices {
                for &index in indices {
                    round_legacy(&mut token[*group][index]);
                }
            }
        }
        if let Some(metrics) = context
            .get_mut("execution_metrics")
            .and_then(Value::as_array_mut)
        {
            for metrics in metrics {
                round_metrics(metrics);
            }
        }
    }
    for token in output["skill_history_context"].as_array_mut().unwrap() {
        round_legacy(&mut token["cast_time"]["seconds"]);
        round_legacy(&mut token["gcd_window"]["seconds"]);
        round_legacy(&mut token["next_cooldown_seconds"]);
        for key in float_resources {
            round_legacy(&mut token["job_resources_consumed"][key]);
        }
    }
    output
}

#[test]
fn snapshots_vectors_tensors_and_cache_restoration_match_baseline() {
    let baseline = observations();
    let rules = rules(&baseline, None);
    let root = project_root();
    let schema = Arc::new(SchemaConfig::load(root).unwrap());
    let precision = PrecisionConfig::load(root).unwrap();
    let formatter = |limit| {
        OutputFormatter::new(
            rules.project().clone(),
            rules.system().clone(),
            rules.job().clone(),
            schema.clone(),
            limit,
        )
        .unwrap()
    };
    let output = formatter(None);
    let floats = rules
        .job()
        .runtime()
        .resources
        .definitions()
        .iter()
        .filter(|(_, definition)| definition.resource_type == "float")
        .map(|(key, _)| key.clone())
        .collect::<BTreeSet<_>>();
    let mut simulator =
        Simulator::from_state(rules.clone(), initial_state(&rules, &baseline["initial"])).unwrap();
    let mut snapshots: BTreeMap<String, SimulationSnapshot<EnginePayload>> = BTreeMap::new();
    for (index, step) in baseline["steps"].as_array().unwrap().iter().enumerate() {
        let input = &step["input"];
        let actual = match input["op"].as_str().unwrap() {
            "submit" => {
                let result = simulator
                    .submit_action(
                        ActionRequest {
                            timestamp: input["timestamp"].as_f64().unwrap(),
                            skill_key: input["skill"].as_str().unwrap().into(),
                        },
                        None,
                        None,
                    )
                    .unwrap();
                json!({"accepted":result.accepted,"queued":result.queued,"reason":result.reason})
            }
            "advance" => {
                simulator
                    .advance_to(input["timestamp"].as_f64().unwrap())
                    .unwrap();
                json!(true)
            }
            "external" => {
                let events: Vec<ExternalCombatEvent> =
                    serde_json::from_value(input["events"].clone()).unwrap();
                assert!(simulator.apply_external_events(&events).unwrap().accepted);
                json!(true)
            }
            "snapshot" => {
                snapshots.insert(
                    input["name"].as_str().unwrap().into(),
                    simulator.create_snapshot(),
                );
                json!(true)
            }
            "restore" => {
                simulator
                    .restore_snapshot(&snapshots[input["name"].as_str().unwrap()])
                    .unwrap();
                json!(true)
            }
            "capture" => {
                let before = simulator.create_snapshot();
                let state = simulator.get_state();
                let current = simulator.capture_model_state().unwrap();
                let keys = rules.action_keys();
                let values = rules.action_values(&state).unwrap();
                let vector = output
                    .format_vectors(&state, keys, &values, &current, None)
                    .unwrap();
                let player_keys = vector["current_state_context"]["player_state_feature_keys"]
                    .as_array()
                    .unwrap();
                assert_eq!(player_keys.len(), 16);
                assert!(
                    player_keys
                        .iter()
                        .all(|key| !key.as_str().unwrap().ends_with(".mp_ratio"))
                );
                let tensor = output
                    .format_tensors(&state, keys, &values, &current, None, &precision)
                    .unwrap();
                // 格式器实际使用完整 F64 canonical，在最后一步才按配置转换。
                assert_eq!(tensor, pack_tensor_payload(&vector, &precision).unwrap());
                let metadata =
                    legacy_model_state(output_schema_metadata(&vector, &schema).unwrap());
                let vector = legacy_vector(vector, &floats);
                let mut seconds = output.format(&state, "seconds").unwrap();
                let mut gcd = output.format(&state, "gcd").unwrap();
                round_metrics(&mut seconds["execution_metrics"]);
                for key in &floats {
                    round_legacy(&mut seconds[key]);
                    let definition = &rules.job().runtime().resources.definitions()[key];
                    if definition.display_unit == "seconds" {
                        let field = format!("{key}_gcd");
                        let unit = gcd["current_gcd_seconds"].as_f64().unwrap();
                        if unit > 0.0 {
                            let seconds = gcd[&field].as_f64().unwrap() * unit;
                            gcd[&field] =
                                json!((seconds * 10_000.0).round_ties_even() / 10_000.0 / unit);
                        }
                    } else {
                        round_legacy(&mut gcd[key]);
                    }
                }
                let retained = step["output"]["retained"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|row| {
                        let limit = row["limit"].as_u64().unwrap() as usize;
                        let vector = formatter(Some(limit))
                            .format_vectors(&state, keys, &values, &current, None)
                            .unwrap();
                        json!({"limit":limit,"vector":legacy_vector(vector,&floats)})
                    })
                    .collect::<Vec<_>>();
                assert_eq!(before, simulator.create_snapshot(), "输出改变了时间线");
                json!({"seconds":seconds,"gcd":gcd,"tensor":pack_tensor_payload(&vector, &precision).unwrap(),
                    "metadata":metadata,"vector":vector,"retained":retained})
            }
            op => panic!("输出基线含未知操作: {op}"),
        };
        assert_equivalent(&step["output"], &actual, &format!("steps[{index}]"));
    }
}
