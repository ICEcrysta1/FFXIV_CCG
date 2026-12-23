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

use crate::common::{self, probe};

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
    output = common::legacy_model_state(output);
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
    let baseline = common::observations();
    let rules = probe::rules(&baseline, None);
    let root = common::project_root();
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
    let mut simulator = Simulator::from_state(
        rules.clone(),
        probe::initial_state(&rules, &baseline["initial"]),
    )
    .unwrap();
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
                let current = simulator.capture_model_state(&state).unwrap();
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
                    common::legacy_model_state(output_schema_metadata(&vector, &schema).unwrap());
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
        common::assert_equivalent(&step["output"], &actual, &format!("steps[{index}]"));
    }
}
