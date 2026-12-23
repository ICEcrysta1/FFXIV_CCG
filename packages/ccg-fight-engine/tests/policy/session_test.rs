// Copyright (C) 2026 ICE_crystal
// SPDX-License-Identifier: GPL-3.0-only

use std::sync::Arc;

use fight_engine::config::{PolicyActionDefinition, PolicyActionRegistry, SkillBook};
use fight_engine::engine::ActionRequest;
use fight_engine::engine::simulator::Simulator;
use fight_engine::policy::{PolicyDecision, PolicySession};
use serde_json::{Value, json};

use crate::assert_equivalent;
use crate::engine::{initial_state, rules};
use crate::outputs::legacy_model_state;

pub(crate) fn policy_sessions() -> Value {
    legacy_model_state(serde_json::from_str(include_str!("policy_sessions.json")).unwrap())
}

pub(crate) fn policy_registry(baseline: &Value, extended: bool) -> Arc<PolicyActionRegistry> {
    let project = serde_json::from_value(baseline["project"].clone()).unwrap();
    let book = SkillBook::from_project_config(&project).unwrap();
    let definitions: Vec<PolicyActionDefinition> = serde_json::from_value(
        baseline[if extended {
            "actions"
        } else {
            "default_actions"
        }]
        .clone(),
    )
    .unwrap();
    Arc::new(PolicyActionRegistry::new(definitions, &book).unwrap())
}

pub(crate) fn policy_summary(sim: &Simulator, policy: &PolicySession) -> Value {
    let state = sim.get_state();
    json!({"time":sim.time(),"mp":state.mp,"history_cursor":sim.history_cursor(),
        "action_history_count":state.history.len(),"policy_history_count":policy.history_count(),
        "cumulative_potency":state.cumulative_potency,"cumulative_dot_potency":state.cumulative_dot_potency})
}

fn operation(
    sim: &mut Simulator,
    policy: &mut PolicySession,
    saved: &mut Vec<PolicyDecision>,
    input: &Value,
) -> Result<Value, String> {
    Ok(match input["op"].as_str().unwrap() {
        "submit" => {
            let r = sim.submit_action(
                ActionRequest {
                    timestamp: input["timestamp"].as_f64().unwrap(),
                    skill_key: input["skill"].as_str().unwrap().into(),
                },
                input["cast_override"].as_f64(),
            )?;
            json!({"accepted":r.accepted,"queued":r.queued,"reason":r.reason,"accepted_timestamp":r.accepted_timestamp,"effect_timestamp":r.effect_timestamp})
        }
        "advance" => {
            sim.advance_to(input["timestamp"].as_f64().unwrap())?;
            json!(true)
        }
        "record" => {
            let r = policy.record(
                sim,
                input["timestamp"].as_f64().unwrap(),
                input["key"].as_str().unwrap(),
                input["next"].as_f64().unwrap(),
            )?;
            json!({"history_sequence":r.history_sequence,"timestamp":r.timestamp,"gcd_index":r.gcd_index,"before_mp":r.state_before.mp,"after_mp":r.state_after.mp,
                "before_time":r.state_before.time(),"after_time":r.state_after.time(),"before_history":r.state_before.history.len(),"after_history":r.state_after.history.len()})
        }
        "capture" => {
            if let Some(after) = input["after"].as_u64() {
                policy.build_vector_delta_context(sim, input["next"].as_f64().unwrap(), after)?
            } else {
                policy.build_vector_context(sim, input["next"].as_f64().unwrap())?
            }
        }
        "snapshot" => {
            *saved = policy.create_snapshot();
            json!(true)
        }
        "restore" => {
            policy.restore_snapshot(saved);
            json!(true)
        }
        "mutate_snapshot" => {
            let mut changed = saved.clone();
            let mut frame = changed[0].model_state.request_state.as_ref().clone();
            frame.state.player.mp = 123;
            changed[0].model_state.request_state = Arc::new(frame);
            policy.restore_snapshot(&changed);
            json!(true)
        }
        "fork_pair" => {
            let mut fork_sim = sim.fork();
            let mut fork_policy = policy.fork();
            let time = fork_sim.time();
            fork_policy.record(&mut fork_sim, time, "ogcd_wait", 6.0)?;
            json!({"original":policy.build_vector_context(sim,6.0)?,"fork":fork_policy.build_vector_context(&fork_sim,6.0)?,"fork_state":policy_summary(&fork_sim,&fork_policy)})
        }
        "pair_restore_record" => {
            let paired_sim = sim.create_snapshot();
            let paired_policy = policy.create_snapshot();
            let time = sim.time();
            policy.record(sim, time, "ogcd_wait", 6.0)?;
            let first = policy.build_vector_context(sim, 6.0)?;
            sim.restore_snapshot(&paired_sim)?;
            policy.restore_snapshot(&paired_policy);
            policy.record(sim, time, "ogcd_wait", 6.0)?;
            json!({"first":first,"restored":policy.build_vector_context(sim,6.0)?})
        }
        "corrupt" => {
            let original = policy.create_snapshot();
            let bad = match input["mode"].as_str().unwrap() {
                "missing" => original[1..].to_vec(),
                "duplicate" => {
                    let mut bad = original.clone();
                    bad.push(original[0].clone());
                    bad
                }
                _ => {
                    let mut bad = original.clone();
                    bad[0].history_sequence = sim.history_cursor() + 1;
                    bad
                }
            };
            policy.restore_snapshot(&bad);
            let rejected = policy.build_vector_delta_context(sim, 100.0, 0).is_err();
            policy.restore_snapshot(&original);
            json!({"error":rejected})
        }
        other => return Err(format!("unknown fixture operation {other}")),
    })
}

#[test]
fn policy_wait_history_delta_and_snapshot_match_baseline() {
    let baseline = policy_sessions();
    for scene in baseline["scenarios"].as_array().unwrap() {
        let limit = scene["max_history"].as_u64().map(|n| n as usize);
        let rules = rules(&baseline, limit);
        let mut sim =
            Simulator::from_state(rules.clone(), initial_state(&rules, &scene["initial"])).unwrap();
        let mut policy = PolicySession::new(
            policy_registry(&baseline, scene["extended"].as_bool().unwrap()),
            limit,
        );
        let mut saved = Vec::new();
        for (index, step) in scene["steps"].as_array().unwrap().iter().enumerate() {
            let path = format!("{}.steps[{index}]", scene["name"].as_str().unwrap());
            let output = legacy_model_state(
                operation(&mut sim, &mut policy, &mut saved, &step["input"])
                    .unwrap_or_else(|_| json!({"error":true})),
            );
            assert_equivalent(&step["output"], &output, &format!("{path}.output"));
            assert_equivalent(
                &step["state"],
                &policy_summary(&sim, &policy),
                &format!("{path}.state"),
            );
        }
    }
}

#[test]
fn policy_record_rejects_invalid_times_without_mutation() {
    let baseline = policy_sessions();
    for limit in [None, Some(0), Some(1)] {
        let rules = rules(&baseline, limit);
        let mut sim = Simulator::new(rules, -2.0, None).unwrap();
        let mut policy = PolicySession::new(policy_registry(&baseline, true), limit);
        let first = policy.record(&mut sim, -2.0, "ogcd_wait", -1.0).unwrap();
        let simulator_before = sim.create_snapshot();
        let policy_before = policy.create_snapshot();
        for (timestamp, next) in [
            (f64::NAN, -1.0),
            (f64::INFINITY, -1.0),
            (f64::NEG_INFINITY, -1.0),
            (-2.0, f64::NAN),
            (-2.0, f64::INFINITY),
            (-2.0, f64::NEG_INFINITY),
            (-3.0, -1.0),
            (-2.0, -3.0),
        ] {
            assert!(
                policy
                    .record(&mut sim, timestamp, "ogcd_wait", next)
                    .is_err(),
                "timestamp={timestamp}, next={next}, limit={limit:?}"
            );
            assert_eq!(simulator_before, sim.create_snapshot());
            assert_eq!(policy_before, policy.create_snapshot());
        }
        let second = policy.record(&mut sim, -2.0, "ogcd_wait", -2.0).unwrap();
        assert_eq!(first.history_sequence + 1, second.history_sequence);
    }
}

#[test]
fn policy_composition_preserves_frozen_skill_charges_and_adds_wait_state() {
    let baseline = policy_sessions();
    let rules = rules(&baseline, None);
    let mut sim = Simulator::new(rules, 0.0, None).unwrap();
    let mut policy = PolicySession::new(policy_registry(&baseline, false), None);
    assert!(
        sim.submit_action(
            ActionRequest {
                timestamp: 0.0,
                skill_key: "charge".into(),
            },
            None
        )
        .unwrap()
        .accepted
    );
    policy.record(&mut sim, 0.0, "ogcd_wait", 1.0).unwrap();
    sim.advance_to(3.0).unwrap();
    let output = policy.build_vector_context(&sim, 3.0).unwrap();
    let keys = output["state_history_context"]["skill_state_feature_keys"]
        .as_array()
        .unwrap();
    let index = |key: &str| keys.iter().position(|field| field == key).unwrap();
    let history = output["state_history_context"]["tokens"][1]["skill_state"]
        .as_array()
        .unwrap();
    let current = output["current_state_context"]["tokens"][0]["skill_state"]
        .as_array()
        .unwrap();
    assert_eq!(history[index("request_state.charge.current_charges")], 1.0);
    assert_eq!(
        history[index("request_state.charge.next_cooldown_seconds")],
        3.0
    );
    assert_eq!(current[index("request_state.charge.current_charges")], 2.0);
    for snapshot in ["previous_action_after", "request_state"] {
        for values in [history, current] {
            assert_eq!(
                values[index(&format!("{snapshot}.ogcd_wait.available"))],
                1.0
            );
            assert_eq!(
                values[index(&format!("{snapshot}.ogcd_wait.current_charges"))],
                1.0
            );
            assert_eq!(
                values[index(&format!("{snapshot}.ogcd_wait.next_cooldown_seconds"))],
                0.0
            );
        }
    }
}
