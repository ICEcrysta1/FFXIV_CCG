// Copyright (C) 2026 ICE_crystal
// SPDX-License-Identifier: GPL-3.0-only

use std::sync::Arc;

use fight_engine::config::{PolicyActionDefinition, PolicyActionRegistry, SkillBook};
use fight_engine::engine::ActionRequest;
use fight_engine::engine::simulator::Simulator;
use fight_engine::policy::PolicySession;
use serde_json::{Value, json};

use crate::assert_equivalent;
use crate::engine::rules;
use crate::outputs::legacy_model_state;

pub(crate) fn policy_sessions() -> Value {
    let mut fixture =
        legacy_model_state(serde_json::from_str(include_str!("policy_sessions.json")).unwrap());
    // 首帧均为 GCD 决策，旧快照的可用性包含所有类型。
    let opening = json!([
        true, false, false, true, false, true, true, false, false, false, true
    ]);
    fixture["sessions"]["initial_delta"]["value"]["action_legal_mask"] = opening.clone();
    for replay in fixture["replays"].as_array_mut().unwrap() {
        let context = &mut replay["output"]["observations"][0]["context"];
        let mut mask = opening.clone();
        mask[10] = context["action_legal_mask"][10].clone();
        context["action_legal_mask"] = mask;
    }
    fixture["sessions"]["after_invalid_reset"]["seconds"]["weave_window_seconds"] = json!(0.0);
    fixture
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

fn open_window(sim: &mut Simulator) {
    assert!(
        sim.submit_action(
            ActionRequest {
                timestamp: sim.time(),
                skill_key: "instant".into()
            },
            None,
            None
        )
        .unwrap()
        .accepted
    );
}

#[test]
fn wait_history_delta_snapshot_and_fork_follow_the_window() {
    let baseline = policy_sessions();
    let mut sim = Simulator::new(rules(&baseline, None), 0.0, None).unwrap();
    let mut policy = PolicySession::new(policy_registry(&baseline, true), None, super::timing());
    assert!(policy.record(&mut sim, 0.0, "ogcd_wait").is_err());
    open_window(&mut sim);
    policy.record(&mut sim, 0.0, "ogcd_wait").unwrap();
    let mut expected = baseline["scenarios"][0]["steps"][3]["output"].clone();
    expected["action_legal_mask"] = json!(vec![false; 11]);
    let full = policy.build_vector_context(&sim).unwrap();
    assert_equivalent(&expected, &legacy_model_state(full.clone()), "wait");
    let delta = policy.build_vector_delta_context(&sim, 1).unwrap();
    assert_eq!(
        delta["skill_history_context"][0],
        full["skill_history_context"][1]
    );
    assert!(policy.build_vector_delta_context(&sim, 3).is_err());

    let saved = policy.create_snapshot();
    let mut fork = policy.fork();
    let mut other = sim.fork();
    other.advance_to(1.0).unwrap();
    assert!(fork.record(&mut other, 1.0, "ogcd_wait").is_err());
    other.advance_to(3.0).unwrap();
    open_window(&mut other);
    fork.record(&mut other, 3.0, "ogcd_wait").unwrap();
    assert_eq!(policy.build_vector_context(&sim).unwrap(), full);
    assert_eq!(
        fork.build_vector_context(&other).unwrap()["history_cursor"],
        4
    );

    let mut bad = saved.clone();
    bad.push(saved[0].clone());
    policy.restore_snapshot(&bad);
    assert!(policy.build_vector_delta_context(&sim, 0).is_err());
    policy.restore_snapshot(&[]);
    assert!(policy.build_vector_delta_context(&sim, 0).is_err());
    policy.restore_snapshot(&saved);
    assert_eq!(policy.build_vector_context(&sim).unwrap(), full);
    sim.advance_to(3.0).unwrap();
    assert!(policy.record(&mut sim, 3.0, "ogcd_wait").is_err());
    assert_eq!(sim.history_cursor(), 2);
}

#[test]
fn policy_record_rejects_invalid_times_without_mutation() {
    let baseline = policy_sessions();
    for limit in [None, Some(0), Some(1)] {
        let rules = rules(&baseline, limit);
        let mut sim = Simulator::new(rules, -2.0, None).unwrap();
        let mut policy =
            PolicySession::new(policy_registry(&baseline, true), limit, super::timing());
        open_window(&mut sim);
        let first = policy.record(&mut sim, -2.0, "ogcd_wait").unwrap();
        let simulator_before = sim.create_snapshot();
        let policy_before = policy.create_snapshot();
        for timestamp in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -3.0] {
            assert!(
                policy.record(&mut sim, timestamp, "ogcd_wait").is_err(),
                "timestamp={timestamp}, limit={limit:?}"
            );
            assert_eq!(simulator_before, sim.create_snapshot());
            assert_eq!(policy_before, policy.create_snapshot());
        }
        assert!(policy.record(&mut sim, -2.0, "ogcd_wait").is_err());
        assert_eq!(first.history_sequence, sim.history_cursor());
        let context = policy.build_vector_context(&sim).unwrap();
        assert_eq!(
            context["skill_history_context"].as_array().unwrap().len(),
            limit.unwrap_or(2)
        );
    }
}

#[test]
fn policy_composition_preserves_frozen_skill_charges_and_adds_wait_state() {
    let baseline = policy_sessions();
    let rules = rules(&baseline, None);
    let mut sim = Simulator::new(rules, 0.0, None).unwrap();
    let mut policy = PolicySession::new(policy_registry(&baseline, false), None, super::timing());
    assert!(
        sim.submit_action(
            ActionRequest {
                timestamp: 0.0,
                skill_key: "charge".into(),
            },
            None,
            None
        )
        .unwrap()
        .accepted
    );
    open_window(&mut sim);
    policy.record(&mut sim, 0.0, "ogcd_wait").unwrap();
    sim.advance_to(3.0).unwrap();
    let output = policy.build_vector_context(&sim).unwrap();
    let keys = output["state_history_context"]["skill_state_feature_keys"]
        .as_array()
        .unwrap();
    let index = |key: &str| keys.iter().position(|field| field == key).unwrap();
    let history = output["state_history_context"]["tokens"][2]["skill_state"]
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
