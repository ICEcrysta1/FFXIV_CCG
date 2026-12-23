// Copyright (C) 2026 ICE_crystal
// SPDX-License-Identifier: GPL-3.0-only

use fight_engine::engine::simulator::Simulator;
use fight_engine::policy::{PolicySession, replay};
use serde_json::json;

use super::{policy_registry, policy_sessions, policy_summary};
use crate::assert_equivalent;
use crate::engine::{initial_state, rules};
use crate::outputs::legacy_model_state;

#[test]
fn replay_validates_and_includes_restored_history_on_the_first_frame() {
    let baseline = policy_sessions();
    let mut sim = Simulator::new(rules(&baseline, None), 0.0, None).unwrap();
    let mut policy = PolicySession::new(policy_registry(&baseline, true), None);
    policy.record(&mut sim, 0.0, "ogcd_wait", 1.0).unwrap();
    let expected = policy.build_vector_delta_context(&sim, 5.0, 0).unwrap();
    let mut snapshot = policy.create_snapshot();
    let requests = r#"[{"timestamp":0,"skill_key":"instant"}]"#;

    snapshot[0].history_sequence = 2;
    policy.restore_snapshot(&snapshot);
    let error = replay::run(&mut sim, &mut policy, requests, "[]", 5.0, "ogcd_wait").unwrap_err();
    assert!(error.contains("contiguous"));

    snapshot[0].history_sequence = 1;
    policy.restore_snapshot(&snapshot);
    let replay = replay::run(&mut sim, &mut policy, requests, "[]", 5.0, "ogcd_wait").unwrap();
    assert_eq!(replay["observations"][0]["context"], expected);
}

#[test]
fn policy_replay_preserves_external_batch_and_wait_order() {
    let baseline = policy_sessions();
    for scene in baseline["replays"].as_array().unwrap() {
        let rules = rules(&baseline, None);
        let mut sim =
            Simulator::from_state(rules.clone(), initial_state(&rules, &scene["initial"])).unwrap();
        let mut policy = PolicySession::new(policy_registry(&baseline, true), None);
        let output = replay::run(
            &mut sim,
            &mut policy,
            &scene["requests"].to_string(),
            &scene["facts"].to_string(),
            scene["fight_duration"].as_f64().unwrap(),
            scene["policy_key"].as_str().unwrap(),
        )
        .unwrap();
        let path = scene["name"].as_str().unwrap();
        assert_equivalent(&scene["output"], &legacy_model_state(output), path);
        assert_equivalent(
            &scene["state"],
            &policy_summary(&sim, &policy),
            &format!("{path}.state"),
        );
    }
    for (kind, expected) in baseline["replay_errors"].as_object().unwrap() {
        let limit = (kind == "bounded").then_some(1);
        let rules = rules(&baseline, limit);
        let mut sim = Simulator::new(rules, 0.0, None).unwrap();
        let mut policy = PolicySession::new(policy_registry(&baseline, true), limit);
        let requests = match kind.as_str() {
            "empty" => json!([]),
            "negative_cast" => {
                json!([{"timestamp":0,"skill_key":"instant","actual_cast_seconds":-1}])
            }
            _ => json!([{"timestamp":0,"skill_key":"instant"}]),
        };
        let facts = if kind == "unsorted_facts" {
            json!([{"timestamp":2,"event_kind":"movement_changed","value":true},{"timestamp":1,"event_kind":"movement_changed","value":false}])
        } else {
            json!([])
        };
        assert_eq!(
            expected.as_bool().unwrap(),
            replay::run(
                &mut sim,
                &mut policy,
                &requests.to_string(),
                &facts.to_string(),
                20.0,
                "ogcd_wait"
            )
            .is_err(),
            "{kind}"
        );
    }
}
