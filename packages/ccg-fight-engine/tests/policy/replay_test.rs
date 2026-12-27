// Copyright (C) 2026 ICE_crystal
// SPDX-License-Identifier: GPL-3.0-only

use fight_engine::engine::simulator::Simulator;
use fight_engine::policy::{PolicySession, replay};
use serde_json::json;

use super::{policy_registry, policy_sessions, policy_summary};
use crate::assert_equivalent;
use crate::engine::{initial_state, rules};
use crate::outputs::legacy_model_state;

pub(crate) fn timing() -> ccg_gcd_ogcd::DecisionTiming {
    ccg_gcd_ogcd::DecisionTiming {
        post_gcd_delay_seconds: 0.05,
        instant_gcd_delay_seconds: 0.4,
        gcd_request_lead_seconds: 0.05,
        ogcd_interval_seconds: 0.3,
        weave_reserve_seconds: 0.1,
    }
}

#[test]
fn replay_validates_and_includes_restored_history_on_the_first_frame() {
    let baseline = policy_sessions();
    let mut sim = Simulator::new(rules(&baseline, None), 0.0, None).unwrap();
    let mut policy = PolicySession::new(policy_registry(&baseline, true), None, timing());
    policy.record(&mut sim, 0.0, "fixed_choice").unwrap();
    let expected = policy.build_vector_delta_context(&sim, 0).unwrap();
    let mut snapshot = policy.create_snapshot();
    let requests = r#"[{"timestamp":0,"skill_key":"instant"}]"#;

    snapshot[0].history_sequence = 2;
    policy.restore_snapshot(&snapshot);
    let error = replay::run(&mut sim, &mut policy, requests, "[]", false).unwrap_err();
    assert!(error.contains("contiguous"));

    snapshot[0].history_sequence = 1;
    policy.restore_snapshot(&snapshot);
    let replay = replay::run(&mut sim, &mut policy, requests, "[]", false).unwrap();
    assert_eq!(replay[0]["context"], expected);
}

#[test]
fn policy_replay_only_executes_supplied_requests() {
    let baseline = policy_sessions();
    for scene in baseline["replays"].as_array().unwrap() {
        let rules = rules(&baseline, None);
        let mut sim =
            Simulator::from_state(rules.clone(), initial_state(&rules, &scene["initial"])).unwrap();
        let mut policy = PolicySession::new(policy_registry(&baseline, true), None, timing());
        let output = replay::run(
            &mut sim,
            &mut policy,
            &scene["requests"].to_string(),
            &scene["facts"].to_string(),
            false,
        )
        .unwrap();
        let path = scene["name"].as_str().unwrap();
        let output = legacy_model_state(output);
        let frames = output.as_array().unwrap();
        let saved = scene["output"]["observations"].as_array().unwrap();
        let real = saved
            .iter()
            .filter(|f| f["is_wait"] == false)
            .collect::<Vec<_>>();
        assert_eq!(frames.len(), real.len(), "{path}");
        assert_equivalent(&real[0]["context"], &frames[0]["context"], path);
        for (index, (a, b)) in real.iter().zip(frames).enumerate() {
            assert_eq!(
                b["timestamp"].as_f64(),
                scene["requests"][index]["timestamp"].as_f64()
            );
            for (key, value) in a["submission"].as_object().unwrap() {
                assert_equivalent(value, &b["submission"][key], path);
            }
        }
        if path == "deferred_death" {
            assert_eq!(
                frames[2]["history_markers"],
                json!([{"token":"<dead/>","timestamp":0.0,"after_history_length":2}])
            );
        }
        let mut expected_state = scene["state"].clone();
        expected_state["policy_history_count"] = json!(0);
        expected_state["history_cursor"] = expected_state["action_history_count"].clone();
        assert_equivalent(
            &expected_state,
            &policy_summary(&sim, &policy),
            &format!("{path}.state"),
        );
    }
    for (kind, expected) in baseline["replay_errors"].as_object().unwrap() {
        let limit = (kind == "bounded").then_some(1);
        let rules = rules(&baseline, limit);
        let mut sim = Simulator::new(rules, 0.0, None).unwrap();
        let mut policy = PolicySession::new(policy_registry(&baseline, true), limit, timing());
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
                false,
            )
            .is_err(),
            "{kind}"
        );
    }
}

#[test]
fn early_observation_only_sees_deaths_through_its_timestamp() {
    let baseline = policy_sessions();
    let mut sim = Simulator::new(rules(&baseline, None), 0.0, None).unwrap();
    let mut policy = PolicySession::new(policy_registry(&baseline, true), None, timing());
    let requests = r#"[
        {"timestamp":1.0,"observe_at":0.5,"skill_key":"instant"},
        {"timestamp":1.5,"skill_key":"punch"}
    ]"#;
    let facts = r#"[
        {"timestamp":0.6,"event_kind":"player_death"},
        {"timestamp":0.9,"event_kind":"player_revived_lb3"}
    ]"#;
    let old_facts = facts.replace("event_kind", "kind");
    let error = replay::run(&mut sim, &mut policy, requests, &old_facts, false).unwrap_err();
    assert!(error.contains("unknown field `kind`"));
    let frames = replay::run(&mut sim, &mut policy, requests, facts, false).unwrap();
    assert_eq!(frames[0]["timestamp"], 0.5);
    assert!(frames[0].get("history_markers").is_none());
    assert_eq!(frames[1]["history_markers"][0]["timestamp"], 0.6);
}

#[test]
fn preview_tracks_actual_acceptance_and_never_changes_the_queue() {
    let baseline = policy_sessions();
    let mut sim = Simulator::new(rules(&baseline, None), 0.0, None).unwrap();
    let mut policy = PolicySession::new(policy_registry(&baseline, true), None, timing());
    let requests = r#"[
        {"timestamp":0,"skill_key":"instant"},
        {"timestamp":2,"skill_key":"instant"},
        {"timestamp":2.1,"skill_key":"punch"},
        {"timestamp":4.5,"skill_key":"instant"}
    ]"#;
    let initial = sim.create_snapshot();
    let preview = replay::run(&mut sim, &mut policy, requests, "[]", true).unwrap();
    assert_eq!(sim.create_snapshot(), initial);
    assert_eq!(policy.history_count(), 0);
    assert_eq!(preview[1]["submission"]["accepted_timestamp"], 2.5);
    assert_eq!(preview[2]["weave"], true);
    assert_eq!(preview[2]["gcd_index"], 1);
    assert_eq!(preview[3]["gcd_index"], 2);
    assert_eq!(preview[3]["window"]["opened_at"], 2.5);
    let frames = replay::run(&mut sim, &mut policy, requests, "[]", false).unwrap();
    assert_eq!(frames.as_array().unwrap().len(), 4);
    assert_eq!(frames[2]["timestamp"], 2.1);
    assert_eq!(frames[3]["context"]["history_cursor"], 3);
    assert_eq!(policy.history_count(), 0);
}
