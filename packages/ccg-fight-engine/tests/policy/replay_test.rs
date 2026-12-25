// Copyright (C) 2026 ICE_crystal
// SPDX-License-Identifier: GPL-3.0-only

use fight_engine::engine::simulator::Simulator;
use fight_engine::policy::{PolicySession, replay};
use serde_json::json;

use super::{policy_registry, policy_sessions, policy_summary};
use crate::assert_equivalent;
use crate::engine::{initial_state, rules};
use crate::outputs::legacy_model_state;

fn timing() -> ccg_gcd_ogcd::DecisionTiming {
    ccg_gcd_ogcd::DecisionTiming {
        post_gcd_delay_seconds: 0.05,
        instant_gcd_delay_seconds: 0.4,
        gcd_request_lead_seconds: 0.05,
        ogcd_interval_seconds: 0.3,
        weave_reserve_seconds: 0.1,
        max_jitter_seconds: 0.0,
        jitter_seed: 42,
    }
}

#[test]
fn replay_validates_and_includes_restored_history_on_the_first_frame() {
    let baseline = policy_sessions();
    let mut sim = Simulator::new(rules(&baseline, None), 0.0, None).unwrap();
    let mut policy = PolicySession::new(policy_registry(&baseline, true), None);
    policy.record(&mut sim, 0.0, "fixed_choice").unwrap();
    let expected = policy.build_vector_delta_context(&sim, 0).unwrap();
    let mut snapshot = policy.create_snapshot();
    let requests = r#"[{"timestamp":0,"skill_key":"instant"}]"#;

    snapshot[0].history_sequence = 2;
    policy.restore_snapshot(&snapshot);
    let error = replay::run(
        &mut sim,
        &mut policy,
        requests,
        "[]",
        5.0,
        "ogcd_wait",
        timing(),
    )
    .unwrap_err();
    assert!(error.contains("contiguous"));

    snapshot[0].history_sequence = 1;
    policy.restore_snapshot(&snapshot);
    let replay = replay::run(
        &mut sim,
        &mut policy,
        requests,
        "[]",
        5.0,
        "ogcd_wait",
        timing(),
    )
    .unwrap();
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
            timing(),
        )
        .unwrap();
        let path = scene["name"].as_str().unwrap();
        let output = legacy_model_state(output);
        let frames = output["observations"].as_array().unwrap();
        let times: Vec<_> = frames
            .iter()
            .map(|frame| frame["timestamp"].as_f64().unwrap())
            .collect();
        let expected: &[f64] = match path {
            "rejection_stops_remaining" => &[0.0, 0.0],
            "wait_and_facts" => &[0.0, 0.4, 0.8, 2.5, 2.9, 5.0],
            "deferred_death" => &[0.0, 0.0, 1.0, 2.45],
            "revive_batch_and_queued_cast" => &[0.0, 0.4, 2.0, 2.2, 5.5],
            _ => panic!("missing timing assertion for {path}"),
        };
        assert_eq!(times, expected, "{path}");
        let saved = scene["output"]["observations"].as_array().unwrap();
        assert_equivalent(&saved[0], &frames[0], path);
        let real = |f: &&serde_json::Value| f["is_wait"] == false;
        assert_eq!(
            saved.iter().filter(real).count(),
            frames.iter().filter(real).count()
        );
        for (a, b) in saved.iter().filter(real).zip(frames.iter().filter(real)) {
            assert_eq!(a["source_index"], b["source_index"]);
            if path != "deferred_death" {
                assert_equivalent(&a["history_markers"], &b["history_markers"], path);
            }
            for (key, value) in a["submission"].as_object().unwrap() {
                assert_equivalent(value, &b["submission"][key], path);
            }
        }
        if path == "deferred_death" {
            // 复活后的第一个真实动作只进历史，死亡标记随下一个监督帧发布。
            assert!(frames[2].get("history_markers").is_none());
            assert_eq!(
                frames[3]["history_markers"],
                json!([{"token":"<dead/>","timestamp":0.0,"after_history_length":2,"step":2}])
            );
        }
        let mut expected_state = scene["state"].clone();
        if path == "deferred_death" {
            // 复活后的单独 oGCD 不会重新打开死亡前的窗口。
            expected_state["policy_history_count"] = json!(0);
            expected_state["history_cursor"] = json!(4);
        }
        if path == "revive_batch_and_queued_cast" {
            // 排队施法尚未结束，不再额外生成第二次等待。
            expected_state["policy_history_count"] = json!(1);
            expected_state["history_cursor"] = json!(4);
        }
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
                "ogcd_wait",
                timing(),
            )
            .is_err(),
            "{kind}"
        );
    }
}
