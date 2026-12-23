// Copyright (C) 2026 ICE_crystal
// SPDX-License-Identifier: GPL-3.0-only

use fight_engine::engine::simulator::Simulator;
use fight_engine::policy::{PolicySession, replay};
use serde_json::json;

use crate::common::{self, probe};

#[test]
fn policy_replay_preserves_external_batch_and_wait_order() {
    let baseline = common::policy_sessions();
    for scene in baseline["replays"].as_array().unwrap() {
        let rules = probe::rules(&baseline, None);
        let mut sim = Simulator::from_state(
            rules.clone(),
            probe::initial_state(&rules, &scene["initial"]),
        )
        .unwrap();
        let mut policy = PolicySession::new(probe::policy_registry(&baseline, true), None);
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
        common::assert_equivalent(&scene["output"], &common::legacy_model_state(output), path);
        common::assert_equivalent(
            &scene["state"],
            &probe::policy_summary(&sim, &policy),
            &format!("{path}.state"),
        );
    }
    for (kind, expected) in baseline["replay_errors"].as_object().unwrap() {
        let limit = (kind == "bounded").then_some(1);
        let rules = probe::rules(&baseline, limit);
        let mut sim = Simulator::new(rules, 0.0, None).unwrap();
        let mut policy = PolicySession::new(probe::policy_registry(&baseline, true), limit);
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
