// Copyright (C) 2026 ICE_crystal
// SPDX-License-Identifier: GPL-3.0-only

use std::sync::Arc;

use fight_engine::config::SchemaConfig;
use fight_engine::engine::ActionRequest;
use fight_engine::engine::simulator::Simulator;
use fight_engine::outputs::OutputFormatter;
use serde_json::json;

use crate::engine::rules;
use crate::outputs::observations;
use crate::project_root;

#[test]
fn registered_skill_states_expand_automatically_and_keep_charges_when_unavailable() {
    let mut baseline = observations();
    let mut added = baseline["project"]["job"]["skills"][0].clone();
    added["key"] = json!("added_skill");
    added["game_id"] = json!(7654321);
    baseline["project"]["job"]["skills"]
        .as_array_mut()
        .unwrap()
        .push(added);
    let rules = rules(&baseline, None);
    let mut state = rules.initial_state(None, None, 0.0).unwrap();
    for (moving, mp) in [(true, 10000), (false, 0)] {
        state.is_moving = moving;
        state.mp = mp;
        let frame = rules.capture_model_frame(&state, false).unwrap();
        let cast = &frame.skill_state["cast"];
        assert!(!cast.available);
        assert_eq!(cast.current_charges, 1);
        assert_eq!(cast.next_cooldown_seconds, 0.0);
    }
    let current = rules.capture_model_state(&state, false).unwrap();
    assert!(
        current
            .request_state
            .skill_state
            .contains_key("added_skill")
    );
    assert!(!current.request_state.skill_state.contains_key("disabled"));

    let root = project_root();
    let schema = Arc::new(SchemaConfig::load(root).unwrap());
    let output = OutputFormatter::new(
        rules.project().clone(),
        rules.system().clone(),
        rules.job().clone(),
        schema,
        None,
    )
    .unwrap();
    let vector = output
        .format_vectors(
            &state,
            rules.action_keys(),
            &rules.action_values(&state).unwrap(),
            &current,
            None,
        )
        .unwrap();
    let fields = ["available", "current_charges", "next_cooldown_seconds"];
    let expected: Vec<_> = ["previous_action_after", "request_state"]
        .into_iter()
        .flat_map(|snapshot| {
            rules.action_keys().iter().flat_map(move |key| {
                fields
                    .into_iter()
                    .map(move |field| format!("{snapshot}.{key}.{field}"))
            })
        })
        .collect();
    assert_eq!(
        vector["current_state_context"]["skill_state_feature_keys"],
        json!(expected)
    );
    assert_eq!(
        vector["current_state_context"]["tokens"][0]["skill_state"]
            .as_array()
            .unwrap()
            .len(),
        2 * rules.action_keys().len() * fields.len()
    );
}

#[test]
fn skill_states_freeze_each_snapshot_and_survive_charge_recovery_and_restore() {
    let baseline = observations();
    let rules = rules(&baseline, None);
    let mut simulator = Simulator::new(rules, 0.0, None).unwrap();
    let initial = simulator
        .capture_model_state(&simulator.get_state())
        .unwrap();
    assert_eq!(
        initial.request_state.skill_state["charge"].current_charges,
        2
    );
    assert!(
        simulator
            .submit_action(
                ActionRequest {
                    timestamp: 0.0,
                    skill_key: "charge".into(),
                },
                None
            )
            .unwrap()
            .accepted
    );
    let saved = simulator.create_snapshot();
    let mut depleted = simulator.fork();
    assert!(
        depleted
            .submit_action(
                ActionRequest {
                    timestamp: 0.0,
                    skill_key: "charge".into(),
                },
                None
            )
            .unwrap()
            .accepted
    );
    let empty = depleted.capture_model_state(&depleted.get_state()).unwrap();
    assert_eq!(empty.request_state.skill_state["charge"].current_charges, 0);
    assert!(!empty.request_state.skill_state["charge"].available);
    assert_eq!(
        empty.request_state.skill_state["charge"].next_cooldown_seconds,
        3.0
    );
    simulator.advance_to(1.234567891).unwrap();
    let current = simulator
        .capture_model_state(&simulator.get_state())
        .unwrap();
    let previous = &current.previous_action_after.skill_state["charge"];
    let request = &current.request_state.skill_state["charge"];
    assert_eq!(previous.current_charges, 1);
    assert_eq!(previous.next_cooldown_seconds, 3.0);
    assert_eq!(request.current_charges, 1);
    assert_eq!(request.next_cooldown_seconds, 3.0 - 1.234567891);
    simulator.advance_to(3.0).unwrap();
    let recovered = simulator
        .capture_model_state(&simulator.get_state())
        .unwrap();
    assert_eq!(
        recovered.request_state.skill_state["charge"].current_charges,
        2
    );
    assert_eq!(
        recovered.request_state.skill_state["charge"].next_cooldown_seconds,
        0.0
    );
    assert_eq!(
        current.request_state.skill_state["charge"].current_charges,
        1
    );
    assert_eq!(
        current.request_state.skill_state["charge"].next_cooldown_seconds,
        3.0 - 1.234567891
    );
    assert_eq!(
        initial.request_state.skill_state["charge"].current_charges,
        2
    );
    assert_eq!(
        recovered.previous_action_after,
        current.previous_action_after
    );
    simulator.restore_snapshot(&saved).unwrap();
    let restored = simulator
        .capture_model_state(&simulator.get_state())
        .unwrap();
    assert_eq!(restored.request_state.skill_state["charge"], *previous);
    assert_eq!(
        restored.previous_action_after,
        current.previous_action_after
    );
}
