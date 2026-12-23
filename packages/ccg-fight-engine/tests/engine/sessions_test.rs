// Copyright (C) 2026 ICE_crystal
// SPDX-License-Identifier: GPL-3.0-only

use fight_engine::engine::sessions::{SessionOptions, SimulationEngine, SimulationSession};
use serde_json::{Value, json};

use super::rules;
use crate::assert_equivalent;
use crate::outputs::legacy_model_state;
use crate::policy::{policy_registry, policy_sessions};

fn projection(session: &SimulationSession) -> Value {
    let mut stats = serde_json::to_value(session.statistics().unwrap()).unwrap();
    stats.as_object_mut().unwrap().remove("queue_entry_count");
    let seconds = session
        .observe_at(stats["timestamp"].as_f64().unwrap(), "seconds", None)
        .unwrap()
        .value;
    json!({"seconds":seconds,"stats":stats})
}

fn options(value: &Value) -> SessionOptions {
    serde_json::from_value(value.clone()).unwrap()
}

#[test]
fn incremental_observation_supports_reread_empty_delta_and_reset() {
    let baseline = policy_sessions();
    let engine =
        SimulationEngine::new(rules(&baseline, None), policy_registry(&baseline, true), 1).unwrap();
    let session = engine.create_session(SessionOptions::default()).unwrap();
    let delta = |after| {
        session
            .observe_vector_delta_at(0.0, 1.0, after)
            .unwrap()
            .value
    };
    let initial = delta(0);
    assert!(
        session
            .submit_action(0.0, "instant", None)
            .unwrap()
            .value
            .accepted
    );
    let first = delta(0);
    session.record_policy_action(0.0, "ogcd_wait", 1.0).unwrap();
    let second = delta(1);
    assert_eq!(second["history_cursor"], 2);
    assert_eq!(delta(2)["skill_history_context"], json!([]));
    let all = delta(0);
    assert_eq!(
        all["skill_history_context"][0],
        first["skill_history_context"][0]
    );
    assert_eq!(
        all["skill_history_context"][1],
        second["skill_history_context"][0]
    );
    assert_eq!(delta(1), second);
    session.reset(SessionOptions::default()).unwrap();
    assert_eq!(delta(0), initial);
}

#[test]
fn independent_sessions_reset_close_and_parallel_execution_match_baseline() {
    let baseline = policy_sessions();
    let expected = &baseline["sessions"];
    let rules = rules(&baseline, None);
    let registry = policy_registry(&baseline, true);
    let engine = SimulationEngine::new(rules.clone(), registry.clone(), 2).unwrap();
    let a = engine
        .create_session(options(&expected["options"][0]))
        .unwrap();
    let b = engine
        .create_session(options(&expected["options"][1]))
        .unwrap();
    let initial = json!({"capacity":engine.capacity(),"job_tag":engine.job_tag(),"active_count":engine.active_count().unwrap(),"ids":[a.id(),b.id()],"states":[projection(&a),projection(&b)]});
    assert_equivalent(&expected["initial"], &initial, "sessions.initial");
    assert_eq!(
        expected["capacity_error"],
        json!(engine.create_session(SessionOptions::default()).is_err())
    );
    a.submit_action(100.0, "instant", None).unwrap();
    a.record_policy_action(100.0, "ogcd_wait", 102.0).unwrap();
    let invalid_reset = a
        .reset(SessionOptions {
            actual_base_gcd: Some(0.0),
            ..Default::default()
        })
        .is_err();
    assert_eq!(expected["invalid_reset"], json!(invalid_reset));
    assert_equivalent(
        &expected["after_invalid_reset"],
        &projection(&a),
        "sessions.after_invalid_reset",
    );
    let validation = json!({"bad_observe":a.observe_at(105.0,"bad",None).is_err(),"bad_vector_next":a.observe_at(105.0,"vector",Some(104.0)).is_err(),
        "bounded_delta":a.observe_vector_delta_at(105.0,106.0,0).is_err(),"bad_cast":a.submit_action(105.0,"cast",Some(-1.0)).is_err(),"time_after":a.statistics().unwrap().timestamp});
    assert_equivalent(
        &expected["validation_errors"],
        &validation,
        "sessions.validation_errors",
    );
    let reset = a.reset(options(&expected["reset_options"])).unwrap();
    assert_equivalent(
        &expected["reset"],
        &serde_json::to_value(reset).unwrap(),
        "sessions.reset",
    );
    assert_equivalent(
        &expected["after_reset"],
        &projection(&a),
        "sessions.after_reset",
    );
    let delta = a.observe_vector_delta_at(10.0, 12.25, 0).unwrap();
    assert_equivalent(
        &expected["initial_delta"],
        &legacy_model_state(serde_json::to_value(delta).unwrap()),
        "sessions.initial_delta",
    );
    let workers = expected["parallel_inputs"]
        .as_array()
        .unwrap()
        .iter()
        .zip([a.clone(), b.clone()])
        .map(|(input, session)| {
            let start = input["start"].as_f64().unwrap();
            let gcd = input["gcd"].as_f64().unwrap();
            let count = input["count"].as_u64().unwrap();
            std::thread::spawn(move || {
                for index in 0..count {
                    assert!(
                        session
                            .submit_action(start + index as f64 * gcd, "instant", None)
                            .unwrap()
                            .value
                            .accepted
                    );
                }
            })
        })
        .collect::<Vec<_>>();
    for worker in workers {
        worker.join().unwrap();
    }
    assert_equivalent(
        &expected["parallel"],
        &json!([projection(&a), projection(&b)]),
        "sessions.parallel",
    );
    a.close().unwrap();
    let closed_error = a.advance_to(100.0).is_err();
    let closed_reset = a.reset(SessionOptions::default()).is_err();
    let closed = a.is_closed().unwrap();
    let active_after_close = engine.active_count().unwrap();
    let replacement = engine
        .create_session(SessionOptions {
            actual_base_gcd: Some(2.5),
            initial_timestamp: 1.0,
            fight_remaining: Some(10.0),
            ..Default::default()
        })
        .unwrap();
    let replacement_state = json!({"id":replacement.id(),"state":projection(&replacement),"active_count":engine.active_count().unwrap()});
    engine.close().unwrap();
    let lifecycle = json!({"closed":closed,"closed_error":closed_error,"closed_reset":closed_reset,"active_after_close":active_after_close,"replacement":replacement_state,
        "active_after_engine_close":engine.active_count().unwrap(),"all_closed":[b.is_closed().unwrap(),replacement.is_closed().unwrap()],
        "create_closed_error":engine.create_session(SessionOptions::default()).is_err(),"old_observe_error":b.observe_at(300.0,"seconds",None).is_err()});
    assert_equivalent(&expected["lifecycle"], &lifecycle, "sessions.lifecycle");
    let errors = json!({"zero":SimulationEngine::new(rules.clone(),registry.clone(),0).is_err(),"too_large":SimulationEngine::new(rules.clone(),registry.clone(),101).is_err()});
    assert_eq!(expected["capacity_errors"], errors);
    let owner = SimulationEngine::new(rules, registry, 1).unwrap();
    let orphan = owner.create_session(SessionOptions::default()).unwrap();
    drop(owner);
    assert!(orphan.is_closed().unwrap());
    assert!(orphan.advance_to(0.0).is_err());
}
