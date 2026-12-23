// Copyright (C) 2026 ICE_crystal
// SPDX-License-Identifier: GPL-3.0-only

use fight_engine::config::ResourceValue;
use fight_engine::state::{CombatState, CooldownState, DotState, StatusState};
use fight_engine::system::timeline::{Timeline, TimelineMutation};
use serde_json::json;

use crate::assert_equivalent;
use crate::config::foundation;

#[test]
fn resource_deadlines_and_clone_isolation_match_csharp() {
    let baseline = foundation();
    let mut state = CombatState::default();
    state
        .statuses
        .insert("probe".into(), StatusState::new(100.0, 12.5, 2));
    state
        .job
        .statuses
        .insert("job_probe".into(), StatusState::new(100.0, 5.0, 1));
    state.job.resources.extend([
        ("heat".into(), ResourceValue::Integer(50)),
        ("active".into(), ResourceValue::Bool(true)),
        ("timer".into(), ResourceValue::Float(12.5)),
    ]);
    state
        .dots
        .insert("dot".into(), DotState::new(100.0, 15.0, 40.0, 3.0, 3.0));
    state.cooldowns.insert(
        "cooldown".into(),
        CooldownState::new(100.0, 1, vec![5.0, 10.0]),
    );
    let mut timeline = Timeline::<()>::new(state).expect("初始时间应有效");
    let mut resources = Vec::new();
    for time in [100.0, 103.0, 120.0] {
        // 这里只推进观测时钟；到期资源的结算留给后续时间线场景。
        let state = timeline
            .advance_to(time, |_| Vec::new(), |_, _| Ok(TimelineMutation::default()))
            .expect("时钟应单调推进");
        let status = &state.statuses["probe"];
        let job_status = &state.job.statuses["job_probe"];
        let dot = &state.dots["dot"];
        let cooldown = &state.cooldowns["cooldown"];
        resources.push(json!({
            "time": state.time(),
            "status_remaining": status.remaining(time),
            "status_expires_at": status.expires_at,
            "status_stacks": state.status_stacks("probe"),
            "has_status": state.has_status("probe"),
            "job_remaining": job_status.remaining(time),
            "job_stacks": state.job.status_stacks(time, "job_probe"),
            "has_job_status": state.job.has_status(time, "job_probe"),
            "dot_remaining": state.dot_remaining("dot"),
            "dot_expires_at": dot.expires_at,
            "dot_next_tick_at": dot.next_tick_at,
            "dot_next_tick_in_seconds": dot.next_tick_in_seconds(time),
            "potency_per_tick": dot.potency_per_tick,
            "tick_interval": dot.tick_interval,
            "available_charges": cooldown.available_charges,
            "recharge_ready_at": cooldown.recharge_ready_at,
            "recharge_timers": cooldown.recharge_timers(time),
        }));
    }
    assert_equivalent(&baseline["resources"], &json!(resources), "resources");

    let state = timeline.state();
    let mut clone = state.clone();
    clone.statuses.get_mut("probe").unwrap().stacks = 99;
    clone.job.statuses.get_mut("job_probe").unwrap().stacks = 99;
    clone
        .job
        .resources
        .insert("heat".into(), ResourceValue::Integer(99));
    clone.dots.get_mut("dot").unwrap().potency_per_tick = 99.0;
    clone
        .cooldowns
        .get_mut("cooldown")
        .unwrap()
        .recharge_ready_at
        .push(999.0);
    let isolated = state.statuses["probe"].stacks == 2
        && state.job.statuses["job_probe"].stacks == 1
        && state.job.resources["heat"] == ResourceValue::Integer(50)
        && state.dots["dot"].potency_per_tick == 40.0
        && state.cooldowns["cooldown"].recharge_ready_at.len() == 2;
    assert_eq!(baseline["clone_isolated"], json!(isolated));
}
