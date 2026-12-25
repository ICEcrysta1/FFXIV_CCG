// Copyright (C) 2026 ICE_crystal
// SPDX-License-Identifier: GPL-3.0-only

use ccg_gcd_ogcd::{
    ActionKind::{Gcd, Ogcd},
    ActionTimingPlan, ActionWindow,
};

fn timing(recast: f64, cast: f64) -> ActionTimingPlan {
    ActionTimingPlan {
        gcd_unit_seconds: 2.5,
        actual_cast_seconds: cast,
        effect_delay_seconds: cast,
        gcd_window_seconds: recast,
    }
}

#[test]
fn queued_gcd_waits_for_all_locks_and_survives_an_instant_weave() {
    let mut window = ActionWindow::new(0.0);
    window.accept(1, 0.0, Gcd, &timing(2.5, 2.25), 0.0);
    let plan = window.submission(2.0, Gcd, Some(2.6), 0.6);
    assert!(plan.queued);
    assert_eq!(plan.accepted_timestamp, 2.6);
    assert!(!window.has_queued_action());
    window.reserve(2, &plan);
    assert_eq!(
        window.submission(2.3, Gcd, Some(2.3), 0.6).reason,
        "action_queue_occupied"
    );
    assert!(window.submission(2.3, Ogcd, Some(2.3), 0.6).accepted);
    window.accept(3, 2.3, Ogcd, &timing(0.0, 0.0), 2.3);
    assert!(window.has_queued_action());
    window.accept(2, 2.6, Gcd, &timing(2.5, 0.0), 2.0);
    assert!(!window.has_queued_action());
    assert_eq!(window.ogcds_weaved(), 0);
}

#[test]
fn death_cancels_queue_and_cast_and_closes_weave_but_preserves_recast() {
    let mut window = ActionWindow::new(-1.0);
    window.accept(1, -1.0, Gcd, &timing(2.5, 2.25), -1.0);
    let plan = window.submission(1.0, Ogcd, Some(1.0), 0.6);
    window.reserve(2, &plan);
    assert!(window.has_queued_action());
    window.interrupt(1.1);
    assert!(!window.has_queued_action());
    assert_eq!(window.cast_remaining(1.1), 0.0);
    assert_eq!(window.weave_window_remaining(1.1), 0.0);
    assert_eq!(window.gcd_ready_at(), 1.5);
}

#[test]
fn weave_uses_only_the_time_after_cast_and_before_recast() {
    let mut window = ActionWindow::new(0.0);
    window.accept(1, 0.2, Gcd, &timing(2.5, 1.5), 0.0);
    assert!((window.weave_window_remaining(0.2) - 0.8).abs() < 1e-12);
    assert_eq!(window.weave_window_remaining(2.0), 0.5);
    for id in 2..=4 {
        window.accept(id, 2.0, Ogcd, &timing(0.0, 0.0), 2.0);
    }
    assert_eq!(window.weave_window_remaining(2.0), 0.0);
    assert_eq!(
        window.submission(2.0, Ogcd, Some(2.0), 0.6).reason,
        "ogcd_limit"
    );
    window.settle(2.5);
    assert_eq!(window.ogcds_weaved(), 0);
}
