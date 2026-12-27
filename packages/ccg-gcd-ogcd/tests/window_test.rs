// Copyright (C) 2026 ICE_crystal
// SPDX-License-Identifier: GPL-3.0-only

use ccg_gcd_ogcd::{
    ActionKind::{Gcd, Ogcd},
    ActionTimingPlan, ActionWindow, LifeEvent,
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
    let plan = window.submission(2.0, Gcd, Some(2.6), 0.6, None);
    assert!(plan.queued);
    assert_eq!(plan.accepted_timestamp, 2.6);
    assert!(!window.has_queued_action());
    window.reserve(2, Gcd, &plan);
    assert_eq!(
        window.submission(2.3, Gcd, Some(2.3), 0.6, None).reason,
        "action_queue_occupied"
    );
    assert!(window.submission(2.3, Ogcd, Some(2.3), 0.6, None).accepted);
    window.accept(3, 2.3, Ogcd, &timing(0.0, 0.0), 2.3);
    assert!(window.has_queued_action());
    assert_eq!(
        window.submission(2.5, Gcd, Some(2.5), 0.6, None).reason,
        "action_queue_occupied"
    );
    window.accept(2, 2.6, Gcd, &timing(2.5, 0.0), 2.0);
    assert!(!window.has_queued_action());
    assert_eq!(window.last_accepted(), Some((2.6, Gcd)));
    assert_eq!(window.ogcds_weaved(), 0);
}

#[test]
fn death_cancels_queue_and_cast_and_closes_weave_but_preserves_recast() {
    let mut window = ActionWindow::new(-1.0);
    window.accept(1, -1.0, Gcd, &timing(2.5, 2.25), -1.0);
    let plan = window.submission(1.0, Ogcd, Some(1.0), 0.6, None);
    window.reserve(2, Ogcd, &plan);
    assert!(window.has_queued_action());
    window.apply_life_event(1.1, LifeEvent::Death, 0).unwrap();
    assert!(window.is_dead());
    assert_eq!(window.last_accepted(), None);
    assert_eq!(window.queued_at(), None);
    assert_eq!(
        window.submission(1.1, Ogcd, Some(1.1), 0.6, None).reason,
        "player_dead"
    );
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
        window.submission(2.0, Ogcd, Some(2.0), 0.6, None).reason,
        "ogcd_limit"
    );
    assert!(window.submission(2.0, Ogcd, Some(2.5), 0.6, None).queued);
    window.settle(2.5);
    assert_eq!(window.ogcds_weaved(), 0);
}

#[test]
fn queued_weave_reserves_the_last_slot_until_it_lands() {
    let mut window = ActionWindow::new(0.0);
    window.accept(1, 0.0, Gcd, &timing(2.5, 0.0), 0.0);
    for id in 2..=3 {
        window.accept(id, 0.7, Ogcd, &timing(0.0, 0.0), 0.7);
    }
    assert_eq!(window.decision_kind(1.0, 0.05), Some(Ogcd));
    let plan = window.submission(1.0, Ogcd, Some(1.5), 0.6, None);
    assert!(plan.queued);
    window.reserve(4, Ogcd, &plan);
    assert_eq!(window.decision_kind(1.1, 0.05), None);
    assert_eq!(
        window.submission(1.1, Ogcd, Some(1.1), 0.6, None).reason,
        "ogcd_limit"
    );
    window.accept(4, 1.5, Ogcd, &timing(0.0, 0.0), 1.0);
    assert_eq!(window.ogcds_weaved(), 3);
    assert_eq!(window.decision_kind(2.45, 0.05), Some(Gcd));
}
