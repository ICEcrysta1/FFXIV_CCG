// Copyright (C) 2026 ICE_crystal
// SPDX-License-Identifier: GPL-3.0-only

use ccg_gcd_ogcd::DecisionTiming;

const TIMING: DecisionTiming = DecisionTiming {
    post_gcd_delay_seconds: 0.05,
    instant_gcd_delay_seconds: 0.60,
    gcd_request_lead_seconds: 0.05,
    ogcd_interval_seconds: 0.50,
    weave_reserve_seconds: 0.10,
    max_jitter_seconds: 0.03,
    jitter_seed: 42,
};

#[test]
fn jitter_is_repeatable_and_independent_of_other_trajectories() {
    let at = 600.00412345;
    let plan = TIMING.after_action(at, 0.0, 2.5, 2.5, true);
    assert!(plan.weave);
    assert!((0.57..=0.63).contains(&(plan.timestamp - at)));
    let other = TIMING.after_action(0.0, 0.0, 2.5, 2.5, true);
    assert_ne!(plan.timestamp - at, other.timestamp);
    assert_eq!(
        plan.timestamp,
        TIMING.after_action(at, 0.0, 2.5, 2.5, true).timestamp
    );
}

#[test]
fn tight_windows_skip_weaving_without_crossing_a_cast_lock() {
    let timing = DecisionTiming {
        max_jitter_seconds: 0.0,
        ..TIMING
    };
    let tight = timing.after_action(0.0, 2.25, 2.5, 2.5, true);
    assert!(!tight.weave);
    assert_eq!(tight.timestamp, 2.45);
    assert_eq!(
        timing.after_action(0.0, 3.0, 2.5, 2.5, true).timestamp,
        3.05
    );
    let instant = timing.after_action(0.0, 0.0, 2.5, 2.5, true);
    assert_eq!(instant.timestamp, 0.6);
    assert!(instant.weave);
}
