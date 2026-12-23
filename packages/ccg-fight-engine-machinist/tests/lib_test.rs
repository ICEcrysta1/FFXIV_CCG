// Copyright (C) 2026 ICE_crystal
// SPDX-License-Identifier: GPL-3.0-only

#![cfg(test)]

#[path = "../../ccg-fight-engine/tests/engine/rules_test.rs"]
mod rules_test;

use fight_engine_machinist::Machinist;

#[test]
fn machinist_matches_real_baseline() {
    rules_test::run_fixture::<Machinist>(include_str!("jobs_machinist.json"));
}
