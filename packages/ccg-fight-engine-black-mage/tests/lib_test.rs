// Copyright (C) 2026 ICE_crystal
// SPDX-License-Identifier: GPL-3.0-only

#![cfg(test)]

#[path = "../../ccg-fight-engine/tests/engine/rules_test.rs"]
mod rules_test;

use fight_engine_black_mage::BlackMage;

#[test]
fn black_mage_matches_real_baseline() {
    rules_test::run_fixture::<BlackMage>(include_str!("jobs_black_mage.json"));
}
