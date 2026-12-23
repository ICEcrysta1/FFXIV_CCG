// Copyright (C) 2026 ICE_crystal
// SPDX-License-Identifier: GPL-3.0-only

#![cfg(test)]

#[path = "../../ccg-fight-engine/tests/common/baseline.rs"]
mod common;
#[path = "../../ccg-fight-engine/tests/common/jobs.rs"]
mod jobs;

use std::sync::Arc;

use fight_engine::config::SchemaConfig;
use fight_engine::contracts::JobRegistry;
use fight_engine_machinist::Machinist;

#[test]
fn machinist_matches_real_baseline() {
    let fixture = include_str!("fixtures/jobs_machinist.json");
    let mut registry = JobRegistry::default();
    registry.register::<Machinist>().unwrap();
    jobs::run_fixture(
        &serde_json::from_str(fixture).unwrap(),
        &registry,
        Arc::new(SchemaConfig::load(common::project_root()).unwrap()),
    );
}
