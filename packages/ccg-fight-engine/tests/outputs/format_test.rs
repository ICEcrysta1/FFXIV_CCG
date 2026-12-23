// Copyright (C) 2026 ICE_crystal
// SPDX-License-Identifier: GPL-3.0-only

use std::sync::Arc;

use fight_engine::config::{PrecisionConfig, SchemaConfig, TensorDtype};
use fight_engine::engine::simulator::Simulator;
use fight_engine::outputs::{
    OutputFormatter, build_death_token, pack_tensor_payload, scene_context,
};
use serde_json::json;

use crate::common::{self, probe};

#[test]
fn numeric_layouts_scene_schema_and_death_marker_match_baseline() {
    let baseline = common::observations();
    let root = common::project_root();
    let schema = SchemaConfig::load(root).unwrap();
    let precision = PrecisionConfig::load(root).unwrap();
    common::assert_equivalent(
        &baseline["packing"]["output"],
        &pack_tensor_payload(&baseline["packing"]["input"], &precision).unwrap(),
        "packing",
    );
    common::assert_equivalent(
        &baseline["empty_scene"],
        &scene_context(&schema).unwrap(),
        "empty_scene",
    );
    let death = &baseline["death_token"];
    common::assert_equivalent(
        death,
        &build_death_token(
            death["timestamp"].as_f64().unwrap(),
            death["after_history_length"].as_u64().unwrap(),
        ),
        "death_token",
    );
}

#[test]
fn tensor_precision_is_applied_without_changing_canonical_or_layout() {
    let baseline = common::observations();
    let rules = probe::rules(&baseline, None);
    let root = common::project_root();
    let output = OutputFormatter::new(
        rules.project().clone(),
        rules.system().clone(),
        rules.job().clone(),
        Arc::new(SchemaConfig::load(root).unwrap()),
        None,
    )
    .unwrap();
    let simulator = Simulator::from_state(
        rules.clone(),
        probe::initial_state(&rules, &baseline["initial"]),
    )
    .unwrap();
    let state = simulator.get_state();
    let current = simulator.capture_model_state(&state).unwrap();
    let keys = rules.action_keys();
    let values = vec![0.4; keys.len()];
    let canonical = output
        .format_vectors(&state, keys, &values, &current, None)
        .unwrap();
    let mut precision = PrecisionConfig::load(root).unwrap();
    for (dtype, expected) in [
        (TensorDtype::Float32, 0.4000000059604645),
        (TensorDtype::Float16, 0.39990234375),
        (TensorDtype::Bfloat16, 0.400390625),
    ] {
        precision.float_dtype = dtype;
        let tensor = output
            .format_tensors(&state, keys, &values, &current, None, &precision)
            .unwrap();
        assert_eq!(tensor["action_values"]["values"][0], json!(expected));
        assert_eq!(tensor["action_values"]["is_null"][0], json!(false));
        assert_eq!(
            pack_tensor_payload(
                &json!([
                    {"value": 0.4, "missing": null, "flag": true, "id": 1},
                    {"value": -0.4, "missing": 1.0, "flag": false, "id": 2},
                ]),
                &precision,
            )
            .unwrap(),
            json!({
                "value": {"values": [expected, -expected], "is_null": [false, false]},
                "missing": {"values": [0.0, 1.0], "is_null": [true, false]},
                "flag": [true, false], "id": [1, 2],
            }),
        );
        assert_eq!(
            canonical,
            output
                .format_vectors(&state, keys, &values, &current, None)
                .unwrap(),
        );
        assert_eq!(canonical["action_values"][0], json!(0.4));
    }
}

#[test]
fn tensor_precision_rounds_once_at_midpoints_subnormals_and_overflow() {
    let root = common::project_root();
    let mut precision = PrecisionConfig::load(root).unwrap();
    for (dtype, ulp, smallest, largest, overflow_midpoint) in [
        (
            TensorDtype::Float32,
            2.0_f64.powi(-23),
            2.0_f64.powi(-149),
            f64::from(f32::MAX),
            2.0_f64.powi(128) - 2.0_f64.powi(103),
        ),
        (
            TensorDtype::Float16,
            2.0_f64.powi(-10),
            2.0_f64.powi(-24),
            65504.0,
            65520.0,
        ),
        (
            TensorDtype::Bfloat16,
            2.0_f64.powi(-7),
            2.0_f64.powi(-133),
            f64::from(f32::from_bits(0x7f7f0000)),
            2.0_f64.powi(128) - 2.0_f64.powi(119),
        ),
    ] {
        precision.float_dtype = dtype;
        let midpoint = 1.0 + ulp / 2.0;
        for (raw, expected) in [
            (0.0, 0.0),
            (-0.0, -0.0),
            (midpoint.next_down(), 1.0),
            (midpoint, 1.0),
            (midpoint.next_up(), 1.0 + ulp),
            (1.0 + 1.5 * ulp, 1.0 + 2.0 * ulp),
            (-midpoint.next_up(), -1.0 - ulp),
            (smallest / 2.0, 0.0),
            ((smallest / 2.0).next_up(), smallest),
            (-smallest / 2.0, -0.0),
            (smallest, smallest),
            (overflow_midpoint.next_down(), largest),
            (largest, largest),
        ] {
            let packed = pack_tensor_payload(&json!([raw]), &precision).unwrap();
            assert_eq!(
                packed["values"][0].as_f64().unwrap().to_bits(),
                expected.to_bits(),
                "{dtype:?}: {raw:e}",
            );
        }
        for raw in [overflow_midpoint, -overflow_midpoint, f64::MAX] {
            assert!(pack_tensor_payload(&json!([raw]), &precision).is_err());
        }
    }
}
