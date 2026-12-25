// Copyright (C) 2026 ICE_crystal
// SPDX-License-Identifier: GPL-3.0-only

use std::path::Path;

use serde_json::Value;

pub(crate) fn project_root() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(2)
        .expect("状态机各包应位于仓库的 packages 目录下")
}

/// 旧 C# 快照单独保存了插入截止时刻和两套同义字段。窗口余量由独立包的边界测试覆盖。
pub(crate) fn window_fixture(source: &str) -> Value {
    fn project(value: &mut Value) {
        match value {
            Value::Object(fields) => {
                fields.remove("weave_ends_at");
                fields.remove("ogcd_window_seconds");
                fields.remove("ogcd_window_gcds");
                fields.values_mut().for_each(project);
            }
            Value::Array(items) => items.iter_mut().for_each(project),
            _ => {}
        }
    }
    let mut value = serde_json::from_str(source).unwrap();
    project(&mut value);
    value
}

/// 离散值和顺序严格比较；浮点保留 FP32 级误差边界并报告字段路径。
pub(crate) fn assert_equivalent(expected: &Value, actual: &Value, path: &str) {
    match (expected, actual) {
        (Value::Object(expected), Value::Object(actual)) => {
            assert_eq!(expected.len(), actual.len(), "{path}: 字段数量不同");
            for (key, expected) in expected {
                let next = format!("{path}.{key}");
                let actual = actual
                    .get(key)
                    .unwrap_or_else(|| panic!("{next}: 缺少字段"));
                assert_equivalent(expected, actual, &next);
            }
        }
        (Value::Array(expected), Value::Array(actual)) => {
            assert_eq!(expected.len(), actual.len(), "{path}: 数组长度不同");
            for (index, (expected, actual)) in expected.iter().zip(actual).enumerate() {
                assert_equivalent(expected, actual, &format!("{path}[{index}]"));
            }
        }
        (Value::Number(expected), Value::Number(actual)) => {
            if let (Some(expected), Some(actual)) = (expected.as_i64(), actual.as_i64()) {
                assert_eq!(expected, actual, "{path}: 整数不同");
            } else {
                let expected = expected.as_f64().unwrap();
                let actual = actual.as_f64().unwrap();
                assert!(
                    (expected - actual).abs() <= expected.abs().max(1.0) * 1e-6,
                    "{path}: C#={expected}, Rust={actual}"
                );
            }
        }
        _ => assert_eq!(expected, actual, "{path}: 值或类型不同"),
    }
}
