// Copyright (C) 2026 ICE_crystal
// SPDX-License-Identifier: GPL-3.0-only

#![cfg(test)]

//! 共享冻结的 C# 基线，测试仅运行 Rust 实现。

mod config;
mod contracts_test;
mod engine;
mod lib_test;
mod outputs;
mod policy;
mod state;
mod system;

use lib_test::{assert_equivalent, project_root};
