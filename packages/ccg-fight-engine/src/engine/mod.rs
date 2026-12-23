// Copyright (C) 2026 ICE_crystal
// SPDX-License-Identifier: GPL-3.0-only
// 附加许可：FightEngine 链接例外 1.1 版，见 LICENSE-FightEngine-Linking-Exception。

//! 装配共享规则，解析动作校验、时序、效果与历史；运行游标由模拟器持有。

pub mod replay;
mod rules;
pub mod sessions;
pub mod simulator;

pub use rules::{
    ActionHistoryMetadata, ActionRequest, ActionSubmissionPlan, ActionTimingPlan, EngineRules,
};
