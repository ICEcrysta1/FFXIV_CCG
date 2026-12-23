// Copyright (C) 2026 ICE_crystal
// SPDX-License-Identifier: GPL-3.0-only
// 附加许可：FightEngine 链接例外 1.1 版，见 LICENSE-FightEngine-Linking-Exception。

//! 公共玩家、MP、冷却、状态和目标 DoT 规则；职业规则由调用方独立组合。

mod rules;
pub mod timeline;

pub use rules::{SystemRules, ZERO_EPSILON};
