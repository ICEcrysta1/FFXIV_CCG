// Copyright (C) 2026 ICE_crystal
// SPDX-License-Identifier: GPL-3.0-only
// 附加许可：FightEngine 链接例外 1.1 版，见 LICENSE-FightEngine-Linking-Exception。

//! 战斗状态与不可变历史；剩余时间始终由绝对截止时刻派生。

mod combat;
pub mod resources;
pub mod skills;
pub mod status;

pub use combat::{
    ActionHistoryEntry, BuffContextEntry, CombatState, CooldownState, DotContextEntry, DotState,
    ExternalCombatEvent, ExternalEventKind, JobState, ModelStateFrame, ModelStateSnapshot,
    PlayerContext, StateContext, StatusState, TargetContext, ValidationResult,
};
