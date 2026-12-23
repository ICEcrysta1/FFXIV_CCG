// Copyright (C) 2026 ICE_crystal
// SPDX-License-Identifier: GPL-3.0-only
// 附加许可：FightEngine 链接例外 1.1 版，见 LICENSE-FightEngine-Linking-Exception。

//! 纯策略决策与冻结模型历史；等待只记录当前事实，不推进游戏时间。

pub mod replay;
mod session;

pub(crate) use session::{HistoryWindow, ReplayCursor};
pub use session::{PolicyDecision, PolicySession};
