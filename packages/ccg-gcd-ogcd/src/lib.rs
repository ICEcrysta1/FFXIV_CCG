// Copyright (C) 2026 ICE_crystal
// SPDX-License-Identifier: GPL-3.0-only

//! 日志监督与在线策略共用的动作窗口、时序计划与决策时钟。

mod life;
mod timing;
mod window;

pub use life::{DeathCursor, DeathMarker, LifeEvent};
pub use timing::{DecisionTiming, NextDecision, RequestAlignment, gcd_request_delay, next_u64};
pub use window::{
    ActionKind, ActionSubmissionPlan, ActionTimingPlan, ActionWindow, GcdScale, TIME_EPSILON,
    ZERO_EPSILON, gcd_units,
};
