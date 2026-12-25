// Copyright (C) 2026 ICE_crystal
// SPDX-License-Identifier: GPL-3.0-only

//! 动作窗口、时序计划与决策时钟。

mod life;
mod timing;
mod window;

pub use life::{DeathCursor, DeathMarker, LifeEvent};
pub use timing::{DecisionTiming, DecisionWindow, NextDecision, gcd_request_delay, next_u64};
pub use window::{
    ActionKind, ActionSubmissionPlan, ActionTimingPlan, ActionWindow, GcdScale, TIME_EPSILON,
    ZERO_EPSILON, gcd_units,
};
