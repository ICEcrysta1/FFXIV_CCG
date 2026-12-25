// Copyright (C) 2026 ICE_crystal
// SPDX-License-Identifier: GPL-3.0-only

use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ActionKind {
    #[default]
    Gcd,
    Ogcd,
}

impl ActionKind {
    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "gcd" => Ok(Self::Gcd),
            "ogcd" => Ok(Self::Ogcd),
            _ => Err(format!("unsupported action kind: {value}")),
        }
    }
}

const MAX_OGCD_PER_WINDOW: i32 = 3;
pub const ZERO_EPSILON: f64 = 0.0001;
pub const TIME_EPSILON: f64 = 0.000_000_1;

/// 每条轨迹独占窗口。只保存绝对截止时刻，当前时间由引擎时间线提供。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ActionWindow {
    gcd_index: i32,
    cast_ends_at: f64,
    gcd_ready_at: f64,
    weaves: Option<i32>,
    queued_action: Option<u64>,
}

impl ActionWindow {
    pub fn new(now: f64) -> Self {
        Self {
            gcd_index: 0,
            cast_ends_at: now,
            gcd_ready_at: now,
            weaves: None,
            queued_action: None,
        }
    }

    pub fn gcd_index(&self) -> i32 {
        self.gcd_index
    }

    pub fn cast_ends_at(&self) -> f64 {
        self.cast_ends_at
    }

    pub fn gcd_ready_at(&self) -> f64 {
        self.gcd_ready_at
    }

    pub fn cast_remaining(&self, now: f64) -> f64 {
        (self.cast_ends_at - now).max(0.0)
    }

    pub fn gcd_remaining(&self, now: f64) -> f64 {
        (self.gcd_ready_at - now).max(0.0)
    }

    pub fn weave_window_remaining(&self, now: f64) -> f64 {
        if self.weaves.is_none() || self.at_weave_limit() {
            return 0.0;
        }
        self.gcd_remaining(now.max(self.cast_ends_at))
    }

    pub fn ogcds_weaved(&self) -> i32 {
        self.weaves.unwrap_or(0)
    }

    fn at_weave_limit(&self) -> bool {
        self.ogcds_weaved() >= MAX_OGCD_PER_WINDOW
    }

    pub fn has_queued_action(&self) -> bool {
        self.queued_action.is_some()
    }

    pub fn submission(
        &self,
        now: f64,
        kind: ActionKind,
        charge_at: Option<f64>,
        queue_seconds: f64,
    ) -> ActionSubmissionPlan {
        let gcd_locked = self.gcd_remaining(now) > ZERO_EPSILON;
        if kind == ActionKind::Ogcd && gcd_locked && self.at_weave_limit() {
            return ActionSubmissionPlan::rejected(now, "ogcd_limit".into());
        }
        let Some(charge_at) = charge_at else {
            return ActionSubmissionPlan::rejected(now, "cooldown_locked".into());
        };
        let casting = self.cast_remaining(now) > ZERO_EPSILON;
        let waiting_gcd = kind == ActionKind::Gcd && gcd_locked;
        let mut ready = now.max(charge_at);
        if casting {
            ready = ready.max(self.cast_ends_at);
        }
        if waiting_gcd {
            ready = ready.max(self.gcd_ready_at);
        }
        if ready == now {
            return ActionSubmissionPlan::accepted(now, false);
        }
        if self.has_queued_action() {
            return ActionSubmissionPlan::rejected(now, "action_queue_occupied".into());
        }
        if ready - now > queue_seconds + ZERO_EPSILON {
            let reason = if casting {
                "cast_locked"
            } else if waiting_gcd {
                "gcd_locked"
            } else {
                "cooldown_locked"
            };
            return ActionSubmissionPlan::rejected(ready, reason.into());
        }
        ActionSubmissionPlan::accepted(ready, true)
    }

    pub fn reserve(&mut self, id: u64, plan: &ActionSubmissionPlan) {
        if plan.queued {
            self.queued_action = Some(id);
        }
    }

    pub fn accept(
        &mut self,
        id: u64,
        now: f64,
        kind: ActionKind,
        timing: &ActionTimingPlan,
        requested: f64,
    ) {
        if self.queued_action == Some(id) {
            self.queued_action = None;
        }
        match kind {
            ActionKind::Gcd => {
                self.gcd_index += 1;
                self.cast_ends_at = timing.cast_ends_at(now);
                self.gcd_ready_at = now.max(requested + timing.gcd_window_seconds);
                self.weaves = Some(0);
            }
            ActionKind::Ogcd => self.weaves = Some(self.ogcds_weaved() + 1),
        }
    }

    pub fn ready_event(&self, now: f64) -> Option<f64> {
        (self.gcd_ready_at > now || self.ogcds_weaved() > 0).then_some(now.max(self.gcd_ready_at))
    }

    pub fn settle(&mut self, now: f64) {
        if self.gcd_ready_at <= now + ZERO_EPSILON {
            self.weaves = None;
        }
    }

    pub fn interrupt(&mut self, now: f64) {
        self.queued_action = None;
        self.cast_ends_at = now;
        self.weaves = None;
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ActionTimingPlan {
    pub gcd_unit_seconds: f64,
    pub actual_cast_seconds: f64,
    pub effect_delay_seconds: f64,
    pub gcd_window_seconds: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ActionSubmissionPlan {
    pub accepted: bool,
    pub queued: bool,
    pub reason: String,
    pub accepted_timestamp: f64,
}

impl ActionSubmissionPlan {
    fn accepted(accepted_timestamp: f64, queued: bool) -> Self {
        Self {
            accepted: true,
            queued,
            reason: String::new(),
            accepted_timestamp,
        }
    }

    pub fn rejected(accepted_timestamp: f64, reason: String) -> Self {
        Self {
            accepted: false,
            queued: false,
            reason,
            accepted_timestamp,
        }
    }
}

pub struct GcdScale {
    pub current: f64,
    pub nominal: f64,
    pub slidecast: f64,
}

impl GcdScale {
    pub fn plan(
        &self,
        kind: ActionKind,
        cast: f64,
        recast: f64,
        multiplier: f64,
        observed: Option<f64>,
    ) -> Result<ActionTimingPlan, String> {
        if self.nominal <= 0.0 {
            return Err("skill_table_base_gcd must be > 0".into());
        }
        let scale = |seconds: f64| seconds * self.current / self.nominal;
        let cast = observed
            .unwrap_or_else(|| scale(cast.max(0.0)) * multiplier.max(0.0))
            .max(0.0);
        Ok(ActionTimingPlan {
            gcd_unit_seconds: self.current,
            actual_cast_seconds: cast,
            effect_delay_seconds: if cast > TIME_EPSILON {
                (cast - self.slidecast).max(0.0)
            } else {
                0.0
            },
            gcd_window_seconds: if kind == ActionKind::Gcd {
                scale(recast)
            } else {
                0.0
            },
        })
    }
}

pub fn gcd_units(seconds: f64, unit: f64) -> f64 {
    if unit > 0.0 { seconds / unit } else { 0.0 }
}

impl ActionTimingPlan {
    pub fn effect_at(&self, accepted: f64) -> f64 {
        accepted + self.effect_delay_seconds
    }

    pub fn cast_ends_at(&self, accepted: f64) -> f64 {
        accepted + self.actual_cast_seconds
    }

    pub fn has_separate_cast_completion(&self) -> bool {
        self.actual_cast_seconds > self.effect_delay_seconds + TIME_EPSILON
    }
}
