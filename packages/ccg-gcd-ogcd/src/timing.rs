// Copyright (C) 2026 ICE_crystal
// SPDX-License-Identifier: GPL-3.0-only

use serde::Serialize;

use crate::{ActionKind, ActionWindow};

const EPSILON: f64 = 1e-6;

#[derive(Clone, Copy, Debug)]
pub struct DecisionTiming {
    pub post_gcd_delay_seconds: f64,
    pub instant_gcd_delay_seconds: f64,
    pub gcd_request_lead_seconds: f64,
    pub ogcd_interval_seconds: f64,
    pub weave_reserve_seconds: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct NextDecision {
    pub timestamp: f64,
    pub weave: bool,
}

/// 上个实际动作之后的决策边界。排队中的请求不会替换已接受动作。
#[derive(Clone, Copy, Debug, Serialize)]
pub struct DecisionWindow {
    pub opened_at: f64,
    pub weave_deadline: Option<f64>,
    pub next_gcd_at: Option<f64>,
    pub previous: ActionKind,
    pub cast_seconds: f64,
    pub delay: f64,
}

impl DecisionWindow {
    pub fn gcd_observation(&self, request: f64, queue_seconds: f64) -> Option<f64> {
        self.next_gcd_at
            .filter(|at| (0.0..=queue_seconds).contains(&(request - at)))
    }
}

pub fn gcd_request_delay(remaining: f64, lead: f64) -> f64 {
    let delay = remaining - lead;
    if delay > EPSILON { delay } else { 0.0 }
}

impl DecisionTiming {
    pub fn initial_timestamp(self) -> f64 {
        -self.ogcd_interval_seconds
    }

    pub fn next_without_action(
        self,
        timestamp: f64,
        gcd_remaining: f64,
        engine_event: Option<f64>,
        scene_event: Option<f64>,
        scene_end: Option<f64>,
    ) -> Option<f64> {
        let delay = gcd_request_delay(gcd_remaining, self.gcd_request_lead_seconds);
        if delay > 0.0 {
            return Some(timestamp + delay);
        }
        // 场景边界即使只差几纳秒也不能跳过。
        [
            engine_event,
            scene_event,
            scene_end,
            Some(timestamp + gcd_remaining),
        ]
        .into_iter()
        .flatten()
        .filter(|&t| t > timestamp)
        .min_by(f64::total_cmp)
    }

    pub fn after_action(
        self,
        accepted: f64,
        cast_remaining: f64,
        gcd_remaining: f64,
        weave_remaining: f64,
        is_gcd: bool,
    ) -> NextDecision {
        let window = self.boundaries(
            accepted,
            cast_remaining,
            gcd_remaining,
            weave_remaining,
            is_gcd,
        );
        let at = window.opened_at + window.delay;
        let weave = window.weave_deadline.is_some_and(|end| at < end);
        NextDecision {
            timestamp: if weave {
                at
            } else {
                window.next_gcd_at.unwrap_or(at)
            },
            weave,
        }
    }

    pub fn decision_window(
        self,
        window: &ActionWindow,
        interrupted_at: Option<f64>,
    ) -> Option<DecisionWindow> {
        let (at, kind) = window.last_accepted()?;
        let mut bounds = self.boundaries(
            at,
            window.cast_remaining(at),
            window.gcd_remaining(at),
            window.weave_window_remaining(at),
            kind == ActionKind::Gcd,
        );
        if window.has_queued_action() {
            bounds.weave_deadline = None;
            bounds.next_gcd_at = None;
        } else if let Some(stop) = interrupted_at {
            bounds.weave_deadline = bounds.weave_deadline.map(|end| end.min(stop));
            bounds.next_gcd_at = None;
        }
        Some(bounds)
    }

    fn boundaries(
        self,
        accepted: f64,
        cast_seconds: f64,
        gcd_remaining: f64,
        weave_remaining: f64,
        is_gcd: bool,
    ) -> DecisionWindow {
        let (delay, reserve) = if !is_gcd {
            (self.ogcd_interval_seconds, self.weave_reserve_seconds)
        } else if cast_seconds > 0.0 {
            (
                self.post_gcd_delay_seconds,
                2.0 * self.weave_reserve_seconds,
            )
        } else {
            (
                self.instant_gcd_delay_seconds,
                2.0 * self.weave_reserve_seconds,
            )
        };
        let opened_at = accepted + cast_seconds;
        let end = accepted + gcd_remaining - reserve.max(self.gcd_request_lead_seconds) - EPSILON;
        let gcd_at = accepted + gcd_request_delay(gcd_remaining, self.gcd_request_lead_seconds);
        DecisionWindow {
            opened_at,
            weave_deadline: (weave_remaining > 0.0 && opened_at < end).then_some(end),
            next_gcd_at: Some(gcd_at.max(opened_at + delay)),
            previous: if is_gcd {
                ActionKind::Gcd
            } else {
                ActionKind::Ogcd
            },
            cast_seconds,
            delay,
        }
    }
}

/// SplitMix64，供固定种子的随机回放使用。
pub fn next_u64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut value = *state;
    value = (value ^ (value >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    value ^ (value >> 31)
}
