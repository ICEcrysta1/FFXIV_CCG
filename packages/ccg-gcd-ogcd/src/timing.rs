// Copyright (C) 2026 ICE_crystal
// SPDX-License-Identifier: GPL-3.0-only

use crate::{ActionKind, ActionWindow};

const EPSILON: f64 = 1e-6;

#[derive(Clone, Copy, Debug)]
pub struct DecisionTiming {
    pub post_gcd_delay_seconds: f64,
    pub instant_gcd_delay_seconds: f64,
    pub gcd_request_lead_seconds: f64,
    pub ogcd_interval_seconds: f64,
    pub weave_reserve_seconds: f64,
    pub max_jitter_seconds: f64,
    pub jitter_seed: u64,
}

#[derive(Clone, Copy, Debug)]
pub struct NextDecision {
    pub timestamp: f64,
    pub weave: bool,
}

#[derive(Default)]
pub struct RequestAlignment {
    pub wait_at: Option<f64>,
    pub decision_at: Option<f64>,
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
        let (delay, reserve) = if is_gcd {
            let delay = if cast_remaining > 0.0 {
                cast_remaining + self.post_gcd_delay_seconds
            } else {
                self.instant_gcd_delay_seconds
            };
            (delay, 2.0 * self.weave_reserve_seconds)
        } else {
            (self.ogcd_interval_seconds, self.weave_reserve_seconds)
        };
        // 按接受时刻采样，避免线程顺序、批量重排和回读快照改变结果。
        let mut key = self.jitter_seed ^ accepted.to_bits();
        let uniform = (next_u64(&mut key) >> 11) as f64 / (1u64 << 53) as f64;
        let candidate = delay + (2.0 * uniform - 1.0) * self.max_jitter_seconds;
        let weave = weave_remaining > 0.0
            && gcd_remaining - candidate > reserve.max(self.gcd_request_lead_seconds) + EPSILON;
        let offset = if weave {
            candidate
        } else {
            delay.max(gcd_request_delay(
                gcd_remaining,
                self.gcd_request_lead_seconds,
            ))
        };
        NextDecision {
            timestamp: accepted + offset,
            weave,
        }
    }

    // 先按在线时钟取样，再用日志选择插入或等待。实际请求时刻不参与采样。
    pub fn align_request(
        self,
        window: &ActionWindow,
        accepted: f64,
        was_gcd: bool,
        request: f64,
        kind: ActionKind,
        queue_seconds: f64,
    ) -> RequestAlignment {
        if window.is_dead() {
            return RequestAlignment::default();
        }
        let next = self.after_action(
            accepted,
            window.cast_remaining(accepted),
            window.gcd_remaining(accepted),
            window.weave_window_remaining(accepted),
            was_gcd,
        );
        let mut at = next.timestamp;
        if at > request {
            return RequestAlignment::default();
        }
        let wait = next.weave && (kind == ActionKind::Gcd || window.gcd_remaining(request) == 0.0);
        let wait_at = wait.then_some(at);
        if wait {
            at += gcd_request_delay(window.gcd_remaining(at), self.gcd_request_lead_seconds);
        }
        let aligned = match kind {
            ActionKind::Gcd => at <= request && request - at <= queue_seconds,
            ActionKind::Ogcd => next.weave && !wait,
        };
        RequestAlignment {
            wait_at,
            decision_at: aligned.then_some(at),
        }
    }
}

/// SplitMix64，固定种子回放与决策抖动共用。
pub fn next_u64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut value = *state;
    value = (value ^ (value >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    value ^ (value >> 31)
}
