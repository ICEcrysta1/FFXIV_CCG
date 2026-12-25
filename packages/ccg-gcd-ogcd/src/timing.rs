// Copyright (C) 2026 ICE_crystal
// SPDX-License-Identifier: GPL-3.0-only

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

impl DecisionTiming {
    pub fn gcd_request_delay(self, remaining: f64) -> f64 {
        let delay = remaining - self.gcd_request_lead_seconds;
        if delay > EPSILON { delay } else { 0.0 }
    }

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
        let delay = self.gcd_request_delay(gcd_remaining);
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
        let weave =
            gcd_remaining - candidate > reserve.max(self.gcd_request_lead_seconds) + EPSILON;
        let offset = if weave {
            candidate
        } else {
            delay.max(self.gcd_request_delay(gcd_remaining))
        };
        NextDecision {
            timestamp: accepted + offset,
            weave,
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
