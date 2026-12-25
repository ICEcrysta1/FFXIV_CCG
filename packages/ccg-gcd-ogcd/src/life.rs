// Copyright (C) 2026 ICE_crystal
// SPDX-License-Identifier: GPL-3.0-only

use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LifeEvent {
    Death,
    Revive,
}

impl LifeEvent {
    pub(crate) fn transition(self, dead: bool) -> Result<bool, String> {
        match self {
            Self::Death => Ok(true),
            Self::Revive if !dead => Err("revival requires a dead player".into()),
            Self::Revive => Ok(false),
        }
    }

    // 日志同刻有复活时整批先结算，单独的死亡排在这一批已记录动作之后。
    pub fn before_actions<T>(facts: &mut [T], life_event: impl Fn(&T) -> Option<Self>) -> usize {
        let mut events = facts
            .iter()
            .enumerate()
            .filter_map(|(index, fact)| life_event(fact).map(|event| (index, event)));
        if let Some((index, Self::Death)) = events.next()
            && events.next().is_none()
        {
            facts[index..].rotate_left(1);
            facts.len() - 1
        } else {
            facts.len()
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DeathMarker {
    pub token: String,
    pub timestamp: f64,
    pub after_history_length: u64,
}

impl DeathMarker {
    pub fn new(timestamp: f64, after_history_length: u64) -> Self {
        Self {
            token: "<dead/>".into(),
            timestamp,
            after_history_length,
        }
    }
}

#[derive(Default)]
pub struct DeathCursor {
    seen: usize,
    step: usize,
}

#[derive(Serialize)]
pub struct ReplayMarker<'a> {
    #[serde(flatten)]
    marker: &'a DeathMarker,
    step: usize,
}

impl DeathCursor {
    // 只在下一次实际观测时发布，取消中的动作和死亡本身都不占历史行。
    pub fn observe<'a>(&mut self, markers: &'a [DeathMarker]) -> Vec<ReplayMarker<'a>> {
        self.step += 1;
        let added = &markers[self.seen..];
        self.seen = markers.len();
        added
            .iter()
            .map(|marker| ReplayMarker {
                marker,
                step: self.step,
            })
            .collect()
    }
}
