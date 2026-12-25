// Copyright (C) 2026 ICE_crystal
// SPDX-License-Identifier: GPL-3.0-only
// 附加许可：FightEngine 链接例外 1.1 版，见 LICENSE-FightEngine-Linking-Exception。

//! 按绝对时间执行显式请求。窗口预览使用独立分支，不改变当前队列。

use ccg_gcd_ogcd::{DeathCursor, LifeEvent};
use serde::Deserialize;
use serde_json::{Value, json};

use super::session::{HistoryWindow, ReplayCursor};
use crate::config::ActionKind;
use crate::engine::ActionRequest;
use crate::engine::simulator::{ActionSubmissionResult, Simulator};
use crate::policy::PolicySession;
use crate::state::{ExternalCombatEvent, ExternalEventKind, ModelStateSnapshot};

#[derive(Deserialize)]
struct ReplayRequest {
    timestamp: f64,
    skill_key: String,
    actual_cast_seconds: Option<f64>,
    observe_at: Option<f64>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ReplayFact {
    timestamp: f64,
    event_kind: ExternalEventKind,
    value: Option<bool>,
    target_count: Option<i32>,
    remaining_seconds: Option<f64>,
    mp: Option<i32>,
}

pub fn run(
    simulator: &mut Simulator,
    policy: &mut PolicySession,
    requests_json: &str,
    facts_json: &str,
    windows_only: bool,
) -> Result<Value, String> {
    if simulator.history_limit().is_some() {
        return Err("policy sequence replay requires full history retention".into());
    }
    let requests: Vec<ReplayRequest> =
        serde_json::from_str(requests_json).map_err(|error| error.to_string())?;
    if requests.is_empty() {
        return Err("replay requests must not be empty".into());
    }
    for request in &requests {
        if !request.timestamp.is_finite() || request.skill_key.trim().is_empty() {
            return Err("replay requests require finite timestamps and skill keys".into());
        }
    }
    let supplied: Vec<ReplayFact> =
        serde_json::from_str(facts_json).map_err(|error| error.to_string())?;
    let mut facts: Vec<ExternalCombatEvent> = Vec::with_capacity(supplied.len());
    for fact in supplied {
        if !fact.timestamp.is_finite()
            || fact.timestamp < simulator.time()
            || facts
                .last()
                .is_some_and(|previous| fact.timestamp < previous.timestamp)
        {
            return Err("replay facts must be ordered at or after the initial time".into());
        }
        let external = ExternalCombatEvent {
            timestamp: fact.timestamp,
            kind: fact.event_kind,
            value: fact.value,
            target_count: fact.target_count,
            remaining_seconds: fact.remaining_seconds,
            mp: fact.mp,
        };
        simulator
            .rules()
            .system()
            .validate_external_event(&external)?;
        facts.push(external);
    }
    let mut branch;
    let simulator = if windows_only {
        branch = simulator.fork();
        &mut branch
    } else {
        simulator
    };
    let mut replay = Replay {
        simulator,
        policy,
        facts,
        fact_index: 0,
        history_cursor: ReplayCursor::default(),
        deaths: DeathCursor::default(),
    };
    let mut frames = Vec::with_capacity(requests.len());
    for (index, request) in requests.iter().enumerate() {
        let (frame, accepted) = if windows_only {
            replay.preview(request)?
        } else {
            replay.execute(request)?
        };
        frames.push(frame);
        if !accepted {
            break;
        }
        if requests
            .get(index + 1)
            .is_none_or(|next| next.timestamp != request.timestamp)
            && replay
                .facts
                .get(replay.fact_index)
                .is_some_and(|fact| fact.timestamp == request.timestamp)
        {
            replay.sync_and_advance(request.timestamp, false)?;
        }
    }
    Ok(Value::Array(frames))
}

impl ReplayRequest {
    fn submit(
        &self,
        simulator: &mut Simulator,
        snapshot: Option<ModelStateSnapshot>,
    ) -> Result<ActionSubmissionResult, String> {
        simulator.submit_action(
            ActionRequest {
                timestamp: self.timestamp,
                skill_key: self.skill_key.clone(),
            },
            self.actual_cast_seconds,
            snapshot,
        )
    }
}

struct Replay<'a> {
    simulator: &'a mut Simulator,
    policy: &'a mut PolicySession,
    facts: Vec<ExternalCombatEvent>,
    fact_index: usize,
    history_cursor: ReplayCursor,
    deaths: DeathCursor,
}

impl Replay<'_> {
    fn preview(&mut self, request: &ReplayRequest) -> Result<(Value, bool), String> {
        if let Some(at) = self
            .simulator
            .window()
            .queued_at()
            .filter(|&at| at <= request.timestamp)
        {
            self.sync_and_advance(at, at == request.timestamp)?;
        }
        let window = self.simulator.window();
        let gcd_index = window.gcd_index();
        let interrupted_at = self.facts[self.fact_index..]
            .iter()
            .take_while(|event| event.timestamp <= request.timestamp)
            .find(|event| event.life_event().is_some())
            .map(|event| event.timestamp);
        let bounds = self.policy.timing.decision_window(window, interrupted_at);
        let gcd_at = bounds.and_then(|bounds| {
            bounds.gcd_observation(
                request.timestamp,
                self.simulator
                    .rules()
                    .project()
                    .engine_timing
                    .action_queue_window_seconds,
            )
        });
        self.sync_and_advance(request.timestamp, true)?;
        let current = self.simulator.window();
        let weave = current.weave_window_remaining(request.timestamp) > 0.0;
        let submission = request.submit(self.simulator, None)?;
        let gcd_observation = gcd_at.filter(|_| submission.kind == ActionKind::Gcd);
        Ok((
            json!({
                "window": bounds,
                "gcd_index": gcd_index,
                "gcd_observation": gcd_observation,
                "weave": weave && submission.kind == ActionKind::Ogcd,
                "submission": submission_value(&submission),
            }),
            submission.accepted,
        ))
    }

    fn execute(&mut self, request: &ReplayRequest) -> Result<(Value, bool), String> {
        let mut observed = None;
        if let Some(at) = request.observe_at {
            if !at.is_finite() || at > request.timestamp {
                return Err("observation must be at or before the request".into());
            }
            self.sync_and_advance(at, at == request.timestamp)?;
            if self
                .simulator
                .validate_action_at(at, &request.skill_key)?
                .ok
            {
                observed = Some(self.observe(self.simulator.decision_kind(self.policy.timing))?);
            }
        }
        self.sync_and_advance(request.timestamp, true)?;
        let phase = self.simulator.decision_kind(self.policy.timing);
        let (timestamp, context, snapshot) = match observed {
            Some(frame) => frame,
            None => self.observe(phase)?,
        };
        let (submission, accepted) = if self.policy.registry.contains(&request.skill_key) {
            let action = self.policy.available_action(&request.skill_key, phase)?;
            self.policy
                .record_observed(self.simulator, action, snapshot)?;
            (Value::Null, true)
        } else {
            let result = request.submit(self.simulator, Some(snapshot))?;
            (submission_value(&result), result.accepted)
        };
        let mut frame =
            json!({"timestamp": timestamp, "context": context, "submission": submission});
        let markers = self.deaths.observe(self.simulator.window().deaths());
        if !markers.is_empty() {
            frame["history_markers"] = json!(markers);
        }
        Ok((frame, accepted))
    }

    fn sync_and_advance(&mut self, timestamp: f64, before_action: bool) -> Result<(), String> {
        if timestamp < self.simulator.time() {
            return Err(
                "scene fact cursor cannot move backwards; reset the trajectory first".into(),
            );
        }
        while self.fact_index < self.facts.len()
            && self.facts[self.fact_index].timestamp <= timestamp
        {
            let mut end = self.fact_index + 1;
            while end < self.facts.len()
                && self.facts[end].timestamp == self.facts[self.fact_index].timestamp
            {
                end += 1;
            }
            let batch = &mut self.facts[self.fact_index..end];
            let count = if before_action && batch[0].timestamp == timestamp {
                LifeEvent::before_actions(batch, ExternalCombatEvent::life_event)
            } else {
                batch.len()
            };
            if count > 0 {
                self.simulator.apply_external_events(&batch[..count])?;
                self.fact_index += count;
            }
            if self.fact_index < end {
                break;
            }
        }
        self.simulator.advance_clock_to(timestamp)
    }

    fn observe(
        &mut self,
        phase: Option<ActionKind>,
    ) -> Result<(f64, Value, ModelStateSnapshot), String> {
        let (context, snapshot) = self.policy.build_context(
            self.simulator,
            phase,
            HistoryWindow::Delta(
                self.history_cursor.sequence(),
                Some(&mut self.history_cursor),
            ),
        )?;
        Ok((self.simulator.time(), context, snapshot))
    }
}

fn submission_value(submission: &ActionSubmissionResult) -> Value {
    json!({
        "accepted":submission.accepted,"queued":submission.queued,"reason":submission.reason,
        "accepted_timestamp":submission.accepted_timestamp,"effect_timestamp":submission.effect_timestamp,
    })
}
