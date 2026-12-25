// Copyright (C) 2026 ICE_crystal
// SPDX-License-Identifier: GPL-3.0-only
// 附加许可：FightEngine 链接例外 1.1 版，见 LICENSE-FightEngine-Linking-Exception。

//! 绝对时间策略回放：同步同刻场景事实，补充停止织入的等待并输出增量观测。

use ccg_gcd_ogcd::DecisionTiming;
use serde::Deserialize;
use serde_json::{Map, Value, json};

use super::session::{HistoryWindow, ReplayCursor};
use crate::config::ActionKind;
use crate::engine::ActionRequest;
use crate::engine::simulator::{ActionSubmissionResult, Simulator};
use crate::outputs::build_death_token;
use crate::policy::PolicySession;
use crate::state::{ExternalCombatEvent, ExternalEventKind, ModelStateSnapshot};

#[derive(Deserialize)]
struct ReplayRequest {
    timestamp: f64,
    skill_key: String,
    actual_cast_seconds: Option<f64>,
}

#[derive(Deserialize)]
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
    fight_duration: f64,
    policy_action_key: &str,
    timing: DecisionTiming,
) -> Result<Value, String> {
    if simulator.history_limit().is_some() {
        return Err("policy sequence replay requires full history retention".into());
    }
    if !fight_duration.is_finite() {
        return Err("fight duration must be finite".into());
    }
    if policy_action_key.trim().is_empty() {
        return Err("policy action key must not be empty".into());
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
        facts.push(ExternalCombatEvent {
            timestamp: fact.timestamp,
            kind: fact.event_kind,
            value: fact.value,
            target_count: fact.target_count,
            remaining_seconds: fact.remaining_seconds,
            mp: fact.mp,
        });
    }
    let initial_time = simulator.time();
    let mut replay = Replay {
        simulator,
        policy,
        timing,
        fight_duration,
        policy_action_key,
        facts,
        fact_index: 0,
        synced_time: initial_time,
        history_cursor: ReplayCursor::default(),
        observations: Vec::with_capacity(requests.len()),
        pending_markers: Vec::new(),
        pending_death: None,
    };
    let mut previous = None;
    for (index, request) in requests.iter().enumerate() {
        let kind = replay
            .simulator
            .rules()
            .resolve_skill(&request.skill_key)?
            .kind;
        let decision = match previous {
            Some((accepted, effect, was_gcd)) if accepted < request.timestamp => {
                replay.decision_before(index, request, kind, accepted, effect, was_gcd)?
            }
            _ => None,
        };

        replay.sync_and_advance(request.timestamp, true)?;
        let history_only = kind == ActionKind::Ogcd
            && decision.is_none()
            && replay
                .simulator
                .get_state_without_history()
                .window
                .gcd_remaining(request.timestamp)
                > 0.0;
        let (timestamp, context, snapshot) = match decision {
            Some(observed) => observed,
            None => replay.observe()?,
        };
        let submission = replay.simulator.submit_action(
            ActionRequest {
                timestamp: request.timestamp,
                skill_key: request.skill_key.clone(),
            },
            request.actual_cast_seconds,
            Some(snapshot),
        )?;
        let mut receipt = submission_value(&submission);
        if history_only {
            receipt["history_only"] = Value::Bool(true);
        }
        replay.add_frame(index, false, timestamp, context, receipt);
        if !submission.accepted {
            break;
        }
        if requests
            .get(index + 1)
            .is_none_or(|next| next.timestamp != request.timestamp)
            && let Some(death) = replay.pending_death.take()
        {
            replay.apply_facts(&death)?;
        }
        previous = submission.accepted_timestamp.map(|at| {
            (
                at,
                submission.effect_timestamp.unwrap_or(at),
                submission.kind == ActionKind::Gcd,
            )
        });
    }
    Ok(Value::Object(Map::from_iter([(
        "observations".into(),
        Value::Array(replay.observations),
    )])))
}

struct Replay<'a> {
    simulator: &'a mut Simulator,
    policy: &'a mut PolicySession,
    timing: DecisionTiming,
    fight_duration: f64,
    policy_action_key: &'a str,
    facts: Vec<ExternalCombatEvent>,
    fact_index: usize,
    synced_time: f64,
    history_cursor: ReplayCursor,
    observations: Vec<Value>,
    pending_markers: Vec<Value>,
    pending_death: Option<Vec<ExternalCombatEvent>>,
}

impl Replay<'_> {
    fn decision_before(
        &mut self,
        index: usize,
        request: &ReplayRequest,
        kind: ActionKind,
        accepted: f64,
        effect: f64,
        was_gcd: bool,
    ) -> Result<Option<(f64, Value, ModelStateSnapshot)>, String> {
        self.sync_and_advance(accepted, false)?;
        let state = self.simulator.get_state_without_history();
        if state.is_dead && effect > accepted {
            return Ok(None);
        }
        let plan = self.timing.after_action(
            accepted,
            state.window.cast_remaining(state.time()),
            state.window.gcd_remaining(state.time()),
            was_gcd,
        );
        if plan.timestamp > request.timestamp || plan.timestamp >= self.fight_duration {
            return Ok(None);
        }

        let mut timestamp = plan.timestamp;
        if plan.weave {
            self.sync_and_advance(timestamp, timestamp == request.timestamp)?;
            let state = self.simulator.get_state_without_history();
            let delay = self
                .timing
                .gcd_request_delay(state.window.gcd_remaining(state.time()));
            if delay == 0.0 {
                return Ok(None);
            }
            // 下一请求只决定标签，不参与决策时刻的采样。
            if kind == ActionKind::Gcd || state.window.gcd_remaining(request.timestamp) == 0.0 {
                let (_, context, _) = self.observe()?;
                self.policy
                    .record(self.simulator, timestamp, self.policy_action_key)?;
                self.add_frame(index, true, timestamp, context, Value::Null);
                if kind == ActionKind::Ogcd {
                    return Ok(None);
                }
                timestamp += delay;
            }
        } else if kind == ActionKind::Ogcd {
            return Ok(None);
        }

        if kind == ActionKind::Gcd {
            // 日志排队过早或停手过久时，保留实际请求，不能越界或跨空档推断标签。
            let tolerance = self
                .simulator
                .rules()
                .project()
                .engine_timing
                .action_queue_window_seconds;
            if timestamp > request.timestamp
                || timestamp >= self.fight_duration
                || request.timestamp - timestamp > tolerance
            {
                return Ok(None);
            }
            self.sync_and_advance(timestamp, timestamp == request.timestamp)?;
        }
        if !self
            .simulator
            .validate_action_at(timestamp, &request.skill_key)?
            .ok
            || self.facts[self.fact_index..]
                .iter()
                .take_while(|fact| fact.timestamp <= request.timestamp)
                .any(|fact| fact.kind == ExternalEventKind::PlayerDeath)
        {
            return Ok(None);
        }
        self.observe().map(Some)
    }

    fn sync_and_advance(&mut self, timestamp: f64, before_action: bool) -> Result<(), String> {
        if timestamp < self.synced_time {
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
            let mut batch = self.facts[self.fact_index..end].to_vec();
            if before_action
                && batch[0].timestamp == timestamp
                && batch
                    .iter()
                    .any(|fact| fact.kind == ExternalEventKind::PlayerDeath)
                && !batch.iter().any(|fact| {
                    matches!(
                        fact.kind,
                        ExternalEventKind::PlayerRevived | ExternalEventKind::PlayerRevivedLb3
                    )
                })
            {
                self.pending_death = Some(
                    batch
                        .iter()
                        .filter(|fact| fact.kind == ExternalEventKind::PlayerDeath)
                        .cloned()
                        .collect(),
                );
                batch.retain(|fact| fact.kind != ExternalEventKind::PlayerDeath);
            }
            if !batch.is_empty() {
                self.apply_facts(&batch)?;
            }
            self.fact_index = end;
        }
        self.synced_time = timestamp;
        self.simulator.advance_clock_to(timestamp)
    }

    fn apply_facts(&mut self, batch: &[ExternalCombatEvent]) -> Result<(), String> {
        let applied = self.simulator.apply_external_events(batch)?;
        if !applied.accepted {
            return Err(format!(
                "scene facts rejected at {}: {}",
                batch[0].timestamp, applied.reason
            ));
        }
        if applied.token.is_some() {
            let cursor = applied
                .history_cursor
                .ok_or("death marker is missing its history cursor")?;
            let mut marker = build_death_token(applied.timestamp, cursor);
            marker["step"] = json!(self.observations.len() + 1);
            self.pending_markers.push(marker);
        }
        Ok(())
    }

    fn observe(&mut self) -> Result<(f64, Value, ModelStateSnapshot), String> {
        let (context, snapshot) = self.policy.build_context(
            self.simulator,
            HistoryWindow::Delta(
                self.history_cursor.sequence(),
                Some(&mut self.history_cursor),
            ),
        )?;
        Ok((self.synced_time, context, snapshot))
    }

    fn add_frame(
        &mut self,
        source_index: usize,
        is_wait: bool,
        timestamp: f64,
        context: Value,
        submission: Value,
    ) {
        let mut frame = json!({
            "source_index":source_index,"is_wait":is_wait,"timestamp":timestamp,
        });
        frame["context"] = context;
        frame["submission"] = submission;
        if !self.pending_markers.is_empty() {
            frame["history_markers"] = Value::Array(std::mem::take(&mut self.pending_markers));
        }
        self.observations.push(frame);
    }
}

fn submission_value(submission: &ActionSubmissionResult) -> Value {
    json!({
        "accepted":submission.accepted,"queued":submission.queued,"reason":submission.reason,
        "accepted_timestamp":submission.accepted_timestamp,"effect_timestamp":submission.effect_timestamp,
    })
}
