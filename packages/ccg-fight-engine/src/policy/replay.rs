// Copyright (C) 2026 ICE_crystal
// SPDX-License-Identifier: GPL-3.0-only
// 附加许可：FightEngine 链接例外 1.1 版，见 LICENSE-FightEngine-Linking-Exception。

//! 绝对时间策略回放：同步同刻场景事实，补充停止织入的等待并输出增量观测。

use ccg_gcd_ogcd::{DeathCursor, DecisionTiming, LifeEvent};
use serde::Deserialize;
use serde_json::{Map, Value, json};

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
        deaths: DeathCursor::default(),
        observations: Vec::with_capacity(requests.len()),
    };
    let mut previous = None;
    for (index, request) in requests.iter().enumerate() {
        let kind = replay
            .simulator
            .rules()
            .resolve_skill(&request.skill_key)?
            .kind;
        let decision = match previous {
            Some((accepted, was_gcd)) if accepted < request.timestamp => {
                replay.decision_before(index, request, kind, accepted, was_gcd)?
            }
            _ => None,
        };

        replay.sync_and_advance(request.timestamp, true)?;
        let aligned = decision.is_some();
        let (frame, snapshot) = match decision {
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
        // 日志读条覆盖只用于物理执行，监督必须来自模型当时可选的动作。
        let action_index = frame.context["action_keys"]
            .as_array()
            .and_then(|keys| keys.iter().position(|key| key == &request.skill_key))
            .ok_or_else(|| {
                format!(
                    "action {} missing from policy vocabulary",
                    request.skill_key
                )
            })?;
        if !submission.accepted
            || kind.is_supervised(
                aligned,
                frame.context["action_legal_mask"][action_index] == true,
            )
        {
            replay.add_frame(index, frame, submission_value(&submission));
        }
        if !submission.accepted {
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
        previous = submission
            .accepted_timestamp
            .map(|at| (at, submission.kind == ActionKind::Gcd));
    }
    Ok(Value::Object(Map::from_iter([(
        "observations".into(),
        Value::Array(replay.observations),
    )])))
}

struct Observation {
    timestamp: f64,
    context: Value,
    cursor: ReplayCursor,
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
    deaths: DeathCursor,
    observations: Vec<Value>,
}

impl Replay<'_> {
    fn decision_before(
        &mut self,
        index: usize,
        request: &ReplayRequest,
        kind: ActionKind,
        accepted: f64,
        was_gcd: bool,
    ) -> Result<Option<(Observation, ModelStateSnapshot)>, String> {
        self.sync_and_advance(accepted, false)?;
        let plan = self.timing.align_request(
            self.simulator.window(),
            accepted,
            was_gcd,
            request.timestamp,
            kind,
            self.simulator
                .rules()
                .project()
                .engine_timing
                .action_queue_window_seconds,
        );
        if let Some(wait) = plan.wait_at.filter(|&at| at < self.fight_duration) {
            self.sync_and_advance(wait, wait == request.timestamp)?;
            if self
                .simulator
                .window()
                .decision_kind(wait, self.timing.gcd_request_lead_seconds)
                != Some(ActionKind::Ogcd)
            {
                return Ok(None);
            }
            let (frame, _) = self.observe()?;
            self.policy
                .record(self.simulator, wait, self.policy_action_key)?;
            self.add_frame(index, frame, Value::Null);
        }
        let Some(timestamp) = plan.decision_at.filter(|&at| at < self.fight_duration) else {
            return Ok(None);
        };
        self.sync_and_advance(timestamp, timestamp == request.timestamp)?;
        if !self
            .simulator
            .validate_action_at(timestamp, &request.skill_key)?
            .ok
            || self.facts[self.fact_index..]
                .iter()
                .take_while(|fact| fact.timestamp <= request.timestamp)
                .any(|fact| fact.life_event().is_some())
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
        self.synced_time = timestamp;
        self.simulator.advance_clock_to(timestamp)
    }

    fn observe(&mut self) -> Result<(Observation, ModelStateSnapshot), String> {
        // 只有导出的决策才推进游标，下一帧一次带走期间已结算的全部动作。
        let mut cursor = self.history_cursor;
        let (mut context, snapshot) = self.policy.build_context(
            self.simulator,
            HistoryWindow::Delta(cursor.sequence(), Some(&mut cursor)),
        )?;
        context
            .as_object_mut()
            .ok_or("invalid replay observation")?
            .remove("history_markers");
        Ok((
            Observation {
                timestamp: self.synced_time,
                context,
                cursor,
            },
            snapshot,
        ))
    }

    fn add_frame(&mut self, source_index: usize, observation: Observation, submission: Value) {
        self.history_cursor = observation.cursor;
        let mut frame = json!({
            "source_index": source_index, "is_wait": submission.is_null(), "timestamp": observation.timestamp,
        });
        let markers = self.deaths.observe(self.simulator.window().deaths());
        if !markers.is_empty() {
            frame["history_markers"] = json!(markers);
        }
        frame["context"] = observation.context;
        frame["submission"] = submission;
        self.observations.push(frame);
    }
}

fn submission_value(submission: &ActionSubmissionResult) -> Value {
    json!({
        "accepted":submission.accepted,"queued":submission.queued,"reason":submission.reason,
        "accepted_timestamp":submission.accepted_timestamp,"effect_timestamp":submission.effect_timestamp,
    })
}
