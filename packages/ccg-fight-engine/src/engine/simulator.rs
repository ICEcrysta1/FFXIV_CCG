// Copyright (C) 2026 ICE_crystal
// SPDX-License-Identifier: GPL-3.0-only
// 附加许可：FightEngine 链接例外 1.1 版，见 LICENSE-FightEngine-Linking-Exception。

//! 单队列模拟游标；动作、外部事实与分支均经过同一个逻辑时钟。

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use ccg_gcd_ogcd::{ActionKind, ActionTimingPlan, DecisionTiming};
use serde::{Deserialize, Serialize};

use crate::config::SkillDefinition;
use crate::state::{
    CombatState, ExternalCombatEvent, ExternalEventKind, ModelStateSnapshot, ValidationResult,
};
use crate::system::timeline::{
    SimulationSnapshot, Timeline, TimelineEvent, TimelineEventKind as Kind,
    TimelineEventPriority as Priority, TimelineEventScope as Scope, TimelineMutation,
};

use super::{ActionHistoryMetadata, ActionRequest, EngineRules};

static NEXT_DECISION_ID: AtomicU64 = AtomicU64::new(1);

/// 请求关联在进程内唯一，不承担技能索引或模型数值的职责。
pub(crate) fn reserve_decision_id() -> Result<u64, String> {
    NEXT_DECISION_ID
        .try_update(Ordering::Relaxed, Ordering::Relaxed, |value| {
            value.checked_add(1)
        })
        .map_err(|_| "decision identifier exhausted".into())
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ActionLifecycle {
    pub action_instance_id: u64,
    pub request: ActionRequest,
    pub skill: SkillDefinition,
    pub request_state: CombatState,
    pub timing: ActionTimingPlan,
    pub accepted_timestamp: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    cooldown_at: Option<f64>,
    pub model_state: ModelStateSnapshot,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum EnginePayload {
    Action(Box<ActionLifecycle>),
    External(ExternalCombatEvent),
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ActionSubmissionResult {
    pub accepted: bool,
    pub queued: bool,
    pub kind: ActionKind,
    pub reason: String,
    pub action_instance_id: Option<u64>,
    pub request_timestamp: f64,
    pub accepted_timestamp: Option<f64>,
    pub effect_timestamp: Option<f64>,
    pub next_scheduled_event_time: Option<f64>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ExternalEventResult {
    pub accepted: bool,
    pub reason: String,
    pub timestamp: f64,
    pub token: Option<String>,
    pub history_cursor: Option<u64>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SimulationStatistics {
    pub history: usize,
    pub pending_events: usize,
    pub queue_entries: usize,
    pub pending_settlements: usize,
}

pub struct Simulator {
    rules: Arc<EngineRules>,
    timeline: Timeline<EnginePayload>,
    history_limit: Option<usize>,
}

impl Simulator {
    pub fn new(
        rules: Arc<EngineRules>,
        initial_timestamp: f64,
        fight_remaining: Option<f64>,
    ) -> Result<Self, String> {
        let state = rules.initial_state(fight_remaining, None, initial_timestamp)?;
        Self::from_state(rules, state)
    }

    pub fn from_state(rules: Arc<EngineRules>, state: CombatState) -> Result<Self, String> {
        let history_limit = rules.max_history;
        Self::with_history_limit(rules, state, history_limit)
    }

    pub fn with_history_limit(
        rules: Arc<EngineRules>,
        state: CombatState,
        history_limit: Option<usize>,
    ) -> Result<Self, String> {
        let mut timeline = Timeline::new(state)?;
        timeline.synchronize_resources(&mut |state| rules.describe_events(state))?;
        Ok(Self {
            rules,
            timeline,
            history_limit,
        })
    }

    pub fn rules(&self) -> &Arc<EngineRules> {
        &self.rules
    }

    pub fn time(&self) -> f64 {
        self.timeline.current_time()
    }

    pub(crate) fn window(&self) -> &ccg_gcd_ogcd::ActionWindow {
        &self.timeline.state().window
    }

    pub(crate) fn decision_kind(&self, timing: DecisionTiming) -> Option<ActionKind> {
        self.window()
            .decision_kind(self.time(), timing.gcd_request_lead_seconds)
    }

    pub fn history_cursor(&self) -> u64 {
        self.timeline.state().last_history_sequence
    }

    pub fn history_limit(&self) -> Option<usize> {
        self.history_limit
    }

    pub fn get_state(&self) -> CombatState {
        self.timeline.get_state()
    }

    pub(crate) fn state(&self) -> &CombatState {
        self.timeline.state()
    }

    pub fn get_state_without_history(&self) -> CombatState {
        self.timeline.state().clone_without_history()
    }

    pub fn next_scheduled_event_time(&self) -> Option<f64> {
        self.timeline.next_scheduled_event_time()
    }

    pub fn statistics(&self) -> SimulationStatistics {
        SimulationStatistics {
            history: self.timeline.state().history.len(),
            pending_events: self.timeline.pending_event_count(),
            queue_entries: self.timeline.pending_event_count(),
            pending_settlements: self.timeline.pending_settlement_count(),
        }
    }

    /// 未知技能在推进前报错；已知但非法的请求仍先结算请求时刻的事实。
    pub fn submit_action(
        &mut self,
        request: ActionRequest,
        actual_cast_seconds: Option<f64>,
        decision: Option<ModelStateSnapshot>,
    ) -> Result<ActionSubmissionResult, String> {
        self.submit_action_by(request, actual_cast_seconds, decision, None)
    }

    pub(crate) fn submit_action_by(
        &mut self,
        request: ActionRequest,
        actual_cast_seconds: Option<f64>,
        decision: Option<ModelStateSnapshot>,
        confirmed_by: Option<f64>,
    ) -> Result<ActionSubmissionResult, String> {
        if actual_cast_seconds.is_some_and(|duration| !duration.is_finite() || duration < 0.0) {
            return Err("actual cast duration must be finite and non-negative".into());
        }
        let skill = self.rules.resolve_skill(&request.skill_key)?.clone();
        self.advance_clock_to(request.timestamp)?;
        let request_state = self.get_state_without_history();
        let mut submission =
            self.rules
                .evaluate_action_submission(&request_state, &skill, actual_cast_seconds)?;
        let kind = skill.kind;
        if !submission.accepted {
            return Ok(ActionSubmissionResult {
                accepted: false,
                queued: false,
                kind,
                reason: submission.reason,
                action_instance_id: None,
                request_timestamp: request.timestamp,
                accepted_timestamp: None,
                effect_timestamp: None,
                next_scheduled_event_time: self.next_scheduled_event_time(),
            });
        }

        let action_instance_id = reserve_decision_id()?;
        let timing =
            self.rules
                .build_action_timing_plan(&request_state, &skill, actual_cast_seconds)?;
        // 日志已确认零效果延迟的动作生效时，可提前结算，仍按原时间扣除充能。
        let mut cooldown_at = None;
        if let Some(at) = confirmed_by
            && submission.queued
            && timing.effect_delay_seconds == 0.0
            && (request.timestamp..submission.accepted_timestamp).contains(&at)
            && request_state.window.cast_ends_at() <= at
        {
            cooldown_at = Some(submission.accepted_timestamp);
            submission.accepted_timestamp = at;
            submission.queued = at > request.timestamp;
        }
        let effect_timestamp = timing.effect_at(submission.accepted_timestamp);
        let model_state = match decision {
            Some(state) => state,
            None => self.capture_model_state()?,
        };
        let mut next = self.get_state();
        next.last_decision_id = Some(action_instance_id);
        next.last_decision_after = None;
        next.window.reserve(action_instance_id, kind, &submission);
        let request_timestamp = request.timestamp;
        let payload = ActionLifecycle {
            action_instance_id,
            request,
            skill,
            request_state,
            timing,
            accepted_timestamp: submission.accepted_timestamp,
            cooldown_at,
            model_state,
        };
        let event = TimelineEvent {
            owner_key: Some(payload.skill.key.clone()),
            action_instance_id: Some(action_instance_id),
            payload: Some(EnginePayload::Action(Box::new(payload))),
            ..TimelineEvent::new(
                submission.accepted_timestamp,
                Priority::ActionAccepted,
                Kind::ActionAccepted,
            )
        };
        self.timeline.apply_mutation(
            TimelineMutation {
                state: Some(next),
                schedule: vec![event],
                cancel: Vec::new(),
            },
            &mut |state| self.rules.describe_events(state),
        )?;
        if !submission.queued {
            self.advance_clock_to(request_timestamp)?;
        }
        Ok(ActionSubmissionResult {
            accepted: true,
            queued: submission.queued,
            kind,
            reason: String::new(),
            action_instance_id: Some(action_instance_id),
            request_timestamp,
            accepted_timestamp: Some(submission.accepted_timestamp),
            effect_timestamp: Some(effect_timestamp),
            next_scheduled_event_time: self.next_scheduled_event_time(),
        })
    }

    pub fn advance_clock_to(&mut self, timestamp: f64) -> Result<(), String> {
        let rules = &self.rules;
        let history_limit = self.history_limit;
        self.timeline.advance_clock_to(
            timestamp,
            &mut |state| rules.describe_events(state),
            &mut |event, timeline| handle_event(rules, event, timeline, history_limit),
        )
    }

    pub fn advance_to(&mut self, timestamp: f64) -> Result<CombatState, String> {
        self.advance_clock_to(timestamp)?;
        Ok(self.get_state())
    }

    pub fn validate_action_at(
        &mut self,
        timestamp: f64,
        skill_key: &str,
    ) -> Result<ValidationResult, String> {
        let skill = self.rules.resolve_skill(skill_key)?.clone();
        self.advance_clock_to(timestamp)?;
        let submission =
            self.rules
                .evaluate_action_submission(self.timeline.state(), &skill, None)?;
        Ok(ValidationResult {
            ok: submission.accepted,
            reason: submission.reason,
        })
    }

    pub fn available_action_keys_at(&mut self, timestamp: f64) -> Result<Vec<String>, String> {
        self.advance_clock_to(timestamp)?;
        self.rules.available_action_keys(self.timeline.state())
    }

    /// 整批校验后再排程，失败的批次不改变时钟、状态或队列。
    pub fn apply_external_events(
        &mut self,
        events: &[ExternalCombatEvent],
    ) -> Result<ExternalEventResult, String> {
        let timestamp = events
            .first()
            .ok_or("external event batch must not be empty")?
            .timestamp;
        let mut kinds = Vec::new();
        for event in events {
            if !event.timestamp.is_finite()
                || event.timestamp < self.time()
                || event.timestamp != timestamp
            {
                return Err("external event batch requires one finite, non-past timestamp".into());
            }
            if kinds.contains(&event.kind) {
                return Err("conflicting external facts".into());
            }
            kinds.push(event.kind);
            self.rules.system.validate_external_event(event)?;
        }
        let before = self.window().deaths().len();
        self.window()
            .validate_life_events(events.iter().filter_map(ExternalCombatEvent::life_event))?;
        for event in events {
            let kind = match event.kind {
                ExternalEventKind::PlayerDeath => Kind::PlayerDeath,
                ExternalEventKind::PlayerRevived | ExternalEventKind::PlayerRevivedLb3 => {
                    Kind::PlayerRevived
                }
                _ => Kind::SceneChanged,
            };
            self.timeline.schedule(TimelineEvent {
                owner_key: Some(external_kind_key(event.kind).into()),
                payload: Some(EnginePayload::External(event.clone())),
                ..TimelineEvent::new(
                    timestamp,
                    if kind == Kind::SceneChanged {
                        Priority::ExternalScene
                    } else {
                        Priority::PlayerReset
                    },
                    kind,
                )
            })?;
        }
        self.advance_clock_to(timestamp)?;
        let marker = self.window().deaths().get(before);
        Ok(ExternalEventResult {
            accepted: true,
            reason: String::new(),
            timestamp,
            token: marker.map(|death| death.token.clone()),
            history_cursor: marker.map(|death| death.after_history_length),
        })
    }

    pub fn capture_model_state(&self) -> Result<ModelStateSnapshot, String> {
        self.rules.capture_model_state(self.timeline.state())
    }

    pub(crate) fn record_policy_decision(
        &mut self,
        decision_id: u64,
        model_state: &ModelStateSnapshot,
        behavior: &str,
    ) -> Result<u64, String> {
        let mut next = self.get_state();
        next.window.apply_policy_action(behavior);
        next.last_decision_id = Some(decision_id);
        next.last_decision_after = Some(model_state.request_state.clone());
        next.last_completed_decision_after = next.last_decision_after.clone();
        let history_sequence = next.reserve_history_sequence()?;
        self.timeline.apply_mutation(
            TimelineMutation {
                state: Some(next),
                ..TimelineMutation::default()
            },
            &mut |state| self.rules.describe_events(state),
        )?;
        Ok(history_sequence)
    }

    pub fn create_snapshot(&self) -> SimulationSnapshot<EnginePayload> {
        self.timeline.create_snapshot()
    }

    pub fn restore_snapshot(
        &mut self,
        snapshot: &SimulationSnapshot<EnginePayload>,
    ) -> Result<(), String> {
        self.timeline.restore_snapshot(snapshot)
    }

    pub fn fork(&self) -> Self {
        Self {
            rules: self.rules.clone(),
            timeline: self.timeline.fork(),
            history_limit: self.history_limit,
        }
    }
}

fn handle_event(
    rules: &EngineRules,
    event: &TimelineEvent<EnginePayload>,
    timeline: &Timeline<EnginePayload>,
    history_limit: Option<usize>,
) -> Result<TimelineMutation<EnginePayload>, String> {
    if matches!(event.kind, Kind::JobPeriodicTick | Kind::JobTimerExpired) {
        let unit = unit_event(event);
        let mutation = if event.kind == Kind::JobPeriodicTick {
            rules
                .job
                .runtime()
                .timeline
                .handle_periodic(&unit, timeline.state())?
        } else {
            rules
                .job
                .runtime()
                .timeline
                .handle_countdown(&unit, timeline.state(), None)?
        };
        return Ok(lift_mutation(mutation));
    }
    let mut next = timeline.get_state();
    let mut cancel = Vec::new();
    let mut schedule = Vec::new();
    match event.kind {
        Kind::ActionAccepted => {
            let payload = action_payload(event)?;
            let mut window_timing = payload.timing.clone();
            if payload.cooldown_at.is_some() {
                // 已确认生效的短读条保留原读条记录，但不再用模拟读条锁阻挡日志中的后续请求。
                window_timing.actual_cast_seconds = 0.0;
            }
            next.window.accept(
                payload.action_instance_id,
                next.time(),
                payload.skill.kind,
                &window_timing,
                payload.request.timestamp,
            );
            rules.system.consume_cooldown_at(
                &mut next,
                &payload.skill,
                payload.cooldown_at.unwrap_or(event.timestamp),
            );
            if payload.skill.kind == ActionKind::Gcd {
                rules
                    .job
                    .consume_timing_resources(&mut next, &payload.skill)?;
            }
            schedule.push(action_event(
                payload,
                payload.timing.effect_at(event.timestamp),
                Kind::ActionEffect,
                Priority::ConfirmedActionEffect,
            ));
            if payload.timing.has_separate_cast_completion() {
                schedule.push(action_event(
                    payload,
                    payload.timing.cast_ends_at(event.timestamp),
                    Kind::CastCompleted,
                    Priority::DecisionBoundary,
                ));
            }
        }
        Kind::ActionEffect => {
            let payload = action_payload(event)?;
            rules.apply_action_effect(&payload.request_state, &mut next, &payload.skill)?;
            let completed = rules.capture_model_frame(&next)?;
            next.last_completed_decision_after = Some(completed.clone());
            if next.last_decision_id == Some(payload.action_instance_id) {
                next.last_decision_after = Some(completed);
            }
            rules.record_timeline_action_history(
                &payload.request_state,
                &mut next,
                &payload.skill,
                &payload.timing,
                ActionHistoryMetadata {
                    action_instance_id: payload.action_instance_id,
                    request_timestamp: payload.request.timestamp,
                    cast_completed_timestamp: payload
                        .timing
                        .cast_ends_at(payload.accepted_timestamp),
                    effect_timestamp: event.timestamp,
                    model_state: payload.model_state.clone(),
                },
            )?;
            if let Some(limit) = history_limit {
                let history = Arc::make_mut(&mut next.history);
                if history.len() > limit {
                    history.drain(..history.len() - limit);
                }
            }
        }
        Kind::SceneChanged | Kind::PlayerRevived | Kind::PlayerDeath => {
            if let Some(EnginePayload::External(external)) = &event.payload {
                rules.system.apply_external_event(&mut next, external)?;
            } else if event.kind == Kind::SceneChanged {
                rules.system.apply_scene_deadline(&mut next, event);
            }
            if event.kind == Kind::PlayerDeath {
                rules.job.on_death(&mut next)?;
                cancel.extend(
                    timeline
                        .iter_pending_events()
                        .filter(|pending| matches!(pending.payload, Some(EnginePayload::Action(_))))
                        .map(|pending| pending.sequence),
                );
                next.last_decision_id = None;
                next.last_decision_after = next.last_completed_decision_after.clone();
            }
        }
        Kind::GcdReady => next.window.settle(event.timestamp),
        Kind::CooldownChargeReady => {
            let skill = rules.resolve_skill(
                event
                    .owner_key
                    .as_deref()
                    .ok_or("cooldown event missing key")?,
            )?;
            rules
                .system
                .settle_cooldown_ready(&mut next, event, skill.charges);
        }
        Kind::StatusExpired => match event.scope {
            Scope::System => rules.system.settle_status_expired(&mut next, event)?,
            Scope::Job => rules
                .job
                .runtime()
                .handle_status_expired(event, &mut next)?,
        },
        Kind::DotTick => rules.system.settle_dot_tick(&mut next, event),
        Kind::MpTick => {
            let amount = rules.job.runtime().timeline.resolve_mp_tick(
                timeline.state(),
                rules.system.config().mp_recovery.in_combat_amount,
            );
            rules.system.settle_mp_tick(&mut next, event, amount);
        }
        Kind::CastCompleted | Kind::DecisionBoundary => return Ok(TimelineMutation::default()),
        Kind::JobPeriodicTick | Kind::JobTimerExpired => unreachable!("职业计时事件已单独派发"),
    }
    Ok(TimelineMutation {
        state: Some(next),
        cancel,
        schedule,
    })
}

fn action_payload(event: &TimelineEvent<EnginePayload>) -> Result<&ActionLifecycle, String> {
    match &event.payload {
        Some(EnginePayload::Action(payload)) => Ok(payload),
        _ => Err("action event missing lifecycle payload".into()),
    }
}

fn action_event(
    payload: &ActionLifecycle,
    timestamp: f64,
    kind: Kind,
    priority: Priority,
) -> TimelineEvent<EnginePayload> {
    TimelineEvent {
        owner_key: Some(payload.skill.key.clone()),
        action_instance_id: Some(payload.action_instance_id),
        payload: Some(EnginePayload::Action(Box::new(payload.clone()))),
        ..TimelineEvent::new(timestamp, priority, kind)
    }
}

fn unit_event(event: &TimelineEvent<EnginePayload>) -> TimelineEvent {
    TimelineEvent {
        timestamp: event.timestamp,
        priority: event.priority,
        kind: event.kind,
        owner_key: event.owner_key.clone(),
        action_instance_id: event.action_instance_id,
        payload: None,
        sequence: event.sequence,
        scope: event.scope,
    }
}

/// 职业契约不依赖动作载荷，转换时完整保留状态、取消和后续排程。
fn lift_mutation(mutation: TimelineMutation) -> TimelineMutation<EnginePayload> {
    TimelineMutation {
        state: mutation.state,
        cancel: mutation.cancel,
        schedule: mutation
            .schedule
            .into_iter()
            .map(|event| TimelineEvent {
                timestamp: event.timestamp,
                priority: event.priority,
                kind: event.kind,
                owner_key: event.owner_key,
                action_instance_id: event.action_instance_id,
                payload: None,
                sequence: event.sequence,
                scope: event.scope,
            })
            .collect(),
    }
}

fn external_kind_key(kind: ExternalEventKind) -> &'static str {
    match kind {
        ExternalEventKind::BossTargetableChanged => "boss_targetable_changed",
        ExternalEventKind::MovementChanged => "movement_changed",
        ExternalEventKind::RaidBuffWindowChanged => "raid_buff_window_changed",
        ExternalEventKind::TargetCountChanged => "target_count_changed",
        ExternalEventKind::PlayerDeath => "player_death",
        ExternalEventKind::PlayerRevived => "player_revived",
        ExternalEventKind::PlayerRevivedLb3 => "player_revived_lb3",
    }
}
