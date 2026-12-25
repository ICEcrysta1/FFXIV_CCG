// Copyright (C) 2026 ICE_crystal
// SPDX-License-Identifier: GPL-3.0-only
// 附加许可：FightEngine 链接例外 1.1 版，见 LICENSE-FightEngine-Linking-Exception。

use std::sync::Arc;

use ccg_gcd_ogcd::{ActionSubmissionPlan, ActionTimingPlan, GcdScale, gcd_units};
use serde::{Deserialize, Serialize};

use crate::config::{ActionKind, ProjectConfig, SchemaConfig, SkillBook, SkillDefinition};
use crate::contracts::{JobRegistry, JobStateMachine};
use crate::outputs::StateContextBuilder;
use crate::state::skills::SkillStateRegistry;
use crate::state::{
    ActionHistoryEntry, CombatState, ModelStateFrame, ModelStateSnapshot, ValidationResult,
};
use crate::system::timeline::TimelineEvent;
use crate::system::{SystemRules, ZERO_EPSILON};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ActionRequest {
    pub timestamp: f64,
    pub skill_key: String,
}

pub struct ActionHistoryMetadata {
    pub action_instance_id: u64,
    pub request_timestamp: f64,
    pub cast_completed_timestamp: f64,
    pub effect_timestamp: f64,
    pub model_state: ModelStateSnapshot,
}

/// 规则装配后只读共享，具体职业由宿主注入。
pub struct EngineRules {
    pub(crate) project: Arc<ProjectConfig>,
    pub(crate) system: Arc<SystemRules>,
    pub(crate) job: Arc<dyn JobStateMachine>,
    pub(crate) skills: SkillBook,
    pub(crate) schema: Arc<SchemaConfig>,
    pub(crate) max_history: Option<usize>,
    skill_states: SkillStateRegistry,
    context_builder: StateContextBuilder,
}

impl EngineRules {
    pub fn from_project(
        project: Arc<ProjectConfig>,
        schema: Arc<SchemaConfig>,
        registry: &JobRegistry,
        max_history: Option<usize>,
    ) -> Result<Self, String> {
        let mut system = SystemRules::new(project.system.clone())?;
        system.register_target_dots(
            project
                .system
                .skills
                .iter()
                .chain(&project.job.skills)
                .filter(|skill| skill.enabled),
        );
        let system = Arc::new(system);
        let job = registry
            .get(&project.runtime.job_tag, project.clone(), system.clone())?
            .ok_or_else(|| {
                format!(
                    "unsupported job tag: {}; supported={}",
                    project.runtime.job_tag,
                    registry.registered_tags().join(", ")
                )
            })?;
        Self::new(project, system, job, schema, max_history)
    }

    pub fn new(
        project: Arc<ProjectConfig>,
        system: Arc<SystemRules>,
        job: Arc<dyn JobStateMachine>,
        schema: Arc<SchemaConfig>,
        max_history: Option<usize>,
    ) -> Result<Self, String> {
        let job_tag = job.runtime().resources.job_tag();
        if project.job.key != job_tag {
            return Err(format!(
                "loaded config job does not match requested tag: config={}, requested={job_tag}",
                project.job.key
            ));
        }
        let skills = SkillBook::from_project_config(&project)?;
        for key in skills.keys() {
            let skill = skills.get(key)?;
            if !system.supports_behavior(&skill.behavior) && !job.supports_behavior(&skill.behavior)
            {
                return Err(format!(
                    "unsupported behavior for skill {}: {}",
                    skill.key, skill.behavior
                ));
            }
        }
        let skill_states = SkillStateRegistry::new(&skills);
        let context_builder =
            StateContextBuilder::new(project.clone(), system.clone(), job.clone());
        Ok(Self {
            project,
            system,
            job,
            skills,
            schema,
            max_history,
            skill_states,
            context_builder,
        })
    }

    pub fn project(&self) -> &Arc<ProjectConfig> {
        &self.project
    }

    pub fn system(&self) -> &Arc<SystemRules> {
        &self.system
    }

    pub fn job(&self) -> &Arc<dyn JobStateMachine> {
        &self.job
    }

    pub fn job_tag(&self) -> &str {
        self.job.runtime().resources.job_tag()
    }

    pub fn initial_state(
        &self,
        fight_remaining: Option<f64>,
        max_mp: Option<i32>,
        start_time: f64,
    ) -> Result<CombatState, String> {
        let duration = match fight_remaining {
            Some(duration) => duration,
            None => self.job.default_fight_remaining()?,
        };
        let mut state = self.system.initial_state(
            duration,
            max_mp.unwrap_or(self.project.engine_resources.max_mp),
            start_time,
        )?;
        self.job.runtime().initialize(&mut state)?;
        Ok(state)
    }

    pub fn resolve_skill(&self, key: &str) -> Result<&SkillDefinition, String> {
        self.skills.get(key)
    }

    fn validate_resources(
        &self,
        state: &CombatState,
        skill: &SkillDefinition,
        actual_cast_seconds_override: Option<f64>,
    ) -> Result<ValidationResult, String> {
        if !skill.enabled {
            return Ok(ValidationResult::invalid("disabled"));
        }
        if !self.system.supports_behavior(&skill.behavior)
            && !self.job.supports_behavior(&skill.behavior)
        {
            return Ok(ValidationResult::invalid("unsupported_behavior"));
        }
        let is_instant = match actual_cast_seconds_override {
            Some(observed) => observed <= ZERO_EPSILON,
            None => self.job.is_instant(state, skill)?,
        };
        let common = self.system.validate_common_action(state, skill, is_instant);
        if !common.ok {
            return Ok(common);
        }
        if skill.behavior == "grant_status" {
            for key in &skill.applies_statuses {
                let validation = if self.system.status_definitions().contains_key(key) {
                    self.system.validate_status(state, key)?
                } else {
                    self.job.runtime().validate_status(state, key)?
                };
                if !validation.ok {
                    return Ok(validation);
                }
            }
        }
        self.job.validate_action(state, skill)
    }

    /// 只有时间锁允许进入容量一队列，非时间资源必须在请求时已经满足。
    pub fn evaluate_action_submission(
        &self,
        state: &CombatState,
        skill: &SkillDefinition,
        actual_cast_seconds_override: Option<f64>,
    ) -> Result<ActionSubmissionPlan, String> {
        let validation = self.validate_resources(state, skill, actual_cast_seconds_override)?;
        let now = state.time();
        if !validation.ok {
            return Ok(ActionSubmissionPlan::rejected(now, validation.reason));
        }
        let charge = if self.system.has_available_charge(state, skill) {
            Some(now)
        } else {
            self.system.next_charge_ready_at(state, skill)
        };
        Ok(state.window.submission(
            now,
            skill.kind,
            charge,
            self.project.engine_timing.action_queue_window_seconds,
        ))
    }

    pub fn build_action_timing_plan(
        &self,
        state: &CombatState,
        skill: &SkillDefinition,
        actual_cast_seconds_override: Option<f64>,
    ) -> Result<ActionTimingPlan, String> {
        let scale = GcdScale {
            current: self.job.current_gcd_duration(state)?,
            nominal: self.project.system.skill_table_base_gcd,
            slidecast: self.schema.slidecast_window_seconds,
        };
        let multiplier =
            if actual_cast_seconds_override.is_some() || self.job.is_instant(state, skill)? {
                0.0
            } else {
                self.job.cast_time_multiplier(state, skill)?
            };
        scale.plan(
            skill.kind,
            skill.cast_time,
            skill.recast_time,
            multiplier,
            actual_cast_seconds_override,
        )
    }

    pub fn apply_action_effect(
        &self,
        source: &CombatState,
        target: &mut CombatState,
        skill: &SkillDefinition,
    ) -> Result<(), String> {
        if !skill.applies_statuses.is_empty() {
            for key in &skill.applies_statuses {
                if self.system.status_definitions().contains_key(key) {
                    self.system.grant_status(target, key, None, None)?;
                } else {
                    self.job.runtime().grant_status(target, key, None, None)?;
                }
            }
        } else if self.job.supports_behavior(&skill.behavior) {
            self.job.apply_action(source, target, skill)?;
        }
        let potency = self
            .job
            .resolve_potency(source, skill, f64::from(skill.potency))?;
        self.system
            .record_target_potency(target, source, skill, potency);
        Ok(())
    }

    /// 跨域同刻事件按资源拥有者的固定装配顺序领取稳定序号。
    pub fn describe_events<P>(&self, state: &CombatState) -> Vec<TimelineEvent<P>> {
        let mut events = self.system.describe_player_events(state);
        events.extend(self.system.describe_status_events(state));
        events.extend(self.job.runtime().describe_status_events(state));
        events.extend(self.system.describe_dot_events(state));
        events.extend(self.system.describe_cooldown_events(state));
        events.extend(self.job.runtime().timeline.describe_events(state));
        events.push(self.system.describe_mp_event(state));
        events
    }

    pub fn action_keys(&self) -> &[String] {
        self.skill_states.keys()
    }

    pub(crate) fn available_action_keys(&self, state: &CombatState) -> Result<Vec<String>, String> {
        let mut keys = Vec::new();
        for skill in self.skill_states.definitions() {
            if self
                .evaluate_action_submission(state, skill, None)?
                .accepted
            {
                keys.push(skill.key.clone());
            }
        }
        Ok(keys)
    }

    pub fn action_values(&self, state: &CombatState) -> Result<Vec<f64>, String> {
        self.skill_states
            .definitions()
            .iter()
            .map(|skill| self.job.resolve_action_value(state, skill, skill.value))
            .collect()
    }

    pub fn capture_model_frame(&self, state: &CombatState) -> Result<Arc<ModelStateFrame>, String> {
        Ok(Arc::new(ModelStateFrame {
            state: self.context_builder.build(state)?,
            skill_state: self.skill_states.snapshot(state, &self.system, |skill| {
                Ok(self
                    .evaluate_action_submission(state, skill, None)?
                    .accepted)
            })?,
        }))
    }

    pub fn capture_model_state(&self, state: &CombatState) -> Result<ModelStateSnapshot, String> {
        Ok(ModelStateSnapshot::capture(
            state.last_decision_after.clone(),
            self.capture_model_frame(state)?,
        ))
    }

    pub fn record_timeline_action_history(
        &self,
        request: &CombatState,
        effect: &mut CombatState,
        skill: &SkillDefinition,
        timing: &ActionTimingPlan,
        metadata: ActionHistoryMetadata,
    ) -> Result<(), String> {
        let state_before = self.context_builder.build(request)?;
        let state_after = self.context_builder.build(effect)?;
        let (next_cooldown_seconds, available_charges, max_charges) =
            self.system.build_cooldown_snapshot(effect, skill);
        let potency = self
            .job
            .resolve_potency(request, skill, f64::from(skill.potency))?;
        let value = self.job.resolve_action_value(request, skill, skill.value)?;
        let transition = self.job.runtime().resource_transition(request, effect)?;
        let history_sequence = effect.reserve_history_sequence()?;
        let history = ActionHistoryEntry {
            skill_key: skill.key.clone(),
            skill_id: skill.game_id,
            skill_name: skill.name.clone(),
            skill_kind: match skill.kind {
                ActionKind::Gcd => "gcd",
                ActionKind::Ogcd => "ogcd",
            }
            .into(),
            potency,
            value,
            mp_before: request.mp,
            mp_after: effect.mp,
            cast_time_seconds: timing.actual_cast_seconds,
            cast_time_gcds: gcd_units(timing.actual_cast_seconds, timing.gcd_unit_seconds),
            gcd_window_seconds: timing.gcd_window_seconds,
            gcd_window_gcds: gcd_units(timing.gcd_window_seconds, timing.gcd_unit_seconds),
            is_legal: true,
            invalid_reason: String::new(),
            next_cooldown_seconds,
            available_charges,
            max_charges,
            job_resources_before: transition.before,
            job_resources_after: transition.after,
            job_resources_consumed: transition.consumed,
            time_seconds: effect.time(),
            gcd_index: effect.window.gcd_index(),
            state_before,
            state_after,
            request_timestamp: Some(metadata.request_timestamp),
            cast_completed_timestamp: Some(metadata.cast_completed_timestamp),
            effect_timestamp: Some(metadata.effect_timestamp),
            action_instance_id: Some(metadata.action_instance_id),
            model_state: Some(metadata.model_state),
            history_sequence,
        };
        let entries = Arc::make_mut(&mut effect.history);
        entries.push(Arc::new(history));
        Ok(())
    }
}
