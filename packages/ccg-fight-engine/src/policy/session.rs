// Copyright (C) 2026 ICE_crystal
// SPDX-License-Identifier: GPL-3.0-only
// 附加许可：FightEngine 链接例外 1.1 版，见 LICENSE-FightEngine-Linking-Exception。

use std::collections::BTreeMap;
use std::sync::Arc;

use ccg_gcd_ogcd::DecisionTiming;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::config::{ActionKind, PolicyActionDefinition, PolicyActionRegistry};
use crate::engine::EngineRules;
use crate::engine::simulator::{Simulator, reserve_decision_id};
use crate::outputs::{ModelHistoryRow, OutputContextBuilder, SkillTokenInput, build_skill_token};
use crate::state::skills::SkillState;
use crate::state::{CombatState, ModelStateFrame, ModelStateSnapshot};
use crate::system::timeline::TIME_EPSILON;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PolicyDecision {
    pub action: PolicyActionDefinition,
    pub timestamp: f64,
    pub gcd_index: i32,
    pub state_before: CombatState,
    pub state_after: CombatState,
    pub model_state: ModelStateSnapshot,
    pub history_sequence: u64,
}

impl PolicyDecision {
    fn snapshot(&self) -> Self {
        Self {
            action: self.action.clone(),
            timestamp: self.timestamp,
            gcd_index: self.gcd_index,
            state_before: self.state_before.clone_without_history(),
            state_after: self.state_after.clone_without_history(),
            model_state: self.model_state.clone(),
            history_sequence: self.history_sequence,
        }
    }
}

struct ContextCache {
    rules: Arc<EngineRules>,
    output: OutputContextBuilder,
    action_keys: Vec<String>,
    action_kinds: Vec<ActionKind>,
    policy_values: Vec<(usize, f64)>,
    real_rows: BTreeMap<usize, (Arc<ModelHistoryRow>, Arc<ModelHistoryRow>)>,
    wait_rows: BTreeMap<usize, (Arc<PolicyDecision>, Arc<ModelHistoryRow>)>,
}

impl ContextCache {
    fn new(rules: &Arc<EngineRules>, registry: &PolicyActionRegistry) -> Result<Self, String> {
        let mut actions = BTreeMap::new();
        for key in rules.action_keys() {
            actions.insert(key.clone(), (rules.resolve_skill(key)?.kind, None));
        }
        for action in registry.actions() {
            if actions
                .insert(action.key.clone(), (action.kind, Some(action.value)))
                .is_some()
            {
                return Err("policy and real action keys must be unique".into());
            }
        }
        let mut action_keys = Vec::with_capacity(actions.len());
        let mut action_kinds = Vec::with_capacity(actions.len());
        let mut policy_values = Vec::new();
        for (key, (kind, value)) in actions {
            if let Some(value) = value {
                policy_values.push((action_keys.len(), value));
            }
            action_keys.push(key);
            action_kinds.push(kind);
        }
        Ok(Self {
            rules: rules.clone(),
            output: OutputContextBuilder::new(
                rules.project().clone(),
                rules.system().clone(),
                rules.job().clone(),
                rules.schema.clone(),
                // 真实历史已由模拟器裁剪，合并控制动作后再应用策略历史上限。
                None,
            )?,
            action_keys,
            action_kinds,
            policy_values,
            real_rows: BTreeMap::new(),
            wait_rows: BTreeMap::new(),
        })
    }
}

// 队列和批量回放独占模拟器与策略，已校验的两段历史只会追加。队列重置时一并重建。
#[derive(Clone, Copy, Default)]
pub(crate) struct ReplayCursor {
    actions: usize,
    waits: usize,
}

impl ReplayCursor {
    pub(super) fn sequence(&self) -> u64 {
        (self.actions + self.waits) as u64
    }
}

pub(crate) enum HistoryWindow<'a> {
    Full,
    Delta(u64, Option<&'a mut ReplayCursor>),
}

pub struct PolicySession {
    pub(super) registry: Arc<PolicyActionRegistry>,
    pub(super) timing: DecisionTiming,
    entries: Vec<Arc<PolicyDecision>>,
    history_limit: Option<usize>,
    context: Option<ContextCache>,
}

impl PolicySession {
    pub fn new(
        registry: Arc<PolicyActionRegistry>,
        history_limit: Option<usize>,
        timing: DecisionTiming,
    ) -> Self {
        Self {
            registry,
            timing,
            entries: Vec::new(),
            history_limit,
            context: None,
        }
    }

    pub fn history_count(&self) -> usize {
        self.entries.len()
    }

    pub fn history_limit(&self) -> Option<usize> {
        self.history_limit
    }

    pub fn record(
        &mut self,
        simulator: &mut Simulator,
        timestamp: f64,
        action_key: &str,
    ) -> Result<PolicyDecision, String> {
        if !timestamp.is_finite() || (simulator.time() - timestamp).abs() > TIME_EPSILON {
            return Err(format!(
                "policy decision timestamp must equal current observation time: {timestamp} != {}",
                simulator.time()
            ));
        }
        let action = self.available_action(action_key, simulator.decision_kind(self.timing))?;
        let model_state = simulator.capture_model_state()?;
        self.record_observed(simulator, action, model_state)
    }

    pub(super) fn available_action(
        &self,
        action_key: &str,
        phase: Option<ActionKind>,
    ) -> Result<PolicyActionDefinition, String> {
        let action = self.registry.get(action_key)?;
        if phase != Some(action.kind) {
            return Err(format!(
                "{action_key} is unavailable in the current action window"
            ));
        }
        Ok(action.clone())
    }

    pub(super) fn record_observed(
        &mut self,
        simulator: &mut Simulator,
        action: PolicyActionDefinition,
        model_state: ModelStateSnapshot,
    ) -> Result<PolicyDecision, String> {
        let before = simulator.get_state_without_history();
        let timestamp = before.time();
        let history_sequence = simulator.record_policy_decision(
            reserve_decision_id()?,
            &model_state,
            &action.behavior,
        )?;
        let decision = PolicyDecision {
            action,
            timestamp,
            gcd_index: before.window.gcd_index(),
            state_after: simulator.get_state_without_history(),
            state_before: before,
            model_state,
            history_sequence,
        };
        self.entries.push(Arc::new(decision.snapshot()));
        trim(&mut self.entries, self.history_limit);
        Ok(decision)
    }

    pub fn create_snapshot(&self) -> Vec<PolicyDecision> {
        self.entries
            .iter()
            .map(|decision| decision.snapshot())
            .collect()
    }

    pub fn restore_snapshot(&mut self, snapshot: &[PolicyDecision]) {
        self.entries = snapshot
            .iter()
            .map(|decision| Arc::new(decision.snapshot()))
            .collect();
        trim(&mut self.entries, self.history_limit);
    }

    pub fn fork(&self) -> Self {
        let mut fork = Self::new(self.registry.clone(), self.history_limit, self.timing);
        fork.entries = self.entries.clone();
        fork
    }

    pub fn build_vector_context(&mut self, simulator: &Simulator) -> Result<Value, String> {
        self.build_live_context(simulator, HistoryWindow::Full)
    }

    pub fn build_vector_delta_context(
        &mut self,
        simulator: &Simulator,
        after_sequence: u64,
    ) -> Result<Value, String> {
        self.build_live_context(simulator, HistoryWindow::Delta(after_sequence, None))
    }

    pub(crate) fn build_live_context(
        &mut self,
        simulator: &Simulator,
        history: HistoryWindow<'_>,
    ) -> Result<Value, String> {
        let (mut context, _) =
            self.build_context(simulator, simulator.decision_kind(self.timing), history)?;
        let deaths = simulator.window().deaths();
        if !deaths.is_empty() {
            context["history_markers"] = json!(deaths);
        }
        Ok(context)
    }

    pub(super) fn build_context(
        &mut self,
        simulator: &Simulator,
        phase: Option<ActionKind>,
        history: HistoryWindow<'_>,
    ) -> Result<(Value, ModelStateSnapshot), String> {
        let state = simulator.get_state();
        let (after_sequence, first_action, first_wait) = match &history {
            HistoryWindow::Full => (None, 0, 0),
            HistoryWindow::Delta(after, Some(cursor)) if *after >= cursor.sequence() => {
                (Some(*after), cursor.actions, cursor.waits)
            }
            // 回读旧游标或允许恢复任意快照的独立策略会话需要重新校验完整前缀。
            HistoryWindow::Delta(after, _) => (Some(*after), 0, 0),
        };
        if let Some(after) = after_sequence {
            if simulator.history_limit().is_some() || self.history_limit.is_some() {
                return Err(
                    "incremental vector observation requires full history retention".into(),
                );
            }
            if after > state.last_history_sequence {
                return Err("history start must be at or before history_cursor".into());
            }
        }
        let rules = simulator.rules();
        let cache = match self.context {
            Some(ref mut cache) if Arc::ptr_eq(&cache.rules, rules) => cache,
            _ => self
                .context
                .insert(ContextCache::new(rules, &self.registry)?),
        };
        let mut action_values = cache.rules.action_values(&state)?;
        // 真实技能已按 key 排序，只需在合并词表中的固定位置插入控制动作。
        for &(index, value) in &cache.policy_values {
            action_values.insert(index, value);
        }
        let snapshot = simulator.capture_model_state()?;
        let current = compose(&snapshot, &self.registry)?;
        let actions = &state.history[first_action..];
        let waits = &self.entries[first_wait..];
        let mut merged = Vec::with_capacity(actions.len() + waits.len());
        let mut real_rows = BTreeMap::new();
        for original in cache.output.collect_history_rows(actions)? {
            let identity = Arc::as_ptr(&original) as usize;
            let row = if let Some((source, row)) = cache.real_rows.get(&identity)
                && Arc::ptr_eq(source, &original)
            {
                row.clone()
            } else {
                Arc::new(ModelHistoryRow {
                    model_state: compose(&original.model_state, &self.registry)?,
                    ..(*original).clone()
                })
            };
            real_rows.insert(identity, (original, row.clone()));
            merged.push(row);
        }
        cache.real_rows = real_rows;
        let mut wait_rows = BTreeMap::new();
        for decision in waits {
            let identity = Arc::as_ptr(decision) as usize;
            let row = if let Some((source, row)) = cache.wait_rows.get(&identity)
                && Arc::ptr_eq(source, decision)
            {
                row.clone()
            } else {
                let consumed = cache
                    .output
                    .build_noop_resource_transition(&decision.state_before)?;
                let action = &decision.action;
                Arc::new(ModelHistoryRow {
                    sequence: decision.history_sequence,
                    model_state: compose(&decision.model_state, &self.registry)?,
                    skill: build_skill_token(SkillTokenInput {
                        skill_id: action.raw_id,
                        skill_key: &action.key,
                        skill_name: &action.name,
                        potency: 0.0,
                        value: action.value,
                        kind: action.kind,
                        actual_mp_cost: 0,
                        cast_time_seconds: 0.0,
                        gcd_window_seconds: 0.0,
                        is_legal: true,
                        invalid_reason: "",
                        next_cooldown_seconds: 0.0,
                        available_charges: 1,
                        max_charges: 1,
                        job_resources_consumed: &consumed,
                    }),
                    execution_metrics: BTreeMap::from([
                        (
                            "cumulative_potency".into(),
                            decision.state_after.cumulative_potency,
                        ),
                        (
                            "cumulative_dot_potency".into(),
                            decision.state_after.cumulative_dot_potency,
                        ),
                    ]),
                })
            };
            wait_rows.insert(identity, (decision.clone(), row.clone()));
            merged.push(row);
        }
        cache.wait_rows = wait_rows;
        merged.sort_by_key(|row| row.sequence);
        if merged.iter().any(|row| row.sequence == 0)
            || merged
                .windows(2)
                .any(|pair| pair[0].sequence == pair[1].sequence)
        {
            return Err("history sequence must be positive and unique".into());
        }
        let rows = if let Some(after) = after_sequence {
            let validated = (first_action + first_wait) as u64;
            if validated + merged.len() as u64 != state.last_history_sequence
                || merged
                    .iter()
                    .enumerate()
                    .any(|(index, row)| row.sequence != validated + index as u64 + 1)
            {
                return Err(
                    "incremental history sequence must be contiguous from 1 to history_cursor"
                        .into(),
                );
            }
            &merged[(after - validated) as usize..]
        } else {
            trim(&mut merged, self.history_limit);
            &merged[..]
        };
        let mut output = cache.output.build_context(
            &state,
            &cache.action_keys,
            &action_values,
            &current,
            Some(rows),
            |index| phase == Some(cache.action_kinds[index]),
        )?;
        if let Some(after) = after_sequence {
            output["history_start"] = json!(after);
        }
        if let HistoryWindow::Delta(_, Some(cursor)) = history {
            if !output["history_cursor"].is_u64() {
                return Err("vector observation is missing history_cursor".into());
            }
            cursor.actions = state.history.len();
            cursor.waits = self.entries.len();
        }
        Ok((output, snapshot))
    }
}

fn compose(
    snapshot: &ModelStateSnapshot,
    registry: &PolicyActionRegistry,
) -> Result<ModelStateSnapshot, String> {
    let frame = |frame: &ModelStateFrame| -> Result<Arc<ModelStateFrame>, String> {
        let mut skill_state = frame.skill_state.clone();
        for action in registry.actions() {
            if skill_state
                .insert(
                    action.key.clone(),
                    SkillState {
                        available: true,
                        current_charges: 1,
                        next_cooldown_seconds: 0.0,
                    },
                )
                .is_some()
            {
                return Err("policy and real action keys must be unique".into());
            }
        }
        Ok(Arc::new(ModelStateFrame {
            state: frame.state.clone(),
            skill_state,
        }))
    };
    Ok(ModelStateSnapshot {
        previous_action_after: frame(&snapshot.previous_action_after)?,
        request_state: frame(&snapshot.request_state)?,
    })
}

fn trim<T>(items: &mut Vec<T>, limit: Option<usize>) {
    if let Some(limit) = limit {
        let remove = items.len().saturating_sub(limit);
        items.drain(..remove);
    }
}
