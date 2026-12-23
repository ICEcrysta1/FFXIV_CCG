// Copyright (C) 2026 ICE_crystal
// SPDX-License-Identifier: GPL-3.0-only
// 附加许可：FightEngine 链接例外 1.1 版，见 LICENSE-FightEngine-Linking-Exception。

//! 读取共享 YAML，装配系统、职业、技能与输出 schema；不执行职业规则。

mod project;
mod yaml;

pub use project::{
    ActionKind, EngineResourceConfig, EngineTimingConfig, JobConfig, JobResourceDefinition,
    JobStateRegistration, PolicyActionDefinition, PolicyActionRegistry, PrecisionConfig,
    ProjectConfig, ResourceValue, RuntimeConfig, SchemaConfig, SkillBook, SkillDefinition,
    StateVectorGroupSchema, StatusDefinition, SystemConfig, SystemMpRecoveryConfig,
    SystemPotencyConfig, TensorDtype,
};
