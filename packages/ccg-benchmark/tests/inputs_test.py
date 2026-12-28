"""验证原生观测与 checkpoint 场景、状态和技能契约的对接。"""

from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import pytest
from ccg_benchmark.inputs import BenchmarkBatchEncoder
from ccg_contracts.action_space import ActionSpace
from ccg_contracts.context_fields import MODEL_INPUT_FIELDS, MODEL_INPUT_NAMES
from ccg_contracts.data_spec import DataSpec
from ccg_contracts.output import STATE_SNAPSHOTS, STATE_VECTOR_GROUP_SCHEMAS
from ccg_contracts.policy import ModelConfig
from ccg_contracts.scene import (
    FORCED_MOVEMENT_CONTEXT_KEY,
    FORCED_MOVEMENT_FEATURE_KEYS,
    TARGETABLE_WINDOW_CONTEXT_KEY,
    TARGETABLE_WINDOW_FEATURE_KEYS,
)
from ccg_contracts.schema import SceneWindowSchema, StateFeatureGroup, TrainingSchema
from ccg_data.encoding.normalizer import Normalizer
from ccg_kernels.normalization.state import raw_history_delta
from ccg_kernels.pytorch.backend import torch
from ccg_models.input_contract import ModelInputContract
from ccg_models.model import CausalPolicyModel
from ccg_runtime.engine.backend import InProcessEngine
from ccg_runtime.scene.state import SceneFactScheduler


def _make_policy(canonical, scene):
    action_space, vocab = ActionSpace.from_job_tag_with_vocab("black_mage")
    normalizer = Normalizer()
    normalizer.configure_job_resources("black_mage")
    state = canonical["current_state_context"]
    skill_fields = ("kind", "potency", "max_charges")
    schema = TrainingSchema(
        scene_context_mode="absolute",
        scene_windows=tuple(
            SceneWindowSchema.from_feature_keys(context_key=key, scene_type_id=index, feature_keys=tuple(payload["feature_keys"]))
            for index, (key, payload) in enumerate(scene.scene_context.items())
        ),
        state_groups=tuple(StateFeatureGroup(
            group.group_key, group.feature_keys_field, tuple(state[group.feature_keys_field]), group.encoding,
        ) for group in STATE_VECTOR_GROUP_SCHEMAS),
        state_snapshots=STATE_SNAPSHOTS,
        skill_history_fields=skill_fields,
    )
    layout = schema.state_layout(action_space.action_keys)
    spec = DataSpec(
        job_tag="black_mage", num_actions=len(action_space.action_keys), state_dim=layout.state_dim,
        base_state_dim=layout.base_state_dim, scene_dim=schema.scene_feature_dim(), skill_feature_dim=len(skill_fields),
        num_scene_types=len(schema.scene_windows), action_keys=action_space.action_keys, skill_feature_names=skill_fields,
        action_to_vocab_id=action_space.action_to_vocab_id, action_is_gcd=action_space.action_is_gcd,
    )
    contract = ModelInputContract.from_training(data_spec=spec, schema=schema, normalizer=normalizer, skill_vocab=vocab)
    config = ModelConfig(context_capacity=9, history_reset_keep=1)
    policy = SimpleNamespace(input_contract=contract, data_spec=spec, model_config=config)
    return policy


def _targetable_window():
    return {TARGETABLE_WINDOW_CONTEXT_KEY: {
        "feature_keys": TARGETABLE_WINDOW_FEATURE_KEYS,
        "tokens": [[0.0, 20.0, 20.0, 1.0, 1.0, 0.0, 0.0]],
    }}


def test_benchmark_inputs_encode_native_scene_history_and_death():
    scene = SceneFactScheduler({**_targetable_window(), FORCED_MOVEMENT_CONTEXT_KEY: {
        "feature_keys": FORCED_MOVEMENT_FEATURE_KEYS,
        "tokens": [[1.0, 3.0, 2.0]],
    }})
    with InProcessEngine("black_mage") as engine, engine.create_backend(max_history=None, initial_timestamp=-4.0) as queue:
        scene.sync_through(queue, -3.5)
        initial = queue.observe_vector_delta_at(-3.5, after_sequence=0).context
        policy = _make_policy(initial, scene)
        encoder = BenchmarkBatchEncoder(policy)
        inputs = encoder.new_scene(scene)
        spec = policy.data_spec
        first_raw = inputs.build(initial)
        first = encoder.encode(first_raw)
        assert first["history_skill_ids"].shape == (1, 0)
        assert first["scene_types"].tolist() == [[0, 1]]
        torch.testing.assert_close(first["scene_vectors"][0, 1, 3:], torch.zeros(spec.scene_dim - 3))

        assert queue.submit_action(-3.5, "fire_iii").accepted
        before_death = queue.observe_vector_delta_at(0.75, after_sequence=inputs.history_cursor).context
        inputs.build(before_death)
        assert inputs.history_cursor == 1

        scene.sync_through(queue, 1.0)
        assert queue.apply_external_events([{"timestamp": 1.0, "event_kind": "player_death"}]).accepted
        observation = queue.observe_vector_delta_at(1.0, after_sequence=inputs.history_cursor).context
        assert observation["state_history_context"]["tokens"] == []
        original = deepcopy(observation)
        raw = inputs.build(observation)
        complete = queue.observe_vector_delta_at(1.0, after_sequence=0).context

    rebuilt = encoder.new_scene(scene).build(complete)
    torch.testing.assert_close(raw, rebuilt, rtol=0, atol=0)
    batch = encoder.encode(raw)

    assert set(batch) == set(MODEL_INPUT_NAMES)
    assert all(tensor.is_cpu for tensor in batch.values())
    assert encoder.legal_actions(observation) == observation["action_legal_mask"]
    assert batch["history_skill_ids"].tolist() == [[spec.action_to_vocab_id[spec.action_keys.index("fire_iii")]]]
    assert batch["history_dead_positions"].tolist() == [[1]]
    assert batch["history_dead_mask"].tolist() == [[True]]
    assert observation == original

    reduced_scene = SceneFactScheduler(_targetable_window())
    reduced_raw = encoder.new_scene(reduced_scene).build(complete)
    reduced = encoder.encode(reduced_raw)
    collated = encoder.encode(encoder.collate([first_raw, reduced_raw]))
    assert collated["scene_mask"].tolist() == [[True, True], [True, False]]
    assert collated["history_mask"].tolist() == [[False], [True]]
    assert collated["history_dead_mask"].tolist() == [[False], [True]]
    assert collated["history_dead_positions"].tolist() == [[0], [1]]
    assert collated["history_state_null_mask"][0].all()
    assert not collated["history_state_reset_mask"][0].any()
    for field in MODEL_INPUT_FIELDS:
        combined = collated[field.name]
        separate = [first[field.name], reduced[field.name]]
        if field.sequence_axis is None:
            torch.testing.assert_close(combined, torch.cat(separate), atol=0, rtol=0)
            continue
        assert combined.shape[1] == max(row.shape[1] for row in separate)
        for row, individual in zip(combined, separate, strict=True):
            length = individual.shape[1]
            torch.testing.assert_close(row[:length], individual[0], atol=0, rtol=0)
            assert (row[length:] == field.padding_value).all()

    config = replace(policy.model_config, d_model=8, n_layers=1, n_heads=2, ff_dim=16, dropout=0.0)
    model = CausalPolicyModel(spec, config, vocab_size=policy.input_contract.create_skill_vocab().size()).eval()
    with torch.inference_mode():
        separate = torch.cat([model(single)["logits"] for single in (first, reduced)])
        torch.testing.assert_close(model(collated)["logits"], separate, atol=2e-6, rtol=2e-6)


def test_benchmark_inputs_rebuild_shared_history_window():
    scene = SceneFactScheduler(_targetable_window())
    with InProcessEngine("black_mage") as engine, engine.create_backend(max_history=None) as queue:
        assert queue.submit_action(0.0, "fire_iii").accepted
        canonical = queue.observe_vector_delta_at(5.0, after_sequence=0).context
        encoder = BenchmarkBatchEncoder(_make_policy(canonical, scene))
        inputs = encoder.new_scene(scene)

    history = canonical["state_history_context"]
    history["tokens"] = [deepcopy(history["tokens"][0]) for _ in range(5)]
    time_column = history["player_state_feature_keys"].index("request_state.time_seconds")
    for index, token in enumerate(history["tokens"]):
        token["player_state"][time_column] = float(index)
    canonical["skill_history_context"] *= 5
    canonical["history_cursor"] = 5
    canonical["history_markers"] = [
        {"token": "<dead/>", "timestamp": float(position), "after_history_length": position}
        for position in (4, 4, 5)
    ]

    first_span = {
        **canonical,
        "state_history_context": {**history, "tokens": history["tokens"][:2]},
        "skill_history_context": canonical["skill_history_context"][:2],
        "history_cursor": 2,
        "history_markers": [],
    }
    inputs.build(first_span)
    assert inputs.history_cursor == 2
    rest = {
        **canonical,
        "state_history_context": {**history, "tokens": history["tokens"][2:]},
        "skill_history_context": canonical["skill_history_context"][2:],
        "history_start": 2,
    }
    raw = inputs.build(rest)
    rebuilt = encoder.new_scene(scene).build(canonical)
    torch.testing.assert_close(raw, rebuilt, rtol=0, atol=0)
    assert inputs.history_cursor == 5
    batch = encoder.encode(raw)

    assert batch["history_mask"].tolist() == [[True, True]]
    assert batch["history_dead_positions"].tolist() == [[1, 1, 2]]
    assert batch["scene_mask"].tolist() == [[True]]
    assert batch["history_state_reset_mask"][0, 0, time_column]
    assert not batch["history_state_reset_mask"][0, 1, time_column]
    with pytest.raises(ValueError, match="live action order"):
        encoder.legal_actions({**canonical, "action_keys": canonical["action_keys"][::-1]})


def test_incremental_history_matches_full_history_across_reanchors_and_growth():
    scene = SceneFactScheduler(_targetable_window())
    with InProcessEngine("black_mage") as engine, engine.create_backend(max_history=None) as queue:
        assert queue.submit_action(0.0, "fire_iii").accepted
        canonical = queue.observe_vector_delta_at(5.0, after_sequence=0).context
    encoder = BenchmarkBatchEncoder(_make_policy(canonical, scene))
    live = encoder.new_scene(scene)
    context = canonical["state_history_context"]
    keys = context["player_state_feature_keys"]
    time_column = keys.index("request_state.time_seconds")
    nullable_column = next(index for index, key in enumerate(keys) if key.endswith(".mp"))
    history = [deepcopy(context["tokens"][0]) for _ in range(36)]
    skills = [dict(canonical["skill_history_context"][0]) for _ in history]
    for index, (token, skill) in enumerate(zip(history, skills, strict=True)):
        token["player_state"][time_column] = float(index)
        token["player_state"][nullable_column] = None if index % 2 == 0 else float(index)
        skill["potency"] = float(index % 3)

    previous_cursor = 0
    previous_raw = None
    for cursor in (0, 1, 2, 2, 7, 17, 18, 31, 32, 36):
        markers = [
            {"token": "<dead/>", "timestamp": float(at), "after_history_length": at}
            for at in (2, 2, 11, 31) if at <= cursor
        ]
        complete = {
            **canonical,
            "state_history_context": {**context, "tokens": history[:cursor]},
            "skill_history_context": skills[:cursor],
            "history_cursor": cursor,
            "history_markers": markers,
        }
        delta = {
            **complete,
            "state_history_context": {**context, "tokens": history[previous_cursor:cursor]},
            "skill_history_context": skills[previous_cursor:cursor],
            "history_start": previous_cursor,
        }
        actual = live.build(delta)
        expected = encoder.new_scene(scene).build(complete)
        difference, reset = raw_history_delta(actual["history_state_abs_values"][0], actual["history_state_null_mask"][0])
        torch.testing.assert_close(actual["history_state_delta_values"][0], difference, atol=0, rtol=0)
        torch.testing.assert_close(actual["history_state_delta_reset_mask"][0], reset, atol=0, rtol=0)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        if previous_raw is not None:
            actual_batch = encoder.encode(encoder.collate([previous_raw, actual]))
            expected_batch = encoder.encode(encoder.collate([previous_raw, expected]))
            torch.testing.assert_close(actual_batch, expected_batch, atol=0, rtol=0)
        previous_cursor = cursor
        previous_raw = actual
