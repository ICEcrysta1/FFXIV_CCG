"""验证分析数据源、检查点输入契约、精度、采样预算和通用绘图工具。"""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch
from ccg_models_analysis import common as analysis_common
from ccg_models_analysis.common import pca_projection, skill_name_by_vocab_id
from ccg_models_analysis.outputs import pca_layers as pca_output

from common.policy.data import ActionSpace, Normalizer, SkillVocab
from common.policy.model.layers.input_encoder import ROLE_SCENE, ROLE_SKILL, ROLE_STATE
from common.pytorch.serialization import safe_torch_load


def test_analysis_scene_uses_independent_env_and_cli_override(monkeypatch, tmp_path):
    monkeypatch.setattr(analysis_common, "PROJECT_ROOT", tmp_path)
    monkeypatch.setenv("MODEL_ANALYSIS_SCENE_JSON", "analysis.json.br")
    monkeypatch.setenv("AUTOREGRESSIVE_REPLAY_SCENE_JSON", "replay.json.br")
    kwargs = {"raw_root": tmp_path, "cache_dir": tmp_path / ".cache",
              "job_tag": "black_mage", "cache_shard_size": 768,
              "normalizer": object(), "skill_vocab": object(),
              "expected_action_space": ActionSpace(("a", "b"), (1, 2), (True, False))}
    assert analysis_common._resolve_analysis_source(None, **kwargs) == tmp_path / "analysis.json.br"
    assert analysis_common._resolve_analysis_source(Path("cli.json.br"), **kwargs) == tmp_path / "cli.json.br"


def test_analysis_scene_defaults_to_prepared_cache(monkeypatch, tmp_path):
    monkeypatch.setenv("MODEL_ANALYSIS_SCENE_JSON", " ")
    monkeypatch.setenv("AUTOREGRESSIVE_REPLAY_SCENE_JSON", "replay.json.br")
    expected = tmp_path / "90-100" / "scene.json.br"
    calls = []

    def select(root, **kwargs):
        calls.append((root, kwargs))
        return expected

    monkeypatch.setattr(analysis_common, "find_prepared_scene_source", select)
    action_space = ActionSpace(("a", "b"), (1, 2), (True, False))
    normalizer, vocab = object(), object()
    assert analysis_common._resolve_analysis_source(
        None, raw_root=tmp_path, cache_dir=tmp_path / ".cache",
        job_tag="black_mage", cache_shard_size=768,
        expected_action_space=action_space,
        normalizer=normalizer, skill_vocab=vocab,
    ) == expected
    assert calls == [(tmp_path, {"cache_dir": tmp_path / ".cache",
                               "job_tag": "black_mage", "cache_shard_size": 768,
                               "expected_action_space": action_space,
                               "normalizer": normalizer, "expected_skill_vocab": vocab})]


def test_pca_projection_returns_coordinates_and_explained_variance():
    values = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
            [1.0, 2.0, 0.0],
        ]
    )

    coordinates, explained = pca_projection(values, 3)

    assert coordinates.shape == (4, 3)
    assert explained.shape == (3,)
    assert np.isclose(explained.sum(), 1.0)
    assert explained[0] >= explained[1] >= explained[2]


def test_skill_labels_use_chinese_names_from_project_config():
    class Vocab:
        @staticmethod
        def size():
            return 3

        @staticmethod
        def reverse_lookup(vocab_id):
            return {1: 0, 2: 152}[vocab_id]

    context = type(
        "AnalysisContext",
        (),
        {
            "dataset": [object()],
            "data_spec": type("DataSpec", (), {"job_tag": "black_mage"})(),
            "vocab": Vocab(),
        },
    )()

    assert skill_name_by_vocab_id(context) == {1: "空输出", 2: "爆炎"}


def test_model_analysis_grid_shape_matches_near_square_rule():
    expected = {
        1: (1, 1),
        2: (2, 1),
        3: (2, 2),
        4: (2, 2),
        7: (3, 3),
        8: (3, 3),
        12: (4, 3),
        16: (4, 4),
        19: (5, 4),
        20: (5, 4),
    }
    for tile_count, shape in expected.items():
        assert analysis_common.grid_shape(tile_count) == shape

    with pytest.raises(ValueError, match="must be positive"):
        analysis_common.grid_shape(0)

    fig, axes = analysis_common.create_grid_figure(19)
    try:
        assert axes.shape == (5, 4)
        analysis_common.hide_empty_tiles(axes, 19)
        assert axes.flat[18].get_visible() is True
        assert axes.flat[19].get_visible() is False
    finally:
        plt.close(fig)

    single_fig, single_ax = analysis_common.create_figure((6.0, 4.0))
    try:
        assert single_ax.get_figure() is single_fig
    finally:
        plt.close(single_fig)


def test_model_analysis_common_helpers(monkeypatch):
    empty_vectors = analysis_common._concat_arrays(
        [], empty_shape=(0, 0), dtype=np.float32
    )
    empty_roles = analysis_common._concat_arrays(
        [], empty_shape=(0,), dtype=np.int64
    )
    empty_metadata = analysis_common._concat_arrays(
        [], empty_shape=(0,), dtype=object
    )
    assert empty_vectors.shape == (0, 0)
    assert empty_vectors.dtype == np.float32
    assert empty_roles.shape == (0,)
    assert empty_roles.dtype == np.int64
    assert empty_metadata.shape == (0,)
    assert empty_metadata.dtype == object
    assert analysis_common._resolve_device("cpu") == torch.device("cpu")
    monkeypatch.setattr(analysis_common.torch.cuda, "is_available", lambda: False)
    assert analysis_common._resolve_device("cuda") == torch.device("cpu")
    with pytest.raises(ValueError, match="at least 3 rows"):
        pca_projection(np.zeros((2, 3)), 3)

    analysis_common.configure_matplotlib()


@pytest.mark.parametrize("reordered_schema,precision,metadata,expected_dtype", [
    (False, "float32", {}, torch.float32),
    (False, "bf16", {}, torch.bfloat16),
    (False, "bf16", {"training_precision": "bf16", "training_parameter_precision": "float32"}, torch.float32),
    (False, "bf16", {"training_parameter_precision": "float32"}, torch.float32),
    (False, "float32", {"training_precision": "bf16", "training_parameter_precision": "float32"}, torch.float32),
    (False, "float32", {"training_precision": "bf16", "training_parameter_precision": "bf16"}, torch.float32),
    (False, "bf16", {"training_precision": "float32", "training_parameter_precision": "float32"}, torch.bfloat16),
    (True, "float32", {}, torch.float32),
])
def test_analysis_restores_saved_input_contract_without_current_yaml(
    monkeypatch, tmp_path, reordered_schema, precision, metadata, expected_dtype,
):
    from dataclasses import asdict, replace

    from scripts.onnx_export.contracts.contract import (
        TENSOR_INPUT_NAMES,
        CapacityContract,
        make_inputs,
    )
    from tests.scripts.onnx_export.test_exporter import _write_small_checkpoint

    checkpoint = tmp_path / "model.pt"
    spec, saved = _write_small_checkpoint(checkpoint)
    payload = safe_torch_load(checkpoint)
    payload.update(metadata)
    torch.save(payload, checkpoint)
    seen = {}

    if precision == "bf16":
        # 真实 CPU BF16 前向验证两种精度，只替换生产路径的 CUDA 设备要求。
        monkeypatch.setattr(analysis_common, "_resolve_device", lambda _name: torch.device("cuda"))
        original_to = torch.nn.Module.to

        def to_cpu(module, *, device, **kwargs):
            assert device.type == "cuda"
            return original_to(module, device="cpu", **kwargs)

        monkeypatch.setattr(analysis_common.CausalPolicyModel, "to", to_cpu)
        monkeypatch.setattr(analysis_common.ContextEncoder, "to", to_cpu)

        def cpu_autocast(device, compute_precision):
            assert device.type == "cuda"
            seen["compute_precision"] = compute_precision
            return torch.autocast(device_type="cpu", dtype=torch.bfloat16)

        monkeypatch.setattr(analysis_common, "autocast_context", cpu_autocast)

    class Dataset:
        def __init__(self, sources, **kwargs):
            seen["dataset"] = kwargs
            for key, value in asdict(spec).items():
                setattr(self, key, value)
            self.schema = saved.schema
            if reordered_schema:
                self.schema = replace(saved.schema, state_groups=tuple(
                    replace(group, feature_keys=tuple(reversed(group.feature_keys)))
                    if group.encoding == "anchored_delta" else group
                    for group in saved.schema.state_groups
                ))

        def __len__(self):
            return 1

    def select(_root, **kwargs):
        seen["source"] = kwargs
        return tmp_path / "source.json.br"

    monkeypatch.setenv("MODEL_ANALYSIS_SCENE_JSON", "")
    monkeypatch.setattr(analysis_common, "TrainingDataset", Dataset)
    monkeypatch.setattr(analysis_common, "find_prepared_scene_source", select)
    monkeypatch.setattr(analysis_common, "Normalizer", lambda: pytest.fail("分析不得从当前 YAML 重建归一化器"))
    monkeypatch.setattr(SkillVocab, "build_from_job_tag", lambda *_a, **_kw: pytest.fail("分析不得重建当前技能词表"))
    kwargs = {"checkpoint_path": checkpoint, "source_path": None, "raw_root": tmp_path,
              "cache_dir": tmp_path / ".cache", "max_history": 4, "cache_shard_size": 512,
              "cache_max_shards": 2, "output_dir": tmp_path / "analysis", "device_name": "cpu", "precision": precision}
    if reordered_schema:
        with pytest.raises(ValueError, match="training state feature keys mismatch"):
            analysis_common.load_loss_landscape_context(**kwargs)
        return
    context = analysis_common.load_loss_landscape_context(**kwargs)
    assert context.vocab.to_dict() == saved.create_skill_vocab().to_dict()
    normalizer = seen["dataset"]["normalizer"]
    assert normalizer.normalization_contract == saved.normalizer_contract
    time_index = saved.schema.state_layout(spec.action_keys).base_feature_keys.index("previous_action_after.time_seconds")
    assert context.context_encoder.state_divisors[time_index] == pytest.approx(normalizer.time_scale)
    assert seen["source"]["normalizer"] is normalizer
    assert seen["source"]["expected_skill_vocab"] is seen["dataset"]["skill_vocab"]
    assert context.model.input_encoder.skill_embed.weight.shape[0] == 8
    assert context.precision == precision
    for name, parameter in context.model.named_parameters():
        parameter_dtype = torch.float32 if name.startswith(('input_encoder.', 'encoder.residual_mix.')) else expected_dtype
        assert parameter.dtype == parameter_dtype, name
        torch.testing.assert_close(parameter, payload["model_state_dict"][name].to(parameter_dtype), rtol=0, atol=0)
    inputs = make_inputs(
        spec, CapacityContract(context_capacity=12), vocab_size=8, scene_valid=1, history_valid=1,
        state_layout=saved.schema.state_layout(spec.action_keys),
        dtype=torch.float32, seed=7,
    )
    forward_dtypes = []
    hook = context.model.encoder.layers[0].linear1.register_forward_hook(
        lambda _module, _inputs, output: forward_dtypes.append(output.dtype)
    )
    with torch.no_grad(), context.autocast():
        logits = context.model(dict(zip(TENSOR_INPUT_NAMES, inputs, strict=True)))["logits"]
    hook.remove()
    assert forward_dtypes == [torch.bfloat16 if precision == "bf16" else torch.float32]
    assert logits.dtype == torch.float32 and torch.isfinite(logits).all()
    if precision == "bf16":
        assert seen["compute_precision"] == "bf16"


@pytest.mark.parametrize("parameter_precision", [None, True, 0, "float64", "bfloat16", []])
def test_analysis_rejects_invalid_saved_parameter_precision(monkeypatch, tmp_path, parameter_precision):
    from tests.scripts.onnx_export.test_exporter import _write_small_checkpoint

    checkpoint = tmp_path / "model.pt"
    _write_small_checkpoint(checkpoint)
    payload = safe_torch_load(checkpoint)
    payload["training_parameter_precision"] = parameter_precision
    torch.save(payload, checkpoint)
    monkeypatch.setattr(analysis_common, "_resolve_analysis_source", lambda *_args, **_kwargs: pytest.fail(
        "参数精度元数据损坏时应先拒绝 checkpoint，不加载分析数据"
    ))

    with pytest.raises(ValueError, match="training_parameter_precision"):
        analysis_common.load_loss_landscape_context(
            checkpoint_path=checkpoint, source_path=None, raw_root=tmp_path,
            cache_dir=tmp_path / ".cache", max_history=4, cache_shard_size=512,
            cache_max_shards=2, output_dir=tmp_path / "analysis", device_name="cpu", precision="float32",
        )


def test_model_analysis_retries_after_compiling_missing_cache(monkeypatch, tmp_path):
    dataset_calls = []
    compiled_calls = []
    sentinel_dataset = object()

    def fake_dataset(source_paths, **kwargs):
        dataset_calls.append((source_paths, kwargs))
        if len(dataset_calls) == 1:
            raise FileNotFoundError("missing compiled cache")
        return sentinel_dataset

    monkeypatch.setattr(analysis_common, "TrainingDataset", fake_dataset)
    monkeypatch.setattr(
        analysis_common,
        "compile_raw_training_caches",
        lambda **kwargs: compiled_calls.append(kwargs),
    )

    source_path = tmp_path / "source.json"
    cache_dir = tmp_path / "cache"
    action_space = ActionSpace(("a", "b"), (1, 2), (True, False))
    vocab = SkillVocab.from_entries([(1001, 1), (1002, 2)])
    normalizer = Normalizer()
    normalizer.configure_job_resources("black_mage")
    result = analysis_common._load_analysis_dataset(
        source_path=source_path,
        cache_dir=cache_dir,
        context_capacity=1024,
        max_history=240,
        history_reset_keep=8,
        cache_shard_size=768,
        cache_max_shards=24,
        job_tag="black_mage",
        skill_vocab=vocab,
        normalizer=normalizer,
        expected_action_space=action_space,
    )

    assert result is sentinel_dataset
    assert len(dataset_calls) == 2
    assert all(call[1]["max_history"] == 240 for call in dataset_calls)
    assert all(call[1]["context_capacity"] == 1024 for call in dataset_calls)
    assert all(call[1]["expected_action_space"] == action_space for call in dataset_calls)
    assert compiled_calls == [
        {
            "source_paths": [source_path],
            "cache_dir": cache_dir,
            "cache_shard_size": 768,
            "job_tag": "black_mage",
            "expected_action_space": action_space,
            "normalizer": normalizer,
            "expected_skill_vocab": vocab,
        }
    ]


def test_real_causal_trace_loads_metadata_and_keeps_current_query_under_token_cap(
    monkeypatch, tmp_path, make_analysis_schema,
):
    """完整分析入口必须兼容真实 trace 和附加历史身份元数据。"""
    from tests.training.test_kv_cache import _make_batch, _make_model

    model = _make_model()
    sample = {"metadata": {"fight_id": "real-trace", "step": 0}}
    batch = _make_batch(1)
    batch["current_state_abs_values"] = batch["current_state_vectors"][:, :model.data_spec.base_state_dim]
    schema = make_analysis_schema(model.data_spec.action_keys, include_mp=False)
    layout = schema.state_layout(model.data_spec.action_keys)
    batch["label_index"] = torch.tensor([0])
    runtime = SimpleNamespace(
        model=model, dataset=SimpleNamespace(schema=schema),
        data_spec=model.data_spec, device=torch.device("cpu"),
        checkpoint_path=tmp_path / "checkpoint.pt", source_path=tmp_path / "source.json",
        output_dir=tmp_path, vocab=SimpleNamespace(), precision="float32", autocast=nullcontext,
        context_encoder=SimpleNamespace(encode=lambda batch: batch, layout=layout),
    )
    class Dataset:
        def __init__(self):
            self.schema = schema
        def __len__(self):
            return 1
        def __getitem__(self, _index):
            return sample
    runtime.dataset = Dataset()
    monkeypatch.setattr(analysis_common, "_load_model_analysis_context", lambda **_kwargs: runtime)
    monkeypatch.setattr(analysis_common, "TrainingCollator", lambda: (lambda _samples: batch))
    context = analysis_common.load_analysis_context(
        checkpoint_path=runtime.checkpoint_path, source_path=runtime.source_path,
        raw_root=tmp_path, cache_dir=tmp_path, max_history=4, cache_shard_size=1,
        cache_max_shards=1, output_dir=tmp_path, max_samples=1, max_tokens=1,
        batch_size=1, device_name="cpu", precision="float32",
    )
    expected_logit = model(batch)["logits"][0, 0].item()
    for roles, metadata in zip(context.layer_roles, context.layer_metadata):
        assert roles.tolist() == [ROLE_STATE]
        assert set(metadata) == set(analysis_common.ANALYSIS_FEATURES)
        # trace 与 SDPA 存在 FP32 舍入差异；接近 0 时补绝对容差，保留原相对阈值。
        assert metadata["model_logit"][0] == pytest.approx(expected_logit, rel=1e-6, abs=1e-6)
    assert all(mask.tolist() == [True] for mask in context.layer_current_state_masks)
    layer_projections, query_projections = pca_output._build_pca_cache(context)
    assert layer_projections[0][0].shape == (1, 3)
    assert query_projections[0][0].shape == (1, 2)
    assert np.isfinite(query_projections[0][0]).all()


@pytest.mark.parametrize(("batch_size", "max_tokens"), [(1, 4), (2, 6), (3, 8)])
def test_analysis_token_budget_covers_late_decisions_and_keeps_metadata_aligned(monkeypatch, tmp_path, batch_size, max_tokens):
    """前批次即使足以填满总预算，后续决策也必须进入分析并保留对应元数据。"""
    def collate(samples):
        return {
            "sample_ids": torch.tensor([sample["id"] for sample in samples]),
            "current_state_abs_values": torch.zeros((len(samples), 1)),
        }

    def trace(batch):
        size = len(batch["sample_ids"])
        hidden = batch["sample_ids"].float()[:, None, None].expand(-1, 4, 2).clone()
        hidden += torch.arange(4)[None, :, None] * 0.01
        return SimpleNamespace(
            hidden=hidden, layer_hidden=(hidden,),
            encoded={
                "role_ids": torch.tensor([[ROLE_SCENE, ROLE_STATE, ROLE_SKILL, ROLE_STATE]]).expand(size, -1),
                "padding_mask": torch.zeros((size, 4), dtype=torch.bool),
                "current_state_positions": torch.full((size,), 3, dtype=torch.long),
            },
        )

    model = SimpleNamespace(
        encoder=SimpleNamespace(layers=(object(),)), trace=trace,
        score_hidden=lambda _encoded, hidden, _batch: torch.zeros((len(hidden), 2)),
    )
    runtime = SimpleNamespace(
        checkpoint_path=tmp_path / "checkpoint.pt", source_path=tmp_path / "source.json",
        output_dir=tmp_path, model=model, dataset=[{"id": index} for index in range(4)],
        data_spec=SimpleNamespace(job_tag="black_mage", action_keys=("a", "b"), action_is_gcd=(True, False)),
        vocab=None, device=torch.device("cpu"),
        precision="float32", autocast=nullcontext,
        context_encoder=SimpleNamespace(encode=lambda batch: batch, layout=None),
    )
    monkeypatch.setattr(analysis_common, "load_project_config", lambda **_kwargs: SimpleNamespace(
        system=SimpleNamespace(skills=()),
        job=SimpleNamespace(skills=(SimpleNamespace(key="a", potency=100), SimpleNamespace(key="b", potency=200))),
    ))
    monkeypatch.setattr(analysis_common, "_load_model_analysis_context", lambda **_kwargs: runtime)
    monkeypatch.setattr(analysis_common, "TrainingCollator", lambda: collate)
    monkeypatch.setattr(analysis_common, "build_token_metadata", lambda _samples, *, batch, encoded, **_kwargs: {
        feature: np.broadcast_to(batch["sample_ids"].numpy()[:, None], encoded["padding_mask"].shape).copy()
        for feature in analysis_common.ANALYSIS_FEATURES
    })
    context = analysis_common.load_analysis_context(
        checkpoint_path=runtime.checkpoint_path, source_path=runtime.source_path,
        raw_root=tmp_path, cache_dir=tmp_path, max_history=4, cache_shard_size=1,
        cache_max_shards=1, output_dir=tmp_path, max_samples=4, max_tokens=max_tokens,
        batch_size=batch_size, device_name="cpu", precision="float32",
    )
    assert len(context.layer_vectors[0]) == max_tokens
    current = context.layer_current_state_masks[0]
    assert current.sum() == 4
    np.testing.assert_array_equal(context.layer_metadata[0]["step_index"][current], np.arange(4))
    np.testing.assert_allclose(context.layer_vectors[0][current, 0], np.arange(4) + 0.03, atol=1e-6)


def test_model_analysis_rejects_bf16_without_cuda(tmp_path):
    with pytest.raises(RuntimeError, match="bf16 requires CUDA"):
        analysis_common._load_model_analysis_context(
            checkpoint_path=tmp_path / "unused.pt",
            source_path=tmp_path / "unused.json",
            raw_root=tmp_path,
            cache_dir=tmp_path / "cache",
            max_history=1,
            cache_shard_size=1,
            cache_max_shards=1,
            output_dir=tmp_path / "output",
            device_name="cpu",
            precision="bf16",
        )


def test_model_analysis_rejects_old_checkpoint_contract_before_old_fields(monkeypatch, tmp_path):
    monkeypatch.setattr(analysis_common, "safe_torch_load", lambda _path: {
        "input_contract": {"version": 9}, "data_spec": {"job_tag": "black_mage"},
    })
    with pytest.raises(ValueError, match="unsupported input contract version"):
        analysis_common._load_model_analysis_context(
            checkpoint_path=tmp_path / "old.pt", source_path=tmp_path / "source.json",
            raw_root=tmp_path, cache_dir=tmp_path, max_history=1,
            cache_shard_size=1, cache_max_shards=1, output_dir=tmp_path,
            device_name="cpu", precision="float32",
        )
