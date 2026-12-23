"""分析数据源、设备和检查点契约。"""

from __future__ import annotations

from pathlib import Path

import pytest
from ccg_contracts.action_space import ActionSpace
from ccg_contracts.skill_vocab import SkillVocab
from ccg_data.encoding.normalizer import Normalizer
from ccg_kernels.pytorch.backend import torch
from ccg_kernels.pytorch.serialization import safe_torch_load
from ccg_models_analysis import context as analysis_context


def test_analysis_scene_uses_independent_env_and_cli_override(monkeypatch, tmp_path):
    monkeypatch.setattr("ccg_config.project.PROJECT_ROOT", tmp_path)
    monkeypatch.setenv("MODEL_ANALYSIS_SCENE_JSON", "analysis.json.br")
    monkeypatch.setenv("AUTOREGRESSIVE_REPLAY_SCENE_JSON", "replay.json.br")
    kwargs = {"raw_root": tmp_path, "cache_dir": tmp_path / ".cache",
              "job_tag": "black_mage", "cache_shard_size": 768,
              "normalizer": object(), "skill_vocab": object(),
              "expected_action_space": ActionSpace(("a", "b"), (1, 2), (True, False))}
    assert analysis_context._resolve_analysis_source(None, **kwargs) == tmp_path / "analysis.json.br"
    assert analysis_context._resolve_analysis_source(Path("cli.json.br"), **kwargs) == tmp_path / "cli.json.br"


def test_analysis_scene_defaults_to_prepared_cache(monkeypatch, tmp_path):
    monkeypatch.setenv("MODEL_ANALYSIS_SCENE_JSON", " ")
    monkeypatch.setenv("AUTOREGRESSIVE_REPLAY_SCENE_JSON", "replay.json.br")
    expected = tmp_path / "90-100" / "scene.json.br"
    calls = []

    def select(root, **kwargs):
        calls.append((root, kwargs))
        return expected

    monkeypatch.setattr(analysis_context, "find_prepared_scene_source", select)
    action_space = ActionSpace(("a", "b"), (1, 2), (True, False))
    normalizer, vocab = object(), object()
    assert analysis_context._resolve_analysis_source(
        None, raw_root=tmp_path, cache_dir=tmp_path / ".cache",
        job_tag="black_mage", cache_shard_size=768,
        expected_action_space=action_space,
        normalizer=normalizer, skill_vocab=vocab,
    ) == expected
    assert calls == [(tmp_path, {"cache_dir": tmp_path / ".cache",
                               "job_tag": "black_mage", "cache_shard_size": 768,
                               "expected_action_space": action_space,
                               "normalizer": normalizer, "expected_skill_vocab": vocab})]


def test_analysis_device_falls_back_to_cpu(monkeypatch):
    assert analysis_context._resolve_device("cpu") == torch.device("cpu")
    monkeypatch.setattr(analysis_context.torch.cuda, "is_available", lambda: False)
    assert analysis_context._resolve_device("cuda") == torch.device("cpu")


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

    from ccg_models_export.contracts.capacity import (
        TENSOR_INPUT_NAMES,
        CapacityContract,
        make_inputs,
    )

    from tests._onnx_export_fixtures import _write_small_checkpoint

    checkpoint = tmp_path / "model.pt"
    spec, saved = _write_small_checkpoint(checkpoint)
    payload = safe_torch_load(checkpoint)
    payload.update(metadata)
    torch.save(payload, checkpoint)
    seen = {}

    if precision == "bf16":
        # 真实 CPU BF16 前向验证两种精度，只替换生产路径的 CUDA 设备要求。
        monkeypatch.setattr(analysis_context, "_resolve_device", lambda _name: torch.device("cuda"))
        original_to = torch.nn.Module.to

        def to_cpu(module, *, device, **kwargs):
            assert device.type == "cuda"
            return original_to(module, device="cpu", **kwargs)

        monkeypatch.setattr(analysis_context.CausalPolicyModel, "to", to_cpu)
        monkeypatch.setattr(analysis_context.ContextEncoder, "to", to_cpu)

        def cpu_autocast(device, compute_precision):
            assert device.type == "cuda"
            seen["compute_precision"] = compute_precision
            return torch.autocast(device_type="cpu", dtype=torch.bfloat16)

        monkeypatch.setattr(analysis_context, "autocast_context", cpu_autocast)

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
    monkeypatch.setattr(analysis_context, "TrainingDataset", Dataset)
    monkeypatch.setattr(analysis_context, "find_prepared_scene_source", select)
    monkeypatch.setattr(analysis_context, "Normalizer", lambda: pytest.fail("分析不得从当前 YAML 重建归一化器"))
    monkeypatch.setattr(SkillVocab, "build_from_job_tag", lambda *_a, **_kw: pytest.fail("分析不得重建当前技能词表"))
    kwargs = {"checkpoint_path": checkpoint, "model_variant": "artzip", "source_path": None, "raw_root": tmp_path,
              "cache_dir": tmp_path / ".cache", "max_history": 4, "cache_shard_size": 512,
              "cache_max_shards": 2, "output_dir": tmp_path / "analysis", "device_name": "cpu", "precision": precision}
    if reordered_schema:
        with pytest.raises(ValueError, match="training state feature keys mismatch"):
            analysis_context.load_model_analysis_context(**kwargs)
        return
    context = analysis_context.load_model_analysis_context(**kwargs)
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
    from tests._onnx_export_fixtures import _write_small_checkpoint

    checkpoint = tmp_path / "model.pt"
    _write_small_checkpoint(checkpoint)
    payload = safe_torch_load(checkpoint)
    payload["training_parameter_precision"] = parameter_precision
    torch.save(payload, checkpoint)
    monkeypatch.setattr(analysis_context, "_resolve_analysis_source", lambda *_args, **_kwargs: pytest.fail(
        "参数精度元数据损坏时应先拒绝 checkpoint，不加载分析数据"
    ))

    with pytest.raises(ValueError, match="training_parameter_precision"):
        analysis_context.load_model_analysis_context(
            model_variant="artzip", checkpoint_path=checkpoint, source_path=None, raw_root=tmp_path,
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

    monkeypatch.setattr(analysis_context, "TrainingDataset", fake_dataset)

    def compile_missing(paths, **kwargs):
        compiled_calls.append((paths, kwargs))
        return paths

    monkeypatch.setattr("ccg_fflogs_convert.cache.compiler.precompile_raw_training_caches", compile_missing)

    source_path = tmp_path / "source.json"
    cache_dir = tmp_path / "cache"
    action_space = ActionSpace(("a", "b"), (1, 2), (True, False))
    vocab = SkillVocab.from_entries([(1001, 1), (1002, 2)])
    normalizer = Normalizer()
    normalizer.configure_job_resources("black_mage")
    result = analysis_context._load_analysis_dataset(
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
    (paths, options), = compiled_calls
    assert paths == [source_path]
    assert options == {
        "cache_dir": cache_dir, "shard_size": 768, "max_shards": 24, "job_tag": "black_mage",
        "expected_action_space": action_space, "normalizer": normalizer, "expected_skill_vocab": vocab,
        "int_dtype": dataset_calls[0][1]["int_dtype"], "float_dtype": dataset_calls[0][1]["float_dtype"],
    }


def test_model_analysis_rejects_bf16_without_cuda(tmp_path):
    with pytest.raises(RuntimeError, match="bf16 requires CUDA"):
        analysis_context.load_model_analysis_context(
            model_variant="artzip", checkpoint_path=tmp_path / "unused.pt",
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
    monkeypatch.setattr(analysis_context, "safe_torch_load", lambda _path: {
        "model_variant": "artzip", "input_contract": {"version": 9}, "data_spec": {"job_tag": "black_mage"},
    })
    with pytest.raises(ValueError, match="unsupported input contract version"):
        analysis_context.load_model_analysis_context(
            model_variant="artzip", checkpoint_path=tmp_path / "old.pt", source_path=tmp_path / "source.json",
            raw_root=tmp_path, cache_dir=tmp_path, max_history=1,
            cache_shard_size=1, cache_max_shards=1, output_dir=tmp_path,
            device_name="cpu", precision="float32",
        )
