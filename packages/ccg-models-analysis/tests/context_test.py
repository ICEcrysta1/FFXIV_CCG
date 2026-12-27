"""分析数据源、设备和检查点契约。"""

from __future__ import annotations

from contextlib import nullcontext

import pytest
from ccg_contracts.skill_vocab import SkillVocab
from ccg_kernels.pytorch.backend import torch
from ccg_kernels.pytorch.serialization import safe_torch_load, write_pt
from ccg_models_analysis import context as analysis_context


@pytest.mark.parametrize("reordered_schema,device_name,precision,metadata,expected_precision,expected_dtype", [
    (False, "cpu", "float32", {}, "float32", torch.float32),
    (False, "cuda", "bf16", {}, "bf16", torch.bfloat16),
    (False, "auto", "bf16", {"training_precision": "bf16", "training_parameter_precision": "float32"}, "bf16", torch.float32),
    (False, "cpu", "float32", {"training_precision": "bf16", "training_parameter_precision": "bf16"}, "float32", torch.float32),
    (False, "cpu", "bf16", {"training_precision": "bf16", "training_parameter_precision": "bf16"}, "float32", torch.float32),
    (False, "auto", "bf16", {"training_precision": "bf16", "training_parameter_precision": "bf16"}, "float32", torch.float32),
    (True, "cpu", "float32", {}, "float32", torch.float32),
])
def test_analysis_restores_saved_input_contract_without_current_yaml(
    monkeypatch, tmp_path, reordered_schema, device_name, precision, metadata, expected_precision, expected_dtype,
):
    from dataclasses import asdict, replace

    from ccg_fixtures.model import make_batch, write_small_checkpoint

    checkpoint = tmp_path / "model.pt"
    spec, saved = write_small_checkpoint(checkpoint)
    payload = safe_torch_load(checkpoint)
    payload.update(metadata)
    write_pt(checkpoint, payload)
    monkeypatch.setenv("FFXIV_JOB_TAG", "machinist")
    seen = {}

    requested_cuda = expected_precision == "bf16"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: requested_cuda)
    if requested_cuda:
        # 模拟 CUDA 设备选择，用 CPU BF16 实际执行前向。
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 2)
        monkeypatch.setattr(torch.cuda, "device", lambda _device: nullcontext())
        monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda *, including_emulation: not including_emulation)
        original_to = torch.nn.Module.to

        def to_cpu(module, *, device, **kwargs):
            assert device == torch.device("cuda:2")
            return original_to(module, device="cpu", **kwargs)

        monkeypatch.setattr(analysis_context.CausalPolicyModel, "to", to_cpu)

        def cpu_autocast(device, compute_precision):
            assert device == torch.device("cpu")
            seen["compute_precision"] = compute_precision
            return torch.autocast(device_type="cpu", dtype=torch.bfloat16)

        monkeypatch.setattr(analysis_context, "autocast_context", cpu_autocast)

    class Dataset:
        def __init__(self, sources, **kwargs):
            seen["dataset"] = kwargs
            assert sources == [tmp_path / "source.json.br"]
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

    monkeypatch.setattr(analysis_context, "TrainingDataset", Dataset)
    monkeypatch.setattr("ccg_data.encoding.normalizer.load_normalizer_config", lambda *_args: pytest.fail(
        "分析不得从当前 YAML 重建归一化器"
    ))
    monkeypatch.setattr(SkillVocab, "build_from_job_tag", lambda *_a, **_kw: pytest.fail("分析不得重建当前技能词表"))
    kwargs = {"checkpoint_path": checkpoint, "job_tag": "black_mage", "model_variant": "artzip", "source_path": tmp_path / "source.json.br",
              "cache_dir": tmp_path / ".cache", "cache_shard_size": 512,
              "cache_max_shards": 2, "output_dir": tmp_path / "analysis", "device_name": device_name, "precision": precision}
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
    assert tuple(seen["dataset"]["skill_vocab"]) == tuple(context.vocab)
    assert context.model.input_encoder.skill_embed.weight.shape[0] == 8
    assert context.device == torch.device("cpu")
    assert context.precision == expected_precision
    for name, parameter in context.model.named_parameters():
        parameter_dtype = torch.float32 if name.startswith(('input_encoder.', 'encoder.residual_mix.')) else expected_dtype
        assert parameter.dtype == parameter_dtype, name
        torch.testing.assert_close(parameter, payload["model_state_dict"][name].to(parameter_dtype), rtol=0, atol=0)
    inputs = make_batch(spec, history_length=1, scene_length=1)
    inputs.pop("label_index")
    forward_dtypes = []
    hook = context.model.encoder.layers[0].linear1.register_forward_hook(
        lambda _module, _inputs, output: forward_dtypes.append(output.dtype)
    )
    with torch.no_grad(), context.autocast():
        logits = context.model(inputs)["logits"]
    hook.remove()
    assert forward_dtypes == [torch.bfloat16 if expected_precision == "bf16" else torch.float32]
    assert logits.dtype == torch.float32 and torch.isfinite(logits).all()
    if expected_precision == "bf16":
        assert seen["compute_precision"] == "bf16"


@pytest.mark.parametrize(
    ("field", "value"),
    [("training_parameter_precision", value) for value in (None, True, 0, "float64", "bfloat16", [])]
    + [("training_precision", "invalid")],
)
def test_analysis_rejects_invalid_saved_precision(monkeypatch, tmp_path, field, value):
    from ccg_fixtures.model import write_small_checkpoint

    checkpoint = tmp_path / "model.pt"
    write_small_checkpoint(checkpoint)
    payload = safe_torch_load(checkpoint)
    payload[field] = value
    write_pt(checkpoint, payload)
    monkeypatch.setattr(analysis_context, "TrainingDataset", lambda *_args, **_kwargs: pytest.fail(
        "参数精度元数据损坏时应先拒绝 checkpoint，不加载分析数据"
    ))

    with pytest.raises(ValueError, match=field):
        analysis_context.load_model_analysis_context(
            job_tag="black_mage", model_variant="artzip", checkpoint_path=checkpoint, source_path=tmp_path / "unused.json.br",
            cache_dir=tmp_path / ".cache", cache_shard_size=512,
            cache_max_shards=2, output_dir=tmp_path / "analysis", device_name="cpu", precision="float32",
        )


def test_model_analysis_rejects_old_checkpoint_contract_before_old_fields(monkeypatch, tmp_path):
    monkeypatch.setattr(analysis_context, "safe_torch_load", lambda _path: {
        "model_variant": "artzip", "input_contract": {"version": 9}, "data_spec": {"job_tag": "black_mage"},
    })
    with pytest.raises(ValueError, match="unsupported input contract version"):
        analysis_context.load_model_analysis_context(
            job_tag="black_mage", model_variant="artzip", checkpoint_path=tmp_path / "old.pt", source_path=tmp_path / "source.json",
            cache_dir=tmp_path,
            cache_shard_size=1, cache_max_shards=1, output_dir=tmp_path,
            device_name="cpu", precision="float32",
        )
