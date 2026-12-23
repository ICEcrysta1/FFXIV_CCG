"""共享混合优化器的参数边界、原生更新一致性与 BC 前后向回归。"""

from __future__ import annotations

import math
from copy import deepcopy

import pytest
import torch
from ccg_contracts.data_spec import DataSpec
from ccg_contracts.optimizer import OptimizerConfig
from ccg_contracts.policy import ModelConfig
from ccg_kernels.pytorch.serialization import safe_torch_load, write_pt
from ccg_models.model import CausalPolicyModel
from ccg_models.precision import set_parameter_dtype
from ccg_training.optimizer import build_optimizer
from torch import nn


def _config(name="muon") -> OptimizerConfig:
    return OptimizerConfig(name=name)


def _build_optimizer(model, config=None, *, weight_decay=0.03):
    return build_optimizer(
        model, config or _config(), learning_rate=0.02, weight_decay=weight_decay,
    )


def _model(*, num_kv_heads=1, dtype=torch.float32, full_attention_residuals=True, n_layers=1) -> CausalPolicyModel:
    spec = DataSpec(
        job_tag="black_mage", num_actions=2, base_state_dim=3, state_dim=(3) + 2 * (2), scene_dim=2,
        skill_feature_dim=2, num_scene_types=1,
        action_keys=("first", "second"),
        skill_feature_names=("kind", "potency"),
        action_to_vocab_id=(1, 2),
        action_is_gcd=(True, True),
    )
    config = ModelConfig(
        d_model=8, n_layers=n_layers, n_heads=2,
        num_kv_heads=num_kv_heads, ff_dim=12, transformer_activation="swiglu",
        dropout=0.0, full_attention_residuals=full_attention_residuals,
    )
    return CausalPolicyModel(spec, config, vocab_size=3).to(dtype=dtype)


def _set_gradients(model: nn.Module, step: int) -> None:
    """固定非恒定梯度，覆盖矩阵方向变换及两类动量状态。"""
    for index, parameter in enumerate(model.parameters()):
        values = torch.arange(parameter.numel(), dtype=torch.float32).reshape(parameter.shape)
        parameter.grad = torch.sin(values + index + step * 0.37).to(parameter)


def _assert_models_equal(first: nn.Module, second: nn.Module) -> None:
    for first_parameter, second_parameter in zip(
        first.parameters(), second.parameters(), strict=True,
    ):
        torch.testing.assert_close(
            first_parameter, second_parameter.to(first_parameter.dtype), rtol=0, atol=0,
        )


def _native_pair(model: nn.Module, config: OptimizerConfig, parameter_names):
    named = dict(model.named_parameters())
    muon = torch.optim.Muon(
        [named[name] for name in parameter_names[0]], lr=0.02,
        weight_decay=0.03, momentum=config.momentum,
        nesterov=config.nesterov, ns_steps=config.ns_steps,
        adjust_lr_fn=config.adjust_lr_fn,
    )
    adamw = torch.optim.AdamW(
        [named[name] for name in parameter_names[1]],
        lr=0.02, weight_decay=0.03,
    )
    return muon, adamw


@pytest.mark.parametrize("num_kv_heads", (1, 2))
def test_muon_groups_only_transformer_projection_matrices(num_kv_heads):
    model = _model(num_kv_heads=num_kv_heads)
    optimizer = _build_optimizer(model)
    groups = {group["optimizer_name"]: group for group in optimizer.param_groups}
    muon_names = set(groups["muon"]["param_names"])
    attention = (
        {f"encoder.layers.0.self_attn.{name}.weight" for name in (
            "q_proj", "k_proj", "v_proj", "out_proj",
        )}
        if num_kv_heads == 1 else {
            "encoder.layers.0.self_attn.in_proj_weight",
            "encoder.layers.0.self_attn.out_proj.weight",
        }
    )
    assert muon_names == attention | {
        f"encoder.layers.0.{name}.weight" for name in ("linear1", "linear2", "gate_proj")
    }
    grouped = [parameter for group in optimizer.param_groups for parameter in group["params"]]
    assert len(grouped) == len({id(parameter) for parameter in grouped})
    assert {id(parameter) for parameter in grouped} == {id(parameter) for parameter in model.parameters()}
    adamw_names = set(groups["adamw"]["param_names"])
    assert "output_head.weight" in adamw_names
    assert "output_head.weight" not in muon_names
    assert "encoder.attention_residual.pseudo_queries" in adamw_names
    assert "encoder.attention_residual.key_norms.0.weight" in adamw_names
    # 主干 RMSNorm 无参数；Full AttnRes 路由自身的尺度仍归 AdamW 管理。
    assert all(not name.startswith((
        "encoder.layers.0.norm1.", "encoder.layers.0.norm2.", "encoder.norm.",
    )) for name in muon_names | adamw_names)
    assert all(name in adamw_names for name, _ in model.named_parameters() if (
        name.startswith("input_encoder.") or name.endswith(".bias")
    ))


@pytest.mark.parametrize("device", ("cpu", "cuda"))
@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16))
def test_muon_step_and_scheduler_match_independent_native_optimizers(dtype, device):
    if device == "cuda" and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
        pytest.skip("需要 CUDA BF16 验证批量 Muon")
    torch.manual_seed(71)
    # 7 层包含 35 个同形矩阵，覆盖 CUDA 打包的完整批与尾批。
    actual = _model(dtype=dtype, n_layers=7 if device == "cuda" else 1).to(device)
    # 低精度前向权重应等于独立 FP32 优化器权重的舍入结果。
    expected = deepcopy(actual).float()
    config = _config()
    optimizer = _build_optimizer(actual, config)
    native_optimizers = _native_pair(
        expected, config, [group["param_names"] for group in optimizer.param_groups],
    )
    schedule = lambda step: 1.0 / (step + 1)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    native_schedulers = [
        torch.optim.lr_scheduler.LambdaLR(native, schedule) for native in native_optimizers
    ]
    for step in range(3):
        _set_gradients(actual, step)
        for parameter, reference in zip(actual.parameters(), expected.parameters(), strict=True):
            reference.grad = parameter.grad.float().clone()
        optimizer.step()
        for native in native_optimizers:
            native.step()
        scheduler.step()
        for native_scheduler in native_schedulers:
            native_scheduler.step()
        _assert_models_equal(actual, expected)
        assert [group["lr"] for group in optimizer.param_groups] == [
            native.param_groups[0]["lr"] for native in native_optimizers
        ]
    optimizer.zero_grad(set_to_none=True)
    assert all(parameter.grad is None for parameter in actual.parameters())


@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16))
def test_muon_restore_continues_both_states_and_scheduler(dtype, tmp_path):
    torch.manual_seed(72)
    original = _model(dtype=dtype)
    optimizer = _build_optimizer(original)
    schedule = lambda step: 1.0 / (step + 1)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    for step in range(2):
        _set_gradients(original, step)
        optimizer.step()
        scheduler.step()
    path = tmp_path / "optimizer.pt"
    write_pt(path, {
        "model": original.state_dict(), "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
    })
    saved = safe_torch_load(path)
    restored = _model(dtype=dtype)
    restored.load_state_dict(saved["model"])
    restored_optimizer = _build_optimizer(restored)
    restored_scheduler = torch.optim.lr_scheduler.LambdaLR(restored_optimizer, schedule)
    restored_optimizer.load_state_dict(saved["optimizer"])
    restored_scheduler.load_state_dict(saved["scheduler"])
    for step in range(2, 5):
        for model, current_optimizer, current_scheduler in (
            (original, optimizer, scheduler),
            (restored, restored_optimizer, restored_scheduler),
        ):
            _set_gradients(model, step)
            current_optimizer.step()
            current_scheduler.step()
        _assert_models_equal(original, restored)
        assert scheduler.get_last_lr() == restored_scheduler.get_last_lr()


def test_adamw_retains_native_optimizer_and_checkpoint_format():
    original = _model()
    expected = deepcopy(original)
    optimizer = _build_optimizer(original, _config("adamw"))
    native = torch.optim.AdamW(expected.parameters(), lr=0.02, weight_decay=0.03)
    assert type(optimizer) is torch.optim.AdamW
    assert set(optimizer.state_dict()) == {"state", "param_groups"}
    _set_gradients(original, 1)
    _set_gradients(expected, 1)
    optimizer.step()
    native.step()
    _assert_models_equal(original, expected)
    optimizer.load_state_dict(deepcopy(native.state_dict()))
    _set_gradients(original, 2)
    _set_gradients(expected, 2)
    optimizer.step()
    native.step()
    _assert_models_equal(original, expected)


@pytest.mark.parametrize("corruption", ("contract_name", "contract_shape", "native_names", "legacy"))
def test_muon_rejects_incompatible_optimizer_groups(corruption):
    optimizer = _build_optimizer(_model())
    state = deepcopy(optimizer.state_dict())
    if corruption == "contract_name":
        state["parameter_contract"][0]["parameters"][0]["name"] = "other.weight"
    elif corruption == "contract_shape":
        state["parameter_contract"][0]["parameters"][0]["shape"] = [1, 1]
    elif corruption == "native_names":
        state["adamw"]["param_groups"][0]["param_names"].reverse()
    else:
        state = torch.optim.AdamW(_model().parameters()).state_dict()
    with pytest.raises(ValueError, match="mismatch"):
        optimizer.load_state_dict(state)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA 验证动量缓冲区")
def test_cuda_muon_rejects_short_momentum_before_writing():
    from torch.utils._triton import has_triton

    if not has_triton():
        pytest.skip("需要 Triton 验证融合写回")
    model = _model().cuda()
    optimizer = _build_optimizer(model)
    _set_gradients(model, 0)
    state = optimizer.state_dict()
    last = state["muon"]["param_groups"][0]["params"][-1]
    state["muon"]["state"][last] = {"momentum_buffer": torch.zeros(1, 1)}
    optimizer.load_state_dict(state)
    with pytest.raises(ValueError, match="momentum buffer"):
        optimizer.step()


def test_muon_keeps_weights_shared_with_input_encoder_in_adamw():
    model = _model()
    model.input_encoder.shared_projection = model.encoder.layers[0].linear1
    optimizer = _build_optimizer(model)
    target = model.encoder.layers[0].linear1.weight
    owners = [group["optimizer_name"] for group in optimizer.param_groups if any(
        parameter is target for parameter in group["params"]
    )]
    assert owners == ["adamw"]


def test_input_and_output_gradients_update_independent_adamw_parameters():
    model = _model()
    weight = model.input_encoder.skill_embed.weight
    head = model.output_head.weight
    input_loss = model.input_encoder.skill_embed(torch.tensor([1, 2])).sum()
    output_loss = model._score_current_hidden(torch.ones(1, model.config.d_model), {}).square().sum()
    input_grad = torch.autograd.grad(input_loss, weight, retain_graph=True)[0]
    output_grad = torch.autograd.grad(output_loss, head, retain_graph=True)[0]
    assert torch.autograd.grad(output_loss, weight, allow_unused=True, retain_graph=True)[0] is None
    (input_loss + output_loss).backward()
    torch.testing.assert_close(weight.grad, input_grad)
    torch.testing.assert_close(head.grad, output_grad)
    optimizer = _build_optimizer(model)
    for parameter in (weight, head):
        assert sum(candidate is parameter for group in optimizer.param_groups for candidate in group["params"]) == 1
        assert next(group["optimizer_name"] for group in optimizer.param_groups
                    if any(candidate is parameter for candidate in group["params"])) == "adamw"


@pytest.mark.parametrize("name", ["adamw", "muon"])
def test_input_embedding_and_independent_head_have_separate_fp32_masters_across_restore(name):
    model = _model(dtype=torch.bfloat16)
    optimizer = _build_optimizer(model, _config(name))
    weight = model.input_encoder.skill_embed.weight
    head = model.output_head.weight
    assert sum(parameter is weight for parameter, _ in optimizer._master_pairs) == 1
    assert sum(parameter is head for parameter, _ in optimizer._master_pairs) == 1
    assert next(master for parameter, master in optimizer._master_pairs if parameter is weight) is not next(
        master for parameter, master in optimizer._master_pairs if parameter is head)
    state = deepcopy(optimizer.state_dict())
    assert len(state["master_weights"]) == len(list(model.parameters()))
    embedding = [parameter for group in state["parameter_contract"] for parameter in group["parameters"]
                 if parameter["name"] == "input_encoder.skill_embed.weight"]
    assert len(embedding) == 1
    restored = _model(dtype=torch.bfloat16)
    restored_optimizer = _build_optimizer(restored, _config(name))
    restored_optimizer.load_state_dict(state)
    restored_weight = restored.input_encoder.skill_embed.weight
    restored_head = restored.output_head.weight
    assert sum(parameter is restored_weight for parameter, _ in restored_optimizer._master_pairs) == 1
    assert sum(parameter is restored_head for parameter, _ in restored_optimizer._master_pairs) == 1
    torch.testing.assert_close(weight, restored_weight, atol=0, rtol=0)
    torch.testing.assert_close(head, restored_head, atol=0, rtol=0)


def test_muon_fails_clearly_without_native_support(monkeypatch):
    monkeypatch.delattr(torch.optim, "Muon")
    with pytest.raises(RuntimeError, match="torch.optim.Muon"):
        _build_optimizer(_model())


@pytest.mark.parametrize("name", ["adamw", "muon"])
@pytest.mark.parametrize(("precision", "fp32_gradients"), [
    ("float32", False), ("bf16", False), ("bf16", True),
])
@pytest.mark.parametrize("full_attention_residuals", [False, True])
def test_train_epoch_updates_both_parameter_groups_with_real_gradients(
    name, precision, fp32_gradients, full_attention_residuals,
):
    from ccg_training.bc.epochs import train_epoch

    if precision == "bf16" and not torch.cuda.is_available():
        pytest.skip("需要 CUDA 验证正式 BF16 训练路径")
    device = torch.device("cuda" if precision == "bf16" else "cpu")
    dtype = torch.bfloat16 if precision == "bf16" and not fp32_gradients else torch.float32
    torch.manual_seed(73)
    model = _model(full_attention_residuals=full_attention_residuals).to(device)
    set_parameter_dtype(model, dtype)
    # 关闭衰减，确保检查到的权重变化确实来自前后向梯度。
    optimizer = _build_optimizer(model, _config(name), weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 0.8**step)
    batch = {
        "history_skill_ids": torch.ones((1, 1), dtype=torch.long),
        "history_skill_features": torch.zeros((1, 1, 2)),
        "history_state_vectors": torch.nn.functional.pad(torch.zeros((1, 1, 3)), (0, 4)),
        "history_state_null_mask": torch.zeros((1, 1, 3), dtype=torch.bool),
        "history_state_reset_mask": torch.ones((1, 1, 3), dtype=torch.bool),
        "history_dead_positions": torch.empty((1, 0), dtype=torch.long),
        "history_dead_mask": torch.zeros((1, 0), dtype=torch.bool),
        "history_mask": torch.ones((1, 1), dtype=torch.bool),
        "current_state_vectors": torch.nn.functional.pad(torch.randn((1, 3)), (0, 4)),
        "current_state_null_mask": torch.zeros((1, 3), dtype=torch.bool),
        "current_state_reset_mask": torch.zeros((1, 3), dtype=torch.bool),
        "action_legal_mask": torch.ones((1, 2), dtype=torch.bool),
        "scene_vectors": torch.zeros((1, 1, 2)),
        "scene_types": torch.zeros((1, 1), dtype=torch.long),
        "scene_mask": torch.ones((1, 1), dtype=torch.bool),
        "label_index": torch.zeros(1, dtype=torch.long),
    }
    matrices = (
        model.encoder.layers[0].linear1.weight,
        model.input_encoder.skill_embed.weight,
        model.output_head.weight,
    )
    if not full_attention_residuals:
        matrices += tuple(parameter for module in model.encoder.residual_mix for parameter in (module.base, module.scale))
    before = [parameter.detach().clone() for parameter in matrices]
    forward_dtypes = []
    hook = model.encoder.layers[0].linear1.register_forward_hook(
        lambda _module, _inputs, output: forward_dtypes.append(output.dtype)
    )

    class Monitor:
        def log_graph(self, batch):
            assert torch.is_autocast_enabled(device.type) == (precision == "bf16")

        def log_gradients(self, global_step, grad_norm=None):
            assert grad_norm.dtype == torch.float32
            assert all(parameter.grad.dtype == parameter.dtype for parameter in model.parameters()
                       if parameter.grad is not None)
            norms = [parameter.grad.float().norm() for parameter in model.parameters()
                     if parameter.grad is not None]
            # 旧 BF16 路径的范数及缩放系数有舍入误差；FP32 路径用更严格阈值。
            tolerance = 0.01 if dtype == torch.bfloat16 else 0.0001
            assert torch.stack(norms).norm() <= 1.0 + tolerance

        def log_step(self, *args, **kwargs):
            pass

    metrics = train_epoch(
        model, [batch], optimizer, scheduler, device, precision, tensorboard_monitor=Monitor(),
    )
    hook.remove()
    assert forward_dtypes == [torch.bfloat16 if precision == "bf16" else torch.float32]
    assert metrics and all(math.isfinite(value) for value in metrics.values())
    assert metrics["cross_entropy_loss"] > 0
    for original, parameter in zip(before, matrices, strict=True):
        assert parameter.grad is not None and parameter.grad.abs().sum() > 0
        assert torch.isfinite(parameter.grad).all()
        assert not torch.equal(original, parameter)
    assert scheduler.get_last_lr() == [0.02 * 0.8] * (2 if name == "muon" else 1)
    if precision == "bf16" and not fp32_gradients:
        assert all(parameter.dtype == (
            torch.float32 if parameter_name.startswith(('input_encoder.', 'encoder.residual_mix.')) else torch.bfloat16
        ) for parameter_name, parameter in model.named_parameters())
        assert optimizer.state_dict()["format"] == "fp32_master_v1"
    else:
        assert all(parameter.dtype == torch.float32 for parameter in model.parameters())
        assert "master_weights" not in optimizer.state_dict()
        assert {id(parameter) for group in optimizer.param_groups for parameter in group["params"]} == {
            id(parameter) for parameter in model.parameters()
        }


@pytest.mark.parametrize("name", ["adamw", "muon"])
def test_hyper_connection_coefficients_keep_fp32_updates_across_bf16_resume(name):
    model = _model(full_attention_residuals=False)
    set_parameter_dtype(model, torch.bfloat16)
    mix = model.encoder.residual_mix
    optimizer = build_optimizer(
        model, _config(name), learning_rate=1e-4, weight_decay=0.0,
    )
    expected_names = {f"encoder.residual_mix.{index}.{field}"
                      for index in range(2) for field in ("fn", "base", "scale")}
    scalar_groups = [group for group in optimizer.param_groups
                     if expected_names.intersection(group["param_names"])]
    assert len(scalar_groups) == 1
    assert scalar_groups[0]["optimizer_name"] == "adamw"
    assert expected_names <= set(scalar_groups[0]["param_names"])
    assert scalar_groups[0]["lr"] == 1e-4
    assert all(parameter.dtype == torch.float32 for parameter in mix.parameters())
    original_scale = mix[0].scale.detach().clone()

    def step(current_model, current_optimizer):
        current_optimizer.zero_grad(set_to_none=True)
        for parameter in current_model.encoder.residual_mix.parameters():
            parameter.grad = torch.ones_like(parameter)
        current_optimizer.step()

    for _ in range(4):
        step(model, optimizer)
    # HC 参数直接保留 FP32，低精度主干的 master pair 不应接管这些系数。
    assert not torch.equal(mix[0].scale, original_scale)
    hc_parameters = {id(parameter) for parameter in mix.parameters()}
    assert all(id(parameter) not in hc_parameters for parameter, _ in optimizer._master_pairs)
    saved_model = deepcopy(model.state_dict())
    saved_optimizer = deepcopy(optimizer.state_dict())
    restored = _model(full_attention_residuals=False)
    set_parameter_dtype(restored, torch.bfloat16)
    restored.load_state_dict(saved_model)
    restored_optimizer = build_optimizer(
        restored, _config(name), learning_rate=1e-4, weight_decay=0.0,
    )
    restored_optimizer.load_state_dict(saved_optimizer)
    for _ in range(50):
        step(model, optimizer)
        step(restored, restored_optimizer)
    for parameter, restored_parameter in zip(
        mix.parameters(), restored.encoder.residual_mix.parameters(), strict=True,
    ):
        torch.testing.assert_close(parameter, restored_parameter, rtol=0, atol=0)
    for first, second in zip(
        optimizer.state_dict()["master_weights"],
        restored_optimizer.state_dict()["master_weights"], strict=True,
    ):
        torch.testing.assert_close(first, second, rtol=0, atol=0)
