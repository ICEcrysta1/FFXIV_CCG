"""验证真实事件、Projector 文件及诊断采样的边界与副作用。"""

import pytest
from ccg_contracts.policy import ModelConfig
from ccg_contracts.repetition import RepetitionConfig
from ccg_contracts.skill_vocab import SkillVocab
from ccg_contracts.tensorboard import TensorBoardConfig
from ccg_fixtures.model import make_batch, make_data_spec
from ccg_kernels.pytorch.backend import torch
from ccg_kernels.pytorch.tensorboard import resolve_summary_writer
from ccg_models.model import CausalPolicyModel
from ccg_models.precision import set_parameter_dtype
from ccg_models.repetition import prepare_repetition_penalty
from ccg_tensorboard.monitor import TensorBoardMonitor
from ccg_tensorboard.writer import write_scalar_metrics
from google.protobuf import text_format
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from tensorboard.plugins.custom_scalar.layout_pb2 import Layout
from tensorboard.plugins.projector.projector_config_pb2 import ProjectorConfig

SummaryWriter = resolve_summary_writer()


def _model(n_layers=1):
    spec = make_data_spec(action_to_vocab_id=(2, 1), action_is_gcd=(True, False))
    return CausalPolicyModel(
        spec, ModelConfig(d_model=8, n_layers=n_layers, n_heads=2, num_kv_heads=1,
                          ff_dim=16, dropout=0.1), vocab_size=4,
    )


def test_real_event_files_activate_supported_panels_and_projector(tmp_path):
    model = _model()
    vocab = SkillVocab.from_entries([(101, 1), (102, 2), (103, 3)])
    writer = SummaryWriter(str(tmp_path))
    monitor = TensorBoardMonitor(
        writer, TensorBoardConfig(enabled=True, histogram_every_steps=2), model=model,
        vocab=vocab, metadata={"training": {"seed": 42}},
    )
    batch = make_batch(model.data_spec, batch_size=2)
    rng = torch.get_rng_state().clone()
    monitor.log_graph(batch)
    torch.testing.assert_close(torch.get_rng_state(), rng)
    assert model.training
    logits = model(batch)["logits"]
    logits.sum().backward()
    monitor.log_gradients(1, grad_norm=torch.tensor(0.3))
    monitor.log_step(logits, global_step=1, labels=batch["label_index"])
    monitor.log_epoch(global_step=2)
    monitor.finish({"train/epoch/top1_accuracy": 2 / 3}, global_step=2)
    monitor.finish({"train/epoch/top1_accuracy": 0}, global_step=3)
    writer.close()
    events = EventAccumulator(str(tmp_path)).Reload()
    tags = events.Tags()
    assert tags["graph"] is True
    assert "参数/输出动作头/权重（output_head.weight）" in tags["histograms"]
    assert "梯度/输出动作头/权重（output_head.weight）" in tags["distributions"]
    assert "运行信息/配置/text_summary" in tags["tensors"]
    assert "custom_scalars__config__" in tags["tensors"]
    assert len(events.Scalars("训练/每轮/Top-1准确率")) == 1
    assert events.Scalars("训练/每轮/Top-1准确率")[0].step == 2
    plugin_tags = {tag for tag, metadata in events.summary_metadata.items() if metadata.plugin_data.plugin_name == "hparams"}
    assert "_hparams_/experiment" in plugin_tags
    assert "_hparams_/session_start_info" in plugin_tags
    assert "_hparams_/session_end_info" in plugin_tags
    projector = text_format.Parse(
        (tmp_path / "projector_config.pbtxt").read_text(encoding="utf-8"), ProjectorConfig(),
    )
    names = {embedding.tensor_name for embedding in projector.embeddings}
    assert "嵌入向量/输入技能表:00000" in names
    assert "嵌入向量/输出动作头:00002" in names
    metadata_files = list(tmp_path.rglob("metadata.tsv"))
    assert len(metadata_files) == 4
    input_metadata = next(path for path in metadata_files if "输入技能表" in str(path) and "00000" in str(path)).read_text(encoding="utf-8").splitlines()
    assert input_metadata[0] == "技能标识\t原始技能ID\t词表ID\t技能类型"
    assert input_metadata[1:] == ["second\t101\t1\togcd", "first\t102\t2\tgcd", "raw_skill_103\t103\t3\tinput_only"]
    output_metadata = next(path for path in metadata_files if "输出动作头" in str(path) and "00000" in str(path)).read_text(encoding="utf-8").splitlines()
    assert output_metadata[1:] == ["first\t102\t2\tgcd", "second\t101\t1\togcd"]
    assert all(path.name.isdigit() for path in tmp_path.iterdir() if path.is_dir())


def test_histograms_are_bounded_finite_and_deterministic():
    class Writer:
        def __init__(self):
            self.values = []

        def add_histogram(self, tag, values, step, **kwargs):
            self.values.append((tag, values.clone(), step))

    writer = Writer()
    model = _model()
    monitor = TensorBoardMonitor(writer, TensorBoardConfig(enabled=True, max_histogram_values=4), model=model)
    rng = torch.get_rng_state().clone()
    logits = torch.tensor([[0., 1., float("inf"), 3., float("nan"), 5., 6., 7., 8.]])
    monitor.log_step(logits, global_step=1)
    assert writer.values[0][0] == "训练/动作原始得分"
    assert writer.values[0][1].numel() <= 4
    assert torch.isfinite(writer.values[0][1]).all()
    torch.testing.assert_close(writer.values[0][1], torch.tensor([0., 3., 6.]))
    torch.testing.assert_close(torch.get_rng_state(), rng)


def test_disabled_monitor_does_not_forward_or_touch_writer():
    class Writer:
        def __getattr__(self, name):
            pytest.fail(f"disabled monitor touched writer.{name}")

    model = _model()
    monitor = TensorBoardMonitor(Writer(), TensorBoardConfig(), model=model)
    model.forward = lambda *_: pytest.fail("disabled monitor performed forward")
    monitor.log_graph({})
    monitor.log_step(torch.zeros(1, 2), global_step=1)
    monitor.log_gradients(1)
    monitor.log_epoch(global_step=1)
    monitor.log_benchmark(ppcd=1.0, best_ppcd=2.0, category_ppcd={"dummy": 1.0}, global_step=1)
    monitor.finish({"loss": 1}, global_step=1)


def test_resumed_embedding_uses_actual_step_and_skips_unchanged_step(tmp_path):
    model = _model()
    with SummaryWriter(str(tmp_path)) as writer:
        monitor = TensorBoardMonitor(writer, TensorBoardConfig(enabled=True), model=model, initial_step=137)
        monitor.log_epoch(global_step=137)
    projector = text_format.Parse(
        (tmp_path / "projector_config.pbtxt").read_text(encoding="utf-8"), ProjectorConfig(),
    )
    names = {embedding.tensor_name for embedding in projector.embeddings}
    assert "嵌入向量/输入技能表:00137" in names
    assert all("00000" not in name for name in names)
    assert len(list(tmp_path.rglob("metadata.tsv"))) == 2


@pytest.mark.parametrize("n_layers", [1, 3])
def test_layer_labels_follow_actual_model_and_keep_unique_parameter_paths(tmp_path, n_layers):
    model = _model(n_layers=n_layers)
    with SummaryWriter(str(tmp_path)) as writer:
        monitor = TensorBoardMonitor(writer, TensorBoardConfig(enabled=True), model=model)
        for parameter in model.parameters():
            parameter.grad = torch.ones_like(parameter)
        monitor.log_gradients(1)
        monitor.log_epoch(global_step=1)
    tags = EventAccumulator(str(tmp_path)).Reload().Tags()
    gradients = tags["histograms"]
    assert len(gradients) == 2 * len(list(model.named_parameters()))
    for index in range(n_layers):
        name = f"encoder.layers.{index}.self_attn.q_proj.weight"
        suffix = f"编码器第{index + 1}层/自注意力/查询投影Q/权重（{name}）"
        assert f"梯度/{suffix}" in gradients
        assert f"参数/{suffix}" in gradients
    assert not any(f"编码器第{n_layers + 1}层/" in tag for tag in gradients)


@pytest.mark.parametrize("mtp_depth", [0, 3])
def test_custom_scalar_layout_references_real_chinese_events(tmp_path, mtp_depth):
    groups = {
        "train/step": {"loss": 1., "top1_accuracy": 0.5, "top3_accuracy": 1., "learning_rate": 0.01},
        "train/epoch": {"loss": 1., "top1_accuracy": 0.5, "top3_accuracy": 1.},
    }
    metadata = {"training": {"mtp": {"enabled": bool(mtp_depth), "depth": mtp_depth or 2}}}
    for metrics in groups.values():
        metrics.update(gcd_top1_accuracy=0.7, ogcd_top1_accuracy=0.5)
        for level in range(1, mtp_depth + 1):
            metrics[f"mtp_{level}_top1_accuracy"] = 0.5
            metrics[f"mtp_{level}_top3_accuracy"] = 0.8
    with SummaryWriter(str(tmp_path)) as writer:
        monitor = TensorBoardMonitor(
            writer, TensorBoardConfig(enabled=True), model=_model(), metadata=metadata,
            benchmark_categories=("dummy", "movement"),
        )
        for prefix, metrics in groups.items():
            write_scalar_metrics(writer, metrics, prefix=prefix, global_step=17)
        monitor.log_benchmark(
            ppcd=527.5, best_ppcd=530.0, category_ppcd={"dummy": 540.0, "movement": 515.0}, global_step=17,
        )
    events = EventAccumulator(str(tmp_path)).Reload()
    layout = Layout.FromString(events.Tensors("custom_scalars__config__")[0].tensor_proto.string_val[0])
    assert layout.category[0].title == "行为克隆训练"
    titles = {chart.title for chart in layout.category[0].chart}
    assert titles >= {"损失", "学习率", "GCD Top-1准确率", "oGCD Top-1准确率"}
    assert {title for title in titles if title.startswith("MTP")} == {
        f"MTP第{level}级准确率" for level in range(1, mtp_depth + 1)
    }
    benchmark = layout.category[1]
    assert benchmark.title == "Benchmark"
    assert [list(chart.multiline.tag) for chart in benchmark.chart] == [
        ["benchmark/ppcd", "benchmark/best_ppcd"],
        ["benchmark/categories/dummy/ppcd", "benchmark/categories/movement/ppcd"],
    ]
    assert [events.Scalars(tag)[0].value for chart in benchmark.chart for tag in chart.multiline.tag] == [
        527.5, 530.0, 540.0, 515.0,
    ]
    for category in layout.category:
        for chart in category.chart:
            if chart.title.startswith("MTP"):
                assert len(chart.multiline.tag) == 4
            for tag in chart.multiline.tag:
                assert tag in events.Tags()["scalars"]
                assert events.Scalars(tag)[0].step == 17


def test_nonfinite_histogram_diagnostics_use_the_same_chinese_source_label():
    class Writer:
        def __init__(self):
            self.scalars = {}
            self.histograms = {}

        def add_scalar(self, tag, value, step):
            self.scalars[tag] = value

        def add_histogram(self, tag, values, step, **kwargs):
            self.histograms[tag] = values

    writer = Writer()
    monitor = TensorBoardMonitor(writer, TensorBoardConfig(enabled=True), model=_model())
    monitor.log_step(torch.tensor([[1., float("inf")]]), global_step=1)
    assert writer.scalars["诊断/非有限值采样数/训练/动作原始得分"] == 1
    torch.testing.assert_close(writer.histograms["训练/动作原始得分"], torch.tensor([1.]))


def test_parameter_histograms_are_written_once_when_interval_and_epoch_end_together():
    class Writer:
        def __init__(self):
            self.writes = []

        def add_histogram(self, tag, _values, step, **_kwargs):
            self.writes.append((tag, step))

    writer = Writer()
    monitor = TensorBoardMonitor(
        writer, TensorBoardConfig(enabled=True, histogram_every_steps=2), model=_model(),
    )
    monitor.log_step(torch.zeros(1, 2), global_step=2)
    monitor.log_epoch(global_step=2)
    monitor.log_epoch(global_step=3)

    assert writer.writes.count(("参数/输出动作头/权重（output_head.weight）", 2)) == 1
    assert writer.writes.count(("参数/输出动作头/权重（output_head.weight）", 3)) == 1


@pytest.mark.parametrize(
    ("device", "dtype"),
    [("cpu", torch.float32), ("cuda", torch.bfloat16), ("cuda", torch.float32)],
)
def test_real_graph_preserves_repetition_rng_and_runtime_state(
    tmp_path, monkeypatch, device, dtype,
):
    """图包含重复惩罚，且 GQA、低精度追踪不改变正式训练的运行时状态。"""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("需要 CUDA 验证训练使用的 BF16 图追踪")

    spec = make_data_spec()
    repetition = RepetitionConfig(mode="blacklist", skills=("first",), penalty=2.5)
    model = CausalPolicyModel(
        spec,
        ModelConfig(
            d_model=16, n_layers=2, n_heads=4, num_kv_heads=2, ff_dim=24,
            dropout=0.2, transformer_activation="swiglu",
        ),
        vocab_size=3,
        repetition=repetition,
    ).to(device=device)
    set_parameter_dtype(model, dtype)
    model.enable_activation_checkpoint_ffn()
    model.enable_activation_checkpoint_attention(block=True)
    batch = prepare_repetition_penalty(make_batch(spec), repetition)
    batch = {
        key: value.to(device=device) if isinstance(value, torch.Tensor) else value
        for key, value in batch.items()
    }
    model.eval()
    with torch.no_grad(), torch.autocast(
        device_type=device, dtype=torch.bfloat16, enabled=device == "cuda", cache_enabled=False,
    ):
        expected_logits = model(batch)["logits"].detach().clone()
        unpenalized = model({**batch, "repetition_penalty_mask": torch.zeros_like(batch["repetition_penalty_mask"])})["logits"]
    torch.testing.assert_close(
        unpenalized[:, 0] - expected_logits[:, 0],
        torch.full_like(expected_logits[:, 0], repetition.penalty),
    )

    model.train()
    # 混合子模块模式和诊断哨兵可以发现 train()/eval() 的隐式副作用。
    model.encoder.layers[0].dropout1.eval()
    debug_sentinel = object()
    model.set_runtime_debug(debug_sentinel)
    modules = tuple(model.modules())
    modes = tuple(module.training for module in modules)
    debug_states = tuple(
        (module, module._runtime_debug)
        for module in modules if hasattr(module, "_runtime_debug")
    )
    parameters = {name: value.detach().clone() for name, value in model.state_dict().items()}
    cpu_rng = torch.random.get_rng_state().clone()
    cuda_rng = torch.cuda.get_rng_state().clone() if device == "cuda" else None

    config = TensorBoardConfig(enabled=True)
    SummaryWriter = resolve_summary_writer()
    with SummaryWriter(str(tmp_path)) as writer:
        monitor = TensorBoardMonitor(writer, config, model=model)
        actual_add_graph = writer.add_graph
        captured_logits = []

        def capture_graph(graph_model, inputs, *args, **kwargs):
            with torch.no_grad():
                captured_logits.append(graph_model(*inputs).detach().clone())
            return actual_add_graph(graph_model, inputs, *args, **kwargs)

        monkeypatch.setattr(writer, "add_graph", capture_graph)
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda"):
            monitor.log_graph(batch)
            monitor.log_graph(batch)

    assert len(captured_logits) == 1
    torch.testing.assert_close(captured_logits[0], expected_logits)
    accumulator = EventAccumulator(str(tmp_path)).Reload()
    assert accumulator.Tags()["graph"]
    assert len(accumulator.Graph().node) > 100
    assert torch.equal(cpu_rng, torch.random.get_rng_state())
    if cuda_rng is not None:
        assert torch.equal(cuda_rng, torch.cuda.get_rng_state())
    assert tuple(module.training for module in modules) == modes
    assert all(module._runtime_debug is original for module, original in debug_states)
    assert all(torch.equal(value, model.state_dict()[name]) for name, value in parameters.items())
