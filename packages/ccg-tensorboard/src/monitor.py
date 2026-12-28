"""记录行为克隆训练的模型诊断。"""

from __future__ import annotations

import json
import logging
import math
import warnings
from collections.abc import Mapping
from contextlib import nullcontext
from dataclasses import asdict, is_dataclass

from ccg_kernels.pytorch.backend import nn, torch

from .labels import tensorboard_tag
from .writer import write_scalar_metrics

logger = logging.getLogger(__name__)


def _serializable(value):
    if is_dataclass(value) and not isinstance(value, type):
        return asdict(value)
    return value


def _hparams(value, prefix="") -> dict[str, object]:
    """HParams 只接受扁平标量；配置序列保存为可读 JSON。"""
    value = _serializable(value)
    if isinstance(value, Mapping):
        result = {}
        for name, item in value.items():
            result.update(_hparams(item, f"{prefix}/{name}".strip("/")))
        return result
    if value is None:
        value = "null"
    elif isinstance(value, float) and not math.isfinite(value):
        value = str(value)
    elif not isinstance(value, (str, bool, int, float)):
        value = json.dumps(value, ensure_ascii=False, default=str)
    return {prefix: value} if prefix else {}


def _metadata_cell(value) -> str:
    return str(value).replace("\t", " ").replace("\r", " ").replace("\n", " ")


def _benchmark_category_metric(category_id: str) -> str:
    return f"categories/{category_id}/ppcd"


class _GraphModel(nn.Module):
    """用张量位置参数和单张量输出适配 TensorBoard 的 JIT tracer。"""

    def __init__(self, model, keys, metadata):
        super().__init__()
        self.model = model
        self.keys = keys
        self.metadata = metadata

    def forward(self, *values):
        return self.model({**self.metadata, **dict(zip(self.keys, values))})["logits"]


class TensorBoardMonitor:
    """有界、确定性的诊断采样，禁用时不额外前向或读取设备标量。"""

    def __init__(
        self, writer, config, *, model, vocab=None, metadata=None, initial_step=0,
        benchmark_categories: tuple[str, ...] = (),
    ):
        self.writer = writer
        self.config = config
        self.model = model
        self.vocab = vocab
        self.enabled = writer is not None and config.enabled
        self._graph_attempted = False
        self._finished = False
        self._epoch = 0
        self._last_embedding_step = None
        self._last_parameter_step = None
        self.action_keys = tuple(getattr(getattr(model, "data_spec", None), "action_keys", ()))
        self._run_config = {
            "model": _serializable(getattr(model, "config", {})),
            "data_spec": _serializable(getattr(model, "data_spec", {})),
            "run": dict(metadata or {}),
        }
        if not self.enabled:
            return
        if self._supports("add_text"):
            self.writer.add_text(
                tensorboard_tag("run/configuration"),
                "```json\n" + json.dumps(self._run_config, ensure_ascii=False, indent=2, default=str) + "\n```",
                initial_step,
            )
            self.writer.add_text(tensorboard_tag("run/model"), "```text\n" + str(model) + "\n```", initial_step)
            self.writer.add_text(
                tensorboard_tag("run/metric_semantics"),
                "步号表示累计优化器更新次数。训练损失和实际学习率按记录区间内的样本数加权平均。"
                "行为克隆的 GCD 和 oGCD Top-1 按真实动作分组，ogcd_wait 只计入 oGCD。"
                "启用 MTP 时，各级 Top-1 和 Top-3 按该级有效的未来动作标签统计，包含等待动作。"
                "Benchmark 各类别曲线记录每轮 PPCD，综合曲线按清单的类别权重汇总。"
                "Embedding 分别展示输入技能表和独立输出头，排除 padding 行。"
                "Graph 是首个真实编码样本的 eval 前向静态图，形状与分支只代表该样本。",
                initial_step,
            )
        if self._supports("add_custom_scalars"):
            training = self._run_config["run"].get("training", {})
            prefixes = ("train/step", "train/epoch")
            panels = {
                "损失": [f"{prefix}/loss" for prefix in prefixes],
                "准确率": [f"{prefix}/{name}" for prefix in prefixes for name in ("top1_accuracy", "top3_accuracy")],
                "学习率": ["train/step/learning_rate"],
            }
            for name in ("gcd_top1_accuracy", "ogcd_top1_accuracy"):
                panels[tensorboard_tag(name)] = [f"{prefix}/{name}" for prefix in prefixes]
            mtp = training.get("mtp", {})
            if mtp.get("enabled"):
                for level in range(1, mtp["depth"] + 1):
                    panels[f"MTP第{level}级准确率"] = [
                        f"{prefix}/mtp_{level}_top{k}_accuracy"
                        for prefix in prefixes for k in (1, 3)
                    ]
            layout = {
                "行为克隆训练": {
                    title: ["Multiline", [tensorboard_tag(tag) for tag in tags]]
                    for title, tags in panels.items()
                },
            }
            if benchmark_categories:
                layout["Benchmark"] = {
                    "综合 PPCD 和历史最佳": ["Multiline", ["benchmark/ppcd", "benchmark/best_ppcd"]],
                    "各类别 PPCD": [
                        "Multiline", [f"benchmark/{_benchmark_category_metric(category)}" for category in benchmark_categories],
                    ],
                }
            self.writer.add_custom_scalars(layout)
        self._log_embeddings(global_step=initial_step)

    def _supports(self, name):
        return self.enabled and callable(getattr(self.writer, name, None))

    def should_log_histograms(self, global_step: int) -> bool:
        return self.enabled and (global_step == 1 or global_step % self.config.histogram_every_steps == 0)

    def log_graph(self, batch) -> None:
        """仅追踪一次真实输入，完整恢复模式、随机数与运行时诊断状态。"""
        if self._graph_attempted or not self.config.graph or not self._supports("add_graph"):
            return
        self._graph_attempted = True
        inputs = {
            name: value.detach()[:1] if value.ndim else value.detach()
            for name, value in batch.items()
            if isinstance(value, torch.Tensor) and name != "label_index"
        }
        if not inputs:
            return
        metadata = {
            name: value[:1] if isinstance(value, (list, tuple)) else value
            for name, value in batch.items() if not isinstance(value, torch.Tensor)
        }
        modules = list(self.model.modules())
        training_modes = [module.training for module in modules]
        saved_debug = [
            (module, module._runtime_debug)
            for module in modules
            if hasattr(module, "_runtime_debug")
        ]
        devices = sorted({tensor.device.index for tensor in inputs.values() if tensor.is_cuda})
        parameter = next(self.model.parameters(), None)
        # FP32 参数训练可在外层使用 BF16 autocast，图追踪必须沿用计算精度。
        autocast_dtype = (
            torch.get_autocast_dtype(parameter.device.type)
            if parameter is not None and torch.is_autocast_enabled(parameter.device.type)
            else parameter.dtype if parameter is not None else None
        )
        autocast = (
            torch.autocast(device_type=parameter.device.type, dtype=autocast_dtype, cache_enabled=False)
            if parameter is not None and autocast_dtype in (torch.float16, torch.bfloat16)
            else nullcontext()
        )
        try:
            with torch.random.fork_rng(devices=devices), torch.no_grad(), autocast:
                self.model.eval()
                for module, _value in saved_debug:
                    module._runtime_debug = None
                with warnings.catch_warnings():
                    # 静态图固定真实样本的形状；shape 分支警告不代表训练路径错误。
                    warnings.simplefilter("ignore", torch.jit.TracerWarning)
                    self.writer.add_graph(_GraphModel(self.model, tuple(inputs), metadata), tuple(inputs.values()))
        except Exception as exc:
            # 可视化失败不应终止一次训练，但必须向日志和面板报告。
            logger.warning("TensorBoard 模型图写入失败：%s", exc, exc_info=True)
            if self._supports("add_text"):
                self.writer.add_text(tensorboard_tag("diagnostics/graph_error"), str(exc), 0)
        finally:
            for module, value in saved_debug:
                module._runtime_debug = value
            for module, training in zip(modules, training_modes):
                module.training = training

    def _histogram(self, tag, values, global_step):
        if not self._supports("add_histogram"):
            return
        values = torch.as_tensor(values).detach()
        if values.is_sparse:
            values = values.coalesce().values()
        values = values.reshape(-1)
        stride = max(1, math.ceil(values.numel() / self.config.max_histogram_values))
        values = values[::stride].float().cpu()
        finite = torch.isfinite(values)
        invalid = int((~finite).sum())
        if invalid and self._supports("add_scalar"):
            self.writer.add_scalar(tensorboard_tag(f"diagnostics/nonfinite_samples/{tag}"), invalid, global_step)
        values = values[finite]
        if values.numel():
            self.writer.add_histogram(tensorboard_tag(tag), values, global_step, bins=64)

    def log_gradients(self, global_step: int, grad_norm=None) -> None:
        if not self.should_log_histograms(global_step):
            return
        if grad_norm is not None and self._supports("add_scalar"):
            norm = float(torch.as_tensor(grad_norm).detach().cpu())
            if math.isfinite(norm):
                self.writer.add_scalar(tensorboard_tag("train/grad_norm"), norm, global_step)
        for name, parameter in self.model.named_parameters():
            if parameter.grad is not None:
                self._histogram(f"gradients/{name}", parameter.grad, global_step)

    def log_step(self, logits, *, global_step: int, labels=None) -> None:
        if not self.should_log_histograms(global_step):
            return
        logits = logits.detach().float()
        self._histogram("train/logits", logits, global_step)
        self._histogram("train/probabilities", logits.softmax(dim=-1), global_step)
        self._histogram("train/predicted_action", logits.argmax(dim=-1), global_step)
        if labels is not None:
            self._histogram("train/label_action", labels, global_step)
        self._log_parameters(global_step)

    def _log_parameters(self, global_step: int) -> None:
        # 区间末步和轮末可能是同一次更新，只记录一份权重分布。
        if self._last_parameter_step == global_step or not self._supports("add_histogram"):
            return
        for name, parameter in self.model.named_parameters():
            self._histogram(f"parameters/{name}", parameter, global_step)
        self._last_parameter_step = global_step

    def _log_embeddings(self, *, global_step):
        if not self._supports("add_embedding") or self._last_embedding_step == global_step:
            return
        self._last_embedding_step = global_step
        data_spec = getattr(self.model, "data_spec", None)
        encoder = getattr(self.model, "input_encoder", None)
        embedding = getattr(encoder, "skill_embed", None)
        action_rows = tuple(getattr(data_spec, "action_to_vocab_id", ()))
        is_gcd = tuple(getattr(data_spec, "action_is_gcd", ()))
        actions = {row: (key, "gcd" if gcd else "ogcd") for row, key, gcd in zip(action_rows, self.action_keys, is_gcd)}
        header = ["技能标识", "原始技能ID", "词表ID", "技能类型"]
        if embedding is not None and embedding.weight.shape[0] > 1:
            rows = range(1, embedding.weight.shape[0])
            metadata = []
            for row in rows:
                raw_id = self.vocab.reverse_lookup(row) if self.vocab is not None else ""
                key, kind = actions.get(row, (f"raw_skill_{raw_id}" if raw_id != "" else f"vocab_{row}", "input_only"))
                metadata.append([_metadata_cell(cell) for cell in (key, raw_id, row, kind)])
            self.writer.add_embedding(
                embedding.weight.detach()[1:].float().cpu(), metadata=metadata,
                metadata_header=header, tag=tensorboard_tag("embeddings/input_skills"), global_step=global_step,
            )
        output_head = getattr(self.model, "output_head", None)
        if output_head is not None and len(self.action_keys) == output_head.weight.shape[0]:
            metadata = [
                [_metadata_cell(cell) for cell in (key, self.vocab.reverse_lookup(row) if self.vocab else "", row, "gcd" if gcd else "ogcd")]
                for key, row, gcd in zip(self.action_keys, action_rows, is_gcd)
            ]
            self.writer.add_embedding(
                output_head.weight.detach().float().cpu(), metadata=metadata,
                metadata_header=header, tag=tensorboard_tag("embeddings/output_actions"), global_step=global_step,
            )

    def log_epoch(self, *, global_step: int) -> None:
        if not self.enabled:
            return
        self._epoch += 1
        self._log_parameters(global_step)
        if self._epoch % self.config.embedding_every_epochs == 0:
            self._log_embeddings(global_step=global_step)

    def log_benchmark(
        self, *, ppcd: float, best_ppcd: float, category_ppcd: Mapping[str, float], global_step: int,
    ) -> None:
        if not self.enabled:
            return
        write_scalar_metrics(
            self.writer,
            {"ppcd": ppcd, "best_ppcd": best_ppcd}
            | {_benchmark_category_metric(category): value for category, value in category_ppcd.items()},
            prefix="benchmark",
            global_step=global_step,
        )

    def finish(self, metrics: Mapping, *, global_step: int) -> None:
        """只结束一次 HParams session，沿用当前 run，避免额外生成伪 run。"""
        if self._finished or not self._supports("add_hparams"):
            return
        self._finished = True
        finite_metrics = {}
        for name, value in metrics.items():
            try:
                scalar = float(value)
            except (TypeError, ValueError, OverflowError):
                continue
            if math.isfinite(scalar):
                finite_metrics[tensorboard_tag(name)] = scalar
        if finite_metrics:
            self.writer.add_hparams(_hparams(self._run_config), finite_metrics, run_name=".", global_step=global_step)
