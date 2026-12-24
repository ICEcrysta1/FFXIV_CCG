"""与职业无关、使用独立动作输出头的因果策略模型。"""

from __future__ import annotations

from contextlib import nullcontext

from ccg_contracts.data_spec import DataSpec
from ccg_contracts.policy import ModelConfig
from ccg_contracts.repetition import RepetitionConfig
from ccg_kernels.attnres.attention_residual import FullAttentionResidual
from ccg_kernels.causal.encoder import run_causal_encoder
from ccg_kernels.causal.trace import ModelTrace, trace_encoder
from ccg_kernels.kv_cache.prefix import TransformerKVCache, encode_with_kv_cache
from ccg_kernels.mhc.residual_mix import HyperConnections
from ccg_kernels.mtp.prediction import MultiTokenPrediction
from ccg_kernels.preln.transformer import TraceableTransformerEncoderLayer
from ccg_kernels.pytorch.backend import nn, torch
from ccg_kernels.rope.position_encoding import RotaryPositionEncoding
from ccg_kernels.sampling.logits import softcap, topk_hits

from .input_encoder import CausalInputEncoder
from .repetition import apply_repetition_penalty


class CausalPolicyModel(nn.Module):
    """从最新状态预测固定动作词表，输出头与输入技能 embedding 独立训练。"""

    def __init__(
        self,
        data_spec: DataSpec,
        config: ModelConfig,
        vocab_size: int,
        repetition: RepetitionConfig | None = None,
    ):
        super().__init__()
        self.data_spec = data_spec
        self.config = config
        self.repetition = repetition or RepetitionConfig()
        self.input_encoder = CausalInputEncoder(data_spec, config, vocab_size)
        if any(index >= vocab_size for index in data_spec.action_to_vocab_id):
            raise ValueError("output actions must map to registered non-padding embedding rows")
        self.register_buffer(
            "action_to_vocab_id",
            torch.tensor(data_spec.action_to_vocab_id, dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "action_groups",
            torch.tensor([(gcd, not gcd) for gcd in data_spec.action_is_gcd]),
            persistent=False,
        )
        # PreNorm 支路与最终输出统一使用无参数 RMSNorm，不对残差流施加幅度上限。
        self.encoder = nn.TransformerEncoder(
            TraceableTransformerEncoderLayer.from_config(config),
            config.n_layers,
            norm=nn.RMSNorm(config.d_model, eps=1e-5, elementwise_affine=False),
        )
        # 位置编码属于 attention 执行边界；输入编码器只提供逻辑 position_ids。
        self.encoder.rotary_position_encoding = RotaryPositionEncoding(
            config.d_model // config.n_heads,
            theta=config.rope_theta,
        )
        if config.full_attention_residuals:
            # attention 与 FFN 各占一个深度步，最后再用一个 query 聚合输出。
            self.encoder.attention_residual = FullAttentionResidual(
                d_model=config.d_model,
                num_queries=2 * config.n_layers + 1,
            )
        else:
            # 每个 attention/FFN 子层独立生成四路残差系数，不与 Full AttnRes 叠加。
            self.encoder.residual_mix = nn.ModuleList(
                HyperConnections(
                    config.d_model, hc_mult=config.hc_mult,
                    hc_sinkhorn_iters=config.hc_sinkhorn_iters, hc_eps=config.hc_eps,
                )
                for _ in range(2 * config.n_layers)
            )
        self._init_weights()
        initial_weight = self.input_encoder.skill_embed.weight[self.action_to_vocab_id]
        # 复制输入动作行作为独立权重；跳过随后会被覆盖的默认随机初始化。
        self.output_head = nn.utils.skip_init(
            nn.Linear, initial_weight.shape[1], initial_weight.shape[0], bias=False,
            device=initial_weight.device, dtype=initial_weight.dtype,
        )
        with torch.no_grad():
            self.output_head.weight.copy_(initial_weight)
        self._kv_cache_enabled = False
        self._kv_cache: TransformerKVCache | None = None
        self._runtime_debug = None
        self._training_graph = None
        self.mtp: MultiTokenPrediction | None = None

    def _init_weights(self) -> None:
        for name, parameter in self.named_parameters():
            if parameter.dim() > 1 and name != "input_encoder.state_reset_proj.weight":
                nn.init.xavier_uniform_(parameter)
        attention_residual = getattr(self.encoder, "attention_residual", None)
        if attention_residual is not None:
            attention_residual.reset_parameters()
        for residual_mix in getattr(self.encoder, "residual_mix", ()):
            residual_mix.reset_parameters()

    def train(self, mode: bool = True):
        """切换训练模式时清空推理缓存，避免缓存进入反向传播路径。"""
        result = super().train(mode)
        if mode:
            self.reset_kv_cache()
        return result

    def enable_kv_cache(self, enabled: bool = True) -> None:
        """开启或关闭模型内部的推理 KV-Cache。"""
        self._kv_cache_enabled = bool(enabled)
        self.reset_kv_cache()

    def reset_kv_cache(self) -> None:
        """清空当前战斗的运行时缓存。"""
        self._kv_cache = None

    def enable_activation_checkpoint_ffn(self, enabled: bool = True) -> None:
        """开启或关闭训练时的 FFN activation checkpoint。"""
        for layer in self.encoder.layers:
            layer.set_activation_checkpoint_ffn(enabled)

    def enable_activation_checkpoint_attention(
        self,
        enabled: bool = True,
        *,
        block: bool = False,
    ) -> None:
        """开启或关闭训练时的 Attention activation checkpoint。

        ``block=True`` 时整块 attention（norm、Q/K/V 投影、SDPA、merge、out_proj）
        一起重算：反向多算一遍投影，但省下投影与 attention 输出的全部中间激活。
        """
        for layer in self.encoder.layers:
            layer.set_activation_checkpoint_attention(enabled)
            layer.set_activation_checkpoint_attention_block(block and enabled)

    def set_runtime_debug(self, recorder=None) -> None:
        """接入可选的训练运行时调试记录器。"""
        self._runtime_debug = recorder
        for index, layer in enumerate(self.encoder.layers):
            layer.set_runtime_debug(recorder, layer_index=index)

    def _debug_stage(self, name: str):
        if self._runtime_debug is None:
            return nullcontext()
        return self._runtime_debug.stage(name)

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """执行前向传播；没有 label 时只返回 logits。"""
        with self._debug_stage("input_encoder"):
            packed = (
                self._training_graph is not None and self.training and torch.is_grad_enabled()
                and batch["history_mask"].is_cuda and torch.is_autocast_enabled("cuda")
                and not torch.jit.is_tracing() and not torch.onnx.is_in_onnx_export()
            )
            encoded = self.input_encoder(batch, packed=True) if packed else self.input_encoder(batch)
            if "decision_rows" in batch:
                encoded["decision_rows"] = batch["decision_rows"]
                encoded["decision_offsets"] = batch["decision_offsets"]
        mtp = self.mtp if self.training or "mtp_targets" in batch else None
        with self._debug_stage("encoder"):
            if self.training or mtp is not None or "decision_rows" in batch or not self._kv_cache_enabled:
                result = run_causal_encoder(
                    self.encoder, encoded, current_only=True, training_graph=self._training_graph,
                    return_prefix=mtp is not None,
                )
                current_hidden = result.hidden
            else:
                with torch.no_grad():
                    hidden, self._kv_cache = encode_with_kv_cache(
                        self.encoder,
                        encoded,
                        self._kv_cache,
                    )
                current_hidden = hidden[:, 0, :]
        with self._debug_stage("lm_head"):
            logits = self._score_current_hidden(current_hidden, batch)
        output: dict[str, torch.Tensor] = {"logits": logits}

        if "label_index" not in batch:
            return output

        label_index = batch["label_index"]
        if mtp is not None:
            # 预测 t+1 时只给 t，后续各级依次右移。缺失的前一动作映射到 padding。
            teachers = torch.cat((label_index[:, None], batch["mtp_targets"][:, :-1]), dim=1)
            ids = self.action_to_vocab_id[teachers.clamp_min(0)].masked_fill(teachers < 0, 0)
            future = mtp(
                current_hidden, self.input_encoder.skill_embed(ids), result.prefix,
                self.encoder.rotary_position_encoding,
                rows=batch.get("decision_rows"), columns=batch.get("decision_columns"),
                offsets=batch.get("decision_offsets"), width=batch.get("_decision_width", 1),
            )
            output["mtp_logits"] = self.compute_action_logits(future)
        top1, top3 = topk_hits(logits, label_index)
        output["top1_accuracy"] = top1.float().mean()
        output["top3_accuracy"] = top3.float().mean()
        groups = self.action_groups[label_index]
        output["action_top1_counts"] = torch.stack((groups & top1[:, None], groups), dim=-1).sum(dim=0)
        return output

    @torch.no_grad()
    def predict(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        output = self.forward(batch)
        return output["logits"].argmax(dim=-1), output["logits"]

    @torch.no_grad()
    def trace(self, batch: dict[str, torch.Tensor], *, collect_attention: bool = True) -> ModelTrace:
        """返回逐层隐藏状态，按需收集各注意力头的权重和可视化掩码。"""
        encoded = self.input_encoder(batch)
        return trace_encoder(self.encoder, encoded, collect_attention=collect_attention)

    @torch.no_grad()
    def encode_with_attention(
        self,
        batch: dict[str, torch.Tensor],
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor, list[torch.Tensor]]:
        """返回编码结果、最终 hidden 和逐 head attention。"""
        trace = self.trace(batch)
        return trace.encoded, trace.hidden, list(trace.attentions)

    def score_hidden(
        self,
        encoded: dict[str, torch.Tensor],
        hidden: torch.Tensor,
        batch: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """从最新状态 hidden 计算固定动作词表 logits。"""
        return self._score_current_hidden(hidden[:, encoded["current_state_position"], :], batch)

    def compute_action_logits(self, current_hidden: torch.Tensor) -> torch.Tensor:
        """训练、回放和 ONNX 共用独立动作头与 FP32 softcap，不含宿主后处理。"""
        return softcap(self.output_head(current_hidden), self.config.logit_softcap)

    def _score_current_hidden(self, current_hidden, batch):
        """先执行输出头与 softcap，再执行一次既有重复惩罚。"""
        logits = self.compute_action_logits(current_hidden)
        return apply_repetition_penalty(logits, batch, self.repetition)
