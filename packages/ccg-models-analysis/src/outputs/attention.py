"""完整因果上下文的逐层与逐 head 注意力矩阵。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from ccg_kernels.pytorch.backend import torch
from ccg_models.input_encoder import ROLE_SCENE
from matplotlib import colormaps
from matplotlib.colors import LogNorm

from ..context import AnalysisContext, select_analysis_samples
from ..plotting import (
    ATTENTION_CMAP_NAME,
    HEATMAP_CELL_SIZE,
    create_grid_figure,
    hide_empty_tiles,
    save_figure,
)


def plot_standard_attention_outputs(
    context: AnalysisContext,
    *,
    steps: int = 28,
) -> tuple[Path, Path]:
    """绘制完整 attention 矩阵，保留 query/key、mask 和 head 维度。"""
    if steps <= 0:
        raise ValueError("attention steps must be positive")
    if not context.dataset:
        raise ValueError("dataset is empty, cannot plot standard attention")

    samples = select_analysis_samples(context.dataset, steps)
    # 选择上下文最长的样本，避免短样本把 history 的结构性区域截掉。
    representative = max(samples, key=_sample_token_count)
    batch = context.encode_batch(representative)
    with torch.no_grad(), context.autocast():
        trace = context.model.trace(batch)

    if not trace.attentions:
        raise ValueError("model trace did not return attention weights")
    attention_arrays = tuple(attention[0].float().cpu().numpy() for attention in trace.attentions)
    blocked = trace.encoded["attention_mask"].cpu().numpy()
    role_ids = trace.encoded["role_ids"][0].cpu().numpy()
    valid_positions = np.flatnonzero(~trace.encoded["padding_mask"][0].cpu().numpy())
    if valid_positions.size != role_ids.size:
        # 失效场景与 padding 同时从 query 和 key 维度裁去。
        attention_arrays = tuple(
            attention[:, valid_positions[:, None], valid_positions]
            for attention in attention_arrays
        )
        blocked = blocked[np.ix_(valid_positions, valid_positions)]
        role_ids = role_ids[valid_positions]
    del batch, trace
    if context.device.type == "cuda":
        torch.cuda.empty_cache()

    matrix_path = context.output_dir / "08_attention_matrix_by_layer.png"
    heads_path = context.output_dir / "09_attention_matrix_last_layer_heads.png"
    _plot_attention_grid(
        tuple(attention.mean(axis=0) for attention in attention_arrays),
        tuple(f"Layer {index + 1} · head mean" for index in range(len(attention_arrays))),
        blocked, role_ids, matrix_path,
        title="Attention by layer",
    )
    heads = tuple(attention_arrays[-1])
    _plot_attention_grid(
        heads,
        tuple(f"Last layer · head {index + 1}" for index in range(len(heads))),
        blocked, role_ids, heads_path,
        title="Attention heads in the last layer",
    )
    return matrix_path, heads_path


def _sample_token_count(sample: dict[str, object]) -> int:
    """按单场尚未补齐的输入宽度估算代表样本的上下文大小。"""
    return (1 + sample["scene_mask"].shape[1] + 2 * sample["history_mask"].shape[1]
            + sample["history_dead_mask"].shape[1])


def _context_spans(role_ids: np.ndarray) -> list[tuple[int, int, str]]:
    """按场景、交错历史、当前状态分区，不按每次 state/skill 切换分区。"""
    if role_ids.size == 0:
        return []
    spans: list[tuple[int, int, str]] = []
    non_scene = np.flatnonzero(role_ids != ROLE_SCENE)
    scene_end = int(non_scene[0]) if non_scene.size else role_ids.size
    if scene_end:
        spans.append((0, scene_end, f"scene\n{scene_end} tokens"))
    if scene_end < role_ids.size:
        history_end = role_ids.size - 1
        if scene_end < history_end:
            history_count = history_end - scene_end
            spans.append((scene_end, history_end, f"history: state / skill\n{history_count} tokens"))
        spans.append((history_end, role_ids.size, "current\nstate"))
    return spans


def _draw_attention_structure(ax, role_ids: np.ndarray) -> None:
    """仅标出大区段边界和因果对角线，避免交错历史形成密集网格。"""
    spans = _context_spans(role_ids)
    ax.grid(False, which="both")
    centers = []
    labels = []
    for start, end, label in spans:
        centers.append((start + end - 1) / 2.0)
        labels.append(label)
        if end < role_ids.size:
            boundary = end - 0.5
            ax.axvline(boundary, color="white", linewidth=0.6, alpha=0.5)
            ax.axhline(boundary, color="white", linewidth=0.6, alpha=0.5)
    if centers:
        ax.set_xticks(centers, labels, fontsize=8)
        ax.set_yticks(centers, labels, fontsize=8)
    # 对角线标出 query 与 key 的同位关系，实际屏蔽区由 mask 决定。
    diagonal_end = max(role_ids.size - 0.5, 0.5)
    ax.plot(
        [-0.5, diagonal_end],
        [-0.5, diagonal_end],
        linestyle="--",
        color="white",
        linewidth=0.8,
        alpha=0.75,
    )


def _plot_attention_grid(
    matrices: tuple[np.ndarray, ...],
    panel_titles: tuple[str, ...],
    blocked: np.ndarray,
    role_ids: np.ndarray,
    path: Path,
    *,
    title: str,
) -> None:
    color_norm = LogNorm(vmin=1e-5, vmax=1.0, clip=True)
    cmap = colormaps[ATTENTION_CMAP_NAME].with_extremes(bad="#d0d0d0")
    fig, axes = create_grid_figure(len(matrices), cell_size=HEATMAP_CELL_SIZE)
    for index, (matrix, panel_title) in enumerate(zip(matrices, panel_titles, strict=True)):
        ax = axes.flat[index]
        display = np.ma.masked_where(blocked, matrix)
        ax.imshow(display, cmap=cmap, norm=color_norm, origin="upper", interpolation="nearest", aspect="equal")
        _draw_attention_structure(ax, role_ids)
        ax.set_title(panel_title)
        ax.set_xlabel("Key tokens (valid sequence order)")
        ax.set_ylabel("Query tokens (valid sequence order)")
    hide_empty_tiles(axes, len(matrices))
    fig.suptitle(f"{title} — valid tokens only\nGray = blocked by mask")
    fig.colorbar(
        axes.flat[0].images[0],
        ax=list(axes.flat),
        ticks=np.geomspace(color_norm.vmin, color_norm.vmax, num=6),
        label="Attention probability (log scale)",
        shrink=0.82,
    )
    save_figure(fig, path)
