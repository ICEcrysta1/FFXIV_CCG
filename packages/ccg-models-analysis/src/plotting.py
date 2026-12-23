"""分析图表的配色、布局和文件输出。"""

from __future__ import annotations

from pathlib import Path

import matplotlib

# 后端必须在导入 pyplot 之前固定，保证无显示环境下也能出图。
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from common.policy.model.layers.input_encoder import (
    ROLE_DEAD,
    ROLE_SCENE,
    ROLE_SKILL,
    ROLE_STATE,
)

from .token_metadata import ROLE_CURRENT_STATE

ROLE_NAMES = {
    ROLE_SCENE: "scene",
    ROLE_STATE: "history state",
    ROLE_SKILL: "skill",
    ROLE_DEAD: "dead",
    ROLE_CURRENT_STATE: "current state",
}

# 模型分析统一使用 attention 图的黑色到白金色阶；有明确正负语义的图仍保留专用发散色阶。
ATTENTION_CMAP_NAME = "magma"
ROLE_COLORS = {
    role: matplotlib.colors.to_hex(color)
    for role, color in zip(
        ROLE_NAMES,
        plt.get_cmap(ATTENTION_CMAP_NAME)(np.linspace(0.15, 0.85, len(ROLE_NAMES))),
    )
}


def configure_matplotlib() -> None:
    """统一科研图表的字体、网格和负号显示。"""
    plt.rcParams.update(
        {
            "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "figure.dpi": 120,
            "savefig.dpi": 180,
            "axes.grid": True,
            "grid.alpha": 0.25,
        }
    )


# ---------------------------------------------------------------------------
# 统一图表布局：所有输出模块共用同一列数规则、尺寸推导与收尾方式。
# ---------------------------------------------------------------------------

# 子图基准尺寸 (宽, 高)，单位英寸；figure 尺寸由网格行列数乘以该基准得到。
GRID_CELL_SIZE = (5.6, 4.6)
# 热图子图基准尺寸：内容为方阵，宽度收紧接近方形避免 imshow 被横向拉伸。
HEATMAP_CELL_SIZE = (4.8, 4.6)
SUPTITLE_FONTSIZE = 16
SAVE_PAD_INCHES = 0.2


def grid_shape(tile_count: int) -> tuple[int, int]:
    """按近正方形规则返回 (rows, columns)。

    先最小化 |行数 - 列数|，同一差异下取更少列，因此网格偏竖向而非横向铺开：
    12 -> (4, 3)、16 -> (4, 4)、19 -> (5, 4)、3 -> (2, 2)、8 -> (3, 3)。
    """
    if tile_count <= 0:
        raise ValueError(f"grid tile count must be positive, got {tile_count}")

    best_rows, best_columns, best_score = tile_count, 1, None
    for columns in range(1, tile_count + 1):
        rows = -(-tile_count // columns)
        score = (abs(rows - columns), columns)
        if best_score is None or score < best_score:
            best_rows, best_columns, best_score = rows, columns, score
    return best_rows, best_columns


def create_grid_figure(
    tile_count: int,
    *,
    cell_size: tuple[float, float] = GRID_CELL_SIZE,
    **subplot_kwargs: object,
) -> tuple[Figure, np.ndarray]:
    """创建统一网格 figure；返回的 axes 恒为二维数组，形状与 grid_shape 一致。"""
    rows, columns = grid_shape(tile_count)
    return plt.subplots(
        rows,
        columns,
        figsize=(columns * cell_size[0], rows * cell_size[1]),
        squeeze=False,
        constrained_layout=True,
        subplot_kw=subplot_kwargs or None,
    )


def create_figure(figsize: tuple[float, float], **subplot_kwargs: object) -> tuple[Figure, Axes]:
    """创建单轴 figure，与网格图共用同一布局引擎和保存方式。"""
    return plt.subplots(
        figsize=figsize,
        constrained_layout=True,
        subplot_kw=subplot_kwargs or None,
    )


def hide_empty_tiles(axes: np.ndarray, tile_count: int) -> None:
    """隐藏网格末端的空位；保留占位以维持网格对齐。"""
    for ax in axes.flat[tile_count:]:
        ax.set_visible(False)


def save_figure(fig: Figure, path: Path, *, dpi: int | None = None) -> None:
    """统一收尾：按同一留白保存并关闭 figure。"""
    fig.savefig(path, bbox_inches="tight", pad_inches=SAVE_PAD_INCHES, dpi=dpi)
    plt.close(fig)
