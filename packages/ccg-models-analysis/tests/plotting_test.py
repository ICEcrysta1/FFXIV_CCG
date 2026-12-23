"""分析图表布局与绘制。"""

from __future__ import annotations

import matplotlib.pyplot as plt
import pytest
from ccg_models_analysis import plotting


def test_model_analysis_grid_shape_matches_near_square_rule():
    plotting.configure_matplotlib()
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
        assert plotting.grid_shape(tile_count) == shape

    with pytest.raises(ValueError, match="must be positive"):
        plotting.grid_shape(0)

    fig, axes = plotting.create_grid_figure(19)
    try:
        assert axes.shape == (5, 4)
        plotting.hide_empty_tiles(axes, 19)
        assert axes.flat[18].get_visible() is True
        assert axes.flat[19].get_visible() is False
    finally:
        plt.close(fig)

    single_fig, single_ax = plotting.create_figure((6.0, 4.0))
    try:
        assert single_ax.get_figure() is single_fig
    finally:
        plt.close(single_fig)
