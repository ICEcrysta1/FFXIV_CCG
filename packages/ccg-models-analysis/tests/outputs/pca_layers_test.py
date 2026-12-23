"""验证数值型决策特征与主成分的对应关系。"""

from __future__ import annotations

import numpy as np
from ccg_models_analysis.outputs.pca_layers import _strongest_pca_axis


def test_pca_axis_association_identifies_numeric_decision_axis():
    coordinates = np.array([
        [-2.0, 0.1],
        [-1.0, -0.1],
        [1.0, 0.0],
        [2.0, 0.2],
    ])
    values = np.array([0.0, 1.0, 3.0, 4.0])

    axis, score = _strongest_pca_axis(coordinates, values, numeric=True)

    assert axis == "PC1"
    assert score > 0.9
