"""连续移动速度的贝塞尔曲线测试。"""

from __future__ import annotations

import numpy as np
import pytest
from ccg_fflogs_convert.extraction.movement_curve import sample_bezier_speed


def test_bezier_does_not_create_negative_or_excessive_peaks():
    _, speed = sample_bezier_speed([(0, 0, 0), (1, 0, 0), (2, 10, 0), (3, 10, 0)],
        sample_step_seconds=0.01)
    assert np.min(speed) >= 0.0
    assert np.max(speed) == pytest.approx(10.0)
    assert speed[round(1.5/0.01)] == pytest.approx(10.0)
    assert speed[0] == speed[-1] == 0.0
