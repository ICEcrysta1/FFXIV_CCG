"""归一化配置与有效尺度校验。"""

import pytest
from ccg_data.encoding.normalization import NormalizerConfig, load_normalizer_config


@pytest.mark.parametrize("field", ["mp_max", "time_scale", "duration_scale", "target_count_max", "current_potency_max"])
@pytest.mark.parametrize("value", [True, 0, -1, float("nan"), float("inf"),
                                 1e-46, 1e-300, 1e-38, 1e39, 1e300])
def test_public_normalization_scales_are_finite_positive_numbers(field, value):
    with pytest.raises(TypeError if value is True else ValueError, match=f"normalizer.{field}"):
        NormalizerConfig(**{field: value})


def test_public_normalizer_yaml_preserves_only_active_scales():
    assert load_normalizer_config() == NormalizerConfig(mp_max=10000, time_scale=270, duration_scale=270,
                                                       target_count_max=5, current_potency_max=2000)
