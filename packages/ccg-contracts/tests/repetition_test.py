"""重复动作惩罚配置校验。"""

import pytest
from ccg_contracts.repetition import parse_repetition_config


@pytest.mark.parametrize(
    ("raw", "message", "error_type"),
    [
        ("invalid", "must be a mapping", TypeError),
        ({"mode": "other"}, "mode must be none", ValueError),
        ({"skills": "fire_iv"}, "skills must be a list", TypeError),
        ({"penalty": -1}, "penalty must be >= 0", ValueError),
        ({"mode": "whitelist", "skills": []}, "skills must not be empty", ValueError),
    ],
)
def test_repetition_config_rejects_invalid_values(raw, message, error_type):
    with pytest.raises(error_type, match=message):
        parse_repetition_config(raw)
