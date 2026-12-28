"""TensorBoard 监控配置校验。"""

import pytest
from ccg_contracts.tensorboard import TensorBoardConfig


def test_tensorboard_config_rejects_invalid_values():
    with pytest.raises(TypeError, match="enabled must be a boolean"):
        TensorBoardConfig.from_mapping({"enabled": "yes"})
    with pytest.raises(ValueError, match="log_every_steps must be >= 1"):
        TensorBoardConfig.from_mapping({"log_every_steps": 0})


def test_config_requires_real_graph_boolean():
    with pytest.raises(TypeError, match="graph must be a boolean"):
        TensorBoardConfig.from_mapping({"graph": 1})


@pytest.mark.parametrize("name", ["histogram_every_steps", "embedding_every_epochs", "max_histogram_values"])
def test_diagnostic_config_requires_positive_integers(name):
    for value, exception in ((0, ValueError), (True, TypeError), (1.5, TypeError)):
        with pytest.raises(exception, match=name):
            TensorBoardConfig.from_mapping({name: value})
