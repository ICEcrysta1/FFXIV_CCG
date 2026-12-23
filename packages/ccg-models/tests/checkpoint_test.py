"""模型权重加载时的输入契约校验。"""

from dataclasses import asdict

import pytest
from ccg_contracts.policy import ModelConfig
from ccg_models.checkpoint import ModelCheckpoint


def test_checkpoint_without_new_input_contract_is_rejected():
    with pytest.raises(TypeError, match="missing input_contract"):
        ModelCheckpoint.from_mapping({"model_config": asdict(ModelConfig())})
