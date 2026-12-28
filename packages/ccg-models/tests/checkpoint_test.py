"""模型权重加载时的输入契约校验。"""

from dataclasses import asdict

import pytest
from ccg_contracts.policy import ModelConfig
from ccg_models.checkpoint import ModelCheckpoint, checkpoint_epoch


def test_checkpoint_without_new_input_contract_is_rejected():
    with pytest.raises(TypeError, match="missing input_contract"):
        ModelCheckpoint.from_mapping({"model_config": asdict(ModelConfig())})


@pytest.mark.parametrize("epoch", [1.9, "2"])
def test_checkpoint_epoch_rejects_non_integer_metadata(epoch):
    with pytest.raises(ValueError, match="epoch must be an integer"):
        checkpoint_epoch({"epoch": epoch})
