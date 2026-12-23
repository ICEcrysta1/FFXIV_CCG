from __future__ import annotations

import ccg_training.bc.dataloaders as dataloaders_module
import pytest
from ccg_config.action_quality import ActionQualityLossConfig
from ccg_config.training import RunConfig, ValuePreferenceConfig
from ccg_kernels.pytorch.backend import torch

from tests._model_fixtures import (
    make_training_dataset,
)


@pytest.mark.parametrize("quality_enabled", [False, True])
def test_build_dataloaders_covers_single_file_empty_shard_and_value_paths(
    tmp_path, monkeypatch, quality_enabled,
):
    dataset = make_training_dataset()
    collators = []

    monkeypatch.setattr(dataloaders_module, "TrainingDataset", lambda *_args, **_kwargs: dataset)
    monkeypatch.setattr(dataloaders_module, "build_sample_weights", lambda *_args: None)
    monkeypatch.setattr(dataloaders_module, "load_skill_values", lambda _job: {"a": 1.0, "b": 2.0})

    class FakeCollator:
        def __init__(self, **kwargs):
            collators.append(kwargs)

    monkeypatch.setattr(dataloaders_module, "TrainingCollator", FakeCollator)
    config = RunConfig(
        raw_data_dir=tmp_path,
        output_dir=tmp_path,
        job_tag="black_mage",
        action_quality_loss=ActionQualityLossConfig(enabled=quality_enabled),
        value_preference=ValuePreferenceConfig(enabled=True, loss_weight=0.1),
    )
    train_loader, val_loader, train_dataset, val_dataset = dataloaders_module.build_dataloaders(
        [tmp_path / "one.json"],
        config,
        validation_paths=[tmp_path / "val.json"],
        int_dtype=torch.int32,
        float_dtype=torch.float32,
    )

    assert train_loader.batch_size == config.batch_size
    assert val_loader.batch_size == config.batch_size
    assert train_dataset is dataset
    assert val_dataset is dataset
    assert "skill_values" not in collators[0]
    assert "skill_values" not in collators[1]
    assert collators[0]["require_quality_percentile"] is quality_enabled
    assert collators[1]["require_quality_percentile"] is False


def test_build_dataloaders_rejects_empty_inputs_and_missing_skill_values(tmp_path, monkeypatch):
    config = RunConfig(raw_data_dir=tmp_path, output_dir=tmp_path, job_tag="black_mage")
    with pytest.raises(ValueError, match="no raw JSON files found"):
        dataloaders_module.build_dataloaders(
            [], config, validation_paths=[tmp_path / "val.json"],
            int_dtype=torch.int32, float_dtype=torch.float32
        )
    with pytest.raises(ValueError, match="no VAL compiled caches found"):
        dataloaders_module.build_dataloaders(
            [tmp_path / "train.json"], config, validation_paths=[],
            int_dtype=torch.int32, float_dtype=torch.float32,
        )
    with pytest.raises(ValueError, match="training and VAL sources must not overlap"):
        dataloaders_module.build_dataloaders(
            [tmp_path / "same.json"], config,
            validation_paths=[tmp_path / "same.json"],
            int_dtype=torch.int32, float_dtype=torch.float32,
        )

    dataset = make_training_dataset(actions=("a", "missing"))
    monkeypatch.setattr(dataloaders_module, "TrainingDataset", lambda *_args, **_kwargs: dataset)
    monkeypatch.setattr(dataloaders_module, "build_sample_weights", lambda *_args: None)
    monkeypatch.setattr(dataloaders_module, "load_skill_values", lambda _job: {"a": 1.0})

    config = RunConfig(
        raw_data_dir=tmp_path,
        output_dir=tmp_path,
        job_tag="black_mage",
        value_preference=ValuePreferenceConfig(enabled=True, loss_weight=0.1),
    )
    with pytest.raises(ValueError, match="missing value for output actions: missing"):
        dataloaders_module.build_dataloaders(
            [tmp_path / "one.json"],
            config,
            validation_paths=[tmp_path / "val.json"],
            int_dtype=torch.int32,
            float_dtype=torch.float32,
        )


def test_worker_options_only_enable_prefetch_for_workers(tmp_path):
    config = RunConfig(raw_data_dir=tmp_path, output_dir=tmp_path, job_tag="black_mage")
    assert dataloaders_module._dataloader_options(config) == {"num_workers": 0, "pin_memory": True}
    worker_config = RunConfig(
        raw_data_dir=tmp_path,
        output_dir=tmp_path,
        job_tag="black_mage",
        num_workers=2,
        prefetch_factor=3,
        persistent_workers=False,
    )
    assert dataloaders_module._dataloader_options(worker_config) == {
        "num_workers": 2,
        "pin_memory": True,
        "prefetch_factor": 3,
        "persistent_workers": False,
    }
