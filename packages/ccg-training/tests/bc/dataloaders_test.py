from __future__ import annotations

import ccg_training.bc.dataloaders as dataloaders_module
import pytest
from ccg_contracts.training import (
    MTPConfig,
    RunConfig,
    ValuePreferenceConfig,
)
from ccg_fixtures.model import make_training_dataset
from ccg_fixtures.training_cache import make_demo_pt
from ccg_kernels.pytorch.backend import torch


def test_build_dataloader_covers_single_file_empty_shard_and_value_paths(
    tmp_path, monkeypatch,
):
    dataset = make_training_dataset()
    collators = []

    monkeypatch.setattr(dataloaders_module, "TrainingDataset", lambda *_args, **_kwargs: dataset)

    class FakeCollator:
        def __init__(self, **kwargs):
            collators.append(kwargs)

    monkeypatch.setattr(dataloaders_module, "TrainingCollator", FakeCollator)
    config = RunConfig(
        raw_data_dir=tmp_path,
        output_dir=tmp_path,
        job_tag="black_mage",
        value_preference=ValuePreferenceConfig(enabled=True, loss_weight=0.1),
    )
    train_loader, train_dataset = dataloaders_module.build_dataloader(
        [tmp_path / "one.json"],
        config,
        int_dtype=torch.int32,
        float_dtype=torch.float32,
    )

    assert train_loader.batch_size == config.batch_size
    assert train_dataset is dataset
    assert "skill_values" not in collators[0]


@pytest.mark.parametrize("enabled", [False, True])
def test_mtp_targets_follow_the_training_setting(tmp_path, enabled):
    train = make_demo_pt(tmp_path, ["fire_iii"], fight_id="train")
    config = RunConfig(
        raw_data_dir=tmp_path, output_dir=tmp_path, job_tag="black_mage", pin_memory=False,
        mtp=MTPConfig(enabled=enabled, depth=2),
    )
    train_loader, _ = dataloaders_module.build_dataloader(
        [train], config, cache_dir=tmp_path / ".cache",
        int_dtype=torch.int32, float_dtype=torch.float32,
    )
    training = next(iter(train_loader))
    if enabled:
        assert training["mtp_targets"].tolist() == [[-100, -100]]
    else:
        assert "mtp_targets" not in training


def test_build_dataloader_rejects_empty_inputs(tmp_path):
    config = RunConfig(raw_data_dir=tmp_path, output_dir=tmp_path, job_tag="black_mage")
    with pytest.raises(ValueError, match="no raw JSON files found"):
        dataloaders_module.build_dataloader(
            [], config,
            int_dtype=torch.int32, float_dtype=torch.float32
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
