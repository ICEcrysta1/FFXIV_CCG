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


def test_build_dataloader_uses_dense_windows_for_single_file(
    tmp_path, monkeypatch,
):
    dataset = make_training_dataset()
    dataset.supervision_windows = lambda: ((range(2),),)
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

    assert list(train_loader.batch_sampler) == [[range(2)]]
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


@pytest.mark.parametrize("alias", ["direct", "to_val", "from_val"])
def test_build_dataloader_rejects_val_before_opening_caches(tmp_path, monkeypatch, alias):
    training_path = tmp_path / "raw" / "M11s" / "fight.json.br"
    validation_path = tmp_path / "raw" / "VAL" / "M11s" / "fight.json.br"
    for path in (training_path, validation_path):
        path.parent.mkdir(parents=True)
    if alias == "to_val":
        training_path.symlink_to(validation_path)
        source = training_path
    elif alias == "from_val":
        validation_path.symlink_to(training_path)
        source = validation_path
    else:
        source = validation_path
    config = RunConfig(raw_data_dir=tmp_path / "raw", output_dir=tmp_path, job_tag="black_mage")
    monkeypatch.setattr(
        dataloaders_module, "TrainingDataset", lambda *_args, **_kwargs: pytest.fail("VAL 打开了训练缓存"),
    )
    with pytest.raises(ValueError, match="训练不能使用 VAL 对照数据"):
        dataloaders_module.build_dataloader(
            [source], config, int_dtype=torch.int32, float_dtype=torch.float32,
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
