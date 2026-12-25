from __future__ import annotations

import ccg_training.bc.dataloaders as dataloaders_module
import pytest
from ccg_contracts.data_spec import DataSpec
from ccg_contracts.policy import ModelConfig
from ccg_contracts.training import (
    ActionQualityLossConfig,
    MTPConfig,
    RunConfig,
    ValuePreferenceConfig,
)
from ccg_data.encoding.context_encoding import ContextEncoder
from ccg_fixtures.model import make_training_dataset
from ccg_fixtures.training_cache import make_demo_pt
from ccg_kernels.mtp.prediction import MultiTokenPrediction
from ccg_kernels.pytorch.backend import DataLoader, torch
from ccg_models.model import CausalPolicyModel
from ccg_training.bc.epochs import validate


@pytest.mark.parametrize("quality_enabled", [False, True])
def test_build_dataloaders_covers_single_file_empty_shard_and_value_paths(
    tmp_path, monkeypatch, quality_enabled,
):
    dataset = make_training_dataset()
    collators = []

    monkeypatch.setattr(dataloaders_module, "TrainingDataset", lambda *_args, **_kwargs: dataset)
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


@pytest.mark.parametrize("enabled", [False, True])
def test_mtp_targets_follow_the_same_setting_in_training_and_validation(tmp_path, enabled):
    train = make_demo_pt(tmp_path, ["fire_iii"], fight_id="train")
    val = make_demo_pt(tmp_path, ["fire_iii", "fire_iv"], fight_id="val")
    config = RunConfig(
        raw_data_dir=tmp_path, output_dir=tmp_path, job_tag="black_mage", pin_memory=False,
        mtp=MTPConfig(enabled=enabled, depth=2),
    )
    train_loader, val_loader, _, _ = dataloaders_module.build_dataloaders(
        [train], config, validation_paths=[val], cache_dir=tmp_path / ".cache",
        int_dtype=torch.int32, float_dtype=torch.float32,
    )
    training, validation = next(iter(train_loader)), next(iter(val_loader))
    if enabled:
        assert training["mtp_targets"].tolist() == [[-100, -100]]
        assert validation["mtp_targets"].tolist() == [[validation["label_index"][1].item(), -100], [-100, -100]]
    else:
        assert "mtp_targets" not in training and "mtp_targets" not in validation


def test_dense_validation_matches_individual_decisions_across_resets_and_fights(tmp_path):
    train = make_demo_pt(tmp_path, ["fire_iii"], fight_id="train")
    val = [make_demo_pt(tmp_path, ["fire_iii"] + ["fire_iv"] * n, fight_id=f"val{n}") for n in (3, 1)]
    config = RunConfig(
        raw_data_dir=tmp_path, output_dir=tmp_path, job_tag="black_mage", pin_memory=False,
        batch_size=2, mtp=MTPConfig(enabled=True, depth=2),
        model=ModelConfig(d_model=16, n_layers=1, n_heads=2, ff_dim=24, context_capacity=8, history_reset_keep=1),
        history_truncation_enabled=True, history_truncation_probability=1.0, history_min_recent=1,
    )
    _, dense, _, dataset = dataloaders_module.build_dataloaders(
        [train], config, validation_paths=val, cache_dir=tmp_path / ".cache",
        int_dtype=torch.int32, float_dtype=torch.float32,
    )
    assert [i for batch in dense.batch_sampler for window in batch for i in window] == list(range(len(dataset)))
    assert not dense.collate_fn.history_truncation_enabled
    single = DataLoader(dataset, batch_size=1, collate_fn=dense.collate_fn)
    torch.manual_seed(63)
    model = CausalPolicyModel(DataSpec.from_dataset(dataset), config.model, vocab_size=dataset.skill_vocab.size())
    model.mtp = MultiTokenPrediction(config.model, depth=2)
    encoder = ContextEncoder(dataset.normalizer, dataset.schema, layout=dataset.state_layout)
    expected = validate(model, single, torch.device("cpu"), context_encoder=encoder)
    actual = validate(model, dense, torch.device("cpu"), context_encoder=encoder)
    assert "mtp_2_top3_accuracy" in actual
    assert actual == pytest.approx(expected, abs=1e-6)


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
