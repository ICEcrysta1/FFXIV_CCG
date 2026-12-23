"""自回归回放测试公共夹具。"""

from __future__ import annotations

from dataclasses import asdict
from types import SimpleNamespace

import pytest
from ccg_config.json_br import write_json_br
from ccg_contracts.data_spec import DataSpec
from ccg_contracts.policy import ModelConfig
from ccg_contracts.repetition import RepetitionConfig
from ccg_contracts.skill_vocab import SkillVocab
from ccg_fflogs_convert.cache import compiler
from ccg_fixtures.model import make_data_spec, make_input_contract
from ccg_fixtures.training_cache import make_dataset, make_demo_pt
from ccg_kernels.pytorch.backend import torch
from ccg_kernels.pytorch.serialization import write_pt
from ccg_models.input_contract import ModelInputContract
from ccg_models_replay import parallel
from ccg_models_replay.config import AutoregressiveReplayConfig
from ccg_runtime.engine.backend import InProcessEngine


@pytest.fixture(autouse=True)
def _isolate_replay_dotenv(monkeypatch):
    """单元测试不读取开发机根目录 `.env`，需要的变量由用例显式提供。"""
    monkeypatch.delenv("AUTOREGRESSIVE_REPLAY_BACKEND", raising=False)
    monkeypatch.setenv("AUTOREGRESSIVE_REPLAY_WORKERS", "1")
    monkeypatch.setattr("ccg_config.project.load_dotenv", lambda *args, **kwargs: False)


@pytest.fixture
def prepare_replay_files(monkeypatch, tmp_path):
    """构造最小 checkpoint/scene，并注入 replay 配置环境变量。"""
    checkpoint = tmp_path / "model.pt"
    scene = tmp_path / "scene.json.br"
    data_spec = make_data_spec()
    write_pt(
        checkpoint,
        {
            "job_tag": "black_mage",
            "model_variant": "artzip",
            "data_spec": asdict(data_spec),
            "model_config": asdict(ModelConfig()),
            "input_contract": make_input_contract(data_spec).to_dict(),
        },
    )
    write_json_br(scene, {})
    monkeypatch.setenv("AUTOREGRESSIVE_REPLAY_BACKEND", "pytorch")
    monkeypatch.setenv("AUTOREGRESSIVE_REPLAY_CHECKPOINT", str(checkpoint))
    monkeypatch.setenv("AUTOREGRESSIVE_REPLAY_SCENE_JSON", str(scene))
    monkeypatch.setenv("FFXIV_JOB_TAG", "black_mage")
    monkeypatch.setenv("AUTOREGRESSIVE_REPLAY_DEVICE", "cpu")
    return checkpoint, scene


@pytest.fixture
def dataset(tmp_path):
    paths = [
        make_demo_pt(tmp_path, ["fire_iii", "fire_iv", "blizzard_iii"][:length], fight_id=f"parallel_{length}")
        for length in (1, 2, 3)
    ]
    return make_dataset(paths)


@pytest.fixture
def policy_config(tmp_path):
    source = make_demo_pt(tmp_path, ["fire_iii", "blizzard_iii"], fight_id="shared")
    dataset = make_dataset([source])
    spec = DataSpec.from_dataset(dataset)
    vocab = SkillVocab.build_from_job_tag(spec.job_tag)

    class Policy:
        model_config = SimpleNamespace(context_capacity=17, history_reset_keep=2)
        supports_batch_inference = True
        data_spec = spec
        input_device = torch.device("cpu")
        input_contract = ModelInputContract.from_training(
            skill_vocab=vocab,
            data_spec=spec, schema=dataset.schema, normalizer=dataset.normalizer,
        )
        repetition = RepetitionConfig()
        vocab_entries = tuple(vocab)
        name = "fixed-reference"
        source_path = tmp_path / "model.pt"
        execution_provider = "cpu"

        def configure_cache(self, enabled):
            assert not enabled

        def raw_logits(self, batch, keys):
            logits = torch.full_like(batch["action_legal_mask"], -10, dtype=torch.float32)
            for key, value in (("fire_iii", 4), ("blizzard_iii", 3), ("ogcd_wait", 2)):
                logits[:, keys.index(key)] = value
            return logits

        def metrics(self):
            return SimpleNamespace(to_dict=dict)

    config = AutoregressiveReplayConfig(
        checkpoint_path=Policy.source_path, output_path=tmp_path / "unused.md",
        scene_json_path=source, cache_dir=tmp_path / ".cache",
        model_context_capacity=17, cache_shard_size=512, cache_max_shards=2,
        max_steps=None, max_duration_seconds=8, max_history=4, initial_action=None,
        temperature=0, use_kv_cache=False, device="cpu", job_tag="black_mage",
    )
    return Policy(), config


@pytest.fixture
def engines(monkeypatch):
    engines = []

    class TrackedEngine(InProcessEngine):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            engines.append(self)

        def close(self):
            assert self.active_count == 0
            super().close()

    monkeypatch.setattr(parallel, "InProcessEngine", TrackedEngine)
    monkeypatch.setattr(compiler, "InProcessEngine", lambda *_a, **_k: pytest.fail("补编译不得另建引擎"))
    return engines
