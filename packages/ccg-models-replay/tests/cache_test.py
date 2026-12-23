"""回放缓存的补编译、复用及跨模型契约校验。"""

import json
from dataclasses import replace
from types import SimpleNamespace

import pytest
from ccg_contracts.action_space import ActionSpace
from ccg_contracts.data_spec import DataSpec
from ccg_contracts.skill_vocab import SkillVocab
from ccg_data.cache.compiled_cache import (
    CACHE_FORMAT,
    cache_path_for_source,
)
from ccg_data.encoding.normalizer import Normalizer
from ccg_kernels.pytorch.backend import torch
from ccg_kernels.pytorch.serialization import safe_torch_load
from ccg_models.input_contract import ModelInputContract
from ccg_models_replay import cache as cache_module
from ccg_models_replay.cache import ReplayCacheStore

from tests import _scene_cache_fixtures as fixtures
from tests._scene_cache_fixtures import (
    _cache_with_inactive_vocab,
    _scene_data_spec,
    _scene_sample,
    _scene_schema,
)

scene_cache = fixtures.scene_cache


def _changed_actions(space, drift):
    if drift == "enabled":
        return ActionSpace(space.action_keys[1:], space.action_to_vocab_id[1:], space.action_is_gcd[1:])
    return replace(space, action_is_gcd=(not space.action_is_gcd[0], *space.action_is_gcd[1:]))


def test_replay_compiles_missing_cache_and_retries(monkeypatch, tmp_path):
    config = SimpleNamespace(
        scene_json_path=tmp_path / "scene.json",
        cache_dir=tmp_path / "cache",
        model_context_capacity=1024,
        cache_shard_size=768,
        cache_max_shards=24,
    )
    normalizer = SimpleNamespace(
        ensure_job_resources=lambda _job_tag: None,
        cache_signature={"version": 1},
    )
    reader = object()
    load_calls = []
    compile_calls = []

    def fake_load(*args, **kwargs):
        load_calls.append((args, kwargs))
        return None if len(load_calls) == 1 else reader

    monkeypatch.setattr(cache_module, "load_compiled_cache_for_source", fake_load)
    monkeypatch.setattr(
        cache_module,
        "precompile_raw_training_caches",
        lambda *args, **kwargs: compile_calls.append((args, kwargs)),
    )

    engine = object()
    action_space = ActionSpace.from_job_tag("black_mage")
    vocab = SkillVocab.build_from_job_tag("black_mage")
    store = ReplayCacheStore(max_shards=24)
    assert store.load(
        config, job_tag="black_mage", normalizer=normalizer, engine=engine, expected_action_space=action_space,
        expected_skill_vocab=vocab,
    ) is reader
    assert len(load_calls) == 2
    assert all(call[1]["expected_action_space"] == action_space for call in load_calls)
    assert compile_calls == [
        (
            ([config.scene_json_path],),
            {
                "job_tag": "black_mage",
                "normalizer": normalizer,
                "expected_action_space": action_space,
                "expected_skill_vocab": vocab,
                "int_dtype": torch.int32,
                "float_dtype": torch.float32,
                "cache_dir": config.cache_dir,
                "shard_size": 768,
                "max_shards": 24,
                "engine": engine,
            },
        )
    ]


def test_replay_cache_store_reuses_reader_for_unchanged_scene(monkeypatch, tmp_path):
    source_path = tmp_path / "scene.json"
    source_path.write_text("{}", encoding="utf-8", newline="\n")
    config = SimpleNamespace(
        scene_json_path=source_path,
        cache_dir=tmp_path / "cache",
        model_context_capacity=1024,
        cache_shard_size=768,
        cache_max_shards=24,
    )
    normalizer = SimpleNamespace(cache_signature={"version": 1}, ensure_job_resources=lambda _job: None)
    reader = object()
    load_calls = []

    monkeypatch.setattr(
        cache_module,
        "load_compiled_cache_for_source",
        lambda *args, **kwargs: load_calls.append((args, kwargs)) or reader,
    )

    store = ReplayCacheStore(max_shards=2)
    engine = object()
    action_space = ActionSpace.from_job_tag("black_mage")
    vocab = SkillVocab.build_from_job_tag("black_mage")
    kwargs = {"job_tag": "black_mage", "normalizer": normalizer, "engine": engine,
              "expected_action_space": action_space, "expected_skill_vocab": vocab}
    assert store.load(config, **kwargs) is reader
    assert store.load(config, **kwargs) is reader
    assert len(load_calls) == 1
    assert load_calls[0][1]["shard_cache"] is store._shard_cache
    # 同一 source 的 reader 不能跨模型动作契约复用。
    changed = replace(action_space, action_is_gcd=(not action_space.action_is_gcd[0], *action_space.action_is_gcd[1:]))
    assert store.load(config, **{**kwargs, "expected_action_space": changed}) is reader
    assert len(load_calls) == 2
    assert load_calls[-1][1]["expected_action_space"] == changed
    # 完整词表发生变化时，即使输出动作未变，也必须重新校验 reader。
    entries = list(vocab)
    entries[0], entries[1] = (entries[0][0], entries[1][1]), (entries[1][0], entries[0][1])
    changed_vocab = SkillVocab.from_entries(entries)
    assert store.load(config, **{**kwargs, "expected_skill_vocab": changed_vocab}) is reader
    assert len(load_calls) == 3


@pytest.mark.parametrize("backend", ["pytorch", "onnxruntime"])
@pytest.mark.parametrize("current_cache_exists", [False, True])
@pytest.mark.parametrize("action_drift", [None, "enabled", "kind"])
def test_default_replay_uses_saved_contract_without_recompiling(
    scene_cache, monkeypatch, tmp_path, backend, current_cache_exists, action_drift,
):
    from dataclasses import asdict

    from ccg_config.policy import ModelConfig
    from ccg_models_replay import config as config_module

    root, cache_dir, create = scene_cache
    normalizer = Normalizer()
    normalizer.ensure_job_resources("black_mage")
    saved_normalizer = normalizer.normalization_contract
    saved_normalizer["config"]["mp_max"] *= 2
    saved_normalizer["resource_limits"] = {
        key: value * 2 for key, value in saved_normalizer["resource_limits"].items()
    }
    saved_spec = _scene_data_spec()
    saved_actions = ActionSpace.from_data_spec(DataSpec.from_dict(saved_spec))
    contract = ModelInputContract(
        job_tag="black_mage", data_spec=saved_spec,
        schema=_scene_schema(),
        normalizer_contract=saved_normalizer,
        skill_vocab_entries=tuple(SkillVocab.build_from_job_tag("black_mage")),
    )
    if current_cache_exists:
        create("AAA/90-100/current.json.br")
    expected = create(
        "ZZZ/80-90/saved.json.br", cache_normalizer=contract.create_normalizer(),
    )
    checkpoint = tmp_path / "model.pt"
    torch.save({"data_spec": saved_spec, "model_variant": "artzip", "model_config": asdict(ModelConfig()),
                "input_contract": contract.to_dict()}, checkpoint)
    package = tmp_path / "deployment"
    package.mkdir()
    (package / "manifest.json").write_text(json.dumps({
        "model": {"model_variant": "artzip"},
        "contract": {"job_tag": "black_mage", "capacity": {"context_capacity": 1024},
                     "model_input_contract": contract.to_dict()},
    }), encoding="utf-8", newline="\n")

    monkeypatch.setattr(config_module, "load_root_dotenv", lambda: None)
    monkeypatch.setenv("AUTOREGRESSIVE_REPLAY_SCENE_JSON", "")
    monkeypatch.setenv("FFXIV_JOB_TAG", "black_mage")
    monkeypatch.setenv("FFXIV_MODEL_VARIANT", "artzip")
    original_load = config_module.load_policy_config

    def load_config(path):
        payload = original_load(path)
        return {**payload, "raw_data_dir": str(root),
                "training": {**payload["training"], "compiled_cache_shard_size": 768}}

    monkeypatch.setattr(config_module, "load_policy_config", load_config)
    monkeypatch.setattr(config_module, "resolve_policy_cache_dir", lambda _job: cache_dir)
    monkeypatch.setattr(
        cache_module, "precompile_raw_training_caches",
        lambda *_args, **_kwargs: pytest.fail("默认场景必须直接复用模型兼容缓存"),
    )
    if action_drift is not None:
        changed = _changed_actions(saved_actions, action_drift)
        monkeypatch.setattr(ActionSpace, "from_job_tag", lambda _job: changed)
    config = config_module.load_replay_config(
        checkpoint=checkpoint, backend=backend, onnx_package=package,
        scene_mode="cache", device="cpu", use_kv_cache=False,
    )
    assert config.scene_json_path == expected
    reader = ReplayCacheStore(max_shards=2).load(
        config, job_tag="black_mage", normalizer=contract.create_normalizer(), engine=object(),
        expected_action_space=saved_actions,
        expected_skill_vocab=contract.create_skill_vocab(),
    )
    sample = reader.sample(0)
    assert sample["action_keys"] == saved_spec["action_keys"]
    assert sample["label_action_key"] == sample["action_keys"][sample["label_index"]]
    assert torch.equal(sample["current_state_abs_values"], torch.zeros(1))


@pytest.mark.parametrize("drift", ["enabled", "kind"])
def test_model_cache_prepare_reuses_saved_actions_and_training_rejects_drift(scene_cache, monkeypatch, drift):
    from ccg_data.cache.prepared_sources import (
        select_prepared_training_sources,
    )
    from ccg_data.dataset import TrainingDataset
    from ccg_fflogs_convert.cache import compiler

    from training.loop.dataloaders import _build_dataset

    root, cache_dir, create = scene_cache
    source = create("FRU/90-100/saved.json.br")
    saved_actions = ActionSpace.from_job_tag("black_mage")
    normalizer = Normalizer()
    normalizer.ensure_job_resources("black_mage")
    changed = _changed_actions(saved_actions, drift)
    engine = SimpleNamespace(job_tag="black_mage", capacity=2)
    config = SimpleNamespace(
        scene_json_path=source, cache_dir=cache_dir, job_tag="black_mage",
        cache_shard_size=768, cache_max_shards=2,
        compiled_cache_shard_size=768, compiled_cache_max_shards=2,
        model=SimpleNamespace(context_capacity=17, history_reset_keep=2),
    )
    before = {path: path.read_bytes() for path in cache_dir.rglob("*.pt")}
    monkeypatch.setattr(ActionSpace, "from_job_tag", lambda _job: changed)
    with pytest.raises(FileNotFoundError, match="cache not found or stale"):
        _build_dataset([source], config, normalizer, torch.int32, torch.float32, cache_dir)
    with pytest.raises(FileNotFoundError, match="训练缓存缺失或已过期"):
        select_prepared_training_sources(
            root, job_tag="black_mage", max_files=1, cache_dir=cache_dir,
            int_dtype=torch.int32, float_dtype=torch.float32, shard_size=768,
        )
    # 正式转换入口未指定模型契约时，仍须按当前 YAML 判定旧 cache 需要重编译。
    compiled = []
    monkeypatch.setattr(
        compiler, "_compile_raw_source_worker",
        lambda path, **_kw: compiled.append(path) or (1, 1),
    )
    assert compiler.precompile_raw_training_caches(
        [source], job_tag="black_mage", normalizer=normalizer, cache_dir=cache_dir,
        int_dtype=torch.int32, float_dtype=torch.float32, shard_size=768, engine=engine,
    ) == []
    assert compiled == [source]

    # checkpoint caller 提供保存的契约后，不应重新读取当前动作配置或启动转换器。
    monkeypatch.setattr(ActionSpace, "from_job_tag", lambda _job: pytest.fail("已有模型兼容缓存不应重建动作空间"))
    monkeypatch.setattr(compiler, "_compile_raw_source_worker", lambda *_a, **_kw: pytest.fail("不应补编译"))
    store = ReplayCacheStore(max_shards=2)
    kwargs = {"job_tag": "black_mage", "normalizer": normalizer, "expected_action_space": saved_actions,
                  "expected_skill_vocab": SkillVocab.build_from_job_tag("black_mage"), "engine": engine}
    store.prepare([config], workers=2, **kwargs)
    reader = store.load(config, **kwargs)
    assert reader.action_keys == saved_actions.action_keys
    assert reader.action_to_vocab_id == saved_actions.action_to_vocab_id
    assert reader.action_is_gcd == saved_actions.action_is_gcd
    dataset = TrainingDataset(
        [source], normalizer=normalizer, expected_action_space=saved_actions,
        context_capacity=1024,
        skill_vocab=SkillVocab.build_from_job_tag("black_mage"), job_tag="black_mage",
        int_dtype=torch.int32, float_dtype=torch.float32, cache_dir=cache_dir,
        compiled_cache_shard_size=768,
    )
    assert ActionSpace.from_data_spec(DataSpec.from_dataset(dataset)) == saved_actions
    assert before == {path: path.read_bytes() for path in cache_dir.rglob("*.pt")}


def test_replay_reloads_replaced_shards_after_reader_eviction(scene_cache):
    _, cache_dir, create = scene_cache
    source = create("FRU/90-100/first.json.br")
    other = create("FRU/90-100/second.json.br")
    store = ReplayCacheStore(max_shards=2, max_readers=1)

    def load(path):
        config = SimpleNamespace(scene_json_path=path, cache_dir=cache_dir, cache_shard_size=768, cache_max_shards=2)
        return store.load(
            config, job_tag="black_mage", normalizer=Normalizer(), engine=object(),
            expected_action_space=ActionSpace.from_job_tag("black_mage"),
            expected_skill_vocab=SkillVocab.build_from_job_tag("black_mage"),
        )

    reader = load(source)
    assert reader.sample(0)["current_state_abs_values"].item() == 0
    load(other)
    sample = _scene_sample()
    sample["current_state_abs_values"].fill_(7)
    new_shard = reader.shard_paths[0].with_suffix(".tmp")
    torch.save({"cache_format": CACHE_FORMAT, "samples": [sample]}, new_shard)
    new_shard.replace(reader.shard_paths[0])
    assert load(source).sample(0)["current_state_abs_values"].item() == 7


@pytest.mark.parametrize("existing_cache", [False, True])
@pytest.mark.parametrize("drift", ["enabled", "kind"])
def test_model_cache_recompile_rejects_current_actions_before_writing(scene_cache, monkeypatch, existing_cache, drift):
    from ccg_fflogs_convert.cache import compiler

    _, cache_dir, create = scene_cache
    source = create("FRU/90-100/saved.json.br", invalid=None if existing_cache else "missing")
    saved_actions = ActionSpace.from_job_tag("black_mage")
    changed = _changed_actions(saved_actions, drift)
    if existing_cache:
        # 请求旧模型契约，但已有 cache 是当前 YAML 的另一套动作契约。
        manifest = cache_path_for_source(cache_dir, source)
        payload = safe_torch_load(manifest)
        payload.update(action_keys=changed.action_keys, action_to_vocab_id=changed.action_to_vocab_id,
                       action_is_gcd=changed.action_is_gcd, num_actions=len(changed.action_keys))
        torch.save(payload, manifest)
    before = {path: path.read_bytes() for path in cache_dir.rglob("*.pt")}
    monkeypatch.setattr(ActionSpace, "from_job_tag", lambda _job: changed)
    monkeypatch.setattr(compiler, "InProcessEngine", lambda *_a, **_kw: pytest.fail("应在启动引擎前拒绝"))
    monkeypatch.setattr(compiler, "_compile_raw_source_worker", lambda *_a, **_kw: pytest.fail("应在写 cache 前拒绝"))
    config = SimpleNamespace(scene_json_path=source, cache_dir=cache_dir, cache_shard_size=768, cache_max_shards=2)
    normalizer = Normalizer()
    engine = SimpleNamespace(job_tag="black_mage", capacity=2)
    kwargs = {"job_tag": "black_mage", "normalizer": normalizer, "expected_action_space": saved_actions,
                  "expected_skill_vocab": SkillVocab.build_from_job_tag("black_mage"), "engine": engine}
    store = ReplayCacheStore(max_shards=2)
    with pytest.raises(ValueError, match="current YAML differs.*model action contract"):
        store.prepare([config], workers=2, **kwargs)
    with pytest.raises(ValueError, match="current YAML differs.*model action contract"):
        store.load(config, **kwargs)
    assert before == {path: path.read_bytes() for path in cache_dir.rglob("*.pt")}
    if not existing_cache:
        assert not cache_dir.exists()


@pytest.mark.parametrize("payload,error_type", [(None, TypeError), ({"version": 1}, ValueError)])
def test_default_replay_rejects_missing_or_old_contract(scene_cache, monkeypatch, payload, error_type):
    from ccg_models_replay.config import _resolve_scene_json

    root, cache_dir, create = scene_cache
    create("FRU/90-100/current.json.br")
    monkeypatch.setenv("AUTOREGRESSIVE_REPLAY_SCENE_JSON", "")
    with pytest.raises(error_type, match="input contract"):
        _resolve_scene_json(
            None, raw_root=root, cache_dir=cache_dir, job_tag="black_mage",
            cache_shard_size=768, input_contract_payload=payload,
        )


def test_model_cache_reuses_complete_vocab_without_current_yaml(scene_cache, monkeypatch):
    source, cache_dir, saved_vocab = _cache_with_inactive_vocab(scene_cache)
    saved_actions = ActionSpace.from_job_tag("black_mage")
    normalizer = Normalizer()
    normalizer.ensure_job_resources("black_mage")
    config = SimpleNamespace(scene_json_path=source, cache_dir=cache_dir, cache_shard_size=768, cache_max_shards=2)
    engine = SimpleNamespace(job_tag="black_mage", capacity=2)
    before = {path: path.read_bytes() for path in cache_dir.rglob("*.pt")}
    monkeypatch.setattr(SkillVocab, "build_from_job_tag", lambda *_a, **_kw: pytest.fail("兼容缓存不读取当前词表 YAML"))
    monkeypatch.setattr(ActionSpace, "from_job_tag", lambda *_a, **_kw: pytest.fail("兼容缓存不重建动作空间"))
    store = ReplayCacheStore(max_shards=2)
    kwargs = {"job_tag": "black_mage", "normalizer": normalizer, "expected_action_space": saved_actions,
                  "expected_skill_vocab": saved_vocab, "engine": engine}
    store.prepare([config], workers=2, **kwargs)
    reader = store.load(config, **kwargs)
    saved_vocab.assert_matches(reader.vocab_signature, context="test")
    assert before == {path: path.read_bytes() for path in cache_dir.rglob("*.pt")}
