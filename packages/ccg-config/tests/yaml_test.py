"""YAML 配置文件的根节点校验。"""

from pathlib import Path

import pytest
from ccg_config.yaml import read_yaml, write_yaml
from yaml.constructor import ConstructorError


@pytest.mark.parametrize("payload", [0, False, "", [], "scalar", [1]])
def test_read_yaml_rejects_non_mapping_falsey_values(
    tmp_path: Path,
    payload: object,
):
    config_path = tmp_path / "config.yaml"
    write_yaml(config_path, payload)

    with pytest.raises(TypeError, match="YAML config must be a mapping"):
        read_yaml(config_path)


def test_read_yaml_treats_empty_document_as_empty_mapping(tmp_path: Path):
    config_path = tmp_path / "empty.yaml"
    config_path.touch()

    assert read_yaml(config_path) == {}


def test_read_yaml_rejects_repeated_keys_in_nested_mapping(tmp_path: Path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text("training:\n  batch_size: 8\n  batch_size: 16\n", encoding="utf-8")

    with pytest.raises(ConstructorError, match="found duplicate key 'batch_size'"):
        read_yaml(config_path)


def test_read_yaml_keeps_explicit_precedence_over_merged_defaults(tmp_path: Path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "defaults: &defaults\n  batch_size: 8\n"
        "first: &first\n  <<: *defaults\n  batch_size: 16\n"
        "second:\n  <<: *first\n",
        encoding="utf-8",
    )

    assert read_yaml(config_path) == {
        "defaults": {"batch_size": 8}, "first": {"batch_size": 16}, "second": {"batch_size": 16},
    }
