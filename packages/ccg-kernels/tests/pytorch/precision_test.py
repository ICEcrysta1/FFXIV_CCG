"""缓存张量与算子索引的精度配置测试。"""

import pytest
import torch
from ccg_config.yaml import write_yaml
from ccg_kernels.pytorch.precision import load_tensor_dtypes, model_dtype


def test_precision_config_separates_value_and_operator_index_dtypes(tmp_path):
    config_path = tmp_path / "precision.yaml"
    config = {"int_dtype": "int32", "index_dtype": "int64", "float_dtype": "float32"}
    write_yaml(config_path, {"precision": config})
    precision = load_tensor_dtypes(config_path)
    assert precision.int_dtype == torch.int32
    assert precision.index_dtype == torch.int64
    assert precision.float_dtype == torch.float32

    write_yaml(config_path, {"precision": {**config, "index_dtype": "int32"}})
    with pytest.raises(ValueError, match="index_dtype"):
        load_tensor_dtypes(config_path)

    write_yaml(config_path, {"precision": {**config, "dtype": "float16"}})
    with pytest.raises(ValueError, match="unknown precision options: dtype"):
        load_tensor_dtypes(config_path)


def test_model_dtype_rejects_unknown_precision():
    assert model_dtype("float32") is torch.float32
    assert model_dtype("float16") is torch.float16
    assert model_dtype("bf16") is torch.bfloat16
    with pytest.raises(ValueError, match="unsupported precision"):
        model_dtype("int8")
