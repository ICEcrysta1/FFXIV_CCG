"""公共组件的依赖方向与基础包导入边界回归。"""

import ast
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize("module", [
    "ccg_config.action_quality",
    "ccg_config.fflogs_convert",
    "ccg_config.fflogs_download",
    "ccg_config.onnx",
    "ccg_config.normalization",
    "ccg_config.policy",
    "ccg_config.policy_actions",
    "ccg_config.repetition",
    "ccg_config.replay",
    "ccg_config.tensorboard",
    "ccg_contracts.output",
    "ccg_contracts.scene",
    "ccg_config.training",
    "ccg_contracts.schema",
    "ccg_contracts.action_space",
    "ccg_contracts.context_fields",
    "ccg_contracts.data_spec",
    "ccg_contracts.skill_vocab",
    "ccg_data.cache.prepared_sources",
    "ccg_models.input_contract",
    "ccg_config.project",
    "ccg_config.game",
    "ccg_config.precision",
    "ccg_runtime.onnx.session",
    "ccg_runtime.onnx.tensors",
    "ccg_runtime.pytorch.serialization",
    "common.training",
    "ccg_config.optimizer",
    "common.training.tensorboard",
])
def test_foundation_imports_do_not_load_training_or_torch(module):
    """非计算入口可独立使用，不隐式初始化命令行、监控、训练或 PyTorch。"""
    probe = """
import importlib
import sys

importlib.import_module(sys.argv[1])
unexpected = sorted(
    name for name in sys.modules
    if name.split('.')[0] in {'ccg_cli', 'ccg_tensorboard', 'training', 'grpo', 'torch'}
)
assert not unexpected, unexpected
"""
    result = subprocess.run(
        [sys.executable, "-c", probe, module],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_common_does_not_import_application_modules():
    """共享组件不能反向加载业务入口，包括函数内的延迟导入。"""
    root = Path(__file__).resolve().parents[1]
    forbidden = {"ccg_cli", "ccg_tensorboard", "training", "grpo"}
    violations = []
    for path in sorted((root / "common").rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                modules = [node.module or ""]
            else:
                continue
            for module in modules:
                if module.split(".")[0] in forbidden:
                    violations.append(f"{path.relative_to(root)}:{node.lineno}: {module}")
    assert not violations, violations
