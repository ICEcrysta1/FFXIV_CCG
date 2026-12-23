"""公共组件的依赖方向与基础包导入边界回归。"""

import ast
import subprocess
import sys
import tomllib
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
    "ccg_kernels.onnx.tensors",
    "ccg_kernels",
    "ccg_kernels.pytorch.precision",
    "ccg_kernels.pytorch.serialization",
    "ccg_training",
    "ccg_training.bc",
    "ccg_training.grpo",
    "ccg_config.grpo",
    "ccg_config.optimizer",
    "ccg_tensorboard.writer",
])
def test_foundation_imports_do_not_load_training_or_torch(module):
    """非计算入口可独立使用，不隐式初始化命令行、监控、训练或 PyTorch。"""
    probe = """
import importlib
import sys

importlib.import_module(sys.argv[1])
unexpected = sorted(
    name for name in sys.modules
    if name.split('.')[0] in {'ccg_cli', 'ccg_tensorboard', 'ccg_training', 'grpo', 'torch'}
    and name.split('.')[0] != sys.argv[1].split('.')[0]
)
assert not unexpected, unexpected
"""
    result = subprocess.run(
        [sys.executable, "-c", probe, module],
        cwd=Path(__file__).resolve().parent,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_shared_dependencies_and_torch_entry_points():
    """共享模块不能反向导入业务入口，PyTorch 和 Triton 由算子包统一加载。"""
    root = Path(__file__).resolve().parent
    training = root / "packages/ccg-training/src"
    fixtures = root / "packages/ccg-fixtures/src"
    kernels = root / "packages/ccg-kernels/src"
    models = root / "packages/ccg-models/src"
    applications = {"ccg_cli", "ccg_tensorboard", "ccg_training"}
    violations = []
    workspace = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["uv"]["workspace"]
    sources = [root / member / "src" for member in workspace["members"]]
    for path in sorted(file for source in sources for file in source.rglob("*.py")):
        forbidden = set() if path.is_relative_to(kernels) else {"torch", "triton"}
        forbidden.update({"common", "training", "grpo"})
        if not path.is_relative_to(fixtures):
            forbidden.add("ccg_fixtures")
        if path.is_relative_to(training):
            forbidden.add("ccg_cli")
        if path.is_relative_to(kernels) or path.is_relative_to(models):
            forbidden.update(applications)
        if path.is_relative_to(kernels):
            forbidden.add("ccg_models")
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
