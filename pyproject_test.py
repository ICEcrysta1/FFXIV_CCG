"""公共组件的依赖方向与基础包导入边界回归。"""

import ast
import re
import subprocess
import sys
import tomllib
from itertools import chain
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent
KERNELS = ROOT / "packages/ccg-kernels"
KERNEL_DEPENDENCIES = {"torch", "triton"}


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
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_only_kernels_declare_torch_dependencies():
    for path in (ROOT / "pyproject.toml", *ROOT.glob("packages/*/pyproject.toml")):
        if path.parent == KERNELS:
            continue
        config = tomllib.loads(path.read_text(encoding="utf-8"))
        project = config.get("project", {})
        groups = [
            project.get("dependencies", []),
            *project.get("optional-dependencies", {}).values(),
            *config.get("dependency-groups", {}).values(),
            config.get("build-system", {}).get("requires", []),
        ]
        for requirement in chain.from_iterable(groups):
            if isinstance(requirement, str):
                name = re.split(r"[^\w.-]", requirement.strip(), maxsplit=1)[0].lower()
                assert name not in KERNEL_DEPENDENCIES, (
                    f"{path.relative_to(ROOT)} 请改为依赖 ccg-kernels，移除 {requirement}"
                )


def test_shared_dependencies_and_torch_entry_points():
    """共享模块不能反向导入业务入口，PyTorch 和 Triton 由算子包统一加载。"""
    training = ROOT / "packages/ccg-training/src"
    fixtures = ROOT / "packages/ccg-fixtures/src"
    kernels = KERNELS / "src"
    models = ROOT / "packages/ccg-models/src"
    applications = {"ccg_cli", "ccg_tensorboard", "ccg_training"}
    violations = []
    sources = set(ROOT.glob("packages/*/src/**/*.py"))
    files = sources.union(ROOT.glob("*.py"), ROOT.glob("packages/*/*.py"), ROOT.glob("packages/*/tests/**/*.py"))
    for path in sorted(files):
        forbidden = {"common", "training", "grpo"}
        if not path.is_relative_to(KERNELS):
            forbidden.update(KERNEL_DEPENDENCIES)
        if path in sources and not path.is_relative_to(fixtures):
            forbidden.add("ccg_fixtures")
        if path.is_relative_to(training):
            forbidden.add("ccg_cli")
        if path.is_relative_to(kernels) or path.is_relative_to(models):
            forbidden.update(applications)
        if path.is_relative_to(kernels):
            forbidden.add("ccg_models")
        loaders = {"__import__", "import_module", "importorskip"}
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                modules = [node.module] if node.level == 0 else []
                for alias in node.names:
                    if alias.name in loaders and alias.asname:
                        loaders.add(alias.asname)
                    if alias.name in KERNEL_DEPENDENCIES and node.module != "ccg_kernels.pytorch.backend":
                        modules.append(alias.name)
            elif isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant):
                loader = getattr(node.func, "id", None) or getattr(node.func, "attr", None)
                if loader not in loaders:
                    continue
                modules = [node.args[0].value]
            else:
                continue
            for module in modules:
                if isinstance(module, str) and module.partition(".")[0] in forbidden:
                    violations.append(f"{path.relative_to(ROOT)}:{node.lineno}: {module}")
    assert not violations, violations
