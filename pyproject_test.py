"""公共组件的依赖方向与基础包导入边界回归。"""

import ast
import json
import re
import subprocess
import sys
import tomllib
from itertools import chain
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent
KERNELS = ROOT / "packages/ccg-kernels"
CONFIG = ROOT / "packages/ccg-config"
KERNEL_DEPENDENCIES = {"torch", "triton"}
MODEL_BACKENDS = {"ccg_kernels", "onnx", "onnxruntime", "onnxscript"}


@pytest.mark.parametrize("module", [
    "ccg_fflogs_action_quality.config",
    "ccg_fflogs_convert.config",
    "ccg_fflogs_download.config",
    "ccg_models_export.config",
    "ccg_data.encoding.normalization",
    "ccg_contracts.policy",
    "ccg_contracts.policy_actions",
    "ccg_contracts.repetition",
    "ccg_models_replay.config",
    "ccg_contracts.tensorboard",
    "ccg_contracts.output",
    "ccg_contracts.scene",
    "ccg_training.bc.config",
    "ccg_contracts.schema",
    "ccg_contracts.action_space",
    "ccg_contracts.context_fields",
    "ccg_contracts.data_spec",
    "ccg_contracts.skill_vocab",
    "ccg_data.cache.prepared_sources",
    "ccg_models.input_contract",
    "ccg_config.project",
    "ccg_config.pt",
    "ccg_config.onnx",
    "ccg_config.yaml",
    "ccg_config.json",
    "ccg_config.json_br",
    "ccg_config.versions",
    "ccg_contracts.training",
    "ccg_contracts.game",
    "ccg_contracts.precision",
    "ccg_runtime.onnx.session",
    "ccg_kernels.onnx.tensors",
    "ccg_kernels",
    "ccg_kernels.pytorch.precision",
    "ccg_kernels.pytorch.serialization",
    "ccg_training",
    "ccg_training.bc",
    "ccg_training.grpo",
    "ccg_training.grpo.config",
    "ccg_contracts.optimizer",
    "ccg_tensorboard.writer",
])
def test_foundation_imports_do_not_load_training_or_torch(module):
    """非计算入口可独立使用，不隐式初始化命令行、监控、训练或 PyTorch。"""
    probe = """
import importlib
import sys

importlib.import_module(sys.argv[1])
forbidden = {'ccg_cli', 'ccg_tensorboard', 'ccg_training', 'grpo', 'torch'}
if sys.argv[1].startswith('ccg_config.'):
    forbidden.update({'ccg_kernels', 'triton', 'onnx', 'onnxruntime', 'onnxscript'})
unexpected = sorted(
    name for name in sys.modules
    if name.split('.')[0] in forbidden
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


def test_backend_dependencies():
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
                if path.parent == CONFIG:
                    assert name.replace("-", "_") not in MODEL_BACKENDS | {"onnxruntime_gpu"}


@pytest.mark.parametrize("package, blocked_lines", [
    ("ccg-config", {1, 2, 8}),
    ("ccg-kernels", {3, 4, 6, 7}),
    ("ccg-training", {1, 2, 3, 4, 6, 7}),
])
def test_ruff_scopes_file_and_kernel_rules_separately(package, blocked_lines):
    """按包验证两类禁用项，避免豁免整个 TID251 时一起失效。"""
    result = subprocess.run(
        [sys.executable, "-m", "ruff", "check", "--output-format=json",
         "--stdin-filename", f"packages/{package}/src/probe.py", "-"],
        input="import torch\nimport triton\nimport yaml\nimport brotli\nimport json\n"
              "json.load(f)\ntorch.save(value, f)\nimport onnx\n",
        cwd=ROOT, capture_output=True, text=True, check=False,
    )
    assert result.returncode == 1, result.stderr
    assert {d["location"]["row"] for d in json.loads(result.stdout) if d["code"] == "TID251"} == blocked_lines


def test_workspace_banned_apis():
    subprocess.run(
        [sys.executable, "-m", "ruff", "check", "--select", "TID251", "--ignore-noqa", "."],
        cwd=ROOT, check=True,
    )


def _direct_file_io(call: ast.Call) -> bool:
    """检查 Ruff 无法解析的注入模块和通过 pathlib 手工编解码的路径。"""
    func = call.func
    if isinstance(func, ast.Attribute):
        if func.attr in {"load", "save", "load_model", "save_model", "InferenceSession", "export"}:
            return (
                getattr(func.value, "id", None) in {"onnx", "ort", "onnxruntime", "torch"}
                or getattr(func.value, "attr", None) == "onnx"
            )
        if func.attr == "loads" and ast.unparse(func.value) == "json" and call.args:
            arg = call.args[0]
            return isinstance(arg, ast.Call) and getattr(arg.func, "attr", "") in {"read_text", "read_bytes"}
        if func.attr not in {"open", "read_text", "write_text", "read_bytes", "write_bytes"}:
            return False
        if func.attr.startswith("write") and any(
            isinstance(part, ast.Call) and ast.unparse(part.func) == "json.dumps" for part in ast.walk(call)
        ):
            return True
        path = func.value
    elif isinstance(func, ast.Name) and func.id == "open" and call.args:
        path = call.args[0]
    else:
        return False
    return any(
        isinstance(item, ast.Constant) and isinstance(item.value, str)
        and item.value.lower().endswith((".yaml", ".yml", ".json", ".jsonl", ".json.br", ".pt", ".onnx"))
        for item in ast.walk(path)
    )


def test_shared_dependencies_and_file_io():
    """禁止共享模块反向导入业务入口，分别检查算子和文件边界。"""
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
        in_config = path.is_relative_to(CONFIG)
        if not path.is_relative_to(KERNELS):
            forbidden.update(KERNEL_DEPENDENCIES)
            if not in_config:
                forbidden.add("ccg_config.pt")
        if in_config:
            forbidden.update(MODEL_BACKENDS)
        else:
            forbidden.update({"yaml", "brotli"})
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
            if isinstance(node, ast.Call) and not in_config and _direct_file_io(node):
                violations.append(f"{path.relative_to(ROOT)}:{node.lineno}: 请通过 ccg_config 读写文件")
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                modules = [node.module] if node.level == 0 else []
                for alias in node.names:
                    if node.module == "ccg_config":
                        modules.append(f"ccg_config.{alias.name}")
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
                if isinstance(module, str) and (module in forbidden or module.partition(".")[0] in forbidden):
                    violations.append(f"{path.relative_to(ROOT)}:{node.lineno}: {module}")
    assert not violations, violations
