#!/usr/bin/env bash
# 准备 Linux／WSL2 环境；根目录 .env 始终由 Python 的 python-dotenv 加载。
set -euo pipefail
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
for argument in "$@"; do
    case "$argument" in
        --help|-h)
            printf '用法：./setup.sh [--help]\n通过 uv 同步 Python 3.12+ 环境与 GPU 依赖，构建 Rust 状态机扩展。\n'
            exit 0 ;;
        *) printf '未知参数：%s\n' "$argument" >&2; exit 2 ;;
    esac
done
cd "$PROJECT_ROOT"
export PYTHONUTF8=1
[[ "$(uname -s)" == Linux ]] || { printf '开发与运行环境要求 Linux／WSL2。\n' >&2; exit 1; }
for executable in python3 uv rustc cargo cc; do
    command -v "$executable" >/dev/null || { printf '缺少命令：%s，请先安装后重新运行。\n' "$executable" >&2; exit 1; }
done
python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 12) else "需要 Python 3.12 或更新版本")'
PROJECT_PYTHON="$PROJECT_ROOT/.venv/bin/python3"
VENV_PYTHON="$(command -v python3)"
if [[ -e .venv && ! -d .venv ]] || [[ -d .venv/Scripts ]]; then
    printf '.venv 不是有效的 Linux 虚拟环境，请移走后重新运行。\n' >&2
    exit 1
fi
if [[ -x "$PROJECT_PYTHON" ]]; then
    "$PROJECT_PYTHON" -c 'import sys; sys.exit(0 if sys.prefix != sys.base_prefix and sys.version_info >= (3, 12) else ".venv 需要有效的 Python 3.12+ 虚拟环境，请移走后重新运行")'
    # 同步时沿用原解释器，避免默认 python3 升级后混用不同版本的依赖。
    VENV_PYTHON="$("$PROJECT_PYTHON" -c 'import sys; print(sys._base_executable)')"
fi
"$VENV_PYTHON" -c 'import sys, sysconfig
from pathlib import Path
header = Path(sysconfig.get_path("include")) / "Python.h"
sys.exit(0 if header.is_file() else f"缺少 Python 开发头文件：{header}，请先安装 python{sys.version_info.major}.{sys.version_info.minor}-dev 后重新运行。")'
# 扩展还依赖绑定目录之外的 Rust 源码和共享 schema。
UV_PROJECT_ENVIRONMENT="$PROJECT_ROOT/.venv" uv sync --locked --python "$VENV_PYTHON" --reinstall-package fight-engine-native
"$PROJECT_PYTHON" -c 'from ccg_kernels.pytorch.backend import torch; import onnxruntime; from ccg_runtime.engine.backend import InProcessEngine; engine = InProcessEngine("black_mage"); backend = engine.create_backend(max_history=0); backend.close(); engine.close(); print("torch:", torch.__version__, "CUDA:", torch.cuda.is_available()); print("ONNX providers:", onnxruntime.get_available_providers())'
if [[ ! -f .env ]]; then
    printf '请参考 .env.example 创建根目录 .env：cp .env.example .env\n'
fi
printf '环境准备完成，运行 ./ffxiv_ccg.sh 打开操作菜单。\n'
