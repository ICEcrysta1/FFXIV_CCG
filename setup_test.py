"""隔离外部命令，验证安装入口的虚拟环境。"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from ccg_config.json import read_json

# 在安装依赖时停止或使用替身，测试不执行联网、系统安装或 GPU 依赖下载。
DEPENDENCY_INSTALL_REACHED = 73
FAKE_COMMAND = r'''
import os
import sys
from pathlib import Path
from ccg_config.json import write_json_line

root = Path.cwd()
command = Path(sys.argv[0])
arguments = sys.argv[1:]
write_json_line(root / "calls.jsonl", [str(command), arguments], append=True)

if command.name == "uname":
    print("Linux")
elif command.name == "uv":
    if os.environ.get("UV_PROJECT_ENVIRONMENT") != str(root / ".venv"):
        sys.exit(99)
    sys.exit(73)
elif command.name.startswith("python3"):
    if arguments[0] != "-c":
        sys.exit(99)
    environment = root / ".venv"
    code = arguments[1]
    if "sysconfig.get_path" in code and (root / "python_headers_missing").exists():
        version = "3.12" if command.name == "python3.12" else "3.14"
        print(f"缺少 Python 开发头文件：/usr/include/python{version}/Python.h，请先安装 python{version}-dev 后重新运行。", file=sys.stderr)
        sys.exit(1)
    if "sys._base_executable" in code:
        version_file = environment / "base_python"
        print(root / "commands" / (version_file.read_text() if version_file.exists() else "python3"))
    elif "sys.prefix" in code:
        if command.parent != environment / "bin" or not (environment / "pyvenv.cfg").exists():
            print(".venv 需要有效的 Python 3.12+ 虚拟环境", file=sys.stderr)
            sys.exit(1)
'''


class SetupTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.commands = self.root / "commands"
        self.commands.mkdir()
        project = Path(__file__).resolve().parent
        self.setup = self.root / "setup.sh"
        self.setup.write_bytes((project / "setup.sh").read_bytes())
        self.bash = shutil.which("bash")
        self.assertIsNotNone(self.bash)
        dirname = shutil.which("dirname")
        self.assertIsNotNone(dirname)
        (self.commands / "dirname").symlink_to(dirname)
        for name in ("python3", "python3.12", "rustc", "cargo", "cc", "uv", "uname"):
            path = self.commands / name
            path.write_text(f"#!{sys.executable}\n" + FAKE_COMMAND, encoding="utf-8")
            path.chmod(0o755)

    def prepare_environment(self):
        environment = self.root / ".venv"
        (environment / "bin").mkdir(parents=True)
        (environment / "bin/python3").symlink_to(self.commands / "python3")
        (environment / "pyvenv.cfg").touch()
        return environment

    def run_setup(self):
        # PATH 只含替身，避免测试意外调用真实 uv 或下载工具。
        result = subprocess.run(
            [self.bash, str(self.setup)], cwd=self.root,
            env={**os.environ, "PATH": str(self.commands)},
            capture_output=True, text=True, check=False,
        )
        calls = read_json(self.root / "calls.jsonl")
        return result, calls

    def assert_sync(self, result, calls, interpreter="python3"):
        self.assertEqual(result.returncode, DEPENDENCY_INSTALL_REACHED, result.stdout + result.stderr)
        self.assertEqual(calls[-1], [
            str(self.commands / "uv"),
            ["sync", "--locked", "--python", str(self.commands / interpreter),
             "--reinstall-package", "fight-engine-native"],
        ])

    def test_sync_uses_system_python_for_new_environment(self):
        result, calls = self.run_setup()
        self.assert_sync(result, calls)

    def test_sync_reuses_existing_environment_python_version(self):
        environment = self.prepare_environment()
        (environment / "base_python").write_text("python3.12")
        result, calls = self.run_setup()
        self.assert_sync(result, calls, "python3.12")

    def test_missing_python_headers_report_selected_interpreter_before_installation(self):
        (self.root / "python_headers_missing").touch()
        for interpreter, version in (("python3", "3.14"), ("python3.12", "3.12")):
            with self.subTest(interpreter=interpreter):
                if interpreter == "python3.12":
                    environment = self.prepare_environment()
                    (environment / "base_python").write_text(interpreter)
                (self.root / "calls.jsonl").unlink(missing_ok=True)
                result, calls = self.run_setup()
                self.assertEqual(result.returncode, 1)
                self.assertIn("Python.h", result.stderr)
                self.assertIn(f"python{version}-dev", result.stderr)
                self.assertEqual(Path(calls[-1][0]).name, interpreter)
                self.assertFalse(any(Path(command).name == "uv" for command, _ in calls))

    def test_missing_uv_reports_manual_install(self):
        (self.commands / "uv").unlink()
        result, _ = self.run_setup()
        self.assertEqual(result.returncode, 1)
        self.assertIn("缺少命令：uv", result.stderr)

    def test_rejects_windows_environment(self):
        (self.root / ".venv/Scripts").mkdir(parents=True)
        result, calls = self.run_setup()
        self.assertEqual(result.returncode, 1)
        self.assertIn("不是有效的 Linux 虚拟环境", result.stderr)
        self.assertFalse(any(Path(command).name == "uv" for command, _ in calls))

    def test_rejects_interpreter_outside_virtual_environment(self):
        environment = self.prepare_environment()
        (environment / "pyvenv.cfg").unlink()
        result, calls = self.run_setup()
        self.assertEqual(result.returncode, 1)
        self.assertIn("有效的 Python", result.stderr)
        self.assertFalse(any(Path(command).name == "uv" for command, _ in calls))

if __name__ == "__main__":
    unittest.main()
