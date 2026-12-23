"""Use a clean child process: the pytest process may already have loaded torch."""
import os
from pathlib import Path
import subprocess
import sys


def test_production_startup_and_two_analyses_in_fresh_process():
    root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env["QT_QPA_PLATFORM"] = "windows" if sys.platform == "win32" else "offscreen"
    result = subprocess.run([sys.executable, str(root / "tests/startup_check.py"), "cpu"],
                            cwd=root, env=env, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
