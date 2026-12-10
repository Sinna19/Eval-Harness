"""Shared helpers for the Claude Code hooks in this folder.

Hooks get a JSON event on stdin. Exit 0 = carry on. Exit 2 = block, and
stderr is shown to Claude so it can fix the problem.
"""

import json
import os
import shutil
import subprocess
import sys

ROOT = os.environ.get("CLAUDE_PROJECT_DIR") or os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)


def read_event() -> dict:
    try:
        return json.load(sys.stdin)
    except (ValueError, OSError):
        return {}


def ruff_cmd() -> list | None:
    """`ruff` if it is on PATH, else `python -m ruff` if installed, else None."""
    if shutil.which("ruff"):
        return ["ruff"]
    probe = subprocess.run([sys.executable, "-m", "ruff", "--version"], capture_output=True, cwd=ROOT)
    return [sys.executable, "-m", "ruff"] if probe.returncode == 0 else None


def run(cmd: list, env: dict | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, env=env)


def block(message: str) -> None:
    print(message, file=sys.stderr)
    sys.exit(2)
