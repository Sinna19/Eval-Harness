"""SessionStart hook: in a fresh cloud (remote) session, install the package
and dev tools so the lint and test hooks can run. Does nothing on a local
machine, where you manage your own environment.
"""

import os
import subprocess
import sys

if os.environ.get("CLAUDE_CODE_REMOTE") != "true":
    sys.exit(0)

root = os.environ.get("CLAUDE_PROJECT_DIR", ".")
probe = subprocess.run([sys.executable, "-c", "import unswayed, litellm, ruff"], capture_output=True, cwd=root)
if probe.returncode == 0:
    sys.exit(0)
result = subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "-e", ".[dev]"], capture_output=True, text=True, cwd=root
)
if result.returncode != 0:
    print("unswayed setup: pip install -e .[dev] failed; lint/test hooks may not run.\n" + result.stderr[-1500:])
