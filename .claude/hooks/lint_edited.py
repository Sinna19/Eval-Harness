"""PostToolUse hook: lint a Python file right after Claude edits it.

1. Sorts imports in that file (`ruff check --fix --select I`): safe, and it
   is a rule CI enforces.
2. Runs `ruff check` (the CI rules in ruff.toml) on that file. Any finding is
   sent back to Claude (exit 2) so it fixes it now, not after CI fails.

It does NOT run `ruff format`: formatting is not enforced in this repo yet and
most files are not ruff-formatted, so formatting on edit would bury each real
change under unrelated whitespace churn. It does not auto-remove unused
imports either, because mid-way through a change an import is often added a
step before the code that uses it.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import block, read_event, ruff_cmd, run  # noqa: E402

event = read_event()
path = (event.get("tool_input") or {}).get("file_path") or ""
if not path.endswith(".py") or not os.path.exists(path):
    sys.exit(0)

ruff = ruff_cmd()
if ruff is None:
    sys.exit(0)  # not installed: CI still lints; the session setup installs it

run(ruff + ["check", "--fix", "--select", "I", "--quiet", path])
result = run(ruff + ["check", "--quiet", path])
if result.returncode != 0:
    block(
        f"ruff found problems in {os.path.basename(path)} (CI will fail on these):\n"
        f"{(result.stdout + result.stderr).strip()}"
    )
