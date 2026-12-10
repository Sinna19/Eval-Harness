"""Lint + offline tests, as a gate. Two modes:

  check.py stop    Stop hook. Before Claude ends its turn, if any code, test,
                   suite or config file has changed, run `ruff check .` and the
                   offline unit tests. On failure Claude is told what failed
                   and keeps working instead of stopping. Runs at most once per
                   stop attempt (stop_hook_active), so it cannot loop forever.

  check.py commit  PreToolUse hook on Bash. If the command is a `git commit`,
                   run the same checks first and block the commit on failure.

The tests run with API keys blanked out, so a test that accidentally makes a
real model call fails loudly instead of quietly spending free-tier quota.
"""

import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import block, read_event, ruff_cmd, run  # noqa: E402

CODE_FILE = re.compile(r"\.(py|ya?ml|toml|cfg|json)$")
COMMIT = re.compile(r"(^|[;&|(]\s*|\s)git\s+(-\S+\s+)*commit\b")
KEYS = (
    "GROQ_API_KEY",
    "GEMINI_API_KEY",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "NVIDIA_NIM_API_KEY",
    "CLOUDFLARE_API_KEY",
    "TOGETHER_API_KEY",
    "MISTRAL_API_KEY",
)


def changed_code_files() -> list:
    status = run(["git", "status", "--porcelain", "--untracked-files=all"])
    if status.returncode != 0:
        return ["?"]  # not a git checkout: check anyway
    files = [line[3:].strip().strip('"') for line in status.stdout.splitlines()]
    return [f for f in files if CODE_FILE.search(f) and not f.startswith(("runs/", "results"))]


def checks() -> str | None:
    """Runs lint and tests. Returns a failure report, or None if all passed."""
    failures = []
    ruff = ruff_cmd()
    if ruff is None:
        failures.append('ruff is not installed, so lint did not run: pip install -e ".[dev]"')
    else:
        lint = run(ruff + ["check", "."])
        if lint.returncode != 0:
            failures.append("ruff check . failed:\n" + (lint.stdout + lint.stderr).strip()[-3000:])
    env = dict(os.environ, PYTHONWARNINGS="ignore", **{k: "" for k in KEYS})
    tests = run([sys.executable, "-m", "unittest", "discover", "-s", "tests"], env=env)
    if tests.returncode != 0:
        failures.append("Offline tests failed (python -m unittest discover -s tests):\n" + tests.stderr.strip()[-4000:])
    return "\n\n".join(failures) or None


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "stop"
    event = read_event()

    if mode == "commit":
        command = (event.get("tool_input") or {}).get("command") or ""
        if not COMMIT.search(command):
            sys.exit(0)
        report = checks()
        if report:
            block("Commit blocked: fix these first.\n\n" + report)
        sys.exit(0)

    # stop
    if event.get("stop_hook_active"):
        sys.exit(0)  # already re-prompted once this stop; don't loop
    if not changed_code_files():
        sys.exit(0)  # nothing code-related changed: nothing to check
    report = checks()
    if report:
        block(
            "Before finishing: lint/tests fail on the current changes. Fix them, "
            "or tell Ash plainly what still fails and why.\n\n" + report
        )


if __name__ == "__main__":
    main()
