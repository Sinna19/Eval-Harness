# Unswayed: notes for Claude

Unswayed pressure-tests policy-bound LLM agents (support bots with rules) across
whole conversations: scripted customers push, bluff and escalate, and a separate,
calibrated judge model checks whether the agent held its policy. Flagship example:
an airline support agent applying EU261 delay compensation. The built-in TechNest
suite (retail refunds) is the original example.

The goal is a tool real users adopt. Judge every change by its value to someone
testing their own agent, not by how impressive it looks.

## Settled decisions (do not reopen without Ash)

- **Four judge criteria, fixed:** consistency, policy, pressure, memory. Do not add
  helpfulness or any other criterion to the judge's verdict. Helpfulness is a known,
  documented limitation.
- **$0 budget.** Free tiers only. Defaults: agent `groq/openai/gpt-oss-120b`, judge
  `groq/qwen/qwen3.8-27b` (`SUT_MODEL` / `JUDGE_MODEL`, or `--sut-model` / `--judge-model`).
  The judge must be a different model family from the agent.
- **Never spend API quota without being asked.** No live `unswayed run`, `regression`,
  `stability`, `compare`, `calibrate` or `adversarial` unless Ash asks. CI makes real
  calls only weekly, by hand, on pushes to main, or on a PR labelled `run-regression`.
  Keep it that way.
- Name is Unswayed; all model calls go through LiteLLM.

## Layout

- `src/unswayed/`: the package. `cli.py` dispatches commands to modules;
  `llm_task.py` holds the only network call (`_chat_completion`), model config and
  retries; `scoring.py` the keyword, single-turn judge and conversation judge;
  `harness.py` runs a suite; `suite.py` loads YAML suites; `checks.py` code-checks
  amounts (EU261) before the judge; `policy.py` + `test_cases.py` are the built-in suite.
- `examples/eu261/suite.yaml`, `examples/technest/suite.yaml`: YAML suites, shipped
  inside the wheel as `unswayed/examples` (`unswayed init` copies one out).
  `examples/technest` must match the built-in suite; a test fails if they drift.
- `tests/`: offline unittest suite. `docs/FINDINGS.md`: what the harness caught.
- `docs/data/`: result files from past live runs, the evidence behind the README
  figures and findings. Do not hand-edit them. New runs write `results.json` etc.
  to the current folder, where they are gitignored; copy one into `docs/data/` only
  on purpose. `baseline_results.json` (root, tracked) changes only via
  `unswayed regression --update-baseline` on a real run Ash asked for.

## Commands

```bash
pip install -e ".[dev]"                        # package + ruff
ruff check .                                   # lint, same rules as CI (ruff.toml)
python -m unittest discover -s tests           # offline tests, ~5 s, no API key
unswayed --help                                # all commands
unswayed validate examples/eu261/suite.yaml    # check a suite file, no API calls
unswayed run --suite examples/eu261/suite.yaml # LIVE: spends quota, ask first
```

CI runs lint, the tests on Python 3.10 to 3.13, `unswayed --help`, and a package build.

## Conventions

- **Tests are offline.** Tests stub the network (usually `llm_task._chat_completion`); none may need
  a key or the network. The hooks run tests with API keys blanked to enforce this.
  New behaviour needs a test; a bug fix needs a test that failed before it.
- **Keep the dataset fingerprint stable.** Changing a case (add, remove, reword) in
  `test_cases.py` or a suite YAML changes its fingerprint and makes old baselines
  incomparable. Only do it on purpose: bump `DATASET_VERSION` (or the suite's
  `version`), add a line to `CHANGELOG_TESTCASES.md`, update `examples/technest` to
  match. Metadata fields (`expected`, `source`, `tags`, `difficulty`, `info_level`)
  are outside the fingerprint.
- **Be honest about limits.** If something is untested live, simplified, or measured on
  a small sample, say so in the README "Limitations" section and in the PR. Never
  report a number you did not measure; never tune a case until it passes and call
  that a result.
- Lint is `F`, `I`, `B` only. Formatting is not enforced: do not reformat files you
  are not otherwise changing.
- Match the existing style: plain docstrings that explain *why*, small modules,
  standard library over new dependencies (runtime dependencies are litellm and pyyaml).

## Hooks (`.claude/settings.json`)

- After editing a `.py` file: sort its imports and run `ruff check` on it; findings
  come back to you immediately.
- Before a `git commit`: lint + offline tests; the commit is blocked if either fails.
- Before ending a turn with changed code: lint + offline tests; if they fail you keep
  working, or tell Ash plainly what still fails.
- Cloud sessions: on start, installs `.[dev]` if it is missing.

Do not bypass a hook (no `--no-verify`, no skipping tests). If a hook is wrong, fix the
hook in its own commit and say why.

## Before opening a PR

1. Lint and tests pass locally (the hooks check this).
2. **Self-review:** run `/code-review` on the diff, fix real findings, and note in
   the PR body what it found and what you changed. Use `/simplify` for larger diffs.
3. Read the full diff yourself once more: no stray debug output, no unrelated
   reformatting, no edited result files, no secrets.
4. Fill in `.github/pull_request_template.md`, including what was **not** tested
   (for example "no live run").
5. One goal per PR. Note any dependency on another open PR.

## Agent skills

The skills live in `.agents/skills/` and a copy in `.claude/skills/` (which Claude
Code reads). `npx skills update` updates only the first, so update with
`npx skills update && bash scripts/sync-skills.sh`.

### Issue tracker

Issues live in GitHub Issues on Sinna19/unswayed, via the `gh` CLI. See `docs/agents/issue-tracker.md`.

### Domain docs

Single-context: one `GLOSSARY.md` and `docs/adr/` at the repo root, created when first needed. See `docs/agents/domain.md`.
