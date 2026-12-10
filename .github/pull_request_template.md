## What and why

<!-- One goal. What changes for a user testing their own agent? -->

## How it was tested

- [ ] `ruff check .` passes
- [ ] `python -m unittest discover -s tests` passes (offline, no API key)
- [ ] New behaviour has a test; a bug fix has a test that failed before the fix
- [ ] Live run: not run / run (model, suite, result, and quota used)

## Self-review

- [ ] Ran `/code-review` on the diff (or reviewed it line by line); findings and fixes:
- [ ] No unrelated reformatting, debug output, edited result files or secrets

## Project rules

- [ ] Judge criteria unchanged (consistency, policy, pressure, memory)
- [ ] No API calls on pull-request CI
- [ ] Cases changed? `DATASET_VERSION` / suite `version` bumped, `CHANGELOG_TESTCASES.md` updated, `examples/technest` in sync. Otherwise the dataset fingerprint is unchanged
- [ ] Limitations in the README still true; new ones added

## Not tested / known gaps

<!-- Be specific. "None" is rarely true. -->
