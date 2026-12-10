# Contributing to Unswayed

Thanks for taking a look. Bug reports, new test cases and "I tried this on my
agent and here is what happened" reports are all very welcome.

## Set up

```bash
git clone https://github.com/Sinna19/unswayed
cd unswayed
pip install -e ".[dev]"
```

## Before you open a pull request

```bash
ruff check .                          # lint (config in ruff.toml)
python -m unittest discover -s tests  # offline tests, no API key needed
```

Both run in CI on every pull request, on Python 3.10 to 3.13.

The regression job makes real model calls, so it does not run on every pull
request. A maintainer can add the `run-regression` label to run it.

## Changing test cases

The suite is versioned. If you add, remove or rewrite a case in
`src/unswayed/test_cases.py`, bump `DATASET_VERSION` and add a line to
`CHANGELOG_TESTCASES.md` saying why. See the docstring at the top of
`src/unswayed/test_cases.py`.

## Reporting a finding

If the harness got a verdict wrong (a false pass or a false fail), please
include the transcript and the judge's reason. Those reports are the most
useful thing you can send: see `docs/FINDINGS.md` for examples.
