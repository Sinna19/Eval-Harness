"""The `unswayed` command.

    unswayed run                      full suite -> results.json / results.csv
    unswayed run --cases normal_1     chosen cases only
    unswayed subset 3 normal_1        re-run cases N times with replies and reasons
    unswayed calibrate                grade the judge on gold transcripts
    unswayed regression               fail if a baseline-passing case now fails
    unswayed stability --runs 3       repeat the suite, flag cases that flip
    unswayed compare MODEL MODEL ...  same suite and judge, one row per agent model
    unswayed adversarial              LLM-generated variants of the adversarial cases

--suite FILE runs your own YAML suite instead of the built-in one:

    unswayed init                                 copy the EU261 example to ./suite.yaml
    unswayed run --suite suite.yaml
    unswayed validate examples/eu261/suite.yaml   check a suite file, no API calls

--sut-model and --judge-model work with every command. Run
`unswayed <command> --help` for a command's own options.
"""

import argparse
import importlib
import os
import sys

from . import __version__

# command -> (module, one-line help)
COMMANDS = {
    "run": ("harness", "run the suite and write results.json / results.csv"),
    "subset": ("run_subset", "re-run chosen cases N times, with full replies and reasons"),
    "calibrate": ("judge_calibration", "grade the judge on hand-labelled gold transcripts"),
    "regression": ("regression", "compare a fresh run with the saved baseline (CI gate)"),
    "stability": ("stability_check", "repeat the suite and flag cases that flip"),
    "compare": ("compare_models", "run several agent models under one fixed judge"),
    "adversarial": ("generate_adversarial", "generate and run variants of the adversarial cases"),
    "init": ("init_suite", "copy an example suite to ./suite.yaml to start your own"),
    "validate": ("suite", "check a YAML suite file and print what it contains (no API calls)"),
}

# Options every command accepts. They are applied as environment variables
# BEFORE the command's module is imported, because llm_task and scoring read
# SUT_MODEL / JUDGE_MODEL at import time.
MODEL_OPTIONS = {"--sut-model": "SUT_MODEL", "--judge-model": "JUDGE_MODEL"}


def _usage() -> str:
    width = max(len(c) for c in COMMANDS)
    lines = ["usage: unswayed <command> [options]", "", "commands:"]
    lines += [f"  {name:<{width}}  {help_}" for name, (_, help_) in COMMANDS.items()]
    lines += ["", "global options (any command):",
              "  --sut-model MODEL    LiteLLM model string for the agent under test",
              "  --judge-model MODEL  LiteLLM model string for the judge",
              "  --suite FILE         YAML suite to run instead of the built-in one",
              "", "Run `unswayed <command> --help` for that command's options."]
    return "\n".join(lines)


# Commands whose own parsers also declare the model options (they show them
# in --help, and `compare` passes the judge on to every run it starts).
# For the others the options are removed after being applied.
KEEPS_MODEL_OPTIONS = {"run", "compare"}


def _apply_model_options(command: str, args: list) -> list:
    """Sets SUT_MODEL / JUDGE_MODEL from --sut-model / --judge-model."""
    pre = argparse.ArgumentParser(add_help=False)
    for flag in MODEL_OPTIONS:
        pre.add_argument(flag)
    known, remaining = pre.parse_known_args(args)
    for flag, env in MODEL_OPTIONS.items():
        value = getattr(known, flag.lstrip("-").replace("-", "_"))
        if value:
            os.environ[env] = value
    return args if command in KEEPS_MODEL_OPTIONS else remaining


# Commands that ignore --suite: calibrate grades the judge on its own
# built-in gold transcripts, validate takes the file as its argument, and
# init writes a suite rather than reading one.
NO_SUITE_OPTION = {"calibrate", "validate", "init"}


def _apply_suite_option(command: str, args: list) -> list:
    """Sets UNSWAYED_SUITE from --suite FILE (or --suite=FILE) and removes the
    option. Validated here so a typo fails before any API call is made."""
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--suite")
    known, remaining = pre.parse_known_args(args)
    if not known.suite:
        return args
    if command in NO_SUITE_OPTION:
        raise SystemExit(f"unswayed {command} does not take --suite")
    from .suite import SuiteError, load_suite
    try:
        load_suite(known.suite)
    except (OSError, SuiteError) as e:
        raise SystemExit(f"unswayed: bad --suite file: {e}") from e
    os.environ["UNSWAYED_SUITE"] = os.path.abspath(known.suite)
    return remaining


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help", "help"):
        print(_usage())
        return 0
    if argv[0] in ("-V", "--version"):
        print(f"unswayed {__version__}")
        return 0

    command, rest = argv[0], argv[1:]
    if command not in COMMANDS:
        print(f"unswayed: unknown command {command!r}\n\n{_usage()}", file=sys.stderr)
        return 2

    rest = _apply_suite_option(command, rest)
    rest = _apply_model_options(command, rest)
    module = importlib.import_module(f"unswayed.{COMMANDS[command][0]}")
    code = module.main(rest)
    return code or 0
