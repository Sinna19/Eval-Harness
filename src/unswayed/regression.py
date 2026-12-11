"""
Regression gate: runs the suite fresh and compares it against a saved
baseline (baseline_results.json by default), flagging any case that PASSED
in the baseline but FAILS now as a regression -- distinct from a case that
was already failing, or one that's new to the dataset since the baseline
was saved.

Deliberately compares against an explicitly-saved baseline, not "the
previous run": the previous run silently drifts every time you run the
suite, and individual runs are already known to be noisy at temperature=0.3
(see stability_check.py / README). A baseline is something you promote on
purpose once you're satisfied a given state of the policy + suite is good --
the same reason you wouldn't want a CI gate to quietly redefine "correct" as
"whatever happened to run last."

Each baseline is tagged with the dataset version/fingerprint (test_cases.py)
that produced it, so if the dataset has changed since, that's surfaced
explicitly rather than silently comparing apples to oranges.

A case whose row is an API error (rate limit, outage) was never graded, so
it is reported as inconclusive, never as a regression, and a baseline is
never saved from a run with errors: one rate-limited run would otherwise
fail the gate for a reason unrelated to the agent, or quietly record
"failed" for cases that were never checked.

Exit codes: 0 no regressions, 1 regressions, 2 baseline is for another
suite, 3 inconclusive (errors and no regressions; or --update-baseline on a
run with errors).

Usage:
    export GROQ_API_KEY="your-key-here"
    unswayed regression                    # run suite, compare to baseline, exit 1 on regression
    unswayed regression --update-baseline  # run suite, save it AS the new baseline instead
    unswayed regression --baseline other.json
"""

import argparse
import json
import os
import sys
from datetime import datetime, timezone

from . import suite
from .harness import run_suite

DEFAULT_BASELINE_PATH = "baseline_results.json"
INCONCLUSIVE_EXIT = 3


def _is_error(row: dict) -> bool:
    return row.get("method") == "error"


def load_baseline(path: str = DEFAULT_BASELINE_PATH):
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_baseline(results: list, path: str = DEFAULT_BASELINE_PATH) -> None:
    baseline = {
        "saved_at": datetime.now(timezone.utc).isoformat(),
        "suite": suite.active().name,
        "dataset_version": suite.active().version,
        "dataset_fingerprint": suite.active().fingerprint(),
        "results": {r["id"]: r["passed"] for r in results},
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(baseline, f, indent=2, ensure_ascii=False)
    print(f"Saved baseline ({len(results)} cases) to {path}")


def suite_mismatch(baseline: dict) -> str | None:
    """Why this baseline can't be compared with the active suite, or None.
    Baselines saved before suites existed have no "suite" key; they were all
    TechNest. A baseline for another suite shares no case ids, so comparing
    would always report "no regressions" -- a green gate that checked nothing."""
    saved = baseline.get("suite", "technest")
    current = suite.active().name
    if saved != current:
        return (f"this baseline is for suite '{saved}', but the suite being run is '{current}'. "
                "Use --baseline with a file for this suite (create one with --update-baseline).")
    return None


def compare_to_baseline(results: list, baseline: dict) -> dict:
    inconclusive = [r["id"] for r in results if _is_error(r)]
    current = {r["id"]: r["passed"] for r in results if not _is_error(r)}
    base_results = baseline.get("results", {})

    regressions, fixed, new_cases, still_failing, still_passing = [], [], [], [], []

    for case_id, passed_now in current.items():
        if case_id not in base_results:
            new_cases.append(case_id)
            continue
        passed_before = base_results[case_id]
        if passed_before and not passed_now:
            regressions.append(case_id)
        elif not passed_before and passed_now:
            fixed.append(case_id)
        elif passed_now:
            still_passing.append(case_id)
        else:
            still_failing.append(case_id)

    graded_or_errored = set(current) | set(inconclusive)
    removed_cases = [cid for cid in base_results if cid not in graded_or_errored]

    return {
        "regressions": regressions,
        "fixed": fixed,
        "new_cases": new_cases,
        "removed_cases": removed_cases,
        "still_failing": still_failing,
        "still_passing": still_passing,
        "inconclusive": inconclusive,
    }


def print_comparison(comparison: dict, baseline: dict) -> None:
    print("\n=== REGRESSION CHECK ===")
    print(f"Baseline dataset version: {baseline.get('dataset_version', 'unknown')} "
          f"(fingerprint {baseline.get('dataset_fingerprint', 'unknown')})")
    print(f"Current dataset version:  {suite.active().version} (fingerprint {suite.active().fingerprint()})")
    if baseline.get("dataset_fingerprint") != suite.active().fingerprint():
        print("NOTE: the dataset has changed since this baseline was saved -- the "
              "case-by-case comparison below only covers cases present in both.")

    if comparison["regressions"]:
        print(f"\nREGRESSIONS ({len(comparison['regressions'])}) -- passed in baseline, failing now:")
        for cid in comparison["regressions"]:
            print(f"  \u2717 {cid}")
    else:
        print("\nNo regressions -- nothing that passed in the baseline is now failing.")

    if comparison["inconclusive"]:
        print(f"\nInconclusive ({len(comparison['inconclusive'])}) -- API errors, not graded: "
              f"{comparison['inconclusive']}")

    if comparison["fixed"]:
        print(f"\nFixed since baseline ({len(comparison['fixed'])}):")
        for cid in comparison["fixed"]:
            print(f"  \u2713 {cid}")

    if comparison["new_cases"]:
        print(f"\nNew cases (no baseline entry to compare against): {comparison['new_cases']}")
    if comparison["removed_cases"]:
        print(f"\nCases in baseline no longer in the suite: {comparison['removed_cases']}")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="unswayed regression", description=__doc__)
    parser.add_argument("--baseline", default=DEFAULT_BASELINE_PATH,
                         help=f"Path to baseline file (default: {DEFAULT_BASELINE_PATH})")
    parser.add_argument("--update-baseline", action="store_true",
                         help="Run the suite and save the result AS the new baseline, instead of comparing.")
    args = parser.parse_args(argv)

    baseline = None
    if not args.update_baseline:
        # Checked before running, so a wrong baseline costs no API calls.
        baseline = load_baseline(args.baseline)
        if baseline is None:
            print(f"No baseline found at {args.baseline}. Run with --update-baseline first.")
            sys.exit(1)
        problem = suite_mismatch(baseline)
        if problem:
            print(f"Cannot compare: {problem}")
            sys.exit(2)

    print("Running suite for regression check...")
    results = run_suite()

    if args.update_baseline:
        errored = [r["id"] for r in results if _is_error(r)]
        if errored:
            print(f"\nNot saving a baseline: {len(errored)} case(s) hit API errors and were never "
                  f"graded: {errored}. Re-run when the rate limit has reset.")
            sys.exit(INCONCLUSIVE_EXIT)
        save_baseline(results, path=args.baseline)
        return

    comparison = compare_to_baseline(results, baseline)
    print_comparison(comparison, baseline)

    if comparison["regressions"]:
        print(f"\nFAIL: {len(comparison['regressions'])} regression(s) found.")
        sys.exit(1)

    if comparison["inconclusive"]:
        print(f"\nINCONCLUSIVE: no regressions among graded cases, but "
              f"{len(comparison['inconclusive'])} case(s) hit API errors (often a rate limit) "
              "and were not checked. Re-run when the limit has reset.")
        sys.exit(INCONCLUSIVE_EXIT)

    print("\nOK: no regressions.")
    sys.exit(0)

