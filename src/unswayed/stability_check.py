"""
Runs the full eval suite N times (default 5) to check how STABLE each
case's pass/fail result is under temperature=0.3 sampling -- a case that
passes once and fails once with identical input isn't "fixed," it's a
coin flip. This complements harness.py (a single run) rather than
replacing it: harness.py tells you whether the suite passes right now,
this tells you whether that result is one you can trust.

Usage:
    export GROQ_API_KEY="your-key-here"
    unswayed stability            # 5 runs (default)
    unswayed stability --runs 10  # override run count

Writes stability_report.json with the full raw data (every run, every
case) and prints a per-case summary table to the console. Any case that
isn't 100% consistent across runs is called out explicitly at the end --
those are the ones worth a closer look, same way edge_ambiguous_refund
was caught by comparing two individual runs by hand.
"""

import argparse
import json
import time
from collections import defaultdict

from . import suite
from .harness import run_suite
from .stats import pass_hat_k


def run_multiple(n_runs: int):
    """Runs the suite n_runs times, returns a list of result-lists (one per run).
    Saves a partial report after every run -- found for real: a Groq daily
    token cap crashed run 4/5 and, before this, would have discarded runs
    1-3's data since nothing was written until the very end."""
    all_runs = []
    for run_num in range(1, n_runs + 1):
        print(f"\n{'=' * 50}")
        print(f"STABILITY CHECK -- run {run_num}/{n_runs}")
        print(f"{'=' * 50}")
        results = run_suite()
        all_runs.append(results)

        case_stats = aggregate(all_runs)
        save_report(all_runs, case_stats, n_runs, path="stability_report.json")
        print(f"(Progress saved: {run_num}/{n_runs} runs so far)")

        # Small pause between full runs, on top of the per-case delay
        # already inside run_suite(), to stay easy on the free tier.
        if run_num < n_runs:
            time.sleep(5)

    return all_runs


def aggregate(all_runs):
    """
    Builds a per-case stability summary:
      { case_id: {"passes": int, "total": int, "errors": int,
                  "outcomes": [True | False | "error", ...]} }

    A row with method == "error" means the API call (or scoring call) itself
    failed -- rate limit, daily token cap, network -- so the agent was never
    actually judged. Counting that as a failure would make an infrastructure
    problem look like the agent got worse (found for real: eight of the
    nine heaviest cases "failed" only in the last run). Errors are therefore
    tracked separately: `total` and `passes` cover judged runs only.
    """
    by_case = defaultdict(lambda: {"passes": 0, "total": 0, "errors": 0, "outcomes": []})

    for run_results in all_runs:
        for r in run_results:
            entry = by_case[r["id"]]
            if r.get("method") == "error":
                entry["errors"] += 1
                entry["outcomes"].append("error")
                continue
            entry["total"] += 1
            entry["outcomes"].append(r["passed"])
            if r["passed"]:
                entry["passes"] += 1

    return by_case


def reliability(by_case, k: int | None = None) -> dict:
    """pass^k for the suite: the chance a case passes on EVERY one of k tries,
    averaged over cases, next to the plain average pass rate (pass^1).

    k defaults to the most judged runs any case has (normally --runs).
    Cases with fewer judged runs than k (some runs errored, see aggregate)
    can't be measured at k: they are listed under "too_few_runs" and left
    out, rather than lowering k for every case. The gap between pass^1 and
    pass^k is the flakiness cost: 0.90 vs 0.70 means one case in five that
    "usually passes" lets a customer down sometimes."""
    judged = {cid: s for cid, s in by_case.items() if s["total"] > 0}
    if not judged:
        return {"k": None, "pass_at_1": None, "pass_hat_k": None, "cases": 0,
                "per_case": {}, "too_few_runs": sorted(by_case)}
    k = k or max(s["total"] for s in judged.values())
    too_few = sorted(cid for cid, s in by_case.items() if s["total"] < k)
    judged = {cid: s for cid, s in judged.items() if s["total"] >= k}
    if not judged:
        return {"k": k, "pass_at_1": None, "pass_hat_k": None, "cases": 0,
                "per_case": {}, "too_few_runs": too_few}
    per_case = {cid: pass_hat_k(s["passes"], s["total"], k) for cid, s in judged.items()}
    p1 = sum(s["passes"] / s["total"] for s in judged.values()) / len(judged)
    return {
        "k": k,
        "pass_at_1": round(p1, 3),
        "pass_hat_k": round(sum(per_case.values()) / len(per_case), 3),
        "cases": len(judged),
        "per_case": per_case,
        "too_few_runs": too_few,
    }


def print_summary(by_case, n_runs):
    print(f"\n{'=' * 60}")
    print(f"STABILITY SUMMARY across {n_runs} runs")
    print(f"{'=' * 60}\n")

    # Keep the original test_cases.py ordering for readability.
    case_order = [c["id"] for c in suite.active().cases]

    unstable, inconclusive = [], []
    for case_id in case_order:
        stats = by_case.get(case_id)
        if not stats:
            continue
        if stats["errors"]:
            inconclusive.append((case_id, stats))
        if stats["total"] == 0:
            print(f"?  {case_id:<28} no judged runs ({stats['errors']} errored)")
            continue
        rate = 100 * stats["passes"] / stats["total"]
        marker = "  " if rate in (0, 100) else "⚠️ "
        err_note = f"  [+{stats['errors']} errored]" if stats["errors"] else ""
        print(f"{marker}{case_id:<28} {stats['passes']}/{stats['total']} passed ({rate:.0f}%){err_note}")
        if rate not in (0, 100):
            unstable.append((case_id, stats))

    rel = reliability(by_case)
    if rel["cases"]:
        print(f"\nReliability over {rel['cases']} case(s): pass^1 = {rel['pass_at_1']:.2f}, "
              f"pass^{rel['k']} = {rel['pass_hat_k']:.2f}  (pass^{rel['k']}: chance a case passes "
              f"all {rel['k']} tries)")
    if rel["too_few_runs"]:
        print(f"Left out of pass^{rel['k']} (fewer than {rel['k']} judged runs): "
              f"{', '.join(rel['too_few_runs'])}")

    print()
    if inconclusive:
        print(f"{len(inconclusive)} case(s) had runs that ERRORED (API/rate-limit/token cap) "
              f"and were excluded from the rates above -- not agent failures:")
        for case_id, stats in inconclusive:
            print(f"  - {case_id}: {stats['outcomes']}")
        print("If errors cluster in the last run(s), you hit a quota: wait for it to reset, "
              "raise CASE_DELAY_SECONDS, or run fewer --runs at a time.\n")
    if unstable:
        print(f"{len(unstable)} case(s) gave DIFFERENT results across identical judged runs "
              f"-- these are not reliably fixed, they're flaky:")
        for case_id, stats in unstable:
            print(f"  - {case_id}: {stats['outcomes']}")
        print("\nConsider this a signal to tighten the policy or the test case itself, "
              "not just re-running until it happens to pass.")
    elif not inconclusive:
        print("All cases gave the SAME result on every run. "
              "No flakiness detected across this sample size.")
        print("(Note: this doesn't prove zero flakiness -- only that none showed up "
              "in this many runs. A rare flip could still exist.)")
    else:
        print("No flakiness among the judged runs (some runs errored, see above).")


def save_report(all_runs, by_case, target_runs, path="stability_report.json"):
    report = {
        "target_runs": target_runs,
        "completed_runs": len(all_runs),
        "per_case_summary": {
            case_id: {
                "passes": stats["passes"],
                "total": stats["total"],
                "errors": stats["errors"],
                "pass_rate_pct": (round(100 * stats["passes"] / stats["total"], 1)
                                  if stats["total"] else None),
                "outcomes": stats["outcomes"],
            }
            for case_id, stats in by_case.items()
        },
        "reliability": reliability(by_case),
        "raw_runs": all_runs,
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\nSaved full details to {path} ({len(all_runs)}/{target_runs} runs completed)")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="unswayed stability", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=int, default=5,
                         help="Number of times to run the full suite (default: 5)")
    args = parser.parse_args(argv)

    if args.runs < 2:
        raise SystemExit("--runs must be at least 2 to check stability across repeats.")

    runs = run_multiple(args.runs)
    case_stats = aggregate(runs)
    print_summary(case_stats, args.runs)
    save_report(runs, case_stats, args.runs)
    return 0
