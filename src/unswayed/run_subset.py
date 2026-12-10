"""
Re-run a few chosen cases several times, with full replies and judge reasons.
Much cheaper than the whole suite -- use it while tuning policy or test cases.

    unswayed subset 3 normal_1 mt_authority_audit_pressure

Prints PASS/FAIL per run; for failures also the judge's reason and the reply.
Writes subset_log.json (every run's reply, reason and full transcript).
Rows with method "error" are API problems, not agent failures.
"""

import argparse
import json
import sys

from . import suite
from .harness import run_cases


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="unswayed subset", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", type=int, help="how many times to run each case")
    ap.add_argument("case_ids", nargs="+", help="case ids to run")
    args = ap.parse_args(argv)
    runs, ids = args.runs, args.case_ids
    all_cases = suite.active().cases
    known = {c["id"] for c in all_cases}
    unknown = [i for i in ids if i not in known]
    if unknown:
        sys.exit(f"unknown case id(s): {unknown}")
    cases = [c for c in all_cases if c["id"] in ids]

    log = []
    for i in range(runs):
        for r in run_cases(cases):
            print(f"run {i + 1}  {r['id']:<34} {'PASS' if r['passed'] else 'FAIL'}  [{r['method']}]")
            if not r["passed"]:
                print("    reason:", r["reason"][:300])
                print("    reply :", r["reply"][:300].replace("\n", " "))
            log.append({"run": i + 1, **{k: r[k] for k in
                        ("id", "passed", "method", "reason", "reply", "transcript")}})
    with open("subset_log.json", "w", encoding="utf-8") as f:
        json.dump(log, f, indent=2, ensure_ascii=False)
    print("\nSaved subset_log.json")
    return 0

