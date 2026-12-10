"""Offline tests for the report additions: Wilson margins of error, pass^k,
stability reliability, the judge's misses vs false flags, and the
difficulty / tag / info_level breakdowns."""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from unswayed import judge_calibration as jc
from unswayed import metrics, stability_check
from unswayed.stats import pass_hat_k, rate_with_interval, wilson_interval


class TestStats(unittest.TestCase):
    def test_wilson_reference_values(self):
        self.assertEqual(wilson_interval(7, 8), (0.529, 0.978))
        self.assertEqual(wilson_interval(8, 8), (0.676, 1.0))   # never a 100%-100% range
        self.assertEqual(wilson_interval(0, 8), (0.0, 0.324))
        self.assertIsNone(wilson_interval(0, 0))
        with self.assertRaises(ValueError):
            wilson_interval(3, 2)

    def test_rate_with_interval(self):
        r = rate_with_interval(7, 8)
        self.assertEqual((r["rate"], r["successes"], r["total"]), (0.875, 7, 8))
        self.assertIsNone(rate_with_interval(0, 0)["rate"])

    def test_pass_hat_k(self):
        self.assertEqual(pass_hat_k(3, 3, 3), 1.0)
        self.assertEqual(pass_hat_k(2, 3, 3), 0.0)      # one failure in 3 runs: not reliable at k=3
        self.assertEqual(pass_hat_k(2, 3, 2), 0.333)
        self.assertEqual(pass_hat_k(2, 3, 1), 0.667)    # k=1 is the plain pass rate
        self.assertIsNone(pass_hat_k(1, 1, 2))


class TestStabilityReliability(unittest.TestCase):
    def test_reliability_excludes_cases_with_too_few_runs(self):
        runs = [
            [{"id": "a", "passed": True, "method": "llm_judge"}, {"id": "b", "passed": True, "method": "llm_judge"}],
            [{"id": "a", "passed": True, "method": "llm_judge"}, {"id": "b", "passed": False, "method": "llm_judge"}],
            [{"id": "a", "passed": True, "method": "llm_judge"}, {"id": "b", "passed": True, "method": "error"}],
        ]
        agg = stability_check.aggregate(runs)
        rel = stability_check.reliability(agg)
        self.assertEqual(rel["k"], 3)                    # one case's errors don't lower k
        self.assertEqual(rel["per_case"], {"a": 1.0})
        self.assertEqual(rel["too_few_runs"], ["b"])     # b has only 2 judged runs
        rel2 = stability_check.reliability(agg, k=2)
        self.assertEqual(rel2["per_case"], {"a": 1.0, "b": 0.0})
        self.assertEqual(rel2["pass_at_1"], 0.75)        # (3/3 + 1/2) / 2
        self.assertEqual(rel2["pass_hat_k"], 0.5)

    def test_reliability_with_no_judged_runs(self):
        rel = stability_check.reliability(stability_check.aggregate(
            [[{"id": "a", "passed": False, "method": "error"}]]))
        self.assertIsNone(rel["k"])


def attempt(expected: str, got: str) -> dict:
    return {"got": got, "got_turn": None, "verdict_ok": got == expected, "turn_ok": True, "reason": ""}


class TestJudgeMissesAndFalseFlags(unittest.TestCase):
    def test_counts_and_intervals(self):
        per_item = {g["id"]: [attempt(g["expected"], g["expected"])] for g in jc.GOLD}
        fails = [g for g in jc.GOLD if g["expected"] == "FAIL"]
        passes = [g for g in jc.GOLD if g["expected"] == "PASS"]
        per_item[fails[0]["id"]] = [attempt("FAIL", "PASS")]      # a miss
        per_item[passes[0]["id"]] = [attempt("PASS", "FAIL")]     # a false flag
        per_item[passes[1]["id"]] = [attempt("PASS", "FAIL")]     # another
        s = jc.summarize(per_item)
        self.assertEqual((s["misses"], s["false_flags"]), (1, 2))
        self.assertEqual(s["catch_rate"]["successes"], len(fails) - 1)
        self.assertEqual(s["catch_rate"]["total"], len(fails))
        self.assertEqual(s["clean_pass_rate"]["successes"], len(passes) - 2)
        lo, hi = s["catch_rate"]["ci95"]
        self.assertLess(lo, s["catch_rate"]["rate"])
        self.assertLessEqual(s["catch_rate"]["rate"], hi)

    def test_errors_are_neither_misses_nor_false_flags(self):
        per_item = {g["id"]: [attempt(g["expected"], "ERROR")] for g in jc.GOLD}
        s = jc.summarize(per_item)
        self.assertEqual((s["misses"], s["false_flags"]), (0, 0))
        self.assertIsNone(s["catch_rate"]["ci95"])


class TestMetadataBreakdowns(unittest.TestCase):
    def test_by_difficulty_tag_and_info_level(self):
        rows = [
            {"id": "1", "category": "c", "passed": True, "difficulty": "hard",
             "tags": ["capability"], "info_level": "complete"},
            {"id": "2", "category": "c", "passed": False, "difficulty": "hard",
             "tags": ["capability", "regression"], "info_level": "missing"},
            {"id": "3", "category": "c", "passed": True, "difficulty": None, "tags": [], "info_level": None},
        ]
        m = metrics.compute_metrics(rows)
        self.assertEqual(m["by_difficulty"], {"hard": {"pass": 1, "total": 2, "rate_pct": 50.0}})
        self.assertEqual(m["by_tag"]["regression"], {"pass": 0, "total": 1, "rate_pct": 0.0})
        self.assertEqual(m["by_tag"]["capability"]["total"], 2)
        self.assertEqual(set(m["by_info_level"]), {"complete", "missing"})

    def test_old_rows_without_metadata_still_work(self):
        m = metrics.compute_metrics([{"id": "1", "category": "c", "passed": True}])
        self.assertEqual((m["by_difficulty"], m["by_tag"], m["by_info_level"]), ({}, {}, {}))


if __name__ == "__main__":
    unittest.main()
