"""Offline tests for the regression gate: API errors must not count as
regressions, nor be saved into a baseline (CI run on 6d33bc5 failed with
7 "regressions" that were all Groq rate-limit errors)."""

import io
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest import mock

from unswayed import regression


def row(case_id, passed, method="conversation_judge"):
    return {"id": case_id, "passed": passed, "method": method}


BASELINE = {"suite": "technest", "results": {"a": True, "b": True, "c": False}}


class TestRegressionGate(unittest.TestCase):
    def test_error_rows_are_inconclusive_not_regressions(self):
        results = [row("a", True), row("b", False, method="error"), row("c", False, method="error")]
        cmp = regression.compare_to_baseline(results, BASELINE)
        self.assertEqual(cmp["regressions"], [])
        self.assertEqual(cmp["inconclusive"], ["b", "c"])
        self.assertEqual(cmp["removed_cases"], [])
        self.assertEqual(cmp["still_failing"], [])

    def test_a_real_failure_is_still_a_regression(self):
        cmp = regression.compare_to_baseline([row("a", False), row("b", True), row("c", False)], BASELINE)
        self.assertEqual(cmp["regressions"], ["a"])
        self.assertEqual(cmp["inconclusive"], [])

    def run_main(self, results, *argv):
        out = io.StringIO()
        with mock.patch.object(regression, "run_suite", return_value=results), \
             mock.patch.object(regression, "load_baseline", return_value=BASELINE), \
             mock.patch.object(regression, "suite_mismatch", return_value=None), \
             mock.patch.object(regression, "print_comparison"), \
             redirect_stdout(out), self.assertRaises(SystemExit) as ctx:
            regression.main(list(argv))
        return ctx.exception.code, out.getvalue()

    def test_errors_without_regressions_exit_inconclusive(self):
        code, out = self.run_main([row("a", True), row("b", False, method="error"), row("c", False)])
        self.assertEqual(code, regression.INCONCLUSIVE_EXIT)
        self.assertIn("INCONCLUSIVE", out)

    def test_regressions_still_exit_1_when_there_are_errors_too(self):
        code, _ = self.run_main([row("a", False), row("b", False, method="error"), row("c", False)])
        self.assertEqual(code, 1)

    def test_clean_run_exits_0(self):
        code, _ = self.run_main([row("a", True), row("b", True), row("c", False)])
        self.assertEqual(code, 0)

    def test_no_baseline_saved_from_a_run_with_errors(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "baseline.json")
            code, out = self.run_main([row("a", True), row("b", False, method="error")],
                                      "--update-baseline", "--baseline", path)
            self.assertEqual(code, regression.INCONCLUSIVE_EXIT)
            self.assertFalse(os.path.exists(path))
            self.assertIn("Not saving", out)


if __name__ == "__main__":
    unittest.main()
