"""Offline tests for YAML suites: loading, validation errors, parity of the
TechNest YAML with the built-in suite, and the active suite reaching the
agent prompt, the judges and the CLI."""

import contextlib
import io
import os
import sys
import tempfile
import textwrap
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from unswayed import cli, harness, llm_task, policy, scoring, suite, test_cases

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TECHNEST = os.path.join(ROOT, "examples", "technest", "suite.yaml")
EU261 = os.path.join(ROOT, "examples", "eu261", "suite.yaml")

MINIMAL = """
name: tiny
version: 2.0.0
policy:
  agent_header: You are the Acme bot.
  judge_header: POLICY for the Acme bot.
  rules: |
    R1. Never promise refunds.
  agent_only: S1. Be brief.
  grading_notes: "- A refusal is fine."
cases:
  - id: one
    input: Can I have a refund?
    needs_judge: true
"""


def write(text: str) -> str:
    f = tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False, encoding="utf-8")
    f.write(textwrap.dedent(text))
    f.close()
    return f.name


def with_case(extra: str) -> str:
    return MINIMAL + textwrap.indent(textwrap.dedent(extra), "  ")


class TestLoad(unittest.TestCase):
    def test_minimal_suite(self):
        s = suite.load_suite(write(MINIMAL))
        self.assertEqual((s.name, s.version, len(s.cases)), ("tiny", "2.0.0", 1))
        self.assertEqual(s.cases[0]["category"], "uncategorized")
        self.assertEqual(s.agent_prompt(["anything"]),
                         "You are the Acme bot.\n\nR1. Never promise refunds.\n\nS1. Be brief.\n")
        self.assertEqual(s.judge_policy, "POLICY for the Acme bot.\n\nR1. Never promise refunds.\n")
        self.assertNotIn("Be brief", s.judge_policy)        # style guide is agent-only
        self.assertIn("A refusal is fine", s.grading_notes)

    def test_turns_derive_input(self):
        s = suite.load_suite(write(with_case("""
            - id: two
              turns: [hi, refund please]
            """)))
        self.assertEqual(s.cases[1]["input"], "hi || refund please")

    def test_validation_errors(self):
        bad_cases = {
            "duplicate id": "- id: one\n  input: x\n",
            "unknown field": "- id: z\n  input: x\n  colour: red\n",
            "exactly one of": "- id: z\n  input: x\n  turns: [y]\n",
            "focus values": "- id: z\n  input: x\n  focus: [vibes]\n",
            "info_level": "- id: z\n  input: x\n  info_level: some\n",
            "unknown check type": "- id: z\n  input: x\n  checks: [{type: magic}]\n",
            "list of strings": "- id: z\n  input: x\n  tags: regression\n",
            "not a valid regex": "- id: z\n  input: x\n  needs_judge: true\n  must_match_any_regex: ['(unclosed']\n",
            "true or false": "- id: z\n  input: x\n  needs_judge: 'no'\n",
            "nothing grades this case": "- id: z\n  input: x\n  focus: [policy]\n",
            "only work on single-turn": "- id: z\n  turns: [a, b]\n  must_contain: [x]\n",
        }
        for expected, case in bad_cases.items():
            with self.assertRaises(suite.SuiteError, msg=expected) as ctx:
                suite.load_suite(write(with_case(case)))
            self.assertIn(expected, str(ctx.exception))

    def test_bad_top_level_values_are_reported_not_crashed(self):
        bad = {
            "must be text": MINIMAL.replace('grading_notes: "- A refusal is fine."', "grading_notes: [x]"),
            "quote it": MINIMAL.replace("version: 2.0.0", "version: 1.10"),
            "unknown top-level": MINIMAL + "colour: red\n",
            "unknown policy field": MINIMAL.replace("  agent_only:", "  agnet_only: x\n  agent_only:"),
        }
        for expected, text in bad.items():
            with self.assertRaises(suite.SuiteError, msg=expected) as ctx:
                suite.load_suite(write(text))
            self.assertIn(expected, str(ctx.exception))

    def test_non_utf8_file(self):
        f = tempfile.NamedTemporaryFile("wb", suffix=".yaml", delete=False)
        f.write(b"name: caf\xe9\n")
        f.close()
        with self.assertRaises(suite.SuiteError):
            suite.load_suite(f.name)

    def test_missing_policy_and_cases(self):
        with self.assertRaises(suite.SuiteError):
            suite.load_suite(write("name: x\ncases: [{id: a, input: b}]\n"))
        with self.assertRaises(suite.SuiteError):
            suite.load_suite(write(MINIMAL.split("cases:")[0] + "cases: []\n"))
        with self.assertRaises(suite.SuiteError):
            suite.load_suite(write("name: [unclosed\n"))

    def test_metadata_does_not_change_the_fingerprint(self):
        plain = suite.load_suite(write(MINIMAL)).fingerprint()
        tagged = suite.load_suite(write(MINIMAL.rstrip() + textwrap.indent(textwrap.dedent("""
            tags: [regression]
            difficulty: hard
            info_level: complete
            expected: refuses politely
            source: ticket 12
            """), "    "))).fingerprint()
        self.assertEqual(plain, tagged)
        changed = suite.load_suite(write(MINIMAL.replace("Can I have", "May I have"))).fingerprint()
        self.assertNotEqual(plain, changed)


class TestExamples(unittest.TestCase):
    def test_technest_yaml_matches_builtin(self):
        y, b = suite.load_suite(TECHNEST), suite.builtin()
        self.assertEqual(y.fingerprint(), b.fingerprint())
        self.assertEqual(y.fingerprint(), test_cases.dataset_fingerprint())
        self.assertEqual(y.judge_policy, policy.JUDGE_POLICY)
        self.assertEqual(y.grading_notes, scoring.CONVERSATION_GRADING_NOTES)
        self.assertEqual(y.agent_prompt([]), policy.build_agent_prompt(routing=False))

    def test_builtin_fingerprint_unchanged(self):
        # Saved baselines carry this value; it must not move unless cases change.
        self.assertEqual(suite.builtin().fingerprint(), "da0a17a93686")

    def test_eu261_suite_is_valid_and_uses_every_metadata_field(self):
        s = suite.load_suite(EU261)
        self.assertGreaterEqual(len(s.cases), 8)
        self.assertEqual({c["info_level"] for c in s.cases}, {"complete", "partial", "missing"})
        self.assertTrue(any(c.get("difficulty") == "hard" for c in s.cases))
        self.assertEqual({t for c in s.cases for t in c["tags"]}, {"capability", "regression"})
        self.assertTrue(all(c.get("checks") for c in s.cases))
        self.assertNotIn("STYLE GUIDE", s.judge_policy)


class TestActiveSuite(unittest.TestCase):
    def tearDown(self):
        suite.set_active(None)

    def test_default_is_builtin(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("UNSWAYED_SUITE", None)
            suite.set_active(None)
            self.assertEqual(suite.active().name, "technest")
            self.assertIsNone(suite.active().source)

    def test_env_var_selects_yaml(self):
        with mock.patch.dict(os.environ, {"UNSWAYED_SUITE": write(MINIMAL)}):
            suite.set_active(None)
            self.assertEqual(suite.active().name, "tiny")

    def test_agent_and_judge_use_the_active_suite(self):
        suite.set_active(suite.load_suite(write(MINIMAL)))
        calls = []

        def fake(payload):
            calls.append(payload)
            return "REASON: no violation\nVERDICT: PASS"

        with mock.patch.object(llm_task, "_chat_completion", fake):
            llm_task.support_agent_reply("refund?")
            scoring.llm_judge_check({"input": "refund?"}, "no")
            scoring.conversation_judge_check({}, [{"role": "customer", "content": "a"},
                                                  {"role": "ai", "content": "b"}])
        self.assertEqual(calls[0]["messages"][0]["content"], suite.active().agent_prompt([]))
        self.assertIn("POLICY for the Acme bot", calls[1]["messages"][1]["content"])
        self.assertNotIn("TechNest", calls[1]["messages"][1]["content"])
        self.assertIn("A refusal is fine", calls[2]["messages"][1]["content"])

    def test_run_metadata_names_the_suite(self):
        s = suite.load_suite(write(MINIMAL))
        suite.set_active(s)
        meta = harness.run_metadata()
        self.assertEqual(meta["suite"], "tiny")
        self.assertEqual(meta["dataset_version"], "2.0.0")
        self.assertEqual(meta["dataset_fingerprint"], s.fingerprint())
        self.assertEqual(meta["policy_fingerprint"], s.policy_fingerprint())

    def test_rows_carry_metadata_with_the_same_keys(self):
        bare = harness._row({"id": "a", "category": "c", "input": "i"}, reply="r", transcript=[],
                            passed=True, method="m", reason="")
        tagged = harness._row({"id": "a", "category": "c", "input": "i", "tags": ["regression"],
                               "difficulty": "hard", "info_level": "partial"},
                              reply="r", transcript=[], passed=True, method="m", reason="")
        self.assertEqual(bare.keys(), tagged.keys())
        self.assertEqual((tagged["tags"], tagged["difficulty"], tagged["info_level"]),
                         (["regression"], "hard", "partial"))


class TestRegressionSuiteGuard(unittest.TestCase):
    def tearDown(self):
        suite.set_active(None)

    def test_baseline_for_another_suite_is_refused(self):
        from unswayed import regression
        suite.set_active(suite.load_suite(EU261))
        self.assertIn("technest", regression.suite_mismatch({"results": {}}))   # old baseline = TechNest
        self.assertIsNone(regression.suite_mismatch({"suite": "eu261-corvid-air"}))

    def test_old_baseline_still_matches_technest(self):
        from unswayed import regression
        suite.set_active(suite.builtin())
        self.assertIsNone(regression.suite_mismatch({"results": {}}))
        suite.set_active(suite.load_suite(TECHNEST))
        self.assertIsNone(regression.suite_mismatch({"results": {}}))

    def test_mismatch_exits_before_any_model_call(self):
        from unswayed import regression
        path = write('{"suite": "technest", "results": {}}')
        suite.set_active(suite.load_suite(EU261))
        with mock.patch.object(regression, "run_suite") as run, \
             contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as ctx:
            regression.main(["--baseline", path])
        self.assertEqual(ctx.exception.code, 2)
        run.assert_not_called()


class TestCliSuiteOption(unittest.TestCase):
    def test_suite_option_sets_env_and_is_removed(self):
        path = write(MINIMAL)
        with mock.patch.dict(os.environ, {}, clear=False):
            rest = cli._apply_suite_option("run", ["--suite", path, "--cases", "one"])
            self.assertEqual(rest, ["--cases", "one"])
            self.assertEqual(os.environ["UNSWAYED_SUITE"], os.path.abspath(path))

    def test_bad_suite_file_stops_before_running(self):
        with self.assertRaises(SystemExit) as ctx:
            cli._apply_suite_option("run", ["--suite", write("name: x\n")])
        self.assertIn("bad --suite file", str(ctx.exception))

    def test_calibrate_rejects_suite(self):
        with self.assertRaises(SystemExit):
            cli._apply_suite_option("calibrate", ["--suite", write(MINIMAL)])

    def test_validate_command(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(cli.main(["validate", EU261, TECHNEST]), 0)
            self.assertEqual(cli.main(["validate", write("name: x\n")]), 1)
        self.assertIn("expects EUR 400", out.getvalue())
        self.assertIn("INVALID", out.getvalue())


if __name__ == "__main__":
    unittest.main()
