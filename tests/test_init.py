"""Offline tests for `unswayed init` (copies an example suite, no model calls)."""

import io
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest import mock

from unswayed import init_suite
from unswayed.suite import load_suite


class TestInit(unittest.TestCase):
    def setUp(self):
        self.cwd = os.getcwd()
        self.tmp = tempfile.TemporaryDirectory()
        os.chdir(self.tmp.name)

    def tearDown(self):
        os.chdir(self.cwd)
        self.tmp.cleanup()

    def run_init(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = init_suite.main(list(argv))
        return code, out.getvalue(), err.getvalue()

    def test_both_examples_are_found(self):
        self.assertEqual(init_suite.available(), ["eu261", "technest"])

    def test_default_writes_a_valid_eu261_suite(self):
        code, out, _ = self.run_init()
        self.assertEqual(code, 0)
        self.assertIn("unswayed validate suite.yaml", out)
        self.assertEqual(load_suite("suite.yaml").name, "eu261-corvid-air")

    def test_other_example_and_path(self):
        code, _, _ = self.run_init("technest", "mine.yaml")
        self.assertEqual(code, 0)
        self.assertEqual(load_suite("mine.yaml").name, "technest")

    def test_refuses_to_overwrite_without_force(self):
        with open("suite.yaml", "w", encoding="utf-8") as f:
            f.write("my edits")
        code, _, err = self.run_init()
        self.assertEqual(code, 1)
        self.assertIn("already exists", err)
        with open("suite.yaml", encoding="utf-8") as f:
            self.assertEqual(f.read(), "my edits")
        self.assertEqual(self.run_init("--force")[0], 0)
        self.assertEqual(load_suite("suite.yaml").name, "eu261-corvid-air")

    def test_missing_examples_is_a_message_not_a_traceback(self):
        with mock.patch.object(init_suite, "examples_dir", side_effect=FileNotFoundError("no example suites found")):
            code, _, err = self.run_init()
        self.assertEqual(code, 1)
        self.assertIn("no example suites found", err)

    def test_unknown_example_is_an_error(self):
        with self.assertRaises(SystemExit):
            self.run_init("nope")


if __name__ == "__main__":
    unittest.main()
