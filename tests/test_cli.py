"""Offline tests for the `unswayed` command line (no model calls)."""

import io
import os
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest import mock

from unswayed import __version__, cli


class TestCli(unittest.TestCase):
    def run_cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = cli.main(list(argv))
        return code, out.getvalue(), err.getvalue()

    def test_help_lists_every_command(self):
        code, out, _ = self.run_cli("--help")
        self.assertEqual(code, 0)
        for name in cli.COMMANDS:
            self.assertIn(name, out)

    def test_no_arguments_prints_help(self):
        code, out, _ = self.run_cli()
        self.assertEqual(code, 0)
        self.assertIn("usage: unswayed", out)

    def test_version(self):
        code, out, _ = self.run_cli("--version")
        self.assertEqual(code, 0)
        self.assertIn(__version__, out)

    def test_unknown_command_exits_2(self):
        code, _, err = self.run_cli("nope")
        self.assertEqual(code, 2)
        self.assertIn("unknown command", err)

    def test_every_command_module_has_main(self):
        import importlib
        for name, (module, _) in cli.COMMANDS.items():
            with self.subTest(command=name):
                self.assertTrue(callable(importlib.import_module(f"unswayed.{module}").main))

    def test_model_options_set_env_and_are_kept_for_run(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SUT_MODEL", None)
            os.environ.pop("JUDGE_MODEL", None)
            args = ["--sut-model", "groq/a", "--judge-model", "groq/b", "--cases", "x"]
            rest = cli._apply_model_options("run", args)
            self.assertEqual(os.environ["SUT_MODEL"], "groq/a")
            self.assertEqual(os.environ["JUDGE_MODEL"], "groq/b")
            self.assertEqual(rest, args)

    def test_model_options_are_removed_for_commands_that_do_not_declare_them(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            rest = cli._apply_model_options("regression", ["--judge-model", "groq/b", "--update-baseline"])
            self.assertEqual(os.environ["JUDGE_MODEL"], "groq/b")
            self.assertEqual(rest, ["--update-baseline"])


if __name__ == "__main__":
    unittest.main()
