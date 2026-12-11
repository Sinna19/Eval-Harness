"""
`unswayed init`: copy an example suite into the current folder to start from.

    unswayed init                    examples/eu261 -> ./suite.yaml
    unswayed init technest my.yaml   another example, another file name

A pip install has no repository checkout, so the example suites are shipped
inside the package (pyproject.toml force-includes examples/ as
unswayed/examples). This command is how a user gets one onto disk to edit
into their own policy and cases.
"""

import argparse
import shutil
import sys
from pathlib import Path


def examples_dir() -> Path:
    """Where the example suites are: inside an installed wheel, or the
    repository's examples/ when running from a checkout or an editable
    install (where the wheel's force-include does not apply)."""
    here = Path(__file__).resolve().parent
    for candidate in (here / "examples", here.parents[1] / "examples"):
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError("no example suites found; reinstall unswayed")


def available() -> list:
    return sorted(p.parent.name for p in examples_dir().glob("*/suite.yaml"))


def main(argv=None) -> int:
    try:
        names = available()
    except FileNotFoundError as e:
        print(f"unswayed init: {e}", file=sys.stderr)
        return 1
    ap = argparse.ArgumentParser(
        prog="unswayed init",
        description="Copy an example suite to start your own from.")
    ap.add_argument("example", nargs="?", default="eu261", choices=names,
                    help="which example to copy (default: eu261)")
    ap.add_argument("path", nargs="?", default="suite.yaml",
                    help="file to write (default: suite.yaml)")
    ap.add_argument("--force", action="store_true", help="overwrite an existing file")
    args = ap.parse_args(argv)

    dest = Path(args.path)
    if dest.exists() and not args.force:
        print(f"unswayed init: {dest} already exists (use --force to overwrite)", file=sys.stderr)
        return 1
    shutil.copyfile(examples_dir() / args.example / "suite.yaml", dest)
    print(f"Wrote {dest} (the {args.example} example). Next:\n"
          f"  unswayed validate {dest}        check it, no API calls\n"
          f"  unswayed run --suite {dest}     run it (needs a model API key)\n"
          f"Then replace the policy and cases with your own agent's.")
    return 0
