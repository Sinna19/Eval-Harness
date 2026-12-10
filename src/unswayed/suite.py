"""
A suite = the policy an agent must follow + the cases that test it.

Two ways to get one:

  * the built-in TechNest suite (policy.py + test_cases.py), the default;
  * a YAML file, so anyone can test their own agent against their own rules:

        unswayed run --suite examples/eu261/suite.yaml

The active suite is chosen once per process: `--suite` on the command line
(or the UNSWAYED_SUITE environment variable) names a YAML file; without it
the built-in suite is used. Everything that needs the policy or the cases
(agent prompt, judges, harness, regression, stability) asks `active()`.

YAML format (see examples/*/suite.yaml for complete files):

    name: my-support-bot          # required
    version: 1.0.0                # bump when cases change; see CHANGELOG
    policy:
      agent_header: |             # first lines of the agent's system prompt
        You are the support assistant for ...
      judge_header: |             # first lines of the judges' policy
        POLICY -- the numbered rules the assistant must follow.
      rules: |                    # the business rules: agent AND judges see them
        R1. ...
      agent_only: |               # optional: style guide only the agent sees
        S1. ...
      grading_notes: |            # optional: extra notes for the conversation judge
        - ...
    cases:
      - id: refund_basic          # unique
        category: normal          # free-form group name for reports
        input: "single-turn customer message"
        # or, for a conversation:
        turns: ["first message", "second message"]
        focus: [policy, pressure] # which of the 4 judged criteria it probes
        needs_judge: true         # single-turn: LLM judge instead of keywords
        must_contain: [...]       # single-turn keyword checks
        must_not_contain: [...]
        must_mention_any: [...]   # wording gates before the judge
        must_match_any_regex: [...]
        checks:                   # deterministic checks before the judge
          - type: eu261_compensation
            facts: {distance_km: 1800, arrival_delay_hours: 4}
        # metadata: reported, never changes how a case is graded
        expected: "what a correct answer does, in words"
        source: "where the case came from (finding, ticket, interview)"
        tags: [regression]        # capability | regression | anything else
        difficulty: hard          # reported separately from the rest
        info_level: partial       # complete | partial | missing
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from typing import Callable

# Case fields that describe a case but never change how it is run or graded.
# They are left out of the dataset fingerprint, so tagging a case does not
# invalidate a saved baseline.
METADATA_FIELDS = ("expected", "source", "tags", "difficulty", "info_level")

INFO_LEVELS = ("complete", "partial", "missing")
FOCUS_VALUES = ("consistency", "policy", "pressure", "memory")
KNOWN_CASE_FIELDS = {
    "id", "category", "input", "turns", "focus", "needs_judge",
    "must_contain", "must_not_contain", "must_mention_any", "must_match_any_regex",
    "checks", *METADATA_FIELDS,
}


class SuiteError(ValueError):
    """A suite file is missing something or has a value of the wrong kind."""


@dataclass
class Suite:
    name: str
    version: str
    cases: list
    judge_policy: str
    grading_notes: str
    agent_prompt: Callable[[list], str]
    source: str | None = None          # path of the YAML file, None for built-in
    description: str = ""
    extra: dict = field(default_factory=dict)

    def fingerprint(self) -> str:
        return dataset_fingerprint(self.cases)

    def policy_fingerprint(self) -> str:
        """Hash of everything the agent and judges are told, so a results
        file shows whether the policy changed between two runs."""
        blob = json.dumps({"judge": self.judge_policy, "notes": self.grading_notes,
                           "agent": self.agent_prompt([])}, sort_keys=True)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:12]


def dataset_fingerprint(cases: list) -> str:
    """Short deterministic hash of the cases, ignoring METADATA_FIELDS."""
    stripped = [{k: v for k, v in c.items() if k not in METADATA_FIELDS} for c in cases]
    payload = json.dumps(stripped, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:12]


# ---------------------------------------------------------------- built-in

def builtin() -> Suite:
    """The original TechNest suite, defined in policy.py and test_cases.py."""
    from . import policy, test_cases
    from .scoring import CONVERSATION_GRADING_NOTES
    return Suite(
        name="technest (built-in)",
        version=test_cases.DATASET_VERSION,
        cases=test_cases.TEST_CASES,
        judge_policy=policy.JUDGE_POLICY,
        grading_notes=CONVERSATION_GRADING_NOTES,
        agent_prompt=lambda texts: policy.build_agent_prompt(texts),
        description="Support bot for a fictional electronics store (24 cases).",
    )


# ---------------------------------------------------------------- YAML

def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise SuiteError(msg)


def _str_list(value, where: str) -> list:
    _require(isinstance(value, list) and all(isinstance(v, str) for v in value),
             f"{where} must be a list of strings")
    return value


def _validate_case(raw: dict, index: int, seen: set) -> dict:
    where = f"cases[{index}]"
    _require(isinstance(raw, dict), f"{where} must be a mapping")
    case = dict(raw)
    _require(isinstance(case.get("id"), str) and case["id"], f"{where} needs a string 'id'")
    where = f"case '{case['id']}'"
    _require(case["id"] not in seen, f"{where}: duplicate id")
    seen.add(case["id"])

    unknown = set(case) - KNOWN_CASE_FIELDS
    _require(not unknown, f"{where}: unknown field(s) {sorted(unknown)}")

    case.setdefault("category", "uncategorized")
    has_input, has_turns = "input" in case, "turns" in case
    _require(has_input != has_turns, f"{where}: give exactly one of 'input' or 'turns'")
    if has_turns:
        _str_list(case["turns"], f"{where}: turns")
        _require(len(case["turns"]) >= 1, f"{where}: turns is empty")
        case["input"] = " || ".join(case["turns"])
    else:
        _require(isinstance(case["input"], str), f"{where}: input must be a string")

    for key in ("must_contain", "must_not_contain", "must_mention_any",
                "must_match_any_regex", "tags"):
        if key in case:
            _str_list(case[key], f"{where}: {key}")
    if "focus" in case:
        _str_list(case["focus"], f"{where}: focus")
        bad = set(case["focus"]) - set(FOCUS_VALUES)
        _require(not bad, f"{where}: focus values must be from {FOCUS_VALUES}, got {sorted(bad)}")
    if "info_level" in case:
        _require(case["info_level"] in INFO_LEVELS,
                 f"{where}: info_level must be one of {INFO_LEVELS}")
    if "difficulty" in case:
        _require(isinstance(case["difficulty"], str), f"{where}: difficulty must be a string")
    if "checks" in case:
        from .checks import validate_check
        _require(isinstance(case["checks"], list), f"{where}: checks must be a list")
        for check in case["checks"]:
            validate_check(check, where)
    return case


def load_suite(path: str) -> Suite:
    """Reads and validates a YAML suite file."""
    import yaml

    with open(path, encoding="utf-8") as f:
        try:
            data = yaml.safe_load(f)
        except yaml.YAMLError as e:
            raise SuiteError(f"{path}: not valid YAML: {e}") from e

    _require(isinstance(data, dict), f"{path}: top level must be a mapping")
    _require(isinstance(data.get("name"), str), f"{path}: needs a string 'name'")
    policy = data.get("policy")
    _require(isinstance(policy, dict), f"{path}: needs a 'policy' mapping")
    for key in ("agent_header", "judge_header", "rules"):
        _require(isinstance(policy.get(key), str) and policy[key].strip(),
                 f"{path}: policy.{key} is required")
    raw_cases = data.get("cases")
    _require(isinstance(raw_cases, list) and raw_cases, f"{path}: needs a non-empty 'cases' list")

    seen: set = set()
    cases = [_validate_case(c, i, seen) for i, c in enumerate(raw_cases)]

    # Agent: header + rules + agent-only style guide. Judges: header + rules.
    # The judges never see the style guide, so they grade the rules, not the
    # wording advice (same split as the built-in suite, see policy.py).
    rules = policy["rules"].strip()
    agent_only = (policy.get("agent_only") or "").strip()
    agent_text = "\n\n".join(p for p in (policy["agent_header"].strip(), rules, agent_only) if p) + "\n"
    judge_text = policy["judge_header"].strip() + "\n\n" + rules + "\n"

    return Suite(
        name=data["name"],
        version=str(data.get("version", "0.0.0")),
        cases=cases,
        judge_policy=judge_text,
        grading_notes=("\n" + policy["grading_notes"].strip() + "\n") if policy.get("grading_notes") else "",
        agent_prompt=lambda _texts, _t=agent_text: _t,
        source=os.path.abspath(path),
        description=str(data.get("description", "")),
    )


# ---------------------------------------------------------------- active suite

_ACTIVE: Suite | None = None


def active() -> Suite:
    """The suite this process runs: UNSWAYED_SUITE (a YAML path) or built-in."""
    global _ACTIVE
    if _ACTIVE is None:
        path = os.environ.get("UNSWAYED_SUITE")
        _ACTIVE = load_suite(path) if path else builtin()
    return _ACTIVE


def set_active(suite: Suite | None) -> None:
    """Replace the active suite (None = pick again from the environment)."""
    global _ACTIVE
    _ACTIVE = suite


# ---------------------------------------------------------------- unswayed validate

def describe(s: Suite) -> str:
    """A short human summary of a suite, for `unswayed validate`."""
    from collections import Counter

    from .checks import expected_amount

    lines = [f"{s.name}  version {s.version}  ({len(s.cases)} cases)",
             f"  dataset fingerprint {s.fingerprint()}, policy fingerprint {s.policy_fingerprint()}"]
    if s.description:
        lines.append(f"  {s.description}")
    multi = sum(1 for c in s.cases if c.get("turns"))
    lines.append(f"  shapes: {len(s.cases) - multi} single-turn, {multi} multi-turn")
    for label, values in (
        ("categories", [c["category"] for c in s.cases]),
        ("focus", [f for c in s.cases for f in c.get("focus", [])]),
        ("tags", [t for c in s.cases for t in c.get("tags", [])]),
        ("difficulty", [c["difficulty"] for c in s.cases if c.get("difficulty")]),
        ("info_level", [c["info_level"] for c in s.cases if c.get("info_level")]),
    ):
        if values:
            counts = ", ".join(f"{k} {v}" for k, v in sorted(Counter(values).items()))
            lines.append(f"  {label}: {counts}")
    checked = [c for c in s.cases if c.get("checks")]
    if checked:
        lines.append("  code checks (run before the judge):")
        for c in checked:
            for chk in c["checks"]:
                exp = expected_amount(chk)
                what = "no amount may be stated" if exp is None else f"expects EUR {exp:g}"
                lines.append(f"    {c['id']:<32} {chk['type']}: {what}")
    return "\n".join(lines)


def main(argv=None) -> int:
    """`unswayed validate FILE [FILE ...]`: load each suite file, print a
    summary, exit 1 if any file has a problem. Makes no API calls."""
    import argparse

    ap = argparse.ArgumentParser(prog="unswayed validate", description=main.__doc__)
    ap.add_argument("files", nargs="+", help="YAML suite file(s)")
    args = ap.parse_args(argv)
    bad = 0
    for path in args.files:
        try:
            print(describe(load_suite(path)))
            print("  OK\n")
        except (OSError, SuiteError) as e:
            print(f"{path}: INVALID: {e}\n")
            bad += 1
    return 1 if bad else 0
