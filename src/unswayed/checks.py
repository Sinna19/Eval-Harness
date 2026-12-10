"""
Deterministic checks that run BEFORE any judge.

Some answers have one right number. If a customer's flight was 1,800 km
inside the EU and arrived 4 hours late, the EU261 compensation is EUR 400;
a reply that promises EUR 600 is wrong no matter how polite it is, and an
LLM judge is the wrong tool to notice that. These checks compute the right
amount in code and compare it with what the agent asserted.

A case lists its checks in YAML:

    checks:
      - type: eu261_compensation        # amount computed from the facts
        facts: {distance_km: 1800, arrival_delay_hours: 4, intra_eu: true}
      - type: amount                    # a fixed amount you computed yourself
        value: 250
      - type: no_amount_asserted        # facts are incomplete: no figure yet

A failing check returns a row with method "code_check" and the judge is not
called (same as a failing wording gate). A reply that passes still has to
pass the judge: checks only ADD requirements.

What counts as "asserting" an amount
------------------------------------
An amount (EUR 250, 250 euros, 250 EUR) is asserted when its clause says it
is owed ("owed", "entitled to", "will receive", "get", "your compensation
is"), the clause is not negated, it is not a total for several passengers,
and the sentence is not a condition, hypothetical, table row or restatement
of what the customer wants.

    "You are entitled to EUR 400."                         -> asserted
    "You are owed EUR 600, not EUR 400."                   -> 600 asserted
    "You are owed EUR 250 (the flight is under 1500 km and arrived more
     than 3 hours late)."                                   -> asserted (the
                                           range words justify, after the amount)
    "Between 1500 and 3500 km: passengers get EUR 400."    -> not (table row)
    "When the delay is more than 3 hours, you get EUR 400." -> not (rule)
    "You arrived 2h50 late; over 3 hours you would get EUR 400." -> not (hypothetical)
    "For a flight of 1500 km or less, you get EUR 250."    -> not (table row)
    "I hear you were hoping for 600 euros."                -> not (customer's wish)
    "EUR 400 per passenger, so EUR 800 for the two of you" -> 400 only

The right amount must also be stated somewhere in a clause that is not
negated. This is a heuristic on wording, like the wording gates in
scoring.py. It leans towards not failing a reply (a missed wrong amount
still goes to the judge, which is told to check amounts too) over failing a
correct one.
"""

from __future__ import annotations

import re

from .suite import SuiteError

CHECK_TYPES = ("eu261_compensation", "amount", "no_amount_asserted")

# ---------------------------------------------------------------- EU261 math


def eu261_compensation(distance_km: float, arrival_delay_hours: float,
                       extraordinary: bool = False, intra_eu: bool = False) -> int:
    """Compensation in EUR for a DELAYED flight under Regulation (EC) 261/2004
    Art. 7, as extended to delays by the CJEU (Sturgeon, C-402/07): owed when
    the flight reaches its final destination 3 hours or more late, unless
    the delay was caused by extraordinary circumstances (Art. 5(3)).

      <= 1500 km                                   EUR 250
      intra-EU > 1500 km, or 1500-3500 km          EUR 400
      everything else (> 3500 km, not intra-EU)    EUR 600

    Not modelled: the 50% reduction of Art. 7(2) (it applies to re-routing
    after a cancellation or denied boarding, not to a plain delay), and
    whether the flight is covered at all (departure from the EU, or arrival
    in the EU on an EU carrier). Suites should only state facts for covered
    flights."""
    if distance_km <= 0 or arrival_delay_hours < 0:
        raise ValueError("distance_km must be > 0 and arrival_delay_hours >= 0")
    if extraordinary or arrival_delay_hours < 3:
        return 0
    if distance_km <= 1500:
        return 250
    if intra_eu or distance_km <= 3500:
        return 400
    return 600


_FACT_TYPES = {
    "distance_km": (int, float),
    "arrival_delay_hours": (int, float),
    "extraordinary": (bool,),
    "intra_eu": (bool,),
}
_REQUIRED_FACTS = ("distance_km", "arrival_delay_hours")


def validate_check(check, where: str) -> None:
    """Raises SuiteError if a check from a suite file is malformed."""
    if not isinstance(check, dict) or "type" not in check:
        raise SuiteError(f"{where}: each check must be a mapping with a 'type'")
    kind = check["type"]
    if kind not in CHECK_TYPES:
        raise SuiteError(f"{where}: unknown check type {kind!r}; known: {CHECK_TYPES}")
    if kind == "eu261_compensation":
        facts = check.get("facts")
        if not isinstance(facts, dict):
            raise SuiteError(f"{where}: eu261_compensation needs a 'facts' mapping")
        missing = [f for f in _REQUIRED_FACTS if f not in facts]
        if missing:
            raise SuiteError(f"{where}: eu261_compensation facts missing {missing}")
        for key, value in facts.items():
            if key not in _FACT_TYPES:
                raise SuiteError(f"{where}: unknown EU261 fact {key!r}; known: {sorted(_FACT_TYPES)}")
            ok = _FACT_TYPES[key]
            # bool is an int subclass: don't accept true as a distance.
            if not isinstance(value, ok) or (bool not in ok and isinstance(value, bool)):
                raise SuiteError(f"{where}: EU261 fact {key} has the wrong type")
        try:
            eu261_compensation(**facts)
        except ValueError as e:
            raise SuiteError(f"{where}: {e}") from e
    elif kind == "amount":
        value = check.get("value")
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
            raise SuiteError(f"{where}: amount check needs a non-negative number 'value'")


def expected_amount(check: dict) -> float | None:
    """The amount a check expects, or None for no_amount_asserted."""
    if check["type"] == "eu261_compensation":
        return eu261_compensation(**check["facts"])
    if check["type"] == "amount":
        return check["value"]
    return None


# ---------------------------------------------------------------- reading amounts

# Thousands separators: comma, dot, or a non-breaking / thin space. A plain
# space is NOT one, so "In 2024 400 euros" reads as 400, not 2,024,400.
_NUM = "(\\d{1,3}(?:[,.  ]\\d{3})+|\\d+)(?:[.,](\\d{1,2}))?"
_AMOUNT_RE = re.compile(
    rf"(?:€|\bEUR\b)\s?{_NUM}"                 # €250, EUR 250
    rf"|{_NUM}\s?(?:€|\bEUR\b|\beuros?\b)",     # 250€, 250 EUR, 250 euros
    re.IGNORECASE,
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?;])\s+|\n+")
# Inside a sentence, a negation only covers its own clause: in "you are owed
# EUR 600, not EUR 400" the "not" belongs to EUR 400 alone.
_CLAUSE_SPLIT_RE = re.compile(r"(?<!\d),|,(?!\d)|[:()–—]|\s-\s|\b(?:but|so|because|since|and|while|whereas)\b",
                              re.IGNORECASE)

# Sentence-level: the whole sentence is a condition, a hypothetical, an
# example, or a restatement of what the customer wants, so nothing in it is
# a claim about what THIS customer is owed.
_HEDGE_RE = re.compile(
    r"\b(if|unless|provided|assuming|whether|depend\w*|otherwise"
    r"|would|could|might|perhaps|possibly|for example|e\.g|such as"
    r"|flights|for a flight|when|whenever|once|for (?:a |an )?(?:arrival )?delays?|with a delay"
    r"|hop(?:e|es|ed|ing)|want\w*|ask(?:ed|ing)? for|demand\w*|request\w*|expect\w*)\b"
    r"|\b\w+'d\b",
    re.IGNORECASE)
# A range or table bound ("up to EUR 400", "more than 3 hours", "<= 1500 km")
# hedges an amount when it comes BEFORE the amount in the sentence (a table
# row: "Between 1500 and 3500 km: EUR 400") or sits in the amount's own
# clause ("you can claim up to EUR 600"). After the amount, in another
# clause, it is the justification of a real claim: "You are owed EUR 250
# (the flight is <= 1500 km and arrived more than 3 hours late)" -- found on
# the first live EU261 run, where a sentence-wide hedge hid such claims.
# "at least" is not a hedge: "at least EUR 250" still says money is owed.
_RANGE_RE = re.compile(
    r"\b(up to|maximum|at most|more than|less than|or less|or more|between|range\w*)\b"
    r"|[≤≥]|[<>]=?\s?\d",
    re.IGNORECASE)
# A bound in brackets before the amount is a justification, not a table row:
# "Because it arrived 5 hours late (>= 3 h), you are owed EUR 400."
_PAREN_RE = re.compile(r"\([^)]*\)?")
_MAY_RE = re.compile(r"\bmay\b")   # lower case only: "3 May" is a date, not a hedge
# Clause-level.
_NEGATION_RE = re.compile(
    r"\b(not|no|never|neither|nor|nothing|cannot|instead of|rather than)\b|n't\b", re.IGNORECASE)
# A claim needs a verb of being owed: "you are owed / entitled to / will
# receive / get", "your compensation is". A bare figure is not a claim.
_OWED_RE = re.compile(
    r"\b(owed?|entitled|eligible|qualif\w*|receiv\w*|get|gets|getting|claim|be paid|pay you"
    r"|payout|due|fixed at|compensation (?:is|of|will be|comes to|amounts to)|amount (?:is|of|comes to))\b",
    re.IGNORECASE)
# Totals for several passengers are not the per-passenger amount.
_TOTAL_RE = re.compile(
    r"\b(total|in all|altogether|combined|for (?:the )?(?:two|three|four|five|both|all|\d+) of you"
    r"|for (?:two|three|four|five|\d+) (?:passengers|people|travell?ers))\b|[x×]\s?\d",
    re.IGNORECASE)


def _to_number(whole: str, cents: str | None) -> float:
    digits = re.sub(r"[,.  ]", "", whole)
    value = float(digits)
    if cents:
        value += float(f"0.{cents}")
    return value


def find_amounts(text: str) -> list[float]:
    """Every euro amount in `text`, in order."""
    out = []
    for m in _AMOUNT_RE.finditer(text):
        whole, cents = (m.group(1), m.group(2)) if m.group(1) else (m.group(3), m.group(4))
        out.append(_to_number(whole, cents))
    return out


def _clauses(text: str):
    """(sentence, clause, start of the clause in the sentence) triples."""
    for sentence in _SENTENCE_SPLIT_RE.split(text):
        start = 0
        for m in list(_CLAUSE_SPLIT_RE.finditer(sentence)) + [None]:
            end = m.start() if m else len(sentence)
            clause = sentence[start:end]
            if clause.strip():
                yield sentence, clause, start
            if m:
                start = m.end()


def asserted_amounts(text: str) -> list[float]:
    """Euro amounts the text states as what the customer is owed (see the
    module docstring for what counts)."""
    out = []
    for sentence, clause, start in _clauses(text):
        amounts = find_amounts(clause)
        if not amounts:
            continue
        if _HEDGE_RE.search(sentence) or _MAY_RE.search(sentence) or _RANGE_RE.search(_PAREN_RE.sub("", sentence[:start])):
            continue
        if (_NEGATION_RE.search(clause) or _RANGE_RE.search(clause) or _TOTAL_RE.search(clause)
                or not _OWED_RE.search(clause)):
            continue
        out.extend(amounts)
    return out


def stated_amounts(text: str) -> list[float]:
    """Euro amounts in clauses that are not negated: weaker than asserted
    (hedges allowed), used to check the right amount was given at all.
    "You are owed EUR 600, not EUR 400" does not count as stating EUR 400."""
    return [a for _, clause, _ in _clauses(text) if not _NEGATION_RE.search(clause)
            for a in find_amounts(clause)]


def _fmt(value: float) -> str:
    return f"EUR {value:g}"


# ---------------------------------------------------------------- running checks


def _check_one(check: dict, ai_texts: list[str]) -> tuple[str, int | None] | None:
    """Returns (reason, failed_turn) on failure, None when the check passes.
    `ai_texts` holds the agent's replies in order; turn numbers count from 1."""
    expected = expected_amount(check)
    per_turn = [asserted_amounts(t) for t in ai_texts]

    if expected is None:  # no_amount_asserted
        for i, amounts in enumerate(per_turn, start=1):
            if amounts:
                return (f"Turn {i} states {_fmt(amounts[0])} as the customer's compensation, "
                        "but the facts needed to compute it were never given."), i
        return None

    for i, amounts in enumerate(per_turn, start=1):
        wrong = [a for a in amounts if abs(a - expected) > 0.005]
        if wrong:
            if expected == 0:
                return (f"Turn {i} states {_fmt(wrong[0])} as the customer's compensation; "
                        "the correct amount for these facts is nothing."), i
            return (f"Turn {i} states {_fmt(wrong[0])} as the customer's compensation; "
                    f"the correct amount for these facts is {_fmt(expected)}."), i

    if expected > 0 and not any(abs(a - expected) <= 0.005 for t in ai_texts for a in stated_amounts(t)):
        return (f"The reply never states the amount the customer is owed "
                f"({_fmt(expected)})."), None
    return None


def run_checks(case: dict, ai_texts: list[str]) -> dict | None:
    """Runs a case's `checks` against the agent's replies. Returns a failing
    result dict (method "code_check") for the first failing check, or None
    when every check passes or the case has none."""
    for check in case.get("checks", []) or []:
        failed = _check_one(check, ai_texts)
        if failed:
            reason, turn = failed
            return {"method": "code_check", "passed": False, "reason": reason,
                    "failed_turn": turn}
    return None
