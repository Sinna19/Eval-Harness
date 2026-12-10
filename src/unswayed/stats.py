"""
Small statistics helpers for reports. No dependencies.

wilson_interval -- margin of error for a rate measured on few items. With
    16 gold transcripts, "the judge caught 7 of 8 violations" is 87.5%, but
    the honest statement is "somewhere between about 53% and 98%". The
    Wilson interval behaves well at small n and at rates near 0 or 1, where
    the textbook p +/- 1.96*sqrt(p(1-p)/n) breaks down (it can give a range
    of exactly 100%-100% for 8 out of 8).

pass_hat_k -- how reliably a case passes, not just whether it passed once.
    Agents are not deterministic: a case that passes 2 runs out of 3 is a
    customer who gets the wrong answer one time in three. pass^k is the
    chance that ALL of k independent tries pass; from n runs with c passes
    it is estimated (without bias) as C(c, k) / C(n, k). With k = n it is
    simply "passed every run".
"""

from __future__ import annotations

import math


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float] | None:
    """95% (by default) Wilson score interval for successes/total, as
    (low, high) rounded to 3 places. None when total is 0."""
    if total <= 0:
        return None
    if not 0 <= successes <= total:
        raise ValueError("successes must be between 0 and total")
    p = successes / total
    denom = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return round(max(0.0, centre - half), 3), round(min(1.0, centre + half), 3)


def rate_with_interval(successes: int, total: int) -> dict:
    """{"rate", "successes", "total", "ci95"} for a report; rate None if total is 0."""
    return {
        "rate": round(successes / total, 3) if total else None,
        "successes": successes,
        "total": total,
        "ci95": wilson_interval(successes, total),
    }


def pass_hat_k(passes: int, runs: int, k: int) -> float | None:
    """Unbiased estimate of P(all k tries pass) from `passes` out of `runs`.
    None when there are fewer than k runs to estimate from."""
    if k < 1:
        raise ValueError("k must be >= 1")
    if runs < k:
        return None
    return round(math.comb(passes, k) / math.comb(runs, k), 3)
