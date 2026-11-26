"""The gate: decides whether a newly trained judge ships, and at which precision.

Pure functions over per-pair correctness (from `scoring.score_pairs`) and latency numbers, so
every rule in PLAN.md section 5, "The gate", is unit-tested without a model.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from quantjudge.config import DOMAINS
from quantjudge.evaluate.scoring import aligned
from quantjudge.evaluate.stats import PairedDiff, paired_diff

PRECISIONS_CHEAPEST_FIRST = ("int4", "int8")


@dataclass
class Check:
    name: str
    passed: bool
    detail: str
    numbers: dict[str, Any] = field(default_factory=dict)


@dataclass
class Decision:
    passed: bool
    checks: list[Check]
    chosen: str | None = None

    def report(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "chosen": self.chosen,
            "checks": [asdict(c) for c in self.checks],
        }

    def summary(self) -> str:
        lines = [
            f"{'PASS' if self.passed else 'FAIL'}" + (f" -> {self.chosen}" if self.chosen else "")
        ]
        lines += [f"  [{'ok' if c.passed else 'x '}] {c.name}: {c.detail}" for c in self.checks]
        return "\n".join(lines)


def _pd(d: PairedDiff) -> dict[str, Any]:
    return {
        "diff": d.diff,
        "lower": d.lower,
        "upper": d.upper,
        "n": d.n,
        "disagreements": d.disagreements,
    }


def _compare(a: pd.DataFrame, b: pd.DataFrame, confidence: float) -> PairedDiff:
    a2, b2 = aligned(a, b)
    return paired_diff(a2["correct"].to_numpy(), b2["correct"].to_numpy(), confidence)


def domain_checks(
    new: pd.DataFrame, old: pd.DataFrame, max_drop: float, confidence: float, label: str
) -> list[Check]:
    """A domain fails only if its drop is larger than `max_drop` AND the paired test confirms a
    loss, so a few pairs of noise in a small domain cannot fail the gate on their own."""
    checks = []
    for d in DOMAINS:
        nd, od = new[new["domain"] == d], old[old["domain"] == d]
        if len(nd) == 0:
            continue
        res = _compare(nd, od, confidence)
        failed = res.diff < -max_drop and res.confirmed_loss
        checks.append(
            Check(
                f"{label}: {d} not down more than {max_drop:.0%}",
                not failed,
                f"change {res.diff:+.1%} (bound {res.upper:+.1%})",
                _pd(res),
            )
        )
    return checks


def floor_checks(
    new: pd.DataFrame, baselines: dict[str, pd.DataFrame], confidence: float
) -> list[Check]:
    checks = []
    for name, base in baselines.items():
        res = _compare(new, base, confidence)
        checks.append(
            Check(
                f"floor: beats {name} baseline",
                res.confirmed_gain,
                f"{res.diff:+.1%} (lower bound {res.lower:+.1%})",
                _pd(res),
            )
        )
    return checks


def sanity_check(scores: np.ndarray) -> Check:
    finite = bool(np.isfinite(scores).all())
    varied = bool(np.nanstd(scores) > 1e-6)
    return Check(
        "floor: scores are finite and not constant",
        finite and varied,
        f"finite={finite}, spread={float(np.nanstd(scores)):.3g}",
    )


def against_deployed(
    new_gate: pd.DataFrame,
    old_gate: pd.DataFrame,
    new_eval: pd.DataFrame,
    old_eval: pd.DataFrame,
    *,
    domain_max_drop: float,
    confidence: float,
    overall_max_drop: float = 0.005,
) -> list[Check]:
    """The part 1 comparisons with the deployed judge (also re-applied to the shipped version).

    "Not worse" fails only for a drop larger than `overall_max_drop` that the paired test
    confirms: with thousands of shared pairs the test can confirm losses too small to matter.
    """
    newest = _compare(new_gate, old_gate, confidence)
    overall = _compare(new_eval, old_eval, confidence)
    return [
        Check(
            "newest data: better than deployed",
            newest.confirmed_gain,
            f"{newest.diff:+.1%} (lower bound {newest.lower:+.1%})",
            _pd(newest),
        ),
        Check(
            f"everything else: not down more than {overall_max_drop:.1%} vs deployed",
            not (overall.diff < -overall_max_drop and overall.confirmed_loss),
            f"{overall.diff:+.1%} (upper bound {overall.upper:+.1%})",
            _pd(overall),
        ),
        *domain_checks(new_eval, old_eval, domain_max_drop, confidence, "vs deployed"),
    ]


def part1(
    new_gate: pd.DataFrame,
    new_eval: pd.DataFrame,
    baselines_eval: dict[str, pd.DataFrame],
    deployed_gate: pd.DataFrame | None = None,
    deployed_eval: pd.DataFrame | None = None,
    *,
    domain_max_drop: float = 0.02,
    overall_max_drop: float = 0.005,
    confidence: float = 0.90,
) -> Decision:
    """Is the new FP16 judge better than the one we have? With nothing deployed (the first
    judge), only the floor checks apply."""
    scores = new_eval[["score_chosen", "score_rejected"]].to_numpy().ravel()
    checks = [sanity_check(scores), *floor_checks(new_eval, baselines_eval, confidence)]
    if deployed_gate is not None and deployed_eval is not None:
        checks += against_deployed(
            new_gate,
            deployed_gate,
            new_eval,
            deployed_eval,
            domain_max_drop=domain_max_drop,
            confidence=confidence,
        )
    return Decision(all(c.passed for c in checks), checks)


@dataclass
class Candidate:
    """One precision of the new judge: its scorings and median latency."""

    gate: pd.DataFrame
    eval: pd.DataFrame
    p50_latency_s: float


def part2(
    fp16: Candidate,
    quantized: dict[str, Candidate],
    deployed_gate: pd.DataFrame | None = None,
    deployed_eval: pd.DataFrame | None = None,
    *,
    quant_max_drop: float = 0.01,
    domain_max_drop: float = 0.02,
    overall_max_drop: float = 0.005,
    latency_tolerance: float = 1.05,
    confidence: float = 0.90,
) -> Decision:
    """Ship the cheapest precision that stays close to the new FP16 and is not slower. FP16 is
    the fallback; it already passed part 1. Whatever ships must also pass part 1's comparison
    with the deployed judge."""
    checks: list[Check] = []
    chosen = "fp16"
    for precision in PRECISIONS_CHEAPEST_FIRST:
        cand = quantized.get(precision)
        if cand is None:
            continue
        overall = _compare(cand.eval, fp16.eval, confidence)
        version_checks = [
            Check(
                f"{precision}: within {quant_max_drop:.0%} of fp16",
                overall.diff >= -quant_max_drop,
                f"{overall.diff:+.1%}",
                _pd(overall),
            ),
            *domain_checks(
                cand.eval, fp16.eval, domain_max_drop, confidence, f"{precision} vs fp16"
            ),
            Check(
                f"{precision}: not slower than fp16",
                cand.p50_latency_s <= fp16.p50_latency_s * latency_tolerance,
                f"p50 {cand.p50_latency_s * 1000:.1f} ms vs {fp16.p50_latency_s * 1000:.1f} ms",
            ),
        ]
        if deployed_gate is not None and deployed_eval is not None:
            version_checks += against_deployed(
                cand.gate,
                deployed_gate,
                cand.eval,
                deployed_eval,
                domain_max_drop=domain_max_drop,
                confidence=confidence,
            )
        checks += version_checks
        if all(c.passed for c in version_checks):
            chosen = precision
            break
    return Decision(True, checks, chosen)
