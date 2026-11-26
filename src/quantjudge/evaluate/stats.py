"""Bootstrap confidence intervals for accuracy, and the paired comparison the gate uses.

Correctness is stored per pair as 1.0 (judge agreed with the human), 0.0 (disagreed) or 0.5 (the
judge gave both answers the same score).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

N_BOOTSTRAP = 10_000


@dataclass(frozen=True)
class Interval:
    estimate: float
    low: float
    high: float
    n: int


@dataclass(frozen=True)
class PairedDiff:
    """Accuracy of A minus accuracy of B on the same pairs, with one-sided bounds.

    `lower`: A is better than B by at least this much, with the given confidence.
    `upper`: A is better than B by at most this much (a negative value confirms a loss).
    """

    diff: float
    lower: float
    upper: float
    n: int
    disagreements: int

    @property
    def confirmed_gain(self) -> bool:
        return self.lower > 0

    @property
    def confirmed_loss(self) -> bool:
        return self.upper < 0


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def accuracy_interval(correct: np.ndarray, confidence: float = 0.95, seed: int = 0) -> Interval:
    correct = np.asarray(correct, dtype=float)
    n = len(correct)
    if n == 0:
        return Interval(float("nan"), float("nan"), float("nan"), 0)
    idx = _rng(seed).integers(0, n, size=(N_BOOTSTRAP, n))
    means = correct[idx].mean(axis=1)
    tail = (1 - confidence) / 2
    return Interval(
        float(correct.mean()),
        float(np.quantile(means, tail)),
        float(np.quantile(means, 1 - tail)),
        n,
    )


def paired_diff(
    correct_a: np.ndarray, correct_b: np.ndarray, confidence: float = 0.90, seed: int = 0
) -> PairedDiff:
    """Paired bootstrap of mean(a) - mean(b). Pairs where both judges agree add nothing to the
    spread, so this is much tighter than comparing two separate accuracies."""
    a = np.asarray(correct_a, dtype=float)
    b = np.asarray(correct_b, dtype=float)
    if a.shape != b.shape:
        raise ValueError("paired comparison needs the same pairs for both judges")
    n = len(a)
    d = a - b
    if n == 0:
        return PairedDiff(float("nan"), float("nan"), float("nan"), 0, 0)
    idx = _rng(seed).integers(0, n, size=(N_BOOTSTRAP, n))
    means = d[idx].mean(axis=1)
    return PairedDiff(
        diff=float(d.mean()),
        lower=float(np.quantile(means, 1 - confidence)),
        upper=float(np.quantile(means, confidence)),
        n=n,
        disagreements=int((d != 0).sum()),
    )
