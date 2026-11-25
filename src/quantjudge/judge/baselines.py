"""Simple judges the trained judge must beat (result table 1, gate floor).

FirstJudge depends on answer order, so evaluation must pass a pair's answers in their original
HelpSteer3 order (response 1, response 2), not as (chosen, rejected).
"""

from __future__ import annotations

import random
from collections.abc import Sequence

from quantjudge.formatting import Message


class LengthJudge:
    """The longer answer wins."""

    name = "length"

    def score(self, conversation: Sequence[Message], answers: Sequence[str]) -> list[float]:
        return [float(len(a)) for a in answers]


class FirstJudge:
    """The first answer wins (position bias baseline)."""

    name = "first"

    def score(self, conversation: Sequence[Message], answers: Sequence[str]) -> list[float]:
        return [float(-i) for i in range(len(answers))]


class RandomJudge:
    """Random scores, seeded for reproducibility."""

    name = "random"

    def __init__(self, seed: int = 0) -> None:
        self._rng = random.Random(seed)

    def score(self, conversation: Sequence[Message], answers: Sequence[str]) -> list[float]:
        return [self._rng.random() for _ in answers]
