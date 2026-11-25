"""The interface every judge implements: the trained model, its quantized versions, baselines."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from quantjudge.formatting import Message


@runtime_checkable
class Judge(Protocol):
    """Scores each answer to the same conversation. Higher is better.

    Scores are only comparable between answers to the same conversation; their absolute level
    means nothing (PLAN.md 4.2).
    """

    name: str

    def score(self, conversation: Sequence[Message], answers: Sequence[str]) -> list[float]: ...


def pick_best(judge: Judge, conversation: Sequence[Message], answers: Sequence[str]) -> int:
    """Index of the highest-scoring answer. Ties go to the earliest answer."""
    if not answers:
        raise ValueError("no answers to pick from")
    scores = judge.score(conversation, answers)
    if len(scores) != len(answers):
        raise ValueError(f"{judge.name} returned {len(scores)} scores for {len(answers)} answers")
    return max(range(len(scores)), key=lambda i: (scores[i], -i))
