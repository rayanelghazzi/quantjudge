"""Score preference pairs with any judge and turn the scores into per-pair correctness."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from quantjudge.config import DOMAINS
from quantjudge.evaluate.stats import accuracy_interval
from quantjudge.formatting import Message
from quantjudge.judge.interface import Judge


def score_flat(
    judge: Judge, conversations: Sequence[Sequence[Message]], answers: Sequence[str]
) -> list[float]:
    """Score many (conversation, answer) items. Uses the judge's batched `score_many` when it has
    one; otherwise scores one conversation at a time."""
    if hasattr(judge, "score_many"):
        return list(judge.score_many(conversations, answers))
    return [judge.score(c, [a])[0] for c, a in zip(conversations, answers, strict=True)]


def score_pairs(judge: Judge, pairs: pd.DataFrame) -> pd.DataFrame:
    """Per-pair scores and correctness.

    Answers are passed in their original HelpSteer3 order (response 1, response 2), so
    order-sensitive baselines such as "first answer wins" are scored fairly.
    """
    first_is_chosen = (pairs["chosen_position"] == 1).to_numpy()
    response1 = np.where(first_is_chosen, pairs["chosen"], pairs["rejected"])
    response2 = np.where(first_is_chosen, pairs["rejected"], pairs["chosen"])
    if hasattr(judge, "score_many"):
        convs = list(pairs["prompt"]) * 2
        flat = score_flat(judge, convs, [*response1, *response2])
        s1, s2 = np.asarray(flat[: len(pairs)]), np.asarray(flat[len(pairs) :])
    else:
        both = [
            judge.score(c, [a, b])
            for c, a, b in zip(pairs["prompt"], response1, response2, strict=True)
        ]
        s1 = np.asarray([s[0] for s in both])
        s2 = np.asarray([s[1] for s in both])
    score_chosen = np.where(first_is_chosen, s1, s2)
    score_rejected = np.where(first_is_chosen, s2, s1)
    correct = np.where(
        score_chosen > score_rejected, 1.0, np.where(score_chosen == score_rejected, 0.5, 0.0)
    )
    return pd.DataFrame(
        {
            "id": pairs["id"].to_numpy(),
            "domain": pairs["domain"].to_numpy(),
            "score_chosen": score_chosen.astype(float),
            "score_rejected": score_rejected.astype(float),
            "correct": correct,
        }
    )


def accuracy_table(scored: pd.DataFrame, confidence: float = 0.95) -> pd.DataFrame:
    """Accuracy overall and per domain, with bootstrap confidence intervals."""
    rows = []
    for name in ("all", *DOMAINS):
        part = scored if name == "all" else scored[scored["domain"] == name]
        if len(part) == 0:
            continue
        iv = accuracy_interval(part["correct"].to_numpy(), confidence)
        rows.append(
            {"domain": name, "n": iv.n, "accuracy": iv.estimate, "low": iv.low, "high": iv.high}
        )
    return pd.DataFrame(rows).set_index("domain")


def aligned(a: pd.DataFrame, b: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The two scorings restricted to the same pairs, in the same order."""
    common = a.merge(b[["id"]], on="id")["id"]
    a2 = a.set_index("id").loc[common].reset_index()
    b2 = b.set_index("id").loc[common].reset_index()
    return a2, b2
