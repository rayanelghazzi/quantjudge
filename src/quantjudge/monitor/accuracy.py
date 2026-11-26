"""The retrain trigger: the serving judge's accuracy on a newly labelled batch, compared with its
reference accuracy (accuracy on held-out data with the mix it was trained on; PLAN.md section 6).
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from quantjudge.config import DOMAINS
from quantjudge.evaluate.scoring import score_pairs
from quantjudge.evaluate.stats import accuracy_interval
from quantjudge.judge.interface import Judge


def accuracy_check(
    judge: Judge, labels: pd.DataFrame, reference_accuracy: float, threshold: float
) -> dict[str, Any]:
    scored = score_pairs(judge, labels)
    overall = accuracy_interval(scored["correct"].to_numpy())
    per_domain = {
        d: float(scored.loc[scored["domain"] == d, "correct"].mean())
        for d in DOMAINS
        if (scored["domain"] == d).any()
    }
    drop = reference_accuracy - overall.estimate
    return {
        "pairs": len(scored),
        "accuracy": overall.estimate,
        "ci95": [overall.low, overall.high],
        "per_domain": per_domain,
        "reference_accuracy": reference_accuracy,
        "drop": drop,
        "threshold": threshold,
        "retrain": bool(drop > threshold),
    }
