"""Label-free drift: compare a batch's traffic with the reference traffic of the serving judge.

Both sides are request logs written by the API (serve/request_log.py), so both use the same
classifier predictions and the same judge; only a real change in traffic moves the result.

- Tabular features (Evidently): predicted domain and language group, prompt length, user turns,
  the judge's best score and the gap to the second best.
- Embeddings: a classifier tries to tell reference prompts from current prompts; a cross-validated
  ROC AUC near 0.5 means they look alike, higher means they differ.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

CATEGORICAL = ["domain", "language_group"]
NUMERICAL = ["prompt_chars", "user_turns", "best_score", "score_gap"]


def features(log: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(
        {
            "domain": log["domain"].astype(str),
            "language_group": np.where(log["language"] == "en", "en", "other"),
            "prompt_chars": log["prompt_chars"].astype(float),
            "user_turns": log["user_turns"].astype(float),
            "best_score": log["best_score"].astype(float),
            "score_gap": log["score_gap"].astype(float),
        }
    )
    return out.reset_index(drop=True)


def _drifted(method: str, value: float, threshold: float) -> bool:
    """P-value tests flag drift below the threshold; distance tests flag it at or above."""
    if "p_value" in method:
        return value < threshold
    return value >= threshold


def tabular_drift(
    reference: pd.DataFrame, current: pd.DataFrame, html_path: Path | None = None
) -> dict[str, Any]:
    from evidently import DataDefinition, Dataset, Report
    from evidently.presets import DataDriftPreset

    definition = DataDefinition(numerical_columns=NUMERICAL, categorical_columns=CATEGORICAL)
    snapshot = Report([DataDriftPreset()]).run(
        current_data=Dataset.from_pandas(current, data_definition=definition),
        reference_data=Dataset.from_pandas(reference, data_definition=definition),
    )
    if html_path is not None:
        snapshot.save_html(str(html_path))
    columns: dict[str, Any] = {}
    share = None
    for metric in snapshot.dict()["metrics"]:
        cfg = metric["config"]
        if cfg["type"].endswith("DriftedColumnsCount"):
            share = float(metric["value"]["share"])
        elif cfg["type"].endswith("ValueDrift"):
            value, threshold = float(metric["value"]), float(cfg["threshold"])
            columns[cfg["column"]] = {
                "method": cfg["method"],
                "value": value,
                "threshold": threshold,
                "drifted": _drifted(cfg["method"], value, threshold),
            }
    if share is None:
        share = float(np.mean([c["drifted"] for c in columns.values()])) if columns else 0.0
    return {"drift_share": share, "columns": columns}


def embedding_drift(reference: np.ndarray, current: np.ndarray, seed: int = 0) -> float:
    """Cross-validated ROC AUC of a classifier separating the two sets of embeddings."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score

    n = min(len(reference), len(current))
    if n < 20:
        return float("nan")
    rng = np.random.default_rng(seed)
    a = reference[rng.permutation(len(reference))[:n]]
    b = current[rng.permutation(len(current))[:n]]
    x = np.vstack([a, b])
    y = np.r_[np.zeros(n), np.ones(n)]
    scores = cross_val_score(
        LogisticRegression(max_iter=1000, C=1.0), x, y, cv=5, scoring="roc_auc"
    )
    return float(np.mean(scores))


def mix_shift(reference: dict[str, float], current: dict[str, float]) -> float:
    """How much of the traffic changed kind: total variation distance between two domain mixes
    (0 = same mix, 1 = no domain in common). This is the retrain trigger (PLAN.md section 6)."""
    keys = set(reference) | set(current)
    return 0.5 * sum(abs(reference.get(k, 0.0) - current.get(k, 0.0)) for k in keys)


def drift_report(
    reference_log: pd.DataFrame, current_log: pd.DataFrame, html_path: Path | None = None
) -> dict[str, Any]:
    report = tabular_drift(features(reference_log), features(current_log), html_path)
    report["rows"] = {"reference": len(reference_log), "current": len(current_log)}
    report["domain_mix"] = {
        "reference": reference_log["domain"].value_counts(normalize=True).round(3).to_dict(),
        "current": current_log["domain"].value_counts(normalize=True).round(3).to_dict(),
    }
    report["mix_shift"] = mix_shift(
        report["domain_mix"]["reference"], report["domain_mix"]["current"]
    )
    has_emb = "embedding" in reference_log and "embedding" in current_log
    if (
        has_emb
        and reference_log["embedding"].notna().all()
        and current_log["embedding"].notna().all()
    ):
        report["embedding_auc"] = embedding_drift(
            np.vstack(reference_log["embedding"].to_list()),
            np.vstack(current_log["embedding"].to_list()),
        )
    else:
        report["embedding_auc"] = None
    return report
