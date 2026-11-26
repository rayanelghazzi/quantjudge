"""Which pairs each training run uses, and how they become TRL input.

- Loop judges (PLAN.md section 6, "What a retrain trains on"): the training part of the latest
  batches, plus a sample of older batches, capped in size.
- The offline judge: the whole replay pool, minus a small early-stopping sample.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from quantjudge.data import paths
from quantjudge.formatting import render


@dataclass
class TrainingData:
    train: pd.DataFrame
    early_stop: pd.DataFrame
    batches: list[int]

    def describe(self) -> dict[str, Any]:
        return {
            "train_pairs": len(self.train),
            "early_stop_pairs": len(self.early_stop),
            "batches": self.batches,
            "train_by_domain": self.train.groupby("domain").size().to_dict(),
        }


def load_batch(k: int) -> pd.DataFrame:
    return pd.read_parquet(paths.batch_dir(k) / "labels.parquet").assign(batch=k)


def loop_training_data(
    k: int,
    *,
    latest_batches: int,
    older_sample_fraction: float,
    max_pairs: int,
    seed: int,
    loader=load_batch,
) -> TrainingData:
    """Training data for the judge retrained after batch `k` arrived (batch 1: the first judge)."""
    rng = np.random.default_rng(seed + 1000 + k)
    batches = {b: loader(b) for b in range(1, k + 1)}
    latest = [b for b in batches if b > k - latest_batches]
    older = [b for b in batches if b not in latest]

    recent = pd.concat([batches[b][batches[b]["role"] == "train"] for b in latest])
    parts = [recent]
    if older:
        old = pd.concat([batches[b][batches[b]["role"] == "train"] for b in older])
        n_old = min(round(len(old) * older_sample_fraction), max(0, max_pairs - len(recent)))
        parts.append(old.iloc[rng.permutation(len(old))[:n_old]])
    train = pd.concat(parts, ignore_index=True)
    if len(train) > max_pairs:
        train = train.iloc[rng.permutation(len(train))[:max_pairs]]
    early = pd.concat(
        [batches[b][batches[b]["role"] == "early_stop"] for b in latest], ignore_index=True
    )
    return TrainingData(train.reset_index(drop=True), early, sorted(batches))


def offline_training_data(pool: pd.DataFrame, early_stop_pairs: int, seed: int) -> TrainingData:
    from quantjudge.config import DOMAINS
    from quantjudge.data.sampling import take

    early, train = take(
        pool, dict.fromkeys(DOMAINS, early_stop_pairs // len(DOMAINS)), np.random.default_rng(seed)
    )
    return TrainingData(train.reset_index(drop=True), early.reset_index(drop=True), [])


def to_text_dataset(pairs: pd.DataFrame, tokenizer: Any):
    """Plain-text preference data for TRL, rendered with the shared formatting function so
    training reads exactly what serving will send."""
    from datasets import Dataset

    chosen = [
        render(p, a, tokenizer) for p, a in zip(pairs["prompt"], pairs["chosen"], strict=True)
    ]
    rejected = [
        render(p, a, tokenizer) for p, a in zip(pairs["prompt"], pairs["rejected"], strict=True)
    ]
    return Dataset.from_dict({"chosen": chosen, "rejected": rejected})
