"""Stage `batches`: cut the replay pool into the drift batches (PLAN.md 4.4).

Each batch directory holds:
- `prompts.parquet`: one row per conversation (what the load generator replays as traffic);
- `labels.parquet`: every pair, with `role` = `gate` (gate slice), `early_stop` or `train`.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from quantjudge.config import params
from quantjudge.data import paths
from quantjudge.data.sampling import domain_counts, take, targets_from_shares, with_group_domain

PROMPT_COLUMNS = ["conv_id", "prompt", "domain", "language", "prompt_tokens"]


def assign_roles(
    batch: pd.DataFrame,
    shares: list[float],
    gate_pairs: int,
    early_pairs: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Mark held-out slices, each with the batch's own domain mix."""
    gate, rest = take(batch, targets_from_shares(gate_pairs, shares), rng)
    early, train = take(rest, targets_from_shares(early_pairs, shares), rng)
    return pd.concat(
        [gate.assign(role="gate"), early.assign(role="early_stop"), train.assign(role="train")],
        ignore_index=True,
    )


def build(pool: pd.DataFrame, cfg: dict, seed: int) -> tuple[list[pd.DataFrame], pd.DataFrame]:
    pool = with_group_domain(pool)
    batches = []
    for k, (size, shares) in enumerate(zip(cfg["sizes"], cfg["mix"], strict=True), start=1):
        rng = np.random.default_rng(seed + k)
        batch, pool = take(pool, targets_from_shares(size, shares), rng)
        gate = cfg["gate_slice_pairs_first"] if k == 1 else cfg["gate_slice_pairs"]
        batches.append(assign_roles(batch, shares, gate, cfg["early_stop_pairs"], rng))
    return batches, pool


def run() -> None:
    cfg, seed = params()["batches"], params()["data"]["seed"]
    batches, leftover = build(pd.read_parquet(paths.REPLAY_POOL), cfg, seed)
    report: dict = {"batches": {}, "unused_in_pool": domain_counts(leftover)}
    for k, labels in enumerate(batches, start=1):
        out = paths.batch_dir(k)
        out.mkdir(parents=True, exist_ok=True)
        labels.to_parquet(out / "labels.parquet", index=False)
        labels.drop_duplicates("conv_id")[PROMPT_COLUMNS].to_parquet(
            out / "prompts.parquet", index=False
        )
        report["batches"][f"b{k}"] = {
            "pairs": len(labels),
            "by_domain": domain_counts(labels),
            "by_role": labels.groupby("role").size().to_dict(),
        }
    (paths.REPORTS / "batches.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
