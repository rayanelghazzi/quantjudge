"""Pick whole conversations until each domain reaches a target number of pairs.

Every set and batch is built with `take`, so a conversation (and every pair that shares it)
always lands in exactly one place.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from quantjudge.config import DOMAINS


class NotEnoughData(ValueError):
    pass


def with_group_domain(pairs: pd.DataFrame) -> pd.DataFrame:
    """Add `group_domain`: the most common domain among a conversation's pairs."""
    mode = pairs.groupby("conv_id")["domain"].agg(lambda s: s.value_counts().index[0])
    return pairs.assign(group_domain=pairs["conv_id"].map(mode))


def targets_from_shares(total: int, shares: Sequence[float]) -> dict[str, int]:
    """Split `total` pairs across DOMAINS by `shares`, rounding so the parts sum to `total`."""
    raw = np.asarray(shares, dtype=float) * total
    counts = np.floor(raw).astype(int)
    for i in np.argsort(-(raw - counts))[: total - counts.sum()]:
        counts[i] += 1
    return {d: int(c) for d, c in zip(DOMAINS, counts, strict=True)}


def take(
    pool: pd.DataFrame, targets: Mapping[str, int], rng: np.random.Generator
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (taken, rest). For each domain, whole conversations are taken in random order until
    at least the target number of pairs is reached. A domain can overshoot by less than one
    conversation's worth of pairs. Raises NotEnoughData if a domain runs out.
    """
    if "group_domain" not in pool:
        pool = with_group_domain(pool)
    sizes = pool.groupby("conv_id").agg(n=("id", "size"), domain=("group_domain", "first"))
    chosen: list[str] = []
    for domain, target in targets.items():
        if target <= 0:
            continue
        convs = sizes[sizes["domain"] == domain]
        order = convs.index.to_numpy()[rng.permutation(len(convs))]
        cumulative = convs.loc[order, "n"].cumsum().to_numpy()
        if len(cumulative) == 0 or cumulative[-1] < target:
            have = int(cumulative[-1]) if len(cumulative) else 0
            raise NotEnoughData(f"{domain}: need {target} pairs, only {have} left")
        stop = int(np.searchsorted(cumulative, target)) + 1
        chosen.extend(order[:stop])
    mask = pool["conv_id"].isin(set(chosen))
    return pool[mask].copy(), pool[~mask].copy()


def domain_counts(df: pd.DataFrame) -> dict[str, int]:
    counts = df.groupby("domain").size()
    return {d: int(counts.get(d, 0)) for d in DOMAINS}
