"""Stage `split`: the length cut, then the fixed evaluation set, the final test set, the best-of-N
prompts and the replay pool (PLAN.md 4.3). Built from whole conversations of the deduplicated
pairs; HelpSteer3's own train/validation split is not used because it leaks (reports/eda.md).
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from quantjudge.config import DOMAINS, params
from quantjudge.data import paths
from quantjudge.data.sampling import domain_counts, take, with_group_domain


def length_cut(pairs: pd.DataFrame, max_length: int) -> tuple[pd.DataFrame, dict[str, dict]]:
    keep = pairs["max_len"] <= max_length
    before, after = domain_counts(pairs), domain_counts(pairs[keep])
    stats = {
        d: {"before": before[d], "after": after[d], "dropped_share": 1 - after[d] / before[d]}
        for d in DOMAINS
        if before[d]
    }
    return pairs[keep].copy(), stats


def bestofn_prompts(
    eval_set: pd.DataFrame, per_domain: int, max_prompt_tokens: int, rng: np.random.Generator
) -> pd.DataFrame:
    convs = (
        eval_set[eval_set["prompt_tokens"] <= max_prompt_tokens]
        .drop_duplicates("conv_id")
        .loc[:, ["conv_id", "prompt", "domain", "language", "prompt_tokens"]]
    )
    picked = []
    for d in DOMAINS:
        group = convs[convs["domain"] == d]
        if len(group) < per_domain:
            raise ValueError(f"best-of-N: only {len(group)} {d} conversations fit")
        picked.append(group.iloc[rng.permutation(len(group))[:per_domain]])
    return pd.concat(picked, ignore_index=True)


def run() -> None:
    cfg = params()["data"]
    rng = np.random.default_rng(cfg["seed"])
    pairs = with_group_domain(pd.read_parquet(paths.PAIRS))
    pairs, cut = length_cut(pairs, cfg["max_length"])

    eval_set, rest = take(pairs, dict.fromkeys(DOMAINS, cfg["eval_pairs_per_domain"]), rng)
    final_test, pool = take(rest, dict.fromkeys(DOMAINS, cfg["final_test_pairs_per_domain"]), rng)
    bon = bestofn_prompts(
        eval_set, cfg["bestofn_prompts_per_domain"], cfg["bestofn_max_prompt_tokens"], rng
    )

    paths.SPLITS.mkdir(parents=True, exist_ok=True)
    for frame, path in [
        (eval_set, paths.EVAL_SET),
        (final_test, paths.FINAL_TEST),
        (pool, paths.REPLAY_POOL),
        (bon, paths.BESTOFN_PROMPTS),
    ]:
        frame.reset_index(drop=True).to_parquet(path, index=False)

    report = {
        "max_length": cfg["max_length"],
        "length_cut": cut,
        "eval_set": domain_counts(eval_set),
        "final_test": domain_counts(final_test),
        "replay_pool": domain_counts(pool),
        "bestofn_prompts": domain_counts(bon),
    }
    sets = [set(eval_set["conv_id"]), set(final_test["conv_id"]), set(pool["conv_id"])]
    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]), "conversation leak"
    paths.REPORTS.mkdir(parents=True, exist_ok=True)
    (paths.REPORTS / "split.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
