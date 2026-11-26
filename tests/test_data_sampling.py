import numpy as np
import pandas as pd
import pytest

from quantjudge.config import DOMAINS
from quantjudge.data.batches import build
from quantjudge.data.eda import LENGTH_CANDIDATES, recommend_max_length
from quantjudge.data.sampling import NotEnoughData, take, targets_from_shares


def make_pairs(per_domain: int = 400, multi_pair_every: int = 10) -> pd.DataFrame:
    """Synthetic pairs; every `multi_pair_every`-th conversation has two pairs."""
    rows = []
    for d in DOMAINS:
        for i in range(per_domain):
            # Pairs i and i+1 share a conversation when i % multi_pair_every == 0.
            conv = f"{d}-m{i // 2}" if i % multi_pair_every < 2 else f"{d}-s{i}"
            rows.append({"id": f"{d}-p{i}", "conv_id": conv, "domain": d, "max_len": 100})
    return pd.DataFrame(rows)


@pytest.mark.parametrize("total", [0, 1, 7, 1800, 4000])
def test_targets_from_shares_sum_to_total(total):
    targets = targets_from_shares(total, [0.25, 0.1, 0.3, 0.35])
    assert sum(targets.values()) == total
    assert set(targets) == set(DOMAINS)


def test_take_keeps_conversations_whole_and_reaches_targets():
    pairs = make_pairs()
    taken, rest = take(pairs, dict.fromkeys(DOMAINS, 50), np.random.default_rng(0))
    assert not set(taken["conv_id"]) & set(rest["conv_id"])
    assert len(taken) + len(rest) == len(pairs)
    counts = taken.groupby("domain").size()
    for d in DOMAINS:
        assert 50 <= counts[d] <= 51  # overshoot by less than one conversation


def test_take_is_reproducible():
    pairs = make_pairs()
    a, _ = take(pairs, {"code": 30}, np.random.default_rng(3))
    b, _ = take(pairs, {"code": 30}, np.random.default_rng(3))
    assert list(a["id"]) == list(b["id"])


def test_take_raises_when_a_domain_runs_out():
    with pytest.raises(NotEnoughData, match="stem"):
        take(make_pairs(per_domain=20), {"stem": 25}, np.random.default_rng(0))


def test_batches_have_the_scheduled_mix_and_roles_and_never_share_conversations():
    cfg = {
        "sizes": [200, 100, 100],
        "mix": [[0.9, 0.1, 0, 0], [0.5, 0.1, 0.2, 0.2], [0.2, 0.1, 0.3, 0.4]],
        "gate_slice_pairs_first": 60,
        "gate_slice_pairs": 30,
        "early_stop_pairs": 10,
    }
    batches, leftover = build(make_pairs(), cfg, seed=1)
    seen: set[str] = set()
    for k, (batch, size, shares) in enumerate(
        zip(batches, cfg["sizes"], cfg["mix"], strict=True), start=1
    ):
        convs = set(batch["conv_id"])
        assert not convs & seen
        seen |= convs
        assert abs(len(batch) - size) <= 4
        counts = batch.groupby("domain").size().reindex(DOMAINS, fill_value=0)
        for d, share in zip(DOMAINS, shares, strict=True):
            assert abs(counts[d] - share * size) <= 1
        roles = batch.groupby("role").size()
        gate = cfg["gate_slice_pairs_first"] if k == 1 else cfg["gate_slice_pairs"]
        assert abs(roles["gate"] - gate) <= 4
        assert abs(roles["early_stop"] - cfg["early_stop_pairs"]) <= 4
        # Held-out slices keep whole conversations out of training.
        for role in ("gate", "early_stop"):
            held = set(batch.loc[batch.role == role, "conv_id"])
            assert not held & set(batch.loc[batch.role == "train", "conv_id"])
    assert not seen & set(leftover["conv_id"])


def test_recommend_max_length_picks_smallest_that_keeps_90_percent_everywhere():
    coverage = pd.DataFrame(
        {1024: [0.6, 0.5], 2048: [0.9, 0.8], 3072: [0.95, 0.91], 4096: [0.99, 0.99]},
        index=["general", "code"],
    )
    assert recommend_max_length(coverage) == 3072
    assert recommend_max_length(coverage * 0.5) == LENGTH_CANDIDATES[-1]
