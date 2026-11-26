"""Stage `eda`: the checks in PLAN.md 4.5, each tied to a decision.

Writes reports/eda.md (for people), reports/eda.json (numbers DVC tracks as metrics) and
reports/figures/eda_*.png.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from quantjudge.config import DOMAINS
from quantjudge.data import paths

LENGTH_CANDIDATES = (1024, 2048, 3072, 4096)
MIN_KEEP_PER_DOMAIN = 0.90


def md_table(rows: Sequence[Sequence[Any]], header: Sequence[str]) -> str:
    def fmt(v: Any) -> str:
        if isinstance(v, float):
            return f"{v:.1%}" if 0 <= v <= 1 else f"{v:,.1f}"
        if isinstance(v, int | np.integer):
            return f"{int(v):,}"
        return str(v)

    lines = ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in rows]
    return "\n".join(lines)


def _key(df: pd.DataFrame) -> pd.Series:
    ctx = df["context"].map(lambda c: json.dumps([[m["role"], m["content"]] for m in c]))
    return ctx + "\x00" + df["response1"] + "\x00" + df["response2"]


def duplicates(raw: dict[str, pd.DataFrame]) -> dict[str, Any]:
    keys = {split: _key(df) for split, df in raw.items()}
    out: dict[str, Any] = {}
    for split, k in keys.items():
        out[split] = {"rows": len(k), "unique_pairs": int(k.nunique())}
    out["validation_pairs_in_train"] = len(set(keys["validation"]) & set(keys["train"]))
    return out


def ties(raw: dict[str, pd.DataFrame]) -> pd.DataFrame:
    df = pd.concat(raw.values(), ignore_index=True)
    df = df.assign(key=_key(df)).drop_duplicates("key")
    return (
        df.assign(tie=df["overall_preference"] == 0)
        .groupby("domain")["tie"]
        .agg(["size", "mean"])
        .reindex(DOMAINS)
    )


def position(pairs: pd.DataFrame) -> pd.DataFrame:
    from scipy.stats import binomtest

    rows = []
    for name, group in [("all", pairs), *[(d, pairs[pairs.domain == d]) for d in DOMAINS]]:
        wins = int((group["chosen_position"] == 1).sum())
        p = binomtest(wins, len(group), 0.5).pvalue
        rows.append((name, len(group), wins / len(group), p))
    return pd.DataFrame(rows, columns=["domain", "pairs", "response1_wins", "p_value"])


def length_baseline(pairs: pd.DataFrame) -> pd.DataFrame:
    chars_c, chars_r = pairs["chosen"].str.len(), pairs["rejected"].str.len()
    longer = pairs.assign(
        longer_wins=chars_c > chars_r, same=chars_c == chars_r, ratio=(chars_c + 1) / (chars_r + 1)
    )
    return (
        longer.groupby("domain")
        .agg(
            pairs=("id", "size"), longer_wins=("longer_wins", "mean"), same_length=("same", "mean")
        )
        .reindex(DOMAINS)
    )


def length_coverage(pairs: pd.DataFrame) -> pd.DataFrame:
    cov = {
        n: pairs.assign(ok=pairs["max_len"] <= n).groupby("domain")["ok"].mean()
        for n in LENGTH_CANDIDATES
    }
    return pd.DataFrame(cov).reindex(DOMAINS)


def recommend_max_length(coverage: pd.DataFrame) -> int:
    for n in LENGTH_CANDIDATES:
        if (coverage[n] >= MIN_KEEP_PER_DOMAIN).all():
            return n
    return LENGTH_CANDIDATES[-1]


def agreement(raw: dict[str, pd.DataFrame], pairs: pd.DataFrame) -> pd.DataFrame:
    """Direction agreement on pairs, and how much annotators differ on strength."""
    df = pd.concat(raw.values(), ignore_index=True)
    df = df.assign(key=_key(df)).drop_duplicates("key")
    scores = df["individual_preference"].map(lambda ps: [int(p["score"]) for p in ps])
    df = df.assign(
        mixed_direction=scores.map(lambda s: len({int(np.sign(x)) for x in s}) > 1),
        spread=scores.map(lambda s: max(s) - min(s) if len(s) else 0),
        tie=df["overall_preference"] == 0,
    )
    out = df.groupby("domain").agg(
        mixed_rows=("mixed_direction", "mean"),
        mixed_are_ties=("mixed_direction", lambda s: bool(df.loc[s.index[s], "tie"].all())),
    )
    nontie = df[~df["tie"]]
    out["strength_spread_2"] = nontie.groupby("domain")["spread"].apply(lambda s: (s >= 2).mean())
    out["pairs_unanimous"] = pairs.groupby("domain")["agreement"].apply(lambda s: (s == 1).mean())
    out["annotators"] = pairs.groupby("domain")["n_annotators"].mean()
    return out.reindex(DOMAINS)


def figures(pairs: pd.DataFrame) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    paths.FIGURES.mkdir(parents=True, exist_ok=True)
    made = []

    fig, ax = plt.subplots(figsize=(7, 4))
    for d in DOMAINS:
        lens = np.sort(pairs.loc[pairs.domain == d, "max_len"].to_numpy())
        ax.plot(lens, np.arange(1, len(lens) + 1) / len(lens), label=d)
    for n in LENGTH_CANDIDATES:
        ax.axvline(n, color="grey", lw=0.6, ls=":")
    ax.set(
        xlabel="tokens in the longer judge input of a pair",
        ylabel="share of pairs",
        xlim=(0, 6000),
        title="Input length by domain",
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(paths.FIGURES / "eda_length.png", dpi=120)
    made.append("eda_length.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    counts = pairs.groupby(["domain", "margin"]).size().unstack().reindex(DOMAINS)
    shares = counts.div(counts.sum(axis=1), axis=0)
    shares.plot.bar(ax=ax, rot=0)
    ax.set(xlabel="", ylabel="share of pairs", title="Preference strength (|score|) by domain")
    ax.legend(title="strength")
    fig.tight_layout()
    fig.savefig(paths.FIGURES / "eda_strength.png", dpi=120)
    made.append("eda_strength.png")
    plt.close(fig)
    return made


def run() -> None:
    raw = {s: pd.read_parquet(paths.raw_split(s)) for s in ("train", "validation")}
    pairs = pd.read_parquet(paths.PAIRS)

    dup = duplicates(raw)
    tie = ties(raw)
    pos = position(pairs)
    lng = length_baseline(pairs)
    cov = length_coverage(pairs)
    max_length = recommend_max_length(cov)
    agr = agreement(raw, pairs)
    strength = pairs.groupby("domain")["margin"].value_counts(normalize=True).unstack()
    turns = pairs.groupby("domain")["n_turns"].describe()[["mean", "50%", "max"]].reindex(DOMAINS)
    conv_sizes = pairs.groupby("conv_id").size()
    domain_counts = pairs.groupby("domain").size().reindex(DOMAINS)
    lang = pairs.groupby(["domain", "language"]).size()
    figs = figures(pairs)

    metrics = {
        "unique_pairs": len(pairs),
        "conversations": int(pairs["conv_id"].nunique()),
        "duplicates": dup,
        "pairs_per_domain": {d: int(domain_counts[d]) for d in DOMAINS},
        "tie_share": {d: float(tie.loc[d, "mean"]) for d in DOMAINS},
        "response1_win_share": float(pos.iloc[0]["response1_wins"]),
        "length_baseline_accuracy": float(
            (pairs["chosen"].str.len() > pairs["rejected"].str.len()).mean()
        ),
        "recommended_max_length": max_length,
        "kept_at_max_length": {d: float(cov.loc[d, max_length]) for d in DOMAINS},
        "unanimous_share": float((pairs["agreement"] == 1).mean()),
        "strength_spread_2_share": float(
            (agr["strength_spread_2"] * domain_counts).sum() / domain_counts.sum()
        ),
    }
    paths.REPORTS.mkdir(parents=True, exist_ok=True)
    (paths.REPORTS / "eda.json").write_text(json.dumps(metrics, indent=2) + "\n")

    top_lang = {
        d: ", ".join(
            f"{k} ({v:,})" for k, v in lang[d].sort_values(ascending=False).head(4).items()
        )
        for d in DOMAINS
    }
    sections = [
        "# Exploratory data analysis: HelpSteer3 `preference`",
        "Generated by `qj data eda` (DVC stage `eda`). Do not edit by hand.",
        "## 1. Duplicates and the official split",
        md_table(
            [
                (
                    s,
                    dup[s]["rows"],
                    dup[s]["unique_pairs"],
                    1 - dup[s]["unique_pairs"] / dup[s]["rows"],
                )
                for s in ("train", "validation")
            ],
            ["split", "rows", "unique pairs", "share that are copies"],
        ),
        f"{dup['validation_pairs_in_train']:,} validation pairs also appear verbatim in train. "
        "Copies carry identical annotations.\n\n**Decision:** keep one copy of each pair, ignore "
        "the official split, and build our own sets grouped by conversation (PLAN.md 4.3).",
        "## 2. Ties and preference strength",
        md_table(
            [(d, int(tie.loc[d, "size"]), float(tie.loc[d, "mean"])) for d in DOMAINS],
            ["domain", "unique rows", "ties"],
        ),
        md_table(
            [(d, *[float(strength.loc[d].get(m, 0.0)) for m in (1, 2, 3)]) for d in DOMAINS],
            ["domain", "strength 1", "strength 2", "strength 3"],
        ),
        "**Decision:** ties are dropped. The margin experiment stays optional.",
        "![strength](figures/eda_strength.png)",
        "## 3. Position bias",
        md_table(
            [(r.domain, r.pairs, r.response1_wins, f"{r.p_value:.3g}") for r in pos.itertuples()],
            ["domain", "pairs", "response 1 wins", "p-value (vs 50%)"],
        ),
        "**Decision:** our judge scores each answer on its own, so answer order cannot affect it "
        'and no swapping is needed. The share above is the accuracy of the "response 1 wins" '
        "baseline.",
        "## 4. Pairs per domain and language",
        md_table(
            [(d, int(domain_counts[d]), top_lang[d]) for d in DOMAINS],
            ["domain", "unique pairs", "most common languages"],
        ),
        "**Decision:** sets the drift batch sizes (PLAN.md 4.4, params.yaml `batches`).",
        "## 5. Lengths and turns",
        md_table(
            [(d, *[float(cov.loc[d, n]) for n in LENGTH_CANDIDATES]) for d in DOMAINS],
            ["domain", *[f"kept at {n}" for n in LENGTH_CANDIDATES]],
        ),
        md_table(
            [
                (d, float(turns.loc[d, "mean"]), int(turns.loc[d, "50%"]), int(turns.loc[d, "max"]))
                for d in DOMAINS
            ],
            ["domain", "mean user turns", "median", "max"],
        ),
        f"**Decision:** maximum input length **{max_length}** tokens, the smallest candidate that "
        f"keeps at least {MIN_KEEP_PER_DOMAIN:.0%} of pairs in every domain.",
        "![length](figures/eda_length.png)",
        "## 6. Does the longer answer win?",
        md_table(
            [
                (
                    d,
                    int(lng.loc[d, "pairs"]),
                    float(lng.loc[d, "longer_wins"]),
                    float(lng.loc[d, "same_length"]),
                )
                for d in DOMAINS
            ],
            ["domain", "pairs", "longer answer wins", "same length"],
        ),
        '**Decision:** "pick the longer answer" is a baseline the judge must beat in table 1 '
        "and in the gate's floor check.",
        "## 7. Annotator agreement",
        md_table(
            [
                (
                    d,
                    float(agr.loc[d, "mixed_rows"]),
                    "yes" if agr.loc[d, "mixed_are_ties"] else "no",
                    float(agr.loc[d, "pairs_unanimous"]),
                    float(agr.loc[d, "strength_spread_2"]),
                    float(agr.loc[d, "annotators"]),
                )
                for d in DOMAINS
            ],
            [
                "domain",
                "rows where annotators disagree on the winner",
                "all of those are ties",
                "pairs where all agree on the winner",
                "pairs with strength spread of 2+",
                "annotators per pair",
            ],
        ),
        "In this release, every row where annotators disagreed on the winner is a tie, so after "
        "dropping ties every pair has full agreement on direction. Annotators still differ on "
        '*strength*.\n\n**Decision:** the planned "drop low-agreement pairs" experiment is not '
        "possible and is removed. Disagreement shows up only as ties, which are already dropped.",
        "## 8. Conversations with several pairs",
        f"{int((conv_sizes > 1).sum()):,} of {len(conv_sizes):,} conversations have more than "
        f"one pair (largest: {int(conv_sizes.max())}). **Decision:** sets and batches are built "
        "from whole conversations, so no conversation is in two sets.",
        f"Figures: {', '.join(figs)}.",
    ]
    (paths.REPORTS / "eda.md").write_text("\n\n".join(sections) + "\n")
    print(json.dumps(metrics, indent=2))
