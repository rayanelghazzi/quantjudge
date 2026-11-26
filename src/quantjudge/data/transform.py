"""Stage `transform`: HelpSteer3 rows become preference pairs (PLAN.md 4.2).

Steps 1 to 5 of PLAN.md 4.2 happen here; the length cut (step 6) happens in `split`, after the
EDA has chosen the limit. `chosen` and `rejected` are stored as plain answer strings; the
training code turns them into judge input with `formatting.render`.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from quantjudge.config import params
from quantjudge.data import paths
from quantjudge.formatting import render

PAIR_COLUMNS = [
    "id",
    "conv_id",
    "source_split",
    "prompt",
    "chosen",
    "rejected",
    "chosen_position",
    "margin",
    "domain",
    "language",
    "language_kind",
    "n_turns",
    "n_annotators",
    "agreement",
]


def _hash(*parts: str) -> str:
    h = hashlib.sha1()
    for part in parts:
        h.update(part.encode())
        h.update(b"\x00")
    return h.hexdigest()[:16]


def _messages(context: Any) -> list[dict[str, str]]:
    return [{"role": str(m["role"]), "content": str(m["content"])} for m in context]


def conversation_id(context: Sequence[dict[str, str]]) -> str:
    return _hash(json.dumps(list(context), ensure_ascii=False, sort_keys=True))


def agreement(overall: int, individual_scores: Sequence[int]) -> float:
    """Share of annotators whose score has the same sign as the overall verdict."""
    if not individual_scores:
        return float("nan")
    sign = np.sign(overall)
    return float(np.mean([np.sign(s) == sign for s in individual_scores]))


def row_to_pair(row: dict[str, Any], split: str) -> dict[str, Any] | None:
    """One HelpSteer3 row to one pair, or None for a tie."""
    overall = int(row["overall_preference"])
    if overall == 0:
        return None
    context = _messages(row["context"])
    r1, r2 = str(row["response1"]), str(row["response2"])
    chosen, rejected, position = (r1, r2, 1) if overall < 0 else (r2, r1, 2)
    individual = row.get("individual_preference")
    scores = [] if individual is None else [int(p["score"]) for p in individual]
    domain = str(row["domain"])
    conv = conversation_id(context)
    return {
        "id": _hash(conv, r1, r2),
        "conv_id": conv,
        "source_split": split,
        "prompt": context,
        "chosen": chosen,
        "rejected": rejected,
        "chosen_position": position,
        "margin": abs(overall),
        "domain": domain,
        "language": str(row["language"]),
        "language_kind": "programming" if domain == "code" else "natural",
        "n_turns": sum(m["role"] == "user" for m in context),
        "n_annotators": len(scores),
        "agreement": agreement(overall, scores),
    }


def to_pairs(raw: pd.DataFrame, split: str) -> pd.DataFrame:
    pairs = [row_to_pair(r, split) for r in raw.to_dict("records")]
    return pd.DataFrame([p for p in pairs if p is not None], columns=PAIR_COLUMNS)


def deduplicate(pairs: pd.DataFrame) -> pd.DataFrame:
    """Keep one copy of each (conversation, response 1, response 2).

    HelpSteer3 repeats many rows verbatim, annotations included, within and across its train and
    validation splits (reports/eda.md). Copies would let a pair appear in training and in an
    evaluation set at once. `n_copies` records how many rows each pair had.
    """
    counts = pairs.groupby("id").size().rename("n_copies")
    # Prefer the train copy when a pair is in both splits; the official split is not used later.
    ordered = pairs.sort_values("source_split", kind="stable")
    unique = ordered.drop_duplicates("id", keep="first").join(counts, on="id")
    return unique.sort_index().reset_index(drop=True)


def add_token_lengths(pairs: pd.DataFrame, tokenizer: Any) -> pd.DataFrame:
    """Token counts of the full judge input for each side, and of the prompt alone."""

    def count(texts: list[str]) -> list[int]:
        out: list[int] = []
        for start in range(0, len(texts), 1000):
            enc = tokenizer(texts[start : start + 1000], add_special_tokens=False)
            out.extend(len(ids) for ids in enc["input_ids"])
        return out

    prompts = [
        tokenizer.apply_chat_template(
            list(p), tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        for p in pairs["prompt"]
    ]
    chosen = [
        render(p, a, tokenizer) for p, a in zip(pairs["prompt"], pairs["chosen"], strict=True)
    ]
    rejected = [
        render(p, a, tokenizer) for p, a in zip(pairs["prompt"], pairs["rejected"], strict=True)
    ]
    out = pairs.copy()
    out["prompt_tokens"] = count(prompts)
    out["chosen_len"] = count(chosen)
    out["rejected_len"] = count(rejected)
    out["max_len"] = out[["chosen_len", "rejected_len"]].max(axis=1)
    return out


def run() -> None:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(params()["models"]["judge_base"])
    frames = []
    for split in ("train", "validation"):
        raw = pd.read_parquet(paths.raw_split(split))
        pairs = to_pairs(raw, split)
        print(f"{split}: {len(raw)} rows, {len(raw) - len(pairs)} ties dropped, {len(pairs)} pairs")
        frames.append(pairs)
    all_pairs = pd.concat(frames, ignore_index=True)
    pairs = deduplicate(all_pairs)
    print(f"{len(all_pairs) - len(pairs)} duplicate pairs dropped, {len(pairs)} unique pairs")
    pairs = add_token_lengths(pairs, tokenizer)
    pairs.to_parquet(paths.PAIRS, index=False)
    print(f"-> {paths.PAIRS}")
