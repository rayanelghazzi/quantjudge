"""File locations shared by the data stages, dvc.yaml and later phases."""

from __future__ import annotations

from pathlib import Path

from quantjudge.config import REPO_ROOT

DATA = REPO_ROOT / "data"
RAW = DATA / "raw"
PAIRS = DATA / "pairs.parquet"
SPLITS = DATA / "splits"
EVAL_SET = SPLITS / "eval.parquet"
FINAL_TEST = SPLITS / "final_test.parquet"
REPLAY_POOL = SPLITS / "replay_pool.parquet"
BESTOFN_PROMPTS = SPLITS / "bestofn_prompts.parquet"
BATCHES = DATA / "batches"
MODELS = REPO_ROOT / "models"
DOMAIN_CLF = MODELS / "domain_clf"
REPORTS = REPO_ROOT / "reports"
FIGURES = REPORTS / "figures"


def raw_split(split: str) -> Path:
    return RAW / f"{split}.parquet"


def batch_dir(k: int) -> Path:
    return BATCHES / f"b{k}"
