"""Stage `download`: HelpSteer3 `preference`, pinned to one Hugging Face commit."""

from __future__ import annotations

from quantjudge.config import params
from quantjudge.data import paths


def run() -> None:
    from datasets import load_dataset

    cfg = params()["data"]
    if not cfg["revision"]:
        raise ValueError("params.yaml data.revision must be pinned to a commit hash")
    dataset = load_dataset(cfg["dataset"], cfg["subset"], revision=cfg["revision"])
    paths.RAW.mkdir(parents=True, exist_ok=True)
    for split in ("train", "validation"):
        dataset[split].to_parquet(paths.raw_split(split))
        print(f"{split}: {dataset[split].num_rows} rows -> {paths.raw_split(split)}")
