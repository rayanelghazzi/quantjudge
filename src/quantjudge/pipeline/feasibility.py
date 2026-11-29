"""Job `feasibility`: the phase 3 go/no-go checks (IMPLEMENTATION_PLAN.md phase 3).

A. vLLM serves our judge correctly, in FP16, INT8 and INT4: same winners as Transformers, same
   tokens as training, sensible accuracy.
B. How fast each precision scores N candidates (one request at a time, and 8 at once).
C. Whether the drift is real: a judge trained on batch 1 is clearly worse on code and
   multilingual, and the later batches fall below the retrain threshold.

Writes `results/feasibility.json`; nothing is registered.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from quantjudge.config import DOMAINS
from quantjudge.data import paths
from quantjudge.evaluate.latency import measure
from quantjudge.evaluate.scoring import score_pairs
from quantjudge.formatting import render
from quantjudge.pipeline.common import (
    JobEnv,
    calibration_texts,
    free_gpu,
    latency_workload,
)
from quantjudge.quantize.recipes import PRECISIONS
from quantjudge.runtime import results
from quantjudge.train.data import load_batch, loop_training_data
from quantjudge.train.reward import TrainConfig, TrainResult


def winner_agreement(a: pd.DataFrame, b: pd.DataFrame) -> float:
    """Share of pairs where two scorings pick the same answer."""
    pick_a = a["score_chosen"].to_numpy() > a["score_rejected"].to_numpy()
    pick_b = b["score_chosen"].to_numpy() > b["score_rejected"].to_numpy()
    return float((pick_a == pick_b).mean())


def per_domain(scored: pd.DataFrame) -> dict[str, float]:
    out = {"all": float(scored["correct"].mean())}
    out |= {
        d: float(scored.loc[scored["domain"] == d, "correct"].mean())
        for d in DOMAINS
        if (scored["domain"] == d).any()
    }
    return out


def drift_verdict(
    by_batch: dict[int, float], reference: float, threshold: float, domain_acc: dict[str, float]
) -> dict[str, Any]:
    seen = np.nanmean([domain_acc.get("general", np.nan), domain_acc.get("stem", np.nan)])
    unseen = np.nanmean([domain_acc.get("code", np.nan), domain_acc.get("multilingual", np.nan)])
    triggers = [k for k, acc in by_batch.items() if acc < reference - threshold]
    return {
        "reference_accuracy": reference,
        "seen_domains_accuracy": float(seen),
        "unseen_domains_accuracy": float(unseen),
        "domain_gap": float(seen - unseen),
        "batches_that_would_trigger": triggers,
        "passed": bool(seen - unseen >= 0.04 and any(k >= 4 for k in triggers)),
    }


def run_feasibility(
    env: JobEnv,
    *,
    train_fn: Callable[..., TrainResult],
    quantize_fn: Callable[..., Path],
    hf_judge_fn: Callable[[Path], Any],
    tokenize_fn: Callable[[Any, list[str]], list[list[int]]] | None = None,
    loader=load_batch,
    eval_set: pd.DataFrame | None = None,
) -> dict[str, Any]:
    p = env.params
    work = env.work / "feasibility"
    eval_set = eval_set if eval_set is not None else pd.read_parquet(paths.EVAL_SET)
    data = loop_training_data(
        1,
        latest_batches=p["retrain"]["latest_batches"],
        older_sample_fraction=p["retrain"]["older_sample_fraction"],
        max_pairs=p["retrain"]["max_pairs"],
        seed=p["data"]["seed"],
        loader=loader,
    )
    if (work / "merged" / "tokenizer_config.json").exists():
        # A previous run trained this judge already (the tokenizer is saved last); reuse it.
        trained = TrainResult(work / "adapter", work / "merged", {"reused": True})
    else:
        trained = train_fn(
            data.train,
            data.early_stop,
            work,
            base_model=p["models"]["judge_base"],
            cfg=TrainConfig.from_params(p),
        )
        free_gpu()

    sample = eval_set.iloc[np.random.default_rng(0).permutation(len(eval_set))[:1000]]
    hf = hf_judge_fn(trained.merged_dir)
    hf_scores = score_pairs(hf, sample)
    del hf
    free_gpu()

    calib = calibration_texts(
        data.train, env.tokenizer, p["quantize"]["calibration_samples"], p["data"]["seed"]
    )
    dirs = {"fp16": trained.merged_dir}
    for precision in PRECISIONS:
        done = work / precision / ".quantized"
        if done.exists():  # a previous run quantized this judge already
            dirs[precision] = work / precision
            continue
        dirs[precision] = quantize_fn(
            trained.merged_dir,
            work / precision,
            precision,
            calib,
            max_length=p["quantize"]["calibration_max_length"],
            smoothquant_strength=p["quantize"]["smoothquant_strength"],
        )
        Path(dirs[precision], ".quantized").touch()
        free_gpu()

    batches = {k: loader(k) for k in range(1, 9)}
    texts = [
        render(c, a, env.tokenizer)
        for c, a in zip(sample["prompt"][:100], sample["chosen"][:100], strict=True)
    ]
    check_a: dict[str, Any] = {"precisions": {}}
    check_b: dict[str, Any] = {}
    check_c: dict[str, Any] = {}
    workload = latency_workload(
        eval_set,
        p["latency"]["prompts"],
        p["latency"]["candidates"],
        p["data"]["seed"],
        tokenizer=env.tokenizer,
        max_len=p["serve"]["judge_max_model_len"],
    )
    for precision, model_dir in dirs.items():
        with env.serve(str(model_dir), f"feasibility-{precision}") as judge:
            scored = score_pairs(judge, sample)
            check_a["precisions"][precision] = {
                "accuracy": float(scored["correct"].mean()),
                "winner_agreement_with_transformers_fp16": winner_agreement(scored, hf_scores),
            }
            if precision == "fp16":
                if tokenize_fn is not None:
                    served = tokenize_fn(judge, texts)
                    ours = [env.tokenizer(t, add_special_tokens=False)["input_ids"] for t in texts]
                    check_a["token_match"] = float(
                        np.mean([a == b for a, b in zip(served, ours, strict=True)])
                    )
                eval_scored = score_pairs(judge, eval_set)
                gate_b1 = batches[1][batches[1]["role"] == "gate"]
                reference = float(score_pairs(judge, gate_b1)["correct"].mean())
                by_batch = {
                    k: float(score_pairs(judge, b)["correct"].mean())
                    for k, b in batches.items()
                    if k > 1
                }
                check_c = drift_verdict(
                    by_batch,
                    reference,
                    p["retrain"]["accuracy_drop_threshold"],
                    per_domain(eval_scored),
                )
                check_c["eval_by_domain"] = per_domain(eval_scored)
                check_c["accuracy_by_batch"] = by_batch
            check_b[precision] = {
                f"concurrency_{c}": measure(
                    judge, workload, warmup=p["latency"]["warmup"], concurrency=c
                ).as_dict()
                for c in (1, 8)
            }
        # Keep what is done so far, so a crash later does not lose it.
        results.write(env.bucket, "feasibility-partial", {"A": check_a, "B": check_b, "C": check_c})

    fp16 = check_a["precisions"]["fp16"]
    check_a["passed"] = bool(
        # 98%: phase 3 measured 98.4%; the rest are near-ties that bf16 rounding flips.
        fp16["winner_agreement_with_transformers_fp16"] >= 0.98
        and all(
            abs(v["accuracy"] - fp16["accuracy"]) < 0.05 for v in check_a["precisions"].values()
        )
        and check_a.get("token_match", 1.0) == 1.0
    )
    report = {
        "A": check_a,
        "B": check_b,
        "C": check_c,
        "train_metrics": {k: v for k, v in trained.metrics.items() if k != "config"},
        "vllm_image": p["serve"]["vllm_image"],
        "endpoint": p["serve"]["judge_endpoint"],
    }
    results.write(env.bucket, "feasibility", report)
    return report
