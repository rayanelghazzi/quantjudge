"""Job `offline`: the judge behind result tables 1 and 2 (IMPLEMENTATION_PLAN.md phase 5).

Trains once on the whole replay pool, quantizes it, and evaluates every precision on the final
test set, next to the simple baselines and an upper-bound reward model. Writes
`results/offline.json`; `qj report tables` turns it into reports/tables.md.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd

from quantjudge.data import paths
from quantjudge.evaluate.scoring import accuracy_table, aligned, score_pairs
from quantjudge.evaluate.stats import paired_diff
from quantjudge.judge import FirstJudge, LengthJudge, RandomJudge
from quantjudge.pipeline.common import JobEnv, calibration_texts, free_gpu, measure_latency
from quantjudge.quantize.recipes import PRECISIONS
from quantjudge.runtime import results
from quantjudge.train.data import offline_training_data
from quantjudge.train.reward import TrainConfig, TrainResult


def _dir_size_gb(path: Path) -> float:
    return sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file()) / 1e9


def _table(scored: pd.DataFrame) -> dict[str, Any]:
    return accuracy_table(scored).reset_index().to_dict(orient="records")


def run_offline(
    env: JobEnv,
    *,
    train_fn: Callable[..., TrainResult],
    quantize_fn: Callable[..., Path],
    pool: pd.DataFrame | None = None,
    test: pd.DataFrame | None = None,
    upper_bound: str | None = None,
) -> dict[str, Any]:
    p = env.params
    mlflow = env.registry.mlflow
    work = env.work / "offline"
    pool = pool if pool is not None else pd.read_parquet(paths.REPLAY_POOL)
    test = test if test is not None else pd.read_parquet(paths.FINAL_TEST)
    upper_bound = upper_bound if upper_bound is not None else p["models"]["upper_bound_judge"]

    data = offline_training_data(pool, p["train"]["offline_early_stop_pairs"], p["data"]["seed"])
    if (work / "merged" / "tokenizer_config.json").exists():
        # A previous run finished training (the tokenizer is saved last); reuse it after a crash.
        metrics_file = work / "train_metrics.json"
        metrics = json.loads(metrics_file.read_text()) if metrics_file.exists() else {}
        trained = TrainResult(work / "adapter", work / "merged", {**metrics, "reused": True})
    else:
        trained = train_fn(
            data.train,
            data.early_stop,
            work,
            base_model=p["models"]["judge_base"],
            cfg=TrainConfig.from_params(p),
        )
        free_gpu()

    model_dirs: dict[str, Path] = {"fp16": trained.merged_dir}
    calib = calibration_texts(
        data.train, env.tokenizer, p["quantize"]["calibration_samples"], p["data"]["seed"]
    )
    for precision in PRECISIONS:
        if (work / precision / ".quantized").exists():
            model_dirs[precision] = work / precision
            continue
        model_dirs[precision] = quantize_fn(
            trained.merged_dir,
            work / precision,
            precision,
            calib,
            max_length=p["quantize"]["calibration_max_length"],
            smoothquant_strength=p["quantize"]["smoothquant_strength"],
        )
        Path(model_dirs[precision], ".quantized").touch()
        free_gpu()

    scored: dict[str, pd.DataFrame] = {
        "length": score_pairs(LengthJudge(), test),
        "first": score_pairs(FirstJudge(), test),
        "random": score_pairs(RandomJudge(seed=p["data"]["seed"]), test),
    }
    latency: dict[str, Any] = {}
    # Each model's scores and latency are kept on disk, so a rerun after a crash skips them.
    cache = work / "scores"
    cache.mkdir(parents=True, exist_ok=True)
    for name, model in [*model_dirs.items(), ("upper_bound", upper_bound)]:
        scores_file, latency_file = cache / f"{name}.parquet", cache / f"{name}.latency.json"
        if scores_file.exists() and (name not in model_dirs or latency_file.exists()):
            scored[name] = pd.read_parquet(scores_file)
            if name in model_dirs:
                latency[name] = json.loads(latency_file.read_text())
            continue
        with env.serve(str(model), name) as judge:
            scored[name] = score_pairs(judge, test)
            if name in model_dirs:
                latency[name] = measure_latency(judge, test, p, env.tokenizer).as_dict()
                latency_file.write_text(json.dumps(latency[name]))
        scored[name].to_parquet(scores_file)

    versus_fp16 = {}
    for precision in PRECISIONS:
        a, b = aligned(scored[precision], scored["fp16"])
        d = paired_diff(a["correct"].to_numpy(), b["correct"].to_numpy(), 0.95)
        versus_fp16[precision] = {
            "diff": d.diff,
            "low": d.lower,
            "high": d.upper,
            "disagreements": d.disagreements,
        }

    report = {
        "train_metrics": {k: v for k, v in trained.metrics.items() if k != "config"},
        "training": data.describe(),
        "test_pairs": len(test),
        "table1": {name: _table(s) for name, s in scored.items() if name not in PRECISIONS},
        "table2": {
            precision: {
                "accuracy": _table(scored[precision]),
                "vs_fp16": versus_fp16.get(precision),
                "size_gb": _dir_size_gb(model_dirs[precision]),
                "latency": latency[precision],
            }
            for precision in model_dirs
        },
        "upper_bound_model": upper_bound,
    }

    # Saved before MLflow logging, so an MLflow failure does not lose the results.
    results.write(env.bucket, "offline", report)
    mlflow.set_experiment("offline")
    with mlflow.start_run(run_name="offline-judge") as run:
        mlflow.log_metrics(
            {f"{n}_test_accuracy": float(s["correct"].mean()) for n, s in scored.items()}
        )
        mlflow.log_dict(report, "offline_report.json")
        mlflow.log_artifacts(str(trained.adapter_dir), artifact_path="adapter")
        for precision, d in model_dirs.items():
            mlflow.log_artifacts(str(d), artifact_path=precision)
        for name, s in scored.items():
            mlflow.log_table(s, f"scores/{name}.json")
        report["run_id"] = run.info.run_id

    results.write(env.bucket, "offline", report)
    return report
