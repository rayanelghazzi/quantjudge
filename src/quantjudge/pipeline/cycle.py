"""Job `cycle k`: retrain the judge after batch k, gate it, and deploy it if it passes.

1. Train on the loop's training data (warm start from the champion's adapter).
2. Score the new FP16 judge and the champion on the same pairs; gate part 1.
3. Quantize to INT8 and INT4, score and time them; gate part 2 picks the precision.
4. Log everything to MLflow, register the chosen version, make it the champion.
5. Leave `results/cycle-k.json` in the bucket for GitHub Actions and the controller.

Batch 1 has no champion to compare with, so its judge only has to pass the floor checks.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from quantjudge.data import paths
from quantjudge.evaluate import gate
from quantjudge.evaluate.scoring import score_pairs
from quantjudge.judge import FirstJudge, LengthJudge
from quantjudge.pipeline.common import (
    JobEnv,
    calibration_texts,
    free_gpu,
    measure_latency,
    score_sets,
)
from quantjudge.quantize.recipes import PRECISIONS
from quantjudge.runtime import results
from quantjudge.train.data import load_batch, loop_training_data
from quantjudge.train.reward import TrainConfig, TrainResult


@dataclass
class Scored:
    gate: pd.DataFrame  # gate slice of the newest batch
    eval: pd.DataFrame  # fixed evaluation set
    reference: pd.DataFrame  # gate slices of every batch trained on
    latency: Any = None


def _reference_slices(batches: list[int], loader=load_batch) -> pd.DataFrame:
    frames = [loader(b) for b in batches]
    return pd.concat([f[f["role"] == "gate"] for f in frames], ignore_index=True)


def _score(
    env: JobEnv, model: str, name: str, sets: dict[str, pd.DataFrame], timed: bool
) -> Scored:
    with env.serve(model, name) as judge:
        s = score_sets(judge, sets)
        lat = measure_latency(judge, sets["eval"], env.params, env.tokenizer) if timed else None
    k = sets["gate_batch"]
    ref = s["reference"]
    return Scored(
        gate=ref[ref["id"].isin(set(k["id"]))], eval=s["eval"], reference=ref, latency=lat
    )


def _gate_kwargs(p: dict[str, Any]) -> dict[str, float]:
    g = p["gate"]
    return {
        "domain_max_drop": g["domain_max_drop"],
        "overall_max_drop": g["overall_max_drop"],
        "confidence": g["confidence"],
    }


def run_cycle(
    k: int,
    env: JobEnv,
    *,
    train_fn: Callable[..., TrainResult],
    quantize_fn: Callable[..., Path],
    loader=load_batch,
    eval_set: pd.DataFrame | None = None,
    max_train_pairs: int | None = None,
) -> dict[str, Any]:
    """`max_train_pairs` is the forced gate-failure test (phase 7): train from scratch on that
    many pairs. Such a run never deploys, and writes `results/cycle-<k>-forced.json`."""
    p = env.params
    mlflow = env.registry.mlflow
    forced = max_train_pairs is not None
    tag = f"cycle-{k}-forced" if forced else f"cycle-{k}"
    work = env.work / tag
    champion = env.registry.champion() if k > 1 else None

    data = loop_training_data(
        k,
        latest_batches=p["retrain"]["latest_batches"],
        older_sample_fraction=p["retrain"]["older_sample_fraction"],
        max_pairs=p["retrain"]["max_pairs"],
        seed=p["data"]["seed"],
        loader=loader,
    )
    if forced:
        data = dataclasses.replace(
            data, train=data.train.sample(n=max_train_pairs, random_state=p["data"]["seed"])
        )
    warm = None
    if champion is not None and not forced:
        warm = env.registry.download(champion.adapter_uri, work / "champion-adapter")

    trained = train_fn(
        data.train,
        data.early_stop,
        work,
        base_model=p["models"]["judge_base"],
        cfg=TrainConfig.from_params(p),
        warm_start_adapter=warm,
    )
    free_gpu()

    eval_set = eval_set if eval_set is not None else pd.read_parquet(paths.EVAL_SET)
    reference = _reference_slices(data.batches, loader)
    sets = {
        "eval": eval_set,
        "reference": reference,
        "gate_batch": reference[reference["batch"] == k],
    }
    baselines = {
        "length": score_pairs(LengthJudge(), eval_set),
        "first": score_pairs(FirstJudge(), eval_set),
    }

    new = _score(env, str(trained.merged_dir), "candidate-fp16", sets, timed=True)
    deployed = None
    if champion is not None:
        champion_dir = env.registry.download(champion.source, work / "champion")
        deployed = _score(env, str(champion_dir), "champion", sets, timed=False)

    kw = _gate_kwargs(p)
    d1 = gate.part1(
        new.gate,
        new.eval,
        baselines,
        deployed.gate if deployed else None,
        deployed.eval if deployed else None,
        **kw,
    )
    report: dict[str, Any] = {
        "cycle": k,
        "forced_gate_test": forced,
        "batches": data.batches,
        "training": data.describe(),
        "train_metrics": {kk: v for kk, v in trained.metrics.items() if kk != "config"},
        "champion_before": champion.version if champion else None,
        "part1": d1.report(),
    }

    candidates: dict[str, Scored] = {"fp16": new}
    model_dirs: dict[str, Path] = {"fp16": trained.merged_dir}
    d2 = None
    if d1.passed:
        calib = calibration_texts(
            data.train, env.tokenizer, p["quantize"]["calibration_samples"], p["data"]["seed"]
        )
        for precision in PRECISIONS:
            model_dirs[precision] = quantize_fn(
                trained.merged_dir,
                work / precision,
                precision,
                calib,
                max_length=p["quantize"]["calibration_max_length"],
                smoothquant_strength=p["quantize"]["smoothquant_strength"],
            )
            free_gpu()
        for precision in PRECISIONS:
            candidates[precision] = _score(
                env, str(model_dirs[precision]), f"candidate-{precision}", sets, timed=True
            )
        d2 = gate.part2(
            gate.Candidate(new.gate, new.eval, new.latency.p50_s),
            {
                q: gate.Candidate(c.gate, c.eval, c.latency.p50_s)
                for q, c in candidates.items()
                if q != "fp16"
            },
            deployed.gate if deployed else None,
            deployed.eval if deployed else None,
            quant_max_drop=p["gate"]["quant_max_drop"],
            latency_tolerance=p["gate"]["latency_tolerance"],
            **kw,
        )
        report["part2"] = d2.report()

    accuracies = {
        f"{name}_{which}_accuracy": float(getattr(s, which)["correct"].mean())
        for name, s in candidates.items()
        for which in ("gate", "eval", "reference")
    }
    if deployed is not None:
        accuracies |= {
            "champion_gate_accuracy": float(deployed.gate["correct"].mean()),
            "champion_eval_accuracy": float(deployed.eval["correct"].mean()),
        }
    report["accuracy"] = accuracies
    report["latency_p50_s"] = {n: s.latency.p50_s for n, s in candidates.items() if s.latency}

    mlflow.set_experiment("loop")
    with mlflow.start_run(run_name=tag) as run:
        mlflow.log_params(
            {
                "cycle": k,
                "batches": json.dumps(data.batches),
                "warm_start": warm is not None,
                "train_pairs": len(data.train),
            }
        )
        mlflow.log_metrics(
            {**accuracies, **{f"latency_p50_{n}": v for n, v in report["latency_p50_s"].items()}}
        )
        mlflow.log_dict(report, "gate_report.json")
        mlflow.log_artifacts(str(trained.adapter_dir), artifact_path="adapter")
        status = "rejected"
        if d2 is not None and forced:
            status = "passed-not-deployed"
        elif d2 is not None:
            chosen = d2.chosen
            mlflow.log_artifacts(str(model_dirs[chosen]), artifact_path="model")
            ref_acc = float(candidates[chosen].reference["correct"].mean())
            version = env.registry.register(
                run.info.run_id,
                "model",
                precision=chosen,
                reference_accuracy=ref_acc,
                batches=data.batches,
                extra_tags={"cycle": str(k)},
            )
            env.registry.promote(version.version)
            status = "deployed"
            report |= {"chosen": chosen, "version": version.version, "reference_accuracy": ref_acc}
        mlflow.set_tag("status", status)
        report |= {"status": status, "run_id": run.info.run_id}

    results.write(env.bucket, tag, report)
    return report
