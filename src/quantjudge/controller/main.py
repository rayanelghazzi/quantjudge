"""Wire the controller to the real world (`qj serve controller`), as run on the serving VM.

Exports Prometheus gauges on :9101 for the "Loop" dashboard and logs one MLflow run per batch
(experiment "monitoring") with the drift report and accuracy check.
"""

from __future__ import annotations

import json
import os
from functools import cache
from pathlib import Path
from typing import Any

from prometheus_client import Counter, Gauge, start_http_server

from quantjudge.config import params, settings
from quantjudge.controller.loop import Controller, ControllerConfig, ControllerDeps

BATCH = Gauge("qj_loop_batch", "Batch the controller is on")
ACCURACY = Gauge("qj_loop_batch_accuracy", "Serving judge's accuracy on a batch", ["batch"])
REFERENCE = Gauge("qj_loop_reference_accuracy", "Reference accuracy of the serving judge")
THRESHOLD = Gauge("qj_loop_retrain_below", "Accuracy below which a retrain starts")
MIX_SHIFT = Gauge("qj_loop_mix_shift", "Domain-mix shift from the training mix", ["batch"])
MIX_SHIFT_THRESHOLD = Gauge("qj_loop_mix_shift_threshold", "Mix shift at which a retrain starts")
DRIFT_SHARE = Gauge("qj_loop_drift_share", "Share of drifted features", ["batch"])
EMB_AUC = Gauge("qj_loop_embedding_auc", "Embedding drift AUC (0.5 = no drift)", ["batch"])
DOMAIN_SHARE = Gauge(
    "qj_loop_domain_share", "Predicted domain share of traffic", ["batch", "domain"]
)
CHAMPION = Gauge("qj_loop_champion_version", "Judge version being served")
RETRAINS = Counter("qj_loop_retrains", "Retrains by outcome", ["status"])
EVENTS = Counter("qj_loop_events", "Controller events", ["type"])


def on_event(event: dict[str, Any]) -> None:
    kind = event["type"]
    EVENTS.labels(type=kind).inc()
    batch = str(event.get("batch", ""))
    if kind == "traffic":
        BATCH.set(event["batch"])
    elif kind == "accuracy":
        ACCURACY.labels(batch=batch).set(event["accuracy"])
        REFERENCE.set(event["reference"])
        THRESHOLD.set(
            event["reference"]
            - event.get("threshold", params()["retrain"]["accuracy_drop_threshold"])
        )
    elif kind == "drift":
        MIX_SHIFT.labels(batch=batch).set(event["mix_shift"])
        MIX_SHIFT_THRESHOLD.set(event["mix_shift_threshold"])
        DRIFT_SHARE.labels(batch=batch).set(event["drift_share"])
        if event.get("embedding_auc") is not None:
            EMB_AUC.labels(batch=batch).set(event["embedding_auc"])
    elif kind == "deployed":
        CHAMPION.set(event["version"])
    elif kind == "retrain_finished":
        RETRAINS.labels(status=str(event.get("status"))).inc()
    print(json.dumps(event, default=str), flush=True)


def log_batch(k: int, report: dict[str, Any]) -> None:
    import mlflow

    for domain, share in report["drift"]["domain_mix"]["current"].items():
        DOMAIN_SHARE.labels(batch=str(k), domain=domain).set(share)
    mlflow.set_experiment("monitoring")
    with mlflow.start_run(run_name=f"batch-{k}"):
        acc, drift = report["accuracy"], report["drift"]
        mlflow.log_params({"batch": k, "champion": report["champion"]})
        mlflow.log_metrics(
            {
                "accuracy": acc["accuracy"],
                "reference_accuracy": acc["reference_accuracy"],
                "drop": acc["drop"],
                "accuracy_trigger": float(acc["retrain"]),
                "mix_shift": drift["mix_shift"],
                "retrained": int(bool(report["retrain_reasons"])),
                "drift_share": drift["drift_share"],
                **({"embedding_auc": drift["embedding_auc"]} if drift["embedding_auc"] else {}),
                **{f"accuracy_{d}": v for d, v in acc["per_domain"].items()},
            }
        )
        mlflow.log_dict(report, "batch_report.json")


@cache
def _tokenizer(model_dir: str) -> Any:
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_dir)


def judge_for(url: str, model_dir: str) -> Any:
    from quantjudge.judge.vllm_judge import VLLMJudge

    return VLLMJudge(url, _tokenizer(model_dir), endpoint=params()["serve"]["judge_endpoint"])


def _mirror_state(state_path: Path, bucket: str) -> None:
    """Copy the state (with its event log) to results/replay-state.json, for `qj report replay`.
    Best effort: the loop does not stop for a failed upload."""
    from quantjudge.runtime import results

    try:
        results.write(bucket, "replay-state", json.loads(Path(state_path).read_text()))
    except Exception as e:
        print(f"could not mirror the state: {e}", flush=True)


def build(state_path: Path, end_batch: int) -> Controller:
    import pandas as pd

    from quantjudge.controller.github import dispatch_retrain, read_secret
    from quantjudge.controller.swap import JudgeSwapper
    from quantjudge.data import paths
    from quantjudge.loadgen.replay import replay
    from quantjudge.runtime import results
    from quantjudge.runtime.registry import Registry
    from quantjudge.runtime.vllm_docker import DockerVLLM
    from quantjudge.serve.request_log import RequestLog
    from quantjudge.train.data import load_batch

    p, s = params(), settings()
    api = os.environ.get("API_URL", "http://127.0.0.1:8080")
    registry = Registry(s.mlflow_tracking_uri, s.registered_model)

    swapper = JudgeSwapper(
        DockerVLLM(),
        registry,
        judge_for,
        api_url=api,
        models_dir=Path(os.environ.get("MODELS_DIR", "/work/models")),
        image=p["serve"]["vllm_image"],
        max_model_len=p["serve"]["judge_max_model_len"],
    )
    log = RequestLog(Path(os.environ.get("REQUEST_LOG_DIR", "/logs/requests")))
    repo = os.environ.get("GITHUB_REPO", "rayanelghazzi/quantjudge")

    def dispatch(batch: int) -> None:
        dispatch_retrain(repo, read_secret(s.gcp_project, "github-dispatch-token"), batch)

    def run_replay(prompts: pd.DataFrame, tag: str, limit: int) -> Any:
        return replay(prompts, api, tag, n=4, concurrency=8, limit=limit, seed=p["data"]["seed"])

    deps = ControllerDeps(
        registry=registry,
        swapper=swapper,
        judge_for=judge_for,
        replay=run_replay,
        read_log=log.read,
        load_labels=load_batch,
        load_prompts=lambda k: pd.read_parquet(paths.batch_dir(k) / "prompts.parquet"),
        dispatch=dispatch,
        read_result=lambda name: results.read(s.bucket, name),
        log_batch=log_batch,
        on_event=lambda event: (on_event(event), _mirror_state(state_path, s.bucket)),
    )
    cfg = ControllerConfig(
        end_batch=end_batch,
        mix_shift_threshold=p["retrain"]["mix_shift_threshold"],
        accuracy_threshold=p["retrain"]["accuracy_drop_threshold"],
        latest_batches=p["retrain"]["latest_batches"],
        older_sample_fraction=p["retrain"]["older_sample_fraction"],
    )
    return Controller(deps, cfg, state_path)


def main(state_path: Path, end_batch: int, metrics_port: int = 9101) -> None:
    start_http_server(metrics_port)
    build(state_path, end_batch).run()
