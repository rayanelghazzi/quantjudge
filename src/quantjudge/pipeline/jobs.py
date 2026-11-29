"""Wire the jobs to the real components: TRL training, llm-compressor, vLLM, MLflow, the bucket.

Run inside the pipeline image on the pipeline VM (`qj job <name>`), with the host's Docker socket,
`/work` and `/cache` mounted at the same paths (see infra/pipeline_runner.sh).
"""

from __future__ import annotations

import os
import subprocess
from functools import cache
from pathlib import Path
from typing import Any

from quantjudge.config import REPO_ROOT, params, settings
from quantjudge.pipeline.common import JobEnv, vllm_serve_fn


@cache
def _tokenizer(model: str) -> Any:
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model)


def real_env() -> JobEnv:
    from quantjudge.runtime.registry import Registry

    p, s = params(), settings()
    return JobEnv(
        work=Path(os.environ.get("QJ_WORK", "/work")),
        bucket=s.bucket,
        params=p,
        registry=Registry(s.mlflow_tracking_uri, s.registered_model),
        serve=vllm_serve_fn(p, _tokenizer),
        tokenizer=_tokenizer(p["models"]["judge_base"]),
    )


def pull_data(targets: tuple[str, ...] = ("split", "batches")) -> None:
    """Fetch the data stages' outputs from the bucket. The image has dvc.yaml, dvc.lock and the
    DVC config but no git repository, so DVC runs without one."""

    def dvc(*args: str) -> None:
        subprocess.run(["dvc", *args], cwd=REPO_ROOT, check=True)

    dvc("config", "--local", "core.no_scm", "true")
    dvc("pull", *targets)


def cycle(k: int, max_train_pairs: int | None = None) -> dict[str, Any]:
    from quantjudge.pipeline.cycle import run_cycle
    from quantjudge.quantize.recipes import quantize
    from quantjudge.train.reward import train

    pull_data()
    return run_cycle(
        k, real_env(), train_fn=train, quantize_fn=quantize, max_train_pairs=max_train_pairs
    )


def offline() -> dict[str, Any]:
    from quantjudge.pipeline.offline import run_offline
    from quantjudge.quantize.recipes import quantize
    from quantjudge.train.reward import train

    pull_data()
    return run_offline(real_env(), train_fn=train, quantize_fn=quantize)


def bestofn() -> dict[str, Any]:
    from quantjudge.pipeline.bestofn import run_bestofn, vllm_generate_fn

    pull_data(("split",))
    env = real_env()
    return run_bestofn(env, generate_fn=vllm_generate_fn(env.params), judges=offline_judges(env))


def offline_judges(env: JobEnv) -> dict[str, str]:
    """The phase 5 judge's three versions: on this VM's disk, or else from its MLflow run."""
    from quantjudge.runtime import results

    local = {"fp16": "merged", "int8": "int8", "int4": "int4"}
    out = {}
    run_id = (results.read(env.bucket, "offline") or {}).get("run_id")
    for precision, sub in local.items():
        here = env.work / "offline" / sub
        if (here / "config.json").exists():
            out[precision] = str(here)
            continue
        if not run_id:
            raise FileNotFoundError("no offline judge on disk and no offline run in MLflow")
        dest = env.work / "offline-mlflow"
        env.registry.mlflow.artifacts.download_artifacts(
            run_id=run_id, artifact_path=precision, dst_path=str(dest)
        )
        out[precision] = str(dest / precision)
    return out


def feasibility() -> dict[str, Any]:
    from quantjudge.judge.hf_judge import HFJudge
    from quantjudge.pipeline.feasibility import run_feasibility
    from quantjudge.quantize.recipes import quantize
    from quantjudge.train.reward import train

    pull_data()
    p = params()
    return run_feasibility(
        real_env(),
        train_fn=train,
        quantize_fn=quantize,
        hf_judge_fn=lambda d: HFJudge(d, batch_size=8, max_length=p["data"]["max_length"]),
        tokenize_fn=lambda judge, texts: judge.tokenize(texts),
    )
