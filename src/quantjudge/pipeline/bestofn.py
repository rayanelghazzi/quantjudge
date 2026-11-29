"""Job `bestofn` (phase 9): how much best-of-N with our judge improves answers (table 3).

1. The chat model writes 8 candidates for each of the 500 best-of-N prompts (cached).
2. The reference judge (Skywork-Reward-V2-Llama-3.1-8B) scores every candidate once; so do the
   offline judge's FP16, INT8 and INT4 versions (cached per judge).
3. For N = 1, 2, 4, 8, using the first N candidates:
   - random pick: the mean reference score of the N candidates (what a random pick gets on
     average; equal to N = 1 in expectation),
   - our pick: the reference score of the candidate our judge scores highest,
   - reference pick: the best reference score among the N, an upper bound for any judge.
   Gains over random are paired per prompt, with bootstrap intervals over prompts.

PLAN.md section 5, "Best-of-N evaluation". Latency and cost per N are measured through the API
on the serving VM, not here.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from quantjudge.config import DOMAINS
from quantjudge.data import paths
from quantjudge.evaluate.stats import accuracy_interval
from quantjudge.pipeline.common import JobEnv, free_gpu
from quantjudge.runtime import results

NS = (1, 2, 4, 8)
PRECISIONS = ("fp16", "int8", "int4")
# prompts (with a `prompt` column), n -> n candidate answers per prompt
GenerateFn = Callable[[pd.DataFrame, int], list[list[str]]]


def score_candidates(judge: Any, prompts: pd.DataFrame, candidates: Sequence[Sequence[str]]):
    """Scores, shape (prompts, candidates). Uses the judge's batch call when it has one."""
    convs = [c for c, cands in zip(prompts["prompt"], candidates, strict=True) for _ in cands]
    flat = [a for cands in candidates for a in cands]
    if hasattr(judge, "score_many"):
        scores = judge.score_many(convs, flat)
    else:
        scores = [
            s
            for c, cands in zip(prompts["prompt"], candidates, strict=True)
            for s in judge.score(c, list(cands))
        ]
    width = len(candidates[0])
    return np.asarray(scores, dtype=float).reshape(len(candidates), width)


def picks(ref: np.ndarray, ours: np.ndarray, n: int) -> dict[str, np.ndarray]:
    """Per-prompt reference score of each way of picking among the first n candidates."""
    r, o = ref[:, :n], ours[:, :n]
    rows = np.arange(len(r))
    return {
        "random": r.mean(axis=1),
        "ours": r[rows, o.argmax(axis=1)],  # ties go to the earliest candidate, as in the API
        "reference": r.max(axis=1),
    }


def _interval(x: np.ndarray, seed: int) -> dict[str, float]:
    i = accuracy_interval(x, 0.95, seed)
    return {"mean": i.estimate, "low": i.low, "high": i.high}


def bon_table(
    ref: np.ndarray, ours: np.ndarray, domains: np.ndarray, seed: int = 0
) -> list[dict[str, Any]]:
    """Table 3 rows: one per (N, domain), domain "all" first."""
    rows = []
    for n in NS:
        p = picks(ref, ours, n)
        for d in ["all", *DOMAINS]:
            m = np.ones(len(ref), bool) if d == "all" else domains == d
            if not m.any():
                continue
            gain = p["ours"][m] - p["random"][m]
            ceiling = p["reference"][m] - p["random"][m]
            rows.append(
                {
                    "n": n,
                    "domain": d,
                    "prompts": int(m.sum()),
                    "random": _interval(p["random"][m], seed),
                    "ours": _interval(p["ours"][m], seed),
                    "reference": _interval(p["reference"][m], seed),
                    "gain": _interval(gain, seed),
                    # Share of the reference judge's gain that ours captures (n = 1 has none).
                    "share_of_upper_bound": (
                        float(gain.mean() / ceiling.mean()) if ceiling.mean() > 0 else None
                    ),
                }
            )
    return rows


def _cached_scores(path: Path, compute: Callable[[], np.ndarray]) -> np.ndarray:
    if path.exists():
        return np.load(path)
    scores = compute()
    np.save(path, scores)
    return scores


def run_bestofn(
    env: JobEnv,
    *,
    generate_fn: GenerateFn,
    prompts: pd.DataFrame | None = None,
    judges: dict[str, str] | None = None,
    reference: str | None = None,
) -> dict[str, Any]:
    p = env.params
    work = env.work / "bestofn"
    work.mkdir(parents=True, exist_ok=True)
    prompts = prompts if prompts is not None else pd.read_parquet(paths.BESTOFN_PROMPTS)
    prompts = prompts.reset_index(drop=True)
    reference = reference or p["models"]["reference_judge"]
    offline = env.work / "offline"
    judges = judges or {
        "fp16": str(offline / "merged"),
        "int8": str(offline / "int8"),
        "int4": str(offline / "int4"),
    }
    for name, model in judges.items():
        if not Path(model).exists():
            raise FileNotFoundError(f"offline judge {name} not found at {model}; run phase 5")
    n_max = max(NS)

    cand_file = work / "candidates.json"
    if cand_file.exists():
        candidates = json.loads(cand_file.read_text())
    else:
        candidates = generate_fn(prompts, n_max)
        cand_file.write_text(json.dumps(candidates))
        free_gpu()
    if len(candidates) != len(prompts) or any(len(c) != n_max for c in candidates):
        raise ValueError("candidate count does not match the prompts")

    max_len = p["bestofn"]["judge_max_model_len"]
    scores: dict[str, np.ndarray] = {}
    for name, model in [("reference", reference), *judges.items()]:

        def compute(model=model, name=name):
            with env.serve(str(model), name, max_model_len=max_len) as judge:
                return score_candidates(judge, prompts, candidates)

        scores[name] = _cached_scores(work / f"scores-{name}.npy", compute)

    domains = prompts["domain"].to_numpy()
    seed = p["data"]["seed"]
    tables = {name: bon_table(scores["reference"], scores[name], domains, seed) for name in judges}
    lengths = [len(a) for c in candidates for a in c]
    report = {
        "prompts": len(prompts),
        "candidates_per_prompt": n_max,
        "chat_model": p["models"]["chat"],
        "reference_judge": reference,
        "generation": p["bestofn"]["generation"],
        "answer_chars": {
            "mean": float(np.mean(lengths)),
            "empty": int(sum(x == 0 for x in lengths)),
        },
        "tables": tables,
    }
    results.write(env.bucket, "bestofn", report)

    mlflow = env.registry.mlflow
    mlflow.set_experiment("bestofn")
    with mlflow.start_run(run_name="bestofn") as run:
        for name, rows in tables.items():
            for r in rows:
                if r["domain"] == "all":
                    mlflow.log_metric(f"{name}_ours_n{r['n']}", r["ours"]["mean"])
                    mlflow.log_metric(f"{name}_gain_n{r['n']}", r["gain"]["mean"])
        mlflow.log_dict(report, "bestofn_report.json")
        mlflow.log_artifact(str(cand_file))
        report["run_id"] = run.info.run_id
    results.write(env.bucket, "bestofn", report)
    return report


def vllm_generate_fn(params: dict[str, Any]) -> GenerateFn:
    """Candidates from the chat model in a vLLM container, many prompts in flight at once."""

    def generate(prompts: pd.DataFrame, n: int) -> list[list[str]]:
        import asyncio

        from quantjudge.runtime.vllm_docker import DockerVLLM, VLLMSpec
        from quantjudge.serve.chat import VLLMChat

        g = params["bestofn"]["generation"]
        spec = VLLMSpec(
            model=params["models"]["chat"],
            port=8102,
            image=params["serve"]["vllm_image"],
            name="qj-chat",
            pooling=False,
            max_model_len=params["serve"]["chat_max_model_len"],
            gpu_memory_utilization=0.85,
        )

        async def run_all(url: str) -> list[list[str]]:
            chat = VLLMChat(url, spec.name)
            sem = asyncio.Semaphore(g["concurrency"])

            async def one(conv) -> list[str]:
                async with sem:
                    return await chat.generate(
                        list(conv), n, g["max_tokens"], g["temperature"], top_p=g["top_p"]
                    )

            return await asyncio.gather(*(one(c) for c in prompts["prompt"]))

        with DockerVLLM().serving(spec) as url:
            return asyncio.run(run_all(url))

    return generate
