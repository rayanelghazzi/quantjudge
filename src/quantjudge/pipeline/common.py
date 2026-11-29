"""What every job needs: where to work, how to serve a model as a judge, and scoring helpers.

Jobs receive a `JobEnv`, so tests can swap in fake servers, trainers and registries.
"""

from __future__ import annotations

import gc
from collections.abc import Callable, Iterator, Sequence
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from quantjudge.evaluate.latency import LatencyResult, measure
from quantjudge.evaluate.scoring import score_pairs
from quantjudge.judge.interface import Judge

# (model directory or Hugging Face id, short name) -> context manager yielding a judge
ServeFn = Callable[[str, str], AbstractContextManager[Judge]]


@dataclass
class JobEnv:
    work: Path
    bucket: str
    params: dict[str, Any]
    registry: Any
    serve: ServeFn
    tokenizer: Any


def free_gpu() -> None:
    """Release cached GPU memory so a vLLM container can start next to this process."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def vllm_serve_fn(params: dict[str, Any], tokenizer_for: Callable[[str], Any]) -> ServeFn:
    """The real `serve`: a vLLM pooling server in a sibling container, wrapped as a judge."""
    from quantjudge.judge.vllm_judge import VLLMJudge
    from quantjudge.runtime.vllm_docker import DockerVLLM, VLLMSpec

    manager = DockerVLLM()

    @contextmanager
    def serve(model: str, name: str, max_model_len: int | None = None) -> Iterator[Judge]:
        spec = VLLMSpec(
            model=str(model),
            port=8101,
            image=params["serve"]["vllm_image"],
            name=f"qj-{name}",
            max_model_len=max_model_len or params["serve"]["judge_max_model_len"],
        )
        with manager.serving(spec) as url:
            yield VLLMJudge(
                url,
                tokenizer_for(str(model)),
                model=spec.name,
                endpoint=params["serve"]["judge_endpoint"],
                name=name,
            )

    return serve


def score_sets(judge: Judge, sets: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    return {name: score_pairs(judge, df) for name, df in sets.items()}


def latency_workload(
    pairs: pd.DataFrame,
    prompts: int,
    candidates: int,
    seed: int,
    tokenizer: Any = None,
    max_len: int | None = None,
) -> list[tuple[Sequence[dict[str, str]], list[str]]]:
    """Realistic scoring requests: real conversations, each with `candidates` real answers drawn
    from the same set (so lengths match what the judge sees). With a tokenizer, only answers that
    fit the judge's context with that conversation are drawn (vLLM rejects longer inputs)."""
    from quantjudge.formatting import render

    rng = np.random.default_rng(seed)
    answers = np.concatenate([pairs["chosen"].to_numpy(), pairs["rejected"].to_numpy()])
    work = []
    for conv in pairs.iloc[rng.permutation(len(pairs))]["prompt"]:
        conv = list(conv)
        picked: list[str] = []
        for i in rng.permutation(len(answers))[: candidates * 20]:
            ans = str(answers[i])
            if tokenizer is not None and max_len is not None:
                text = render(conv, ans, tokenizer)
                if len(tokenizer(text, add_special_tokens=False)["input_ids"]) > max_len:
                    continue
            picked.append(ans)
            if len(picked) == candidates:
                break
        if len(picked) == candidates:
            work.append((conv, picked))
        if len(work) == prompts:
            break
    return work


def measure_latency(
    judge: Judge, pairs: pd.DataFrame, params: dict[str, Any], tokenizer: Any = None
) -> LatencyResult:
    cfg = params["latency"]
    workload = latency_workload(
        pairs,
        cfg["prompts"],
        cfg["candidates"],
        params["data"]["seed"],
        tokenizer=tokenizer,
        max_len=params["serve"]["judge_max_model_len"],
    )
    return measure(judge, workload, warmup=cfg["warmup"])


def calibration_texts(pairs: pd.DataFrame, tokenizer: Any, n: int, seed: int) -> list[str]:
    from quantjudge.formatting import render

    sample = pairs.iloc[np.random.default_rng(seed).permutation(len(pairs))[:n]]
    return [
        render(p, a, tokenizer) for p, a in zip(sample["prompt"], sample["chosen"], strict=True)
    ]
