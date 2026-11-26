"""Latency harness for judge scoring (IMPLEMENTATION_PLAN.md phase 3, check B).

Provisional method until the quantization discussion settles it: one judge server alone on the
GPU, warm-up requests first, then each request scores the N candidates of one prompt.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass

import numpy as np

from quantjudge.formatting import Message
from quantjudge.judge.interface import Judge


@dataclass
class LatencyResult:
    requests: int
    candidates: int
    concurrency: int
    p50_s: float
    p95_s: float
    requests_per_s: float

    def as_dict(self) -> dict:
        return asdict(self)


def measure(
    judge: Judge,
    workload: Sequence[tuple[Sequence[Message], Sequence[str]]],
    *,
    warmup: int = 20,
    concurrency: int = 1,
) -> LatencyResult:
    """`workload`: (conversation, candidates) items; every request scores one item."""
    for conv, answers in list(workload)[:warmup]:
        judge.score(conv, answers)

    def one(item: tuple[Sequence[Message], Sequence[str]]) -> float:
        start = time.perf_counter()
        judge.score(*item)
        return time.perf_counter() - start

    wall = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        times = np.asarray(list(pool.map(one, workload)))
    wall = time.perf_counter() - wall
    return LatencyResult(
        requests=len(times),
        candidates=len(workload[0][1]) if workload else 0,
        concurrency=concurrency,
        p50_s=float(np.median(times)),
        p95_s=float(np.quantile(times, 0.95)),
        requests_per_s=len(times) / wall if wall > 0 else float("nan"),
    )
