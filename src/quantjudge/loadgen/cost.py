"""Latency and GPU cost of best-of-N for each N, measured through the API (table 3, phase 9).

For each N, two runs over the same prompts:
- one request at a time: end-to-end latency (p50, p95), what a user waits;
- `concurrency` at a time: throughput. The VM's one GPU serves every request in flight, so
  GPU-seconds per request = wall seconds / requests completed, and the dollar cost per 1,000
  requests follows from the VM's hourly price.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import pandas as pd

from quantjudge.loadgen.replay import ReplayStats, replay

ReplayFn = Callable[..., ReplayStats]


def measure_cost(
    prompts: pd.DataFrame,
    url: str,
    *,
    ns: Sequence[int] = (1, 2, 4, 8),
    requests: int = 100,
    concurrency: int = 8,
    max_tokens: int = 1024,
    usd_per_hour: float,
    seed: int = 0,
    replay_fn: ReplayFn = replay,
) -> dict[str, Any]:
    by_n: dict[str, Any] = {}
    for n in ns:
        kw = dict(n=n, max_tokens=max_tokens, limit=requests, seed=seed)
        single = replay_fn(prompts, url, f"cost-n{n}-c1", concurrency=1, **kw)
        many = replay_fn(prompts, url, f"cost-n{n}-c{concurrency}", concurrency=concurrency, **kw)
        gpu_s = many.seconds / max(many.ok, 1)
        by_n[str(n)] = {
            "p50_s": single.p50_s,
            "p95_s": single.p95_s,
            "gpu_s": gpu_s,
            "usd_per_1000": gpu_s / 3600 * usd_per_hour * 1000,
            "failed": single.failed + many.failed,
        }
    return {
        "requests": requests,
        "concurrency": concurrency,
        "max_tokens": max_tokens,
        "usd_per_hour": usd_per_hour,
        "by_n": by_n,
    }
