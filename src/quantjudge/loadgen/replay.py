"""Load generator: send conversations to the best-of-N API with a fixed concurrency.

The true domain and language of each prompt stay in the batch files; the API only sees the
conversation, as it would with real users.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import asdict, dataclass

import httpx
import numpy as np
import pandas as pd


@dataclass
class ReplayStats:
    tag: str
    sent: int
    ok: int
    failed: int
    seconds: float
    p50_s: float
    p95_s: float

    def as_dict(self) -> dict:
        return asdict(self)


async def _replay(
    conversations: list[list[dict[str, str]]],
    url: str,
    tag: str,
    n: int,
    max_tokens: int,
    concurrency: int,
    client: httpx.AsyncClient | None,
) -> ReplayStats:
    own = client is None
    client = client or httpx.AsyncClient(base_url=url, timeout=600)
    sem = asyncio.Semaphore(concurrency)
    latencies: list[float] = []
    failed = 0

    async def one(conv: list[dict[str, str]]) -> None:
        nonlocal failed
        async with sem:
            start = time.perf_counter()
            try:
                resp = await client.post(
                    "/v1/best_of_n",
                    json={"messages": conv, "n": n, "max_tokens": max_tokens, "tag": tag},
                )
                resp.raise_for_status()
                latencies.append(time.perf_counter() - start)
            except httpx.HTTPError:
                failed += 1

    start = time.perf_counter()
    try:
        await asyncio.gather(*(one(c) for c in conversations))
    finally:
        if own:
            await client.aclose()
    lat = np.asarray(latencies) if latencies else np.asarray([np.nan])
    return ReplayStats(
        tag=tag,
        sent=len(conversations),
        ok=len(latencies),
        failed=failed,
        seconds=time.perf_counter() - start,
        p50_s=float(np.nanmedian(lat)),
        p95_s=float(np.nanquantile(lat, 0.95)),
    )


def sample_conversations(prompts: pd.DataFrame, limit: int | None, seed: int) -> list:
    order = np.random.default_rng(seed).permutation(len(prompts))
    picked = prompts.iloc[order[:limit] if limit else order]
    return [
        [{"role": m["role"], "content": m["content"]} for m in conv] for conv in picked["prompt"]
    ]


def replay(
    prompts: pd.DataFrame,
    url: str,
    tag: str,
    *,
    n: int = 4,
    max_tokens: int = 512,
    concurrency: int = 8,
    limit: int | None = None,
    seed: int = 0,
    client: httpx.AsyncClient | None = None,
) -> ReplayStats:
    conversations = sample_conversations(prompts, limit, seed)
    return asyncio.run(_replay(conversations, url, tag, n, max_tokens, concurrency, client))
