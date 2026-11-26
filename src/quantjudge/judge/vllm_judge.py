"""A judge served by vLLM as a pooling (scoring) model, called over HTTP.

The judge input is rendered here with `formatting.render`, the same function training uses, and
sent as plain text. Which endpoint returns the score, and with which activation, is confirmed
in phase 3 (IMPLEMENTATION_PLAN.md, check A). Any increasing activation keeps the ranking, so the
choice only has to be the same everywhere.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import httpx

from quantjudge.formatting import Message, render


def parse_scores(endpoint: str, body: dict[str, Any]) -> list[float]:
    """Extract one score per input from a vLLM pooling response."""
    rows = sorted(body["data"], key=lambda r: r.get("index", 0))
    if endpoint == "classify":
        return [float(r["probs"][0]) for r in rows]
    if endpoint == "pooling":
        values = [r["data"] for r in rows]
        return [float(v[0] if isinstance(v, list) else v) for v in values]
    raise ValueError(f"unknown endpoint {endpoint!r}")


class VLLMJudge:
    def __init__(
        self,
        base_url: str,
        tokenizer: Any,
        *,
        model: str | None = None,
        endpoint: str = "classify",
        name: str = "vllm",
        timeout: float = 120.0,
        batch_size: int = 64,
        client: httpx.Client | None = None,
    ) -> None:
        self.name = name
        self.tokenizer = tokenizer
        self.endpoint = endpoint
        self.batch_size = batch_size
        self._client = client or httpx.Client(base_url=base_url, timeout=timeout)
        self._model = model or self._served_model()

    def _served_model(self) -> str:
        return self._client.get("/v1/models").json()["data"][0]["id"]

    def score_texts(self, texts: Sequence[str]) -> list[float]:
        out: list[float] = []
        for start in range(0, len(texts), self.batch_size):
            chunk = list(texts[start : start + self.batch_size])
            resp = self._client.post(
                f"/{self.endpoint}", json={"model": self._model, "input": chunk}
            )
            resp.raise_for_status()
            out.extend(parse_scores(self.endpoint, resp.json()))
        return out

    def score_many(
        self, conversations: Sequence[Sequence[Message]], answers: Sequence[str]
    ) -> list[float]:
        texts = [render(c, a, self.tokenizer) for c, a in zip(conversations, answers, strict=True)]
        return self.score_texts(texts)

    def score(self, conversation: Sequence[Message], answers: Sequence[str]) -> list[float]:
        return self.score_many([conversation] * len(answers), answers)

    def tokenize(self, texts: Sequence[str]) -> list[list[int]]:
        """Token IDs vLLM itself produces for each text (phase 3 token check)."""
        out = []
        for text in texts:
            resp = self._client.post("/tokenize", json={"model": self._model, "prompt": text})
            resp.raise_for_status()
            out.append(list(resp.json()["tokens"]))
        return out

    def healthy(self) -> bool:
        try:
            return self._client.get("/health").status_code == 200
        except httpx.HTTPError:
            return False
