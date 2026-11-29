"""Generate N candidate answers with the chat model served by vLLM (OpenAI-compatible API).

vLLM samples all N in one request and shares the prompt's KV cache between them.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

import httpx

from quantjudge.formatting import Message


class ChatModel(Protocol):
    async def generate(
        self, messages: Sequence[Message], n: int, max_tokens: int, temperature: float
    ) -> list[str]: ...


class VLLMChat:
    def __init__(self, base_url: str, model: str, client: httpx.AsyncClient | None = None):
        self.model = model
        self._client = client or httpx.AsyncClient(base_url=base_url, timeout=300)

    async def generate(
        self,
        messages: Sequence[Message],
        n: int,
        max_tokens: int,
        temperature: float,
        top_p: float = 0.95,
    ) -> list[str]:
        resp = await self._client.post(
            "/v1/chat/completions",
            json={
                "model": self.model,
                "messages": [{"role": m["role"], "content": m["content"]} for m in messages],
                "n": n,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "top_p": top_p,
            },
        )
        resp.raise_for_status()
        choices = sorted(resp.json()["choices"], key=lambda c: c["index"])
        return [c["message"]["content"] or "" for c in choices]

    async def healthy(self) -> bool:
        try:
            return (await self._client.get("/health")).status_code == 200
        except httpx.HTTPError:
            return False
