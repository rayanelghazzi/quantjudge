"""The best-of-N API.

POST /v1/best_of_n   generate N answers, let the judge pick one, log the request
GET  /healthz        chat and judge reachable
GET  /metrics        Prometheus
GET  /admin/status   current judge, last request time (used by the idle shutdown)
POST /admin/judge    switch to another judge server (local callers only; used by the controller)
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.concurrency import run_in_threadpool
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field, field_validator

from quantjudge.judge.interface import Judge
from quantjudge.serve.chat import ChatModel
from quantjudge.serve.metrics import Metrics
from quantjudge.serve.request_log import RequestLog

LOCAL_HOSTS = {"127.0.0.1", "::1", "localhost", "testclient"}


class ChatMessage(BaseModel):
    role: str
    content: str


class BestOfNRequest(BaseModel):
    messages: list[ChatMessage] = Field(min_length=1)
    n: int = Field(default=4, ge=1, le=8)
    max_tokens: int = Field(default=512, ge=1, le=2048)
    temperature: float = Field(default=0.8, ge=0, le=2)
    tag: str = Field(default="live", max_length=64)
    return_candidates: bool = False

    @field_validator("messages")
    @classmethod
    def ends_with_user(cls, messages: list[ChatMessage]) -> list[ChatMessage]:
        if messages[-1].role != "user":
            raise ValueError("the last message must come from the user")
        return messages


class JudgeSwitch(BaseModel):
    url: str
    version: str
    model_dir: str


@dataclass
class ServeState:
    chat: ChatModel
    judge_factory: Callable[[str, str], Judge]  # (url, model_dir) -> judge
    log: RequestLog
    metrics: Metrics = field(default_factory=Metrics)
    classifier: Any = None  # quantjudge.classify.PromptClassifier, optional
    judge: Judge | None = None
    judge_version: str = "none"
    last_request: float = 0.0
    # Requests still running per judge version; a swap waits for the old one to reach 0.
    in_flight: dict[str, int] = field(default_factory=dict)


def create_app(state: ServeState) -> FastAPI:
    app = FastAPI(title="quantjudge", version="0.1.0")
    app.state.qj = state

    @app.post("/v1/best_of_n")
    async def best_of_n(req: BestOfNRequest) -> dict[str, Any]:
        judge, version = state.judge, state.judge_version
        if judge is None:
            raise HTTPException(503, "no judge loaded yet")
        state.last_request = time.time()
        messages = [m.model_dump() for m in req.messages]
        start = time.perf_counter()
        state.in_flight[version] = state.in_flight.get(version, 0) + 1
        try:
            candidates = await state.chat.generate(messages, req.n, req.max_tokens, req.temperature)
            generated = time.perf_counter()
            scores = await run_in_threadpool(judge.score, messages, candidates)
            judged = time.perf_counter()
        except Exception as exc:
            state.metrics.requests.labels(judge_version=version, status="error").inc()
            raise HTTPException(502, f"upstream failed: {type(exc).__name__}") from exc
        finally:
            state.in_flight[version] -= 1

        best = max(range(len(scores)), key=lambda i: (scores[i], -i))
        ordered = sorted(scores, reverse=True)
        label = await run_in_threadpool(_label, state.classifier, messages)
        total = time.perf_counter() - start

        m = state.metrics
        m.requests.labels(judge_version=version, status="ok").inc()
        m.request_latency.labels(judge_version=version).observe(total)
        m.generate_latency.labels(n=str(req.n)).observe(generated - start)
        m.judge_latency.labels(judge_version=version, n=str(req.n)).observe(judged - generated)
        m.best_score.labels(judge_version=version).observe(scores[best])
        m.prompts.labels(
            domain=label["domain"], language_group="en" if label["language"] == "en" else "other"
        ).inc()

        state.log.append(
            req.tag,
            {
                "time": time.time(),
                "tag": req.tag,
                "judge_version": version,
                "n": req.n,
                "language": label["language"],
                "domain": label["domain"],
                "prompt_chars": sum(len(x["content"]) for x in messages),
                "user_turns": sum(x["role"] == "user" for x in messages),
                "best_score": scores[best],
                "score_gap": (ordered[0] - ordered[1]) if len(ordered) > 1 else 0.0,
                "generate_s": generated - start,
                "judge_s": judged - generated,
                "total_s": total,
                "embedding": label["embedding"],
            },
        )
        body: dict[str, Any] = {
            "answer": candidates[best],
            "index": best,
            "scores": scores,
            "judge_version": version,
            "labels": {"language": label["language"], "domain": label["domain"]},
            "timings_ms": {
                "generate": round((generated - start) * 1000, 1),
                "judge": round((judged - generated) * 1000, 1),
                "total": round(total * 1000, 1),
            },
        }
        if req.return_candidates:
            body["candidates"] = candidates
        return body

    @app.get("/healthz")
    async def healthz() -> dict[str, Any]:
        chat_ok = await state.chat.healthy() if hasattr(state.chat, "healthy") else True
        judge = state.judge
        judge_ok = judge is not None and (not hasattr(judge, "healthy") or judge.healthy())
        if not (chat_ok and judge_ok):
            raise HTTPException(503, {"chat": chat_ok, "judge": judge_ok})
        return {"chat": True, "judge": True, "judge_version": state.judge_version}

    @app.get("/metrics")
    async def metrics() -> Response:
        return Response(generate_latest(state.metrics.registry), media_type=CONTENT_TYPE_LATEST)

    @app.get("/admin/status")
    async def status() -> dict[str, Any]:
        return {
            "judge_version": state.judge_version,
            "last_request": state.last_request,
            "in_flight": {v: n for v, n in state.in_flight.items() if n},
        }

    @app.post("/admin/judge")
    async def switch_judge(body: JudgeSwitch, request: Request) -> dict[str, Any]:
        if request.client is None or request.client.host not in LOCAL_HOSTS:
            raise HTTPException(403, "local callers only")
        state.judge = await run_in_threadpool(state.judge_factory, body.url, body.model_dir)
        state.judge_version = body.version
        state.metrics.set_judge(body.version)
        return {"judge_version": body.version}

    return app


def _label(classifier: Any, messages: list[dict[str, str]]) -> dict[str, Any]:
    if classifier is None:
        return {"language": "unknown", "domain": "unknown", "embedding": None}
    lab = classifier.label([messages])[0]
    return {"language": lab.language, "domain": lab.domain, "embedding": lab.embedding}
