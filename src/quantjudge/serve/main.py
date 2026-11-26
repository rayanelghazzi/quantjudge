"""Build the API from the environment (`qj serve api`), as run on the serving VM.

Environment:
  CHAT_URL         vLLM chat server, default http://127.0.0.1:8000
  CHAT_MODEL       served chat model name, default "chat"
  CLASSIFIER_DIR   models/domain_clf from DVC; without it prompts are labelled "unknown"
  REQUEST_LOG_DIR  where request logs go, default /logs/requests
The judge is set later by the controller through POST /admin/judge.
"""

from __future__ import annotations

import os
from functools import cache
from pathlib import Path
from typing import Any

from fastapi import FastAPI

from quantjudge.config import params
from quantjudge.serve.app import ServeState, create_app
from quantjudge.serve.chat import VLLMChat
from quantjudge.serve.request_log import RequestLog


@cache
def _tokenizer(model_dir: str) -> Any:
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_dir)


def judge_factory(url: str, model_dir: str) -> Any:
    from quantjudge.judge.vllm_judge import VLLMJudge

    return VLLMJudge(
        url, _tokenizer(model_dir), endpoint=params()["serve"]["judge_endpoint"], name="served"
    )


def build_app() -> FastAPI:
    classifier = None
    clf_dir = os.environ.get("CLASSIFIER_DIR")
    if clf_dir and Path(clf_dir, "meta.json").exists():
        from quantjudge.classify import PromptClassifier

        classifier = PromptClassifier(Path(clf_dir), device="cpu")
    state = ServeState(
        chat=VLLMChat(
            os.environ.get("CHAT_URL", "http://127.0.0.1:8000"),
            os.environ.get("CHAT_MODEL", "chat"),
        ),
        judge_factory=judge_factory,
        log=RequestLog(Path(os.environ.get("REQUEST_LOG_DIR", "/logs/requests"))),
        classifier=classifier,
    )
    return create_app(state)
