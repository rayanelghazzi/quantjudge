"""A judge that runs a scoring model directly with Transformers.

Used for tests, for checking vLLM's scores (phase 3), and as the fallback if vLLM cannot serve
the quantized judge.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from quantjudge.formatting import Message, render


class HFJudge:
    def __init__(
        self,
        model: str | Path | Any,
        tokenizer: Any = None,
        *,
        device: str | None = None,
        batch_size: int = 8,
        max_length: int = 3072,
        name: str = "hf",
    ) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.name = name
        self._torch = torch
        if isinstance(model, str | Path):
            self.tokenizer = tokenizer or AutoTokenizer.from_pretrained(model)
            dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
            model = AutoModelForSequenceClassification.from_pretrained(model, dtype=dtype)
        else:
            self.tokenizer = tokenizer
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device).eval()
        self.model.config.pad_token_id = self.tokenizer.pad_token_id
        self.batch_size = batch_size
        self.max_length = max_length

    def score_texts(self, texts: Sequence[str]) -> list[float]:
        out: list[float] = []
        with self._torch.inference_mode():
            for start in range(0, len(texts), self.batch_size):
                enc = self.tokenizer(
                    list(texts[start : start + self.batch_size]),
                    add_special_tokens=False,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                ).to(self.device)
                logits = self.model(**enc).logits[:, 0]
                out.extend(logits.float().cpu().tolist())
        return out

    def score_many(
        self, conversations: Sequence[Sequence[Message]], answers: Sequence[str]
    ) -> list[float]:
        texts = [render(c, a, self.tokenizer) for c, a in zip(conversations, answers, strict=True)]
        return self.score_texts(texts)

    def score(self, conversation: Sequence[Message], answers: Sequence[str]) -> list[float]:
        return self.score_many([conversation] * len(answers), answers)
