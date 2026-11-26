"""Label a prompt's language and domain, for drift monitoring (PLAN.md section 6).

- Language: fastText `lid.176` on the user messages. Not English means the `multilingual`
  domain, which is exactly how HelpSteer3 defines it (reports/eda.md).
- Domain for English prompts: logistic regression over `multilingual-e5-small` embeddings,
  choosing between general, stem and code.

The serving API loads one `PromptClassifier` at start-up; the `domain_clf` data stage trains it.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from quantjudge.formatting import Message

EMBEDDING_MODEL = "intfloat/multilingual-e5-small"
LID_URL = "https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.ftz"
ENGLISH_DOMAINS = ("general", "stem", "code")


def user_text(conversation: Sequence[Message], max_chars: int = 4000) -> str:
    """All user turns, oldest first. The first request usually says what the topic is."""
    text = "\n".join(m["content"] for m in conversation if m["role"] == "user")
    return text[:max_chars]


@dataclass
class Label:
    language: str
    domain: str
    embedding: list[float] | None = None


class LanguageDetector:
    def __init__(self, model_path: Path) -> None:
        import fasttext

        self._model = fasttext.load_model(str(model_path))

    def detect(self, texts: Sequence[str]) -> list[str]:
        out = []
        for text in texts:
            labels, _ = self._model.predict(" ".join(text.split())[:2000] or " ", k=1)
            out.append(labels[0].removeprefix("__label__"))
        return out


class Embedder:
    def __init__(self, device: str | None = None) -> None:
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(EMBEDDING_MODEL, device=device)

    def embed(self, texts: Sequence[str], batch_size: int = 64) -> Any:
        return self._model.encode(
            [f"query: {t}" for t in texts],
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )


class PromptClassifier:
    """Loads what the `domain_clf` stage saved in `directory`."""

    def __init__(self, directory: Path, device: str | None = None) -> None:
        import joblib

        meta = json.loads((directory / "meta.json").read_text())
        self.languages = LanguageDetector(directory / meta["lid_file"])
        self.embedder = Embedder(device)
        self.domain_model = joblib.load(directory / meta["domain_model_file"])

    def label(self, conversations: Sequence[Sequence[Message]]) -> list[Label]:
        """Language, domain and the prompt embedding (logged for embedding drift)."""
        texts = [user_text(c) for c in conversations]
        languages = self.languages.detect(texts)
        embeddings = self.embedder.embed(texts)
        domains = ["multilingual"] * len(texts)
        english = [i for i, lang in enumerate(languages) if lang == "en"]
        if english:
            predicted = self.domain_model.predict(embeddings[english])
            for i, d in zip(english, predicted, strict=True):
                domains[i] = str(d)
        return [
            Label(lang, d, [round(float(x), 5) for x in emb])
            for lang, d, emb in zip(languages, domains, embeddings, strict=True)
        ]
