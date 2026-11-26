"""Stage `domain_clf`: train and evaluate the prompt classifier used for drift monitoring.

Trains on the replay pool's English conversations, evaluates on the fixed evaluation set, and
writes models/domain_clf/ plus reports/domain_clf.json.
"""

from __future__ import annotations

import json
import urllib.request

import numpy as np
import pandas as pd

from quantjudge.classify import (
    ENGLISH_DOMAINS,
    LID_URL,
    Embedder,
    PromptClassifier,
    user_text,
)
from quantjudge.config import DOMAINS, params
from quantjudge.data import paths


def _conversations(path) -> pd.DataFrame:
    df = pd.read_parquet(path).drop_duplicates("conv_id")
    return df.assign(text=df["prompt"].map(user_text))


def _device() -> str | None:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else None


def run() -> None:
    import joblib
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import classification_report, confusion_matrix

    out = paths.DOMAIN_CLF
    out.mkdir(parents=True, exist_ok=True)
    lid_path = out / "lid.176.ftz"
    if not lid_path.exists():
        urllib.request.urlretrieve(LID_URL, lid_path)

    train = _conversations(paths.REPLAY_POOL)
    test = _conversations(paths.EVAL_SET)
    embedder = Embedder(device=_device())

    english = train[train["domain"].isin(ENGLISH_DOMAINS)]
    model = LogisticRegression(max_iter=2000, C=4.0, class_weight="balanced")
    model.fit(embedder.embed(english["text"].tolist()), english["domain"])
    joblib.dump(model, out / "domain_model.joblib")
    meta = {
        "lid_file": lid_path.name,
        "domain_model_file": "domain_model.joblib",
        "embedding_model": "intfloat/multilingual-e5-small",
        "trained_on_conversations": len(english),
        "seed": params()["data"]["seed"],
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")

    # Evaluate the full pipeline (language detector, then domain model) on held-out data.
    clf = PromptClassifier(out, device=_device())
    labels = clf.label(test["prompt"].tolist())
    predicted = np.array([lab.domain for lab in labels])
    truth = test["domain"].to_numpy()
    lang_is_multi = predicted == "multilingual"
    report = {
        "test_conversations": len(test),
        "accuracy": float((predicted == truth).mean()),
        "multilingual_detection": {
            "recall": float(lang_is_multi[truth == "multilingual"].mean()),
            "false_positive_rate": float(lang_is_multi[truth != "multilingual"].mean()),
        },
        "per_domain": {
            d: {
                k: float(v)
                for k, v in classification_report(truth, predicted, output_dict=True)[d].items()
            }
            for d in DOMAINS
        },
        "confusion": {
            "labels": list(DOMAINS),
            "matrix": confusion_matrix(truth, predicted, labels=list(DOMAINS)).tolist(),
        },
    }
    (paths.REPORTS / "domain_clf.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("accuracy", "multilingual_detection")}, indent=2))
