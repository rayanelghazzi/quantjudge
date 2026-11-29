"""Stand-ins for GPU jobs: a fake trainer writes a 'model' that is just a
number saying how good it is, a fake quantizer copies it with a small loss, and a fake server
turns that number into a judge with matching accuracy."""

import hashlib
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

from quantjudge.config import DOMAINS
from quantjudge.train.reward import TrainResult


def make_pairs(prefix: str, n: int, domain_cycle=DOMAINS) -> pd.DataFrame:
    pads = np.random.default_rng(sum(map(ord, prefix)) + n).integers(0, 10, size=(n, 2))
    rows = []
    for i in range(n):
        rows.append(
            {
                "id": f"{prefix}{i}",
                "conv_id": f"{prefix}c{i}",
                "domain": domain_cycle[i % len(domain_cycle)],
                "prompt": [{"role": "user", "content": f"q{i}"}],
                # Lengths vary independently of quality, so "pick the longer" is no shortcut.
                "chosen": f"good {prefix}{i} " + "." * pads[i, 0],
                "rejected": f"bad {prefix}{i} " + "." * pads[i, 1],
                "chosen_position": 1 + i % 2,
            }
        )
    return pd.DataFrame(rows)


def make_batch(k: int) -> pd.DataFrame:
    parts = []
    for role, n in (("train", 60), ("gate", 400), ("early_stop", 10)):
        parts.append(make_pairs(f"b{k}{role}", n).assign(role=role))
    return pd.concat(parts, ignore_index=True).assign(batch=k)


class QualityJudge:
    """Agrees with the human label on a fixed share of pairs, decided by a hash of the pair id,
    so a better 'model' is right on a superset of a worse one's pairs."""

    def __init__(self, quality: float, name: str):
        self.quality, self.name = quality, name

    def score_many(self, conversations, answers):
        out = []
        for _conv, ans in zip(conversations, answers, strict=True):
            key = ans.split(" ")[1]
            # Stable hash (Python's hash() changes between runs).
            bucket = int(hashlib.md5(key.encode()).hexdigest()[:8], 16) % 1000
            right = bucket / 1000 < self.quality
            good = ans.startswith("good")
            out.append(1.0 if good == right else 0.0)
        return out

    def score(self, conversation, answers):
        return self.score_many([conversation] * len(answers), answers)


def fake_train(quality: float):
    def train_fn(train, early, out_dir, *, base_model, cfg, warm_start_adapter=None):
        out_dir = Path(out_dir)
        for sub in ("adapter", "merged"):
            (out_dir / sub).mkdir(parents=True, exist_ok=True)
            (out_dir / sub / "quality").write_text(str(quality))
        return TrainResult(
            out_dir / "adapter",
            out_dir / "merged",
            {"steps": 1, "warm_start": warm_start_adapter is not None},
        )

    return train_fn


def fake_quantize(loss: dict[str, float]):
    def quantize_fn(merged, out, precision, calib, **kw):
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        q = float((Path(merged) / "quality").read_text()) - loss[precision]
        (out / "quality").write_text(str(q))
        (out / "speed").write_text("0.5" if precision == "int8" else "0.6")
        return out

    return quantize_fn


@contextmanager
def fake_serve(model: str, name: str, **kwargs):
    quality = float((Path(model) / "quality").read_text())
    judge = QualityJudge(quality, name)
    speed_file = Path(model) / "speed"
    speed = float(speed_file.read_text()) if speed_file.exists() else 1.0

    def score(conversation, answers, _inner=judge.score):
        import time

        time.sleep(0.0005 * speed)
        return _inner(conversation, answers)

    judge.score = score
    yield judge
