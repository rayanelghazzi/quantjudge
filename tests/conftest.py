"""Shared fixtures."""

import pytest
from fakes import fake_serve

from quantjudge.config import params
from quantjudge.pipeline.common import JobEnv
from quantjudge.runtime.registry import Registry


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    p = dict(params())
    p["latency"] = {"prompts": 20, "candidates": 4, "warmup": 2}
    p["quantize"] = {**p["quantize"], "calibration_samples": 4}
    reg = Registry(f"file://{tmp_path}/mlruns", "cycle-test")
    tok = type(
        "Tok",
        (),
        {
            "apply_chat_template": lambda self, c, **k: str(c),
            "__call__": lambda self, t, **k: {"input_ids": t.split()},
        },
    )()
    return JobEnv(
        work=tmp_path / "work",
        bucket=str(tmp_path / "bucket"),
        params=p,
        registry=reg,
        serve=fake_serve,
        tokenizer=tok,
    )
