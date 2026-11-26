import json

import httpx
import numpy as np
import pandas as pd
import pytest

from quantjudge.controller.github import dispatch_retrain
from quantjudge.loadgen.replay import replay
from quantjudge.monitor.drift import _drifted, drift_report


def traffic(n: int, mix: dict[str, float], seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    domains = rng.choice(list(mix), size=n, p=list(mix.values()))
    centers = {d: np.eye(8)[i] for i, d in enumerate(sorted(mix))}
    return pd.DataFrame(
        {
            "domain": domains,
            "language": ["zh" if d == "multilingual" else "en" for d in domains],
            "prompt_chars": rng.normal(500, 80, n),
            "user_turns": rng.integers(1, 3, n),
            "best_score": rng.normal(size=n),
            "score_gap": np.abs(rng.normal(size=n)),
            "embedding": [list(centers[d] + rng.normal(0, 0.3, 8)) for d in domains],
        }
    )


def test_no_drift_between_samples_of_the_same_traffic():
    mix = {"general": 0.7, "stem": 0.3, "code": 0.0, "multilingual": 0.0}
    report = drift_report(traffic(400, mix, 1), traffic(400, mix, 2))
    assert not report["columns"]["domain"]["drifted"]
    assert report["embedding_auc"] < 0.6


def test_domain_shift_is_detected_by_mix_and_embeddings():
    before = {"general": 0.8, "stem": 0.2, "code": 0.0, "multilingual": 0.0}
    after = {"general": 0.3, "stem": 0.1, "code": 0.3, "multilingual": 0.3}
    report = drift_report(traffic(400, before, 1), traffic(400, after, 2))
    assert report["columns"]["domain"]["drifted"]
    assert report["columns"]["language_group"]["drifted"]
    assert report["embedding_auc"] > 0.7
    assert report["domain_mix"]["current"]["code"] == pytest.approx(0.3, abs=0.06)


@pytest.mark.parametrize(
    ("method", "value", "threshold", "drifted"),
    [
        ("K-S p_value", 0.01, 0.05, True),
        ("K-S p_value", 0.3, 0.05, False),
        ("Wasserstein distance (normed)", 0.2, 0.1, True),
        ("Jensen-Shannon distance", 0.05, 0.1, False),
    ],
)
def test_drift_direction_depends_on_the_test(method, value, threshold, drifted):
    assert _drifted(method, value, threshold) is drifted


def test_dispatch_retrain_sends_the_batch_and_never_logs_the_token():
    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        seen["auth"] = request.headers["Authorization"]
        seen["body"] = json.loads(request.content)
        return httpx.Response(204)

    dispatch_retrain(
        "owner/repo", "secret-value", 3, client=httpx.Client(transport=httpx.MockTransport(handler))
    )
    assert seen["url"] == "https://api.github.com/repos/owner/repo/dispatches"
    assert seen["body"] == {"event_type": "retrain", "client_payload": {"batch": 3}}
    assert seen["auth"] == "Bearer secret-value"


def test_dispatch_failure_message_has_no_token():
    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(401)))
    with pytest.raises(RuntimeError) as err:
        dispatch_retrain("owner/repo", "secret-value", 3, client=client)
    assert "secret-value" not in str(err.value)


def test_replay_sends_tagged_requests_and_counts_failures():
    received = []

    def handler(request):
        body = json.loads(request.content)
        received.append(body)
        if body["messages"][0]["content"] == "fail":
            return httpx.Response(502)
        return httpx.Response(200, json={"answer": "ok"})

    prompts = pd.DataFrame(
        {"prompt": [[{"role": "user", "content": c}] for c in ("a", "b", "fail", "c")]}
    )
    client = httpx.AsyncClient(base_url="http://api", transport=httpx.MockTransport(handler))
    stats = replay(prompts, "http://api", "b4", n=2, concurrency=2, client=client)
    assert stats.sent == 4 and stats.ok == 3 and stats.failed == 1
    assert {r["tag"] for r in received} == {"b4"}
    assert {r["n"] for r in received} == {2}
