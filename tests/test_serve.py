import pytest
from fastapi.testclient import TestClient

from quantjudge.judge import LengthJudge
from quantjudge.serve.app import ServeState, create_app
from quantjudge.serve.request_log import RequestLog


class FakeChat:
    def __init__(self):
        self.calls = []

    async def generate(self, messages, n, max_tokens, temperature):
        self.calls.append((messages, n))
        return [f"answer {'x' * i}" for i in range(n)]  # the last one is longest

    async def healthy(self):
        return True


class FakeLabel:
    language, domain, embedding = "en", "code", [0.1, 0.2]


class FakeClassifier:
    def label(self, conversations):
        return [FakeLabel() for _ in conversations]


@pytest.fixture
def setup(tmp_path):
    state = ServeState(
        chat=FakeChat(),
        judge_factory=lambda url, model_dir: LengthJudge(),
        log=RequestLog(tmp_path / "logs"),
        classifier=FakeClassifier(),
    )
    return state, TestClient(create_app(state))


BODY = {"messages": [{"role": "user", "content": "How do I sort a list?"}], "n": 4, "tag": "b3"}


def test_no_judge_means_503(setup):
    _, client = setup
    assert client.post("/v1/best_of_n", json=BODY).status_code == 503
    assert client.get("/healthz").status_code == 503


def test_best_of_n_picks_the_judges_favourite_and_logs_it(setup):
    state, client = setup
    assert (
        client.post(
            "/admin/judge", json={"url": "http://j", "version": "v7", "model_dir": "/m"}
        ).status_code
        == 200
    )
    resp = client.post("/v1/best_of_n", json={**BODY, "return_candidates": True})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["index"] == 3 and body["answer"] == "answer xxx"
    assert body["judge_version"] == "v7"
    assert body["labels"] == {"language": "en", "domain": "code"}
    assert len(body["candidates"]) == 4
    logged = state.log.read("b3")
    assert len(logged) == 1
    row = logged.iloc[0]
    assert row["domain"] == "code" and row["judge_version"] == "v7"
    assert row["score_gap"] == pytest.approx(1.0)
    assert list(row["embedding"]) == [0.1, 0.2]
    assert client.get("/healthz").json()["judge_version"] == "v7"


def test_metrics_are_exported(setup):
    _, client = setup
    client.post("/admin/judge", json={"url": "u", "version": "v1", "model_dir": "/m"})
    client.post("/v1/best_of_n", json=BODY)
    text = client.get("/metrics").text
    assert 'qj_requests_total{judge_version="v1",status="ok"} 1.0' in text
    assert 'qj_prompts_total{domain="code",language_group="en"} 1.0' in text
    assert 'qj_judge_info{judge_version="v1"} 1.0' in text


@pytest.mark.parametrize(
    "bad",
    [
        {"messages": []},
        {"messages": [{"role": "assistant", "content": "hi"}]},
        {"messages": BODY["messages"], "n": 9},
    ],
)
def test_bad_requests_are_rejected(setup, bad):
    _, client = setup
    client.post("/admin/judge", json={"url": "u", "version": "v1", "model_dir": "/m"})
    assert client.post("/v1/best_of_n", json=bad).status_code == 422


def test_admin_is_local_only(tmp_path):
    state = ServeState(
        chat=FakeChat(), judge_factory=lambda u, m: LengthJudge(), log=RequestLog(tmp_path)
    )
    remote = TestClient(create_app(state), client=("203.0.113.5", 5000))
    assert (
        remote.post(
            "/admin/judge", json={"url": "u", "version": "v1", "model_dir": "/m"}
        ).status_code
        == 403
    )


def test_upstream_failure_is_a_502_and_counted(setup):
    state, client = setup
    client.post("/admin/judge", json={"url": "u", "version": "v1", "model_dir": "/m"})

    async def broken(*a, **k):
        raise RuntimeError("chat down")

    state.chat.generate = broken
    assert client.post("/v1/best_of_n", json=BODY).status_code == 502
    assert 'status="error"} 1.0' in client.get("/metrics").text


def test_in_flight_counts_requests_per_judge_until_they_finish(setup):
    state, client = setup
    client.post("/admin/judge", json={"url": "http://j", "version": "v1", "model_dir": "/m"})
    seen = []

    class SlowChat(FakeChat):
        async def generate(self, messages, n, max_tokens, temperature):
            seen.append(dict(state.in_flight))  # while this request is running
            return await super().generate(messages, n, max_tokens, temperature)

    state.chat = SlowChat()
    assert client.post("/v1/best_of_n", json=BODY).status_code == 200
    assert seen == [{"v1": 1}]
    assert client.get("/admin/status").json()["in_flight"] == {}


def test_swap_waits_for_the_old_judges_requests_before_stopping_it(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from quantjudge.controller import swap

    status = {"judge_version": "v1", "in_flight": {"v1": 2}}
    events = []

    def get(url, timeout):
        events.append(("status", dict(status["in_flight"])))
        out = {**status, "in_flight": dict(status["in_flight"])}
        if status["in_flight"].get("v1"):
            status["in_flight"]["v1"] -= 1  # one old request finishes per poll
        return SimpleNamespace(json=lambda: out)

    def post(url, json, timeout):
        events.append(("switch", json["version"]))
        return SimpleNamespace(raise_for_status=lambda: None)

    monkeypatch.setattr(swap.httpx, "get", get)
    monkeypatch.setattr(swap.httpx, "post", post)
    monkeypatch.setattr(swap, "wait_healthy", lambda url, is_alive: None)

    class Manager:
        def start(self, spec):
            events.append(("start", spec.name))

        def stop(self, name):
            events.append(("stop", name))

        def is_running(self, name):
            return True

    class Judge:
        def score(self, conv, answers):
            return [0.0] * len(answers)

    (tmp_path / "v2").mkdir()
    (tmp_path / "v2" / ".path").write_text(str(tmp_path / "v2"))
    (tmp_path / "v2" / ".complete").touch()
    s = swap.JudgeSwapper(
        Manager(),
        None,
        lambda url, d: Judge(),
        api_url="http://api",
        models_dir=tmp_path,
        image="vllm",
        max_model_len=512,
    )
    s.color = "blue"
    s.deploy(SimpleNamespace(version=2, source="unused"))
    stop = events.index(("stop", "qj-judge-blue"))
    assert ("switch", "v2") in events[:stop]
    # The old judge is stopped only after a poll saw none of its requests left.
    assert events[stop - 1] == ("status", {"v1": 0})


def test_a_judge_that_exits_while_starting_is_started_again(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from quantjudge.controller import swap

    monkeypatch.setattr(
        swap.httpx,
        "get",
        lambda url, timeout: SimpleNamespace(json=lambda: {"judge_version": None}),
    )
    monkeypatch.setattr(
        swap.httpx,
        "post",
        lambda url, json, timeout: SimpleNamespace(raise_for_status=lambda: None),
    )
    tries = []

    def wait_healthy(url, is_alive):
        tries.append(url)
        if len(tries) == 1:  # the chat model still holds the GPU memory it is profiling
            raise RuntimeError("vLLM container exited before becoming healthy")

    monkeypatch.setattr(swap, "wait_healthy", wait_healthy)
    events = []

    class Manager:
        def start(self, spec):
            events.append(("start", spec.name))

        def stop(self, name):
            events.append(("stop", name))

        def is_running(self, name):
            return True

    class Judge:
        def score(self, conv, answers):
            return [0.0] * len(answers)

    (tmp_path / "v1").mkdir()
    (tmp_path / "v1" / ".path").write_text(str(tmp_path / "v1"))
    (tmp_path / "v1" / ".complete").touch()
    waits = []
    s = swap.JudgeSwapper(
        Manager(),
        None,
        lambda url, d: Judge(),
        api_url="http://api",
        models_dir=tmp_path,
        image="vllm",
        max_model_len=512,
        sleep=waits.append,
    )
    url, _ = s.deploy(SimpleNamespace(version=1, source="unused"))
    assert url == "http://127.0.0.1:8101"
    assert events == [
        ("start", "qj-judge-blue"),
        ("stop", "qj-judge-blue"),
        ("start", "qj-judge-blue"),
    ]
    assert waits == [60.0]

    # It gives up after three tries.
    tries.clear()
    monkeypatch.setattr(
        swap, "wait_healthy", lambda url, is_alive: (_ for _ in ()).throw(RuntimeError("exited"))
    )
    s.color = None
    with pytest.raises(RuntimeError):
        s.deploy(SimpleNamespace(version=1, source="unused"))
    assert len(waits) == 3
