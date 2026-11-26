"""The controller's replay loop in a simulated world.

The first judge is trained on general and STEM and is worse on code and multilingual. Batches move
toward code and multilingual, as in the real schedule. A retrain produces a judge that is good on
every domain it has seen. The controller should retrain when accuracy drops, swap the new judge
in, rebuild its drift reference, and carry on.
"""

import hashlib
from dataclasses import dataclass

import numpy as np
import pandas as pd
import pytest

from quantjudge.controller.loop import Controller, ControllerConfig, ControllerDeps, State
from quantjudge.serve.request_log import RequestLog

# general, stem, code, multilingual. Batch 2's shift is milder than the real schedule's so that
# "no retrain yet" is not decided by sampling noise.
MIXES = {
    1: (0.9, 0.1, 0.0, 0.0),
    2: (0.8, 0.15, 0.05, 0.0),
    3: (0.6, 0.15, 0.2, 0.05),
    4: (0.5, 0.1, 0.25, 0.15),
    5: (0.4, 0.1, 0.3, 0.2),
}
DOMAINS = ("general", "stem", "code", "multilingual")


def make_batch(k: int, n: int = 2000) -> pd.DataFrame:
    rows = []
    counts = (np.array(MIXES[k]) * n).round().astype(int)
    i = 0
    for d, c in zip(DOMAINS, counts, strict=True):
        for _ in range(c):
            role = "gate" if i % 4 == 0 else "train"
            rows.append(
                {
                    "id": f"b{k}-{i}",
                    "conv_id": f"b{k}-c{i}",
                    "domain": d,
                    "role": role,
                    "prompt": [{"role": "user", "content": f"{d} question {k}-{i}"}],
                    "chosen": f"good b{k}-{i}",
                    "rejected": f"bad b{k}-{i}",
                    "chosen_position": 1 + i % 2,
                    "batch": k,
                }
            )
            i += 1
    return pd.DataFrame(rows)


BATCHES = {k: make_batch(k) for k in MIXES}


def prompts_of(k: int) -> pd.DataFrame:
    return BATCHES[k][["conv_id", "prompt", "domain"]]


class DomainJudge:
    """Right on a deterministic share of pairs that depends on the prompt's domain."""

    def __init__(self, quality: dict[str, float]):
        self.quality, self.name = quality, "sim"

    def score(self, conversation, answers):
        domain = conversation[-1]["content"].split()[0]
        out = []
        for ans in answers:
            key = ans.split()[1]
            bucket = int(hashlib.md5(key.encode()).hexdigest()[:8], 16) % 1000 / 1000
            right = bucket < self.quality[domain]
            out.append(1.0 if ans.startswith("good") == right else 0.0)
        return out


@dataclass
class Version:
    version: int
    batches: list[int]
    reference_accuracy: float
    precision: str = "int8"

    @property
    def quality(self) -> dict[str, float]:
        seen = {d for b in self.batches for d, s in zip(DOMAINS, MIXES[b], strict=True) if s > 0}
        return {d: (0.72 if d in seen else 0.55) for d in DOMAINS}


class World:
    def __init__(self, tmp_path):
        self.versions = [Version(1, [1], 0.72)]
        self.champion_v = 1
        self.results: dict[str, dict] = {}
        self.deployed: list[int] = []
        self.dispatched: list[int] = []
        self.log = RequestLog(tmp_path / "logs")
        self.rng = np.random.default_rng(0)
        self.clock = 0.0

    def sleep(self, seconds):
        self.clock += seconds

    # registry and swapper
    def champion(self):
        return next(v for v in self.versions if v.version == self.champion_v)

    def deploy(self, version):
        self.deployed.append(version.version)
        return f"http://judge-v{version.version}", f"/models/v{version.version}"

    def judge_for(self, url, model_dir):
        n = int(url.rsplit("v", 1)[1])
        return DomainJudge(next(v for v in self.versions if v.version == n).quality)

    # traffic
    def replay(self, prompts, tag, limit):
        picked = prompts.iloc[self.rng.permutation(len(prompts))[:limit]]
        centers = {d: np.eye(8)[i] for i, d in enumerate(DOMAINS)}
        for d in picked["domain"]:
            self.log.append(
                tag,
                {
                    "domain": d,
                    "language": "zh" if d == "multilingual" else "en",
                    "prompt_chars": float(self.rng.normal(900 if d == "code" else 500, 80)),
                    "user_turns": 1,
                    "best_score": float(self.rng.normal()),
                    "score_gap": float(abs(self.rng.normal())),
                    "embedding": list(centers[d] + self.rng.normal(0, 0.3, 8)),
                },
            )
        return {"sent": len(picked), "ok": len(picked)}

    # the pipeline, as seen from the controller
    def dispatch(self, k):
        self.dispatched.append(k)
        new = Version(len(self.versions) + 1, list(range(1, k + 1)), 0.72)
        self.versions.append(new)
        self.champion_v = new.version
        self.results[f"cycle-{k}"] = {
            "status": "deployed",
            "version": new.version,
            "chosen": "int8",
        }


@pytest.fixture
def world(tmp_path):
    return World(tmp_path)


def controller(world, tmp_path, end_batch=5):
    deps = ControllerDeps(
        registry=type("R", (), {"champion": lambda self: world.champion()})(),
        swapper=type("S", (), {"deploy": lambda self, v: world.deploy(v)})(),
        judge_for=world.judge_for,
        replay=world.replay,
        read_log=world.log.read,
        load_labels=BATCHES.__getitem__,
        load_prompts=prompts_of,
        dispatch=world.dispatch,
        read_result=world.results.get,
        sleep=world.sleep,
        now=lambda: world.clock,
    )
    cfg = ControllerConfig(end_batch=end_batch, traffic_per_batch=400, reference_prompts=200)
    return Controller(deps, cfg, tmp_path / "state.json")


def test_retrains_when_accuracy_drops_then_settles(world, tmp_path):
    reports = controller(world, tmp_path).run()
    assert [r["batch"] for r in reports] == [2, 3, 4, 5]
    # Batch 2 (5% unseen domains) dips less than the 3-point threshold; batch 3 (25%) does not.
    assert not reports[0]["accuracy"]["retrain"]
    assert reports[1]["accuracy"]["retrain"]
    assert world.dispatched == [3]
    assert world.deployed == [1, 2]
    # After the retrain, the new judge has seen every domain and stays above the threshold.
    assert not any(r["accuracy"]["retrain"] for r in reports[2:])
    # Drift: batch 3's traffic differs from the first judge's reference, and the embeddings see it.
    assert reports[1]["drift"]["columns"]["domain"]["drifted"]
    assert reports[1]["drift"]["embedding_auc"] > 0.6
    state = State.load(tmp_path / "state.json")
    assert state.next_batch == 6 and state.served_version == 2
    assert state.reference_tag == "ref-v2"
    kinds = [e["type"] for e in state.events]
    assert kinds.count("reference_built") == 2 and kinds[-1] == "replay_finished"


def test_resumes_from_saved_state(world, tmp_path):
    first = controller(world, tmp_path, end_batch=3)
    first.run()
    second = controller(world, tmp_path, end_batch=5)
    reports = second.run()
    assert [r["batch"] for r in reports] == [4, 5]
    assert world.dispatched == [3]


def test_no_champion_starts_with_cycle_1(world, tmp_path):
    world.versions, world.champion_v = [], None
    original = world.champion
    world.champion = lambda: None if world.champion_v is None else original()

    def first_dispatch(k):
        world.dispatched.append(k)
        world.versions.append(Version(1, [1], 0.72))
        world.champion_v = 1
        world.results["cycle-1"] = {"status": "deployed", "version": 1}

    world.dispatch = first_dispatch
    controller(world, tmp_path, end_batch=2).run()  # batch 2 does not trigger a retrain
    assert world.dispatched[0] == 1
    assert world.deployed[0] == 1


def test_waiting_for_a_retrain_times_out(world, tmp_path):
    world.dispatch = lambda k: world.dispatched.append(k)  # the pipeline never answers
    ctrl = controller(world, tmp_path, end_batch=3)
    with pytest.raises(TimeoutError, match="cycle 3"):
        ctrl.run()
    assert world.clock >= ctrl.cfg.retrain_timeout_s
