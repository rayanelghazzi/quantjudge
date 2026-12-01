"""The controller's replay loop in a simulated world.

The first judge is trained on general and STEM. Batches move toward code and multilingual, as in
the real schedule. As phase 3 measured, the judge is not worse on the new domains, so the trigger
is the shift in the domain mix; an accuracy drop is a safety net, tested with a judge that does get
worse on domains it has not seen. A retrain produces a new champion; the controller swaps it in,
rebuilds its drift reference, and carries on.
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
    unseen_quality: float = 0.72  # as measured: no worse on domains it has not trained on

    @property
    def quality(self) -> dict[str, float]:
        seen = {d for b in self.batches for d, s in zip(DOMAINS, MIXES[b], strict=True) if s > 0}
        return {d: (0.72 if d in seen else self.unseen_quality) for d in DOMAINS}


class World:
    def __init__(self, tmp_path, unseen_quality=0.72):
        self.unseen_quality = unseen_quality
        self.versions = [Version(1, [1], 0.72, unseen_quality=unseen_quality)]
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
        new = Version(
            len(self.versions) + 1, list(range(1, k + 1)), 0.72, unseen_quality=self.unseen_quality
        )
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


def controller(world, tmp_path, end_batch=5, mix_shift_threshold=0.2):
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
    cfg = ControllerConfig(
        end_batch=end_batch,
        traffic_per_batch=1000,
        reference_prompts=800,
        mix_shift_threshold=mix_shift_threshold,
    )
    return Controller(deps, cfg, tmp_path / "state.json")


def test_retrains_when_the_domain_mix_moves(world, tmp_path):
    reports = controller(world, tmp_path).run()
    assert [r["batch"] for r in reports] == [2, 3, 4, 5]
    # Batch 2 moved 10% of the traffic: no retrain. Batch 3 moved 30%: retrain.
    assert reports[0]["drift"]["mix_shift"] < 0.15 and not reports[0]["retrain_reasons"]
    assert reports[1]["drift"]["mix_shift"] > 0.25
    assert reports[1]["retrain_reasons"] == ["mix_shift"]
    assert world.dispatched[0] == 3
    # Accuracy never drops (the judge is as good on new domains), so it never triggers.
    assert not any(r["accuracy"]["retrain"] for r in reports)
    assert all(r["retrain_reasons"] in ([], ["mix_shift"]) for r in reports)
    # Drift: batch 3's traffic differs from the first judge's reference, and the embeddings see it.
    assert reports[1]["drift"]["columns"]["domain"]["drifted"]
    assert reports[1]["drift"]["embedding_auc"] > 0.6
    state = State.load(tmp_path / "state.json")
    assert state.next_batch == 6 and state.served_version == len(world.versions)
    assert state.reference_tag == f"ref-v{len(world.versions)}"
    kinds = [e["type"] for e in state.events]
    assert kinds.count("reference_built") == len(world.versions)
    assert kinds.count("decision") == 4 and kinds[-1] == "replay_finished"


def test_the_reference_follows_the_new_training_mix(world, tmp_path):
    """After the retrain on batches 1-3, the reference looks like that mix, so batch 4 is measured
    against what the new judge learned from, not against the first judge's data."""
    from quantjudge.monitor.drift import drift_report

    controller(world, tmp_path, end_batch=4).run()
    assert world.dispatched[0] == 3
    b4 = world.log.read("b4")
    old = drift_report(world.log.read("ref-v1"), b4)["mix_shift"]
    new = drift_report(world.log.read("ref-v2"), b4)["mix_shift"]
    assert new < old - 0.1


def test_accuracy_drop_is_a_safety_net(tmp_path):
    world = World(tmp_path, unseen_quality=0.55)  # this judge is bad on domains it has not seen
    reports = controller(world, tmp_path, mix_shift_threshold=1.0).run()  # mix never triggers
    assert not reports[0]["retrain_reasons"]  # batch 2: 5% unseen, a dip under 3 points
    assert reports[1]["retrain_reasons"] == ["accuracy_drop"]
    assert world.dispatched == [3]
    # After the retrain, the new judge has seen every domain and stays above the threshold.
    assert not any(r["retrain_reasons"] for r in reports[2:])


def test_resumes_from_saved_state(tmp_path):
    whole = World(tmp_path / "whole")
    controller(whole, tmp_path / "whole").run()
    split = World(tmp_path / "split")
    controller(split, tmp_path / "split", end_batch=3).run()
    reports = controller(split, tmp_path / "split", end_batch=5).run()
    assert [r["batch"] for r in reports] == [4, 5]
    assert split.dispatched == whole.dispatched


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


class VMStopped(Exception):
    """The retrain workflow stopped the serving VM while the controller was waiting."""


def test_resumes_a_retrain_after_the_serving_vm_was_paused(tmp_path):
    whole = World(tmp_path / "whole")
    expected = controller(whole, tmp_path / "whole").run()

    world = World(tmp_path / "paused")
    pipeline = world.dispatch
    world.dispatch = lambda k: world.dispatched.append(k)  # the cycle is still running...

    def stop_vm(seconds):
        raise VMStopped

    world.sleep = stop_vm
    with pytest.raises(VMStopped):
        controller(world, tmp_path / "paused").run()
    state = State.load(tmp_path / "paused" / "state.json")
    assert state.pending["batch"] == 3 and state.pending["dispatched"]
    assert world.dispatched == [3]

    # ...it finishes while the VM is stopped; the VM starts again and so does the controller.
    pipeline(3)
    world.dispatched.pop()  # pipeline() records the dispatch too
    world.dispatch, world.sleep = pipeline, World.sleep.__get__(world)
    traffic_before = len(world.log.read("b3"))
    reports = controller(world, tmp_path / "paused").run()
    assert [r["batch"] for r in reports] == [3, 4, 5]
    assert len(world.log.read("b3")) == traffic_before  # batch 3 was not replayed again
    assert reports[0]["retrain"]["status"] == "deployed"
    assert world.dispatched == [d for d in whole.dispatched]  # no second dispatch for batch 3
    assert [r["retrain_reasons"] for r in reports] == [r["retrain_reasons"] for r in expected[1:]]
    kinds = [e["type"] for e in State.load(tmp_path / "paused" / "state.json").events]
    assert "resumed" in kinds and State.load(tmp_path / "paused" / "state.json").pending is None


def test_a_result_older_than_the_request_is_ignored(world, tmp_path):
    from datetime import UTC, datetime

    ctrl = controller(world, tmp_path)
    world.clock = datetime(2026, 12, 1, 12, tzinfo=UTC).timestamp()
    stale = {"status": "rejected", "written_at": "2026-11-30T02:00:00Z"}
    fresh = {"status": "deployed", "written_at": "2026-12-01T14:00:00Z"}
    answers = iter([stale, stale, fresh])
    world.results = {}
    ctrl.deps.read_result = lambda name: next(answers)
    assert ctrl.wait_for_cycle(3, requested_at=world.clock) == fresh


def test_a_finished_batch_is_never_replayed(world, tmp_path):
    """The resume bug of 2026-12-01: the state said batch 4 was next although its retrain had
    finished. The controller must move on to batch 5, not replay batch 4 and retrain again."""
    ctrl = controller(world, tmp_path, end_batch=3)
    ctrl.run()
    state = State.load(tmp_path / "state.json")
    assert any(e["type"] == "retrain_finished" and e["batch"] == 3 for e in state.events)
    state.next_batch, state.pending = 3, None  # what the broken resume left behind
    state.save(tmp_path / "state.json")
    dispatched = len(world.dispatched)
    reports = controller(world, tmp_path, end_batch=4).run()
    assert [r["batch"] for r in reports] == [4]
    assert len(world.dispatched) == dispatched + (1 if reports[0]["retrain_reasons"] else 0)
    assert world.dispatched.count(3) == 1
    kinds = [e["type"] for e in State.load(tmp_path / "state.json").events]
    assert "skipped_finished" in kinds
