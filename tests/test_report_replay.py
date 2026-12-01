"""The replay record, from a simulated controller run's event log (see test_controller.py)."""

import json

import pytest
from test_controller import World, controller

from quantjudge.controller.loop import State
from quantjudge.report import replay

REJECTED_CYCLE = {
    "status": "rejected",
    "batches": [1, 2, 3],
    "run_id": "abc123",
    "part1": {
        "passed": False,
        "checks": [
            {"name": "floor: beats length baseline", "passed": True, "detail": "+14.4%"},
            {
                "name": "newest data: better than deployed",
                "passed": False,
                "detail": "+1.4% (lower bound -0.6%)",
            },
        ],
    },
    "accuracy": {"fp16_gate_accuracy": 0.696, "champion_gate_accuracy": 0.682},
}


def run_world(tmp_path, reject_first=False, end_batch=5):
    world = World(tmp_path)
    if reject_first:
        deploy = world.dispatch

        def dispatch(k):
            if not world.dispatched:
                world.dispatched.append(k)
                world.results[f"cycle-{k}"] = {"status": "rejected"}
            else:
                deploy(k)

        world.dispatch = dispatch
    controller(world, tmp_path, end_batch=end_batch).run()
    return world, State.load(tmp_path / "state.json")


def test_rows_follow_the_event_log(tmp_path):
    world, state = run_world(tmp_path)
    rows = replay.batch_rows(state.events)
    assert [r["batch"] for r in rows] == [2, 3, 4, 5]
    assert rows[0]["served_version"] == 1 and rows[0]["retrain_reasons"] == []
    assert rows[1]["retrain_reasons"] == ["mix_shift"]
    assert rows[1]["retrain"]["status"] == "deployed" and rows[1]["retrain"]["version"] == 2
    assert rows[2]["served_version"] == 2  # the new judge serves the next batch
    s = replay.summary(rows, state.events)
    assert s["finished"] and s["retrains"] == len(world.dispatched)
    assert s["deployed"] == s["retrains"] and s["first_version"] == 1
    assert s["requests"] == 4000


def test_gate_failures_are_explained(tmp_path):
    _, state = run_world(tmp_path, reject_first=True)
    rows = replay.batch_rows(state.events, {3: REJECTED_CYCLE})
    r3 = next(r for r in rows if r["batch"] == 3)
    assert r3["retrain"]["status"] == "rejected"
    assert r3["gate"]["failed_checks"] == [
        "newest data: better than deployed: +1.4% (lower bound -0.6%)"
    ]
    text = replay.replay_markdown(rows, state.events, commit="abc1234", figure="figures/x.png")
    assert "| 3 | v1 (int8) |" in text and "| rejected |" in text
    assert "lower bound -0.6%" in text and "MLflow run `abc123`" in text
    assert "1 rejected by the gate" in text
    assert "![Replay timeline](figures/x.png)" in text


def test_figure_is_written(tmp_path):
    pytest.importorskip("matplotlib")
    _, state = run_world(tmp_path, reject_first=True)
    path = tmp_path / "replay.png"
    replay.replay_figure(replay.batch_rows(state.events), str(path))
    assert path.stat().st_size > 10_000


def test_unfinished_replay_is_reported_as_such(tmp_path):
    _, state = run_world(tmp_path, end_batch=3)
    events = [e for e in state.events if e["type"] not in ("retrain_finished", "replay_finished")]
    rows = replay.batch_rows(events)
    assert rows[-1].get("retrain") is None
    text = replay.replay_markdown(rows, events)
    assert "had not finished" in text and "1 still running" in text and "running |" in text


def test_demo_state_replays_one_batch_like_the_original(tmp_path):
    world, _ = run_world(tmp_path / "full")
    full = json.loads((tmp_path / "full" / "state.json").read_text())
    k = replay.retrained_batches(full)[0]
    demo = replay.demo_state(full, k)
    assert demo["next_batch"] == k and demo["served_version"] == 1
    assert demo["reference_tag"] == "ref-v1"

    # Run that batch again from the demo state, in a world rolled back to the same judge.
    again = World(tmp_path / "demo")
    again.log = world.log  # the reference traffic is on the VM's disk already
    (tmp_path / "demo").mkdir(exist_ok=True)
    (tmp_path / "demo" / "state.json").write_text(json.dumps(demo))
    reports = controller(again, tmp_path / "demo", end_batch=k).run()
    assert [r["batch"] for r in reports] == [k]
    assert reports[0]["retrain_reasons"] == ["mix_shift"] and again.dispatched == [k]
