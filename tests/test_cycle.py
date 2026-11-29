"""The retrain cycle end to end with the stand-ins in fakes.py."""

import numpy as np
import pytest
from fakes import fake_quantize, fake_train, make_batch, make_pairs

from quantjudge.pipeline.cycle import run_cycle
from quantjudge.runtime import results


def test_first_cycle_deploys_and_later_cycles_need_to_beat_the_champion(env):
    batches = {k: make_batch(k) for k in (1, 2, 3)}
    eval_set = make_pairs("eval", 800)
    loader = batches.__getitem__

    first = run_cycle(
        1,
        env,
        train_fn=fake_train(0.70),
        quantize_fn=fake_quantize({"int8": 0.002, "int4": 0.06}),
        loader=loader,
        eval_set=eval_set,
    )
    assert first["status"] == "deployed", first
    assert first["chosen"] == "int8"  # int4 lost too much accuracy
    assert env.registry.champion().version == first["version"]
    assert results.read(env.bucket, "cycle-1")["status"] == "deployed"

    better = run_cycle(
        2,
        env,
        train_fn=fake_train(0.80),
        quantize_fn=fake_quantize({"int8": 0.002, "int4": 0.004}),
        loader=loader,
        eval_set=eval_set,
    )
    assert better["status"] == "deployed", better
    assert better["chosen"] == "int4"
    assert better["champion_before"] == first["version"]
    assert env.registry.get("previous").version == first["version"]

    worse = run_cycle(
        3,
        env,
        train_fn=fake_train(0.75),
        quantize_fn=fake_quantize({"int8": 0.0, "int4": 0.0}),
        loader=loader,
        eval_set=eval_set,
    )
    assert worse["status"] == "rejected"
    assert "part2" not in worse
    assert env.registry.champion().version == better["version"]
    failed = [c["name"] for c in worse["part1"]["checks"] if not c["passed"]]
    assert "newest data: better than deployed" in failed


def test_reference_accuracy_is_recorded_on_the_registered_version(env):
    batches = {1: make_batch(1)}
    out = run_cycle(
        1,
        env,
        train_fn=fake_train(0.7),
        quantize_fn=fake_quantize({"int8": 0.0, "int4": 0.0}),
        loader=batches.__getitem__,
        eval_set=make_pairs("e", 400),
    )
    champ = env.registry.champion()
    assert champ.reference_accuracy == pytest.approx(out["reference_accuracy"])
    assert 0.6 < champ.reference_accuracy < 0.8
    assert champ.batches == [1]
    assert np.isclose(out["accuracy"]["fp16_eval_accuracy"], 0.7, atol=0.06)


def test_forced_gate_test_trains_on_few_pairs_and_never_deploys(env):
    batches = {k: make_batch(k) for k in (1, 2)}
    eval_set = make_pairs("eval", 800)
    loader = batches.__getitem__
    first = run_cycle(
        1,
        env,
        train_fn=fake_train(0.70),
        quantize_fn=fake_quantize({"int8": 0.0, "int4": 0.0}),
        loader=loader,
        eval_set=eval_set,
    )
    seen = {}

    def tiny_train(train, early, out_dir, **kw):
        seen.update(pairs=len(train), warm=kw.get("warm_start_adapter"))
        return fake_train(0.5)(train, early, out_dir, **kw)

    forced = run_cycle(
        2,
        env,
        train_fn=tiny_train,
        quantize_fn=fake_quantize({"int8": 0.0, "int4": 0.0}),
        loader=loader,
        eval_set=eval_set,
        max_train_pairs=50,
    )
    assert seen == {"pairs": 50, "warm": None}
    assert forced["status"] == "rejected" and not forced["part1"]["passed"]
    assert env.registry.champion().version == first["version"]
    assert results.read(env.bucket, "cycle-2-forced")["forced_gate_test"] is True
    assert results.read(env.bucket, "cycle-2") is None
