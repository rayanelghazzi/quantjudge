"""The offline and feasibility jobs with the stand-ins in fakes.py."""

import pytest
from fakes import QualityJudge, fake_quantize, fake_train, make_batch, make_pairs

from quantjudge.pipeline.feasibility import drift_verdict, run_feasibility
from quantjudge.pipeline.offline import run_offline
from quantjudge.runtime import results


def test_offline_job_builds_tables_1_and_2(env, tmp_path):
    ub = tmp_path / "upper"
    ub.mkdir()
    (ub / "quality").write_text("0.9")
    report = run_offline(
        env,
        train_fn=fake_train(0.75),
        quantize_fn=fake_quantize({"int8": 0.0, "int4": 0.05}),
        pool=make_pairs("pool", 900),
        test=make_pairs("test", 800),
        upper_bound=str(ub),
    )
    t1 = {name: rows[0]["accuracy"] for name, rows in report["table1"].items()}
    assert t1["upper_bound"] > t1["fp16"] > t1["length"]
    assert set(report["table2"]) == {"fp16", "int8", "int4"}
    assert report["table2"]["int4"]["vs_fp16"]["diff"] < report["table2"]["int8"]["vs_fp16"]["diff"]
    assert report["table2"]["fp16"]["latency"]["requests"] == 20
    assert results.read(env.bucket, "offline")["run_id"] == report["run_id"]


def test_feasibility_job_reports_all_three_checks(env):
    batches = {k: make_batch(k) for k in range(1, 9)}
    report = run_feasibility(
        env,
        train_fn=fake_train(0.72),
        quantize_fn=fake_quantize({"int8": 0.0, "int4": 0.0}),
        hf_judge_fn=lambda d: QualityJudge(0.72, "hf"),
        loader=batches.__getitem__,
        eval_set=make_pairs("eval", 1200),
    )
    a = report["A"]["precisions"]
    assert a["fp16"]["winner_agreement_with_transformers_fp16"] == 1.0
    assert report["A"]["passed"]
    assert set(report["B"]["int4"]) == {"concurrency_1", "concurrency_8"}
    # The stand-in judge is equally good everywhere, so there is no drift to find.
    assert report["C"]["passed"] is False
    assert set(report["C"]["accuracy_by_batch"]) == set(range(2, 9))


def test_feasibility_rerun_reuses_the_trained_judge(env):
    batches = {k: make_batch(k) for k in range(1, 9)}
    merged = env.work / "feasibility" / "merged"
    merged.mkdir(parents=True)
    (merged / "tokenizer_config.json").write_text("{}")
    (merged / "quality").write_text("0.72")

    def must_not_train(*args, **kwargs):
        raise AssertionError("trained again")

    report = run_feasibility(
        env,
        train_fn=must_not_train,
        quantize_fn=fake_quantize({"int8": 0.0, "int4": 0.0}),
        hf_judge_fn=lambda d: QualityJudge(0.72, "hf"),
        loader=batches.__getitem__,
        eval_set=make_pairs("eval", 1200),
    )
    assert report["A"]["passed"]


@pytest.mark.parametrize(
    ("domains", "by_batch", "passed"),
    [
        (
            {"general": 0.72, "stem": 0.70, "code": 0.60, "multilingual": 0.62},
            {4: 0.64, 5: 0.63},
            True,
        ),
        (
            {"general": 0.72, "stem": 0.70, "code": 0.70, "multilingual": 0.71},
            {4: 0.69, 5: 0.70},
            False,
        ),
    ],
)
def test_drift_verdict(domains, by_batch, passed):
    assert drift_verdict(by_batch, 0.71, 0.03, domains)["passed"] is passed


def test_latency_workload_only_draws_answers_that_fit(env):
    from quantjudge.pipeline.common import latency_workload

    pairs = make_pairs("lat", 60)
    long = " ".join(["word"] * 5000)
    pairs.loc[: len(pairs) // 2, "chosen"] = long
    work = latency_workload(pairs, 10, 4, 0, tokenizer=env.tokenizer, max_len=3072)
    assert len(work) == 10
    assert all(long not in answers for _, answers in work)
