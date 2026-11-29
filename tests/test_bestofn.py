"""Phase 9: best-of-N quality, with stand-in judges and a stand-in chat model."""

from contextlib import contextmanager

import numpy as np
import pandas as pd
import pytest

from quantjudge.config import DOMAINS
from quantjudge.pipeline.bestofn import bon_table, picks, run_bestofn
from quantjudge.runtime import results


def test_picks_random_ours_and_reference():
    ref = np.array([[1.0, 3.0, 2.0, 0.0]])
    ours = np.array([[0.0, 0.1, 0.9, 0.2]])  # prefers candidate 2
    p = picks(ref, ours, 4)
    assert p["random"][0] == 1.5 and p["ours"][0] == 2.0 and p["reference"][0] == 3.0
    p1 = picks(ref, ours, 1)
    assert p1["random"][0] == p1["ours"][0] == p1["reference"][0] == 1.0


def test_a_perfect_judge_captures_the_whole_upper_bound():
    rng = np.random.default_rng(0)
    ref = rng.normal(size=(200, 8))
    domains = np.array([DOMAINS[i % 4] for i in range(200)])
    rows = bon_table(ref, ref.copy(), domains)
    n8 = next(r for r in rows if r["n"] == 8 and r["domain"] == "all")
    assert abs(n8["share_of_upper_bound"] - 1.0) < 1e-9 and n8["gain"]["low"] > 0
    noise = bon_table(ref, rng.normal(size=(200, 8)), domains)
    n8 = next(r for r in noise if r["n"] == 8 and r["domain"] == "all")
    assert abs(n8["share_of_upper_bound"]) < 0.2  # a random judge gains nothing


class LenJudge:
    """Scores an answer by its length, optionally with noise; a stand-in for any judge."""

    def __init__(self, name, noise=0.0):
        self.name, self.noise = name, noise
        self.rng = np.random.default_rng(1)

    def score_many(self, conversations, answers):
        return [len(a) + self.noise * self.rng.normal() for a in answers]


def test_job_generates_scores_caches_and_reports(env, tmp_path):
    prompts = pd.DataFrame(
        {
            "conv_id": [f"c{i}" for i in range(40)],
            "prompt": [[{"role": "user", "content": f"q{i}"}] for i in range(40)],
            "domain": [DOMAINS[i % 4] for i in range(40)],
        }
    )
    judges = {}
    for name in ("fp16", "int8", "int4"):
        (tmp_path / name).mkdir()
        judges[name] = str(tmp_path / name)
    noise = {"reference": 0.0, "fp16": 1.0, "int8": 1.0, "int4": 3.0}
    calls = []

    @contextmanager
    def serve(model, name, **kwargs):
        calls.append(name)
        yield LenJudge(name, noise[name])

    env.serve = serve
    rng = np.random.default_rng(2)

    def generate(p, n):
        calls.append("generate")
        return [["x" * int(k) for k in rng.integers(0, 50, n)] for _ in range(len(p))]

    report = run_bestofn(env, generate_fn=generate, prompts=prompts, judges=judges, reference="r")
    assert calls == ["generate", "reference", "fp16", "int8", "int4"]
    fp16 = {r["n"]: r for r in report["tables"]["fp16"] if r["domain"] == "all"}
    assert fp16[1]["gain"]["mean"] == 0
    assert fp16[8]["ours"]["mean"] > fp16[4]["ours"]["mean"] > fp16[1]["ours"]["mean"]
    assert fp16[8]["share_of_upper_bound"] > 0.8
    assert results.read(env.bucket, "bestofn")["run_id"] == report["run_id"]

    calls.clear()  # a rerun reuses the candidates and every judge's scores
    again = run_bestofn(env, generate_fn=generate, prompts=prompts, judges=judges, reference="r")
    assert calls == [] and again["tables"] == report["tables"]


def test_table_3_and_figure_render(tmp_path):
    from quantjudge.report.tables import bestofn_figure, bestofn_table

    rng = np.random.default_rng(0)
    ref = rng.normal(size=(80, 8))
    domains = np.array([DOMAINS[i % 4] for i in range(80)])
    tables = {
        p: bon_table(ref, ref + rng.normal(size=ref.shape), domains)
        for p in ("fp16", "int8", "int4")
    }
    report = {
        "prompts": 80,
        "candidates_per_prompt": 8,
        "chat_model": "chat",
        "reference_judge": "ref",
        "tables": tables,
        "run_id": "r1",
    }
    cost = {"by_n": {"1": {"p50_s": 1, "p95_s": 2, "gpu_s": 1, "usd_per_1000": 0.2}}}
    md = bestofn_table(report, cost=cost)
    assert "## Table 3" in md and "INT4 W4A16" in md and "$0.200" in md
    pytest.importorskip("matplotlib")  # in the analysis extra, not in CI's
    bestofn_figure(report, str(tmp_path / "bon.png"))
    assert (tmp_path / "bon.png").stat().st_size > 1000


def test_cost_per_n_comes_from_throughput():
    from quantjudge.loadgen.cost import measure_cost
    from quantjudge.loadgen.replay import ReplayStats

    def fake_replay(prompts, url, tag, *, n, concurrency, limit, **kw):
        secs = n * 10.0 / concurrency  # bigger N costs more; concurrency shares the GPU
        return ReplayStats(tag, limit, limit, 0, secs, 0.1 * n, 0.2 * n)

    out = measure_cost(
        pd.DataFrame({"prompt": []}),
        "u",
        requests=10,
        concurrency=8,
        usd_per_hour=0.72,
        replay_fn=fake_replay,
    )
    one, eight = out["by_n"]["1"], out["by_n"]["8"]
    assert eight["gpu_s"] == 8 * one["gpu_s"] and eight["p50_s"] > one["p50_s"]
    assert abs(one["usd_per_1000"] - one["gpu_s"] / 3600 * 0.72 * 1000) < 1e-12
