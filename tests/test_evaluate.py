import httpx
import numpy as np
import pandas as pd
import pytest

from quantjudge.config import DOMAINS
from quantjudge.evaluate import gate
from quantjudge.evaluate.latency import measure
from quantjudge.evaluate.scoring import accuracy_table, score_pairs
from quantjudge.evaluate.stats import accuracy_interval, paired_diff
from quantjudge.judge import FirstJudge, LengthJudge
from quantjudge.judge.vllm_judge import VLLMJudge, parse_scores

# --- statistics -------------------------------------------------------------------------------


def test_accuracy_interval_contains_estimate():
    iv = accuracy_interval(np.array([1, 1, 1, 0] * 100))
    assert iv.estimate == 0.75
    assert iv.low < 0.75 < iv.high
    assert iv.high - iv.low < 0.1


def test_paired_diff_detects_a_real_gain_and_ignores_agreement():
    rng = np.random.default_rng(0)
    base = (rng.random(2000) < 0.7).astype(float)
    better = base.copy()
    wrong = np.flatnonzero(base == 0)
    better[wrong[:100]] = 1.0  # fixes 100 pairs: +5 points
    res = paired_diff(better, base)
    assert res.diff == pytest.approx(0.05)
    assert res.confirmed_gain and not res.confirmed_loss
    assert res.disagreements == 100


def test_paired_diff_of_identical_judges_is_zero_and_inconclusive():
    a = np.array([1.0, 0.0, 1.0, 1.0])
    res = paired_diff(a, a)
    assert res.diff == 0 and not res.confirmed_gain and not res.confirmed_loss


def test_paired_diff_rejects_different_lengths():
    with pytest.raises(ValueError):
        paired_diff(np.ones(3), np.ones(4))


# --- scoring ----------------------------------------------------------------------------------


def pairs_frame() -> pd.DataFrame:
    conv = [{"role": "user", "content": "q"}]
    return pd.DataFrame(
        [
            # longer answer chosen, in position 1
            {
                "id": "a",
                "domain": "code",
                "prompt": conv,
                "chosen": "long answer",
                "rejected": "short",
                "chosen_position": 1,
            },
            # longer answer chosen, in position 2
            {
                "id": "b",
                "domain": "stem",
                "prompt": conv,
                "chosen": "a longer one",
                "rejected": "tiny",
                "chosen_position": 2,
            },
            # shorter answer chosen, in position 2
            {
                "id": "c",
                "domain": "general",
                "prompt": conv,
                "chosen": "ok",
                "rejected": "rambling text",
                "chosen_position": 2,
            },
        ]
    )


def test_score_pairs_with_length_and_first_baselines():
    pairs = pairs_frame()
    assert list(score_pairs(LengthJudge(), pairs)["correct"]) == [1.0, 1.0, 0.0]
    # "First answer wins" is right only when the chosen answer was response 1.
    assert list(score_pairs(FirstJudge(), pairs)["correct"]) == [1.0, 0.0, 0.0]


def test_score_pairs_uses_batched_scoring_and_counts_ties_as_half():
    class Batched:
        name = "batched"
        calls = 0

        def score_many(self, conversations, answers):
            self.calls += 1
            return [1.0] * len(answers)

        def score(self, conversation, answers):
            raise AssertionError("should use score_many")

    judge = Batched()
    scored = score_pairs(judge, pairs_frame())
    assert judge.calls == 1
    assert list(scored["correct"]) == [0.5, 0.5, 0.5]


def test_accuracy_table_has_overall_and_domains():
    table = accuracy_table(score_pairs(LengthJudge(), pairs_frame()))
    assert table.loc["all", "accuracy"] == pytest.approx(2 / 3)
    assert table.loc["general", "accuracy"] == 0.0


# --- the gate ---------------------------------------------------------------------------------


def scored(correct_by_domain: dict[str, np.ndarray], prefix: str = "p") -> pd.DataFrame:
    rows = []
    for d, correct in correct_by_domain.items():
        for i, c in enumerate(correct):
            rows.append(
                {
                    "id": f"{prefix}{d}{i}",
                    "domain": d,
                    "score_chosen": float(c) + i * 1e-3,
                    "score_rejected": 0.5,
                    "correct": float(c),
                }
            )
    return pd.DataFrame(rows)


def accurate(acc: float, n: int = 500, seed: int = 0) -> np.ndarray:
    return (np.random.default_rng(seed).random(n) < acc).astype(float)


def with_fixes(base: np.ndarray, extra_correct: int) -> np.ndarray:
    out = base.copy()
    out[np.flatnonzero(out == 0)[:extra_correct]] = 1.0
    return out


def with_breaks(base: np.ndarray, extra_wrong: int) -> np.ndarray:
    out = base.copy()
    out[np.flatnonzero(out == 1)[:extra_wrong]] = 0.0
    return out


@pytest.fixture
def deployed():
    eval_ = {d: accurate(0.70, seed=i) for i, d in enumerate(DOMAINS)}
    gate_slice = {"code": accurate(0.62, seed=9)}
    baselines = {
        "length": scored({d: accurate(0.59, seed=20 + i) for i, d in enumerate(DOMAINS)}),
        "first": scored({d: accurate(0.50, seed=30 + i) for i, d in enumerate(DOMAINS)}),
    }
    return eval_, gate_slice, baselines


def test_first_judge_needs_only_the_floor(deployed):
    eval_, gate_slice, baselines = deployed
    decision = gate.part1(scored(gate_slice), scored(eval_), baselines)
    assert decision.passed
    assert all(c.name.startswith("floor") for c in decision.checks)


def test_part1_passes_a_clear_improvement(deployed):
    eval_, gate_slice, baselines = deployed
    new_gate = {"code": with_fixes(gate_slice["code"], 40)}  # +8 points on the newest data
    new_eval = {d: with_fixes(v, 5) for d, v in eval_.items()}
    decision = gate.part1(
        scored(new_gate), scored(new_eval), baselines, scored(gate_slice), scored(eval_)
    )
    assert decision.passed, decision.summary()


def test_part1_fails_when_the_newest_data_did_not_improve(deployed):
    eval_, gate_slice, baselines = deployed
    decision = gate.part1(
        scored(gate_slice), scored(eval_), baselines, scored(gate_slice), scored(eval_)
    )
    assert not decision.passed
    failed = [c.name for c in decision.checks if not c.passed]
    assert failed == ["newest data: better than deployed"]


def test_part1_fails_when_one_domain_is_broken(deployed):
    eval_, gate_slice, baselines = deployed
    new_gate = {"code": with_fixes(gate_slice["code"], 40)}
    new_eval = dict(eval_)
    new_eval["stem"] = with_breaks(eval_["stem"], 40)  # -8 points on STEM only
    decision = gate.part1(
        scored(new_gate), scored(new_eval), baselines, scored(gate_slice), scored(eval_)
    )
    assert not decision.passed
    assert any("stem" in c.name and not c.passed for c in decision.checks)


def test_part1_tolerates_a_small_noisy_domain_drop(deployed):
    eval_, gate_slice, baselines = deployed
    new_gate = {"code": with_fixes(gate_slice["code"], 40)}
    new_eval = dict(eval_)
    new_eval["stem"] = with_breaks(eval_["stem"], 5)  # -1 point: under the 2-point rule
    decision = gate.part1(
        scored(new_gate), scored(new_eval), baselines, scored(gate_slice), scored(eval_)
    )
    assert decision.passed, decision.summary()


def test_part1_fails_a_broken_training_run(deployed):
    _, gate_slice, baselines = deployed
    flat = scored({d: np.full(500, 0.5) for d in DOMAINS}).assign(
        score_chosen=0.0, score_rejected=0.0
    )
    decision = gate.part1(scored(gate_slice), flat, baselines)
    assert not decision.passed
    assert not decision.checks[0].passed  # scores constant


def candidate(eval_: dict[str, np.ndarray], gate_slice: dict[str, np.ndarray], p50: float):
    return gate.Candidate(scored(gate_slice), scored(eval_), p50)


def test_part2_ships_the_cheapest_version_that_passes(deployed):
    eval_, gate_slice, _ = deployed
    fp16_eval = {d: with_fixes(v, 5) for d, v in eval_.items()}
    fp16_gate = {"code": with_fixes(gate_slice["code"], 40)}
    fp16 = candidate(fp16_eval, fp16_gate, p50=0.100)
    int8 = candidate(fp16_eval, fp16_gate, p50=0.070)
    int4 = candidate({d: with_breaks(v, 20) for d, v in fp16_eval.items()}, fp16_gate, p50=0.060)
    decision = gate.part2(fp16, {"int4": int4, "int8": int8}, scored(gate_slice), scored(eval_))
    assert decision.chosen == "int8", decision.summary()


def test_part2_rejects_a_slower_quantized_version(deployed):
    eval_, gate_slice, _ = deployed
    fp16_eval = {d: with_fixes(v, 5) for d, v in eval_.items()}
    fp16_gate = {"code": with_fixes(gate_slice["code"], 40)}
    fp16 = candidate(fp16_eval, fp16_gate, p50=0.100)
    slow_int4 = candidate(fp16_eval, fp16_gate, p50=0.120)
    decision = gate.part2(fp16, {"int4": slow_int4}, scored(gate_slice), scored(eval_))
    assert decision.chosen == "fp16"


# --- vLLM judge client ------------------------------------------------------------------------


class _Tok:
    def apply_chat_template(self, conversation, **kwargs):
        return "".join(f"<{m['role']}>{m['content']}" for m in conversation)


def test_vllm_judge_sends_rendered_text_and_parses_scores():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "judge"}]})
        body = __import__("json").loads(request.content)
        seen.update(body)
        data = [{"index": i, "probs": [0.1 * (i + 1)]} for i in range(len(body["input"]))]
        return httpx.Response(200, json={"data": data})

    client = httpx.Client(base_url="http://judge", transport=httpx.MockTransport(handler))
    judge = VLLMJudge("http://judge", _Tok(), client=client)
    scores = judge.score([{"role": "user", "content": "q"}], ["a", "b"])
    assert scores == pytest.approx([0.1, 0.2])
    assert seen["model"] == "judge"
    assert seen["input"] == ["<user>q<assistant>a", "<user>q<assistant>b"]


def test_parse_scores_pooling_endpoint_and_order():
    body = {"data": [{"index": 1, "data": [2.0]}, {"index": 0, "data": [1.0]}]}
    assert parse_scores("pooling", body) == [1.0, 2.0]


def test_latency_measure_reports_percentiles():
    res = measure(
        LengthJudge(),
        [([{"role": "user", "content": "q"}], ["a", "bb"])] * 30,
        warmup=2,
        concurrency=2,
    )
    assert res.requests == 30 and res.candidates == 2
    assert 0 <= res.p50_s <= res.p95_s
