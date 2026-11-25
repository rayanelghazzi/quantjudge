import pytest

from quantjudge.judge import FirstJudge, Judge, LengthJudge, RandomJudge, pick_best

CONV = [{"role": "user", "content": "question"}]


@pytest.mark.parametrize("judge", [LengthJudge(), FirstJudge(), RandomJudge(seed=1)])
def test_baselines_implement_the_judge_interface(judge):
    assert isinstance(judge, Judge)
    assert len(judge.score(CONV, ["a", "bb", "ccc"])) == 3


def test_length_judge_picks_the_longest():
    assert pick_best(LengthJudge(), CONV, ["short", "a much longer answer", "mid"]) == 1


def test_first_judge_picks_the_first():
    assert pick_best(FirstJudge(), CONV, ["x", "much longer", "y"]) == 0


def test_random_judge_is_reproducible():
    answers = ["a", "b", "c", "d"]
    assert RandomJudge(seed=7).score(CONV, answers) == RandomJudge(seed=7).score(CONV, answers)


def test_pick_best_breaks_ties_towards_the_first_answer():
    class Flat:
        name = "flat"

        def score(self, conversation, answers):
            return [1.0] * len(answers)

    assert pick_best(Flat(), CONV, ["a", "b", "c"]) == 0


def test_pick_best_rejects_wrong_number_of_scores():
    class Broken:
        name = "broken"

        def score(self, conversation, answers):
            return [1.0]

    with pytest.raises(ValueError, match="returned 1 scores for 2"):
        pick_best(Broken(), CONV, ["a", "b"])


def test_pick_best_rejects_no_answers():
    with pytest.raises(ValueError, match="no answers"):
        pick_best(LengthJudge(), CONV, [])
