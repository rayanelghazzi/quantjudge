import math

import pandas as pd

from quantjudge.data.transform import agreement, deduplicate, row_to_pair, to_pairs

# The example row from PLAN.md 4.2.
ROW = {
    "domain": "code",
    "language": "python",
    "context": [
        {
            "role": "user",
            "content": "How do I reverse a list in Python without changing the original?",
        }
    ],
    "response1": (
        "Use slicing: rev = items[::-1]. It returns a new list and leaves items unchanged."
    ),
    "response2": "Call items.reverse(). This reverses the list.",
    "overall_preference": -2,
    "individual_preference": [
        {"score": -2, "reasoning": "r", "feedback1": "f", "feedback2": "f"},
        {"score": -3, "reasoning": "r", "feedback1": "f", "feedback2": "f"},
        {"score": -1, "reasoning": "r", "feedback1": "f", "feedback2": "f"},
    ],
}


def test_example_row_becomes_the_documented_pair():
    pair = row_to_pair(ROW, "train")
    assert pair["prompt"] == ROW["context"]
    assert pair["chosen"] == ROW["response1"]
    assert pair["rejected"] == ROW["response2"]
    assert pair["chosen_position"] == 1
    assert pair["margin"] == 2
    assert pair["domain"] == "code"
    assert pair["language"] == "python"
    assert pair["language_kind"] == "programming"
    assert pair["n_turns"] == 1
    assert pair["n_annotators"] == 3
    assert pair["agreement"] == 1.0
    assert len(pair["id"]) == len(pair["conv_id"]) == 16


def test_positive_score_makes_response2_chosen():
    pair = row_to_pair({**ROW, "overall_preference": 1, "domain": "general"}, "train")
    assert pair["chosen"] == ROW["response2"]
    assert pair["chosen_position"] == 2
    assert pair["language_kind"] == "natural"


def test_ties_are_dropped():
    assert row_to_pair({**ROW, "overall_preference": 0}, "train") is None
    raw = pd.DataFrame([ROW, {**ROW, "overall_preference": 0}])
    assert len(to_pairs(raw, "train")) == 1


def test_ids_depend_on_content_not_on_split():
    a, b = row_to_pair(ROW, "train"), row_to_pair(ROW, "validation")
    assert a["id"] == b["id"]
    other = row_to_pair({**ROW, "response2": "Something else."}, "train")
    assert other["id"] != a["id"]
    assert other["conv_id"] == a["conv_id"]


def test_agreement():
    assert agreement(-2, [-2, -3, -1]) == 1.0
    assert agreement(2, [3, -1]) == 0.5
    assert math.isnan(agreement(1, []))


def test_deduplicate_keeps_one_copy_and_counts_them():
    raw_train = pd.DataFrame([ROW, ROW, {**ROW, "response2": "Other."}])
    raw_val = pd.DataFrame([ROW])
    pairs = pd.concat([to_pairs(raw_train, "train"), to_pairs(raw_val, "validation")])
    unique = deduplicate(pairs.reset_index(drop=True))
    assert len(unique) == 2
    copies = dict(zip(unique["chosen"] + "|" + unique["rejected"], unique["n_copies"], strict=True))
    assert copies[ROW["response1"] + "|" + ROW["response2"]] == 3
    assert set(unique["source_split"]) == {"train"}
