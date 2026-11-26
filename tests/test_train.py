"""Training code on a tiny random Qwen3 scoring model, on CPU.

Needs the `train` extra and the Qwen3 tokenizer (downloaded once), so CI skips it; it runs
locally and on the GPU machines.
"""

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("trl")
pytest.importorskip("peft")

from quantjudge.judge.hf_judge import HFJudge  # noqa: E402
from quantjudge.train.data import loop_training_data  # noqa: E402
from quantjudge.train.reward import TrainConfig, train  # noqa: E402

pytestmark = [pytest.mark.network, pytest.mark.slow]


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory):
    from transformers import AutoTokenizer, Qwen3Config, Qwen3ForSequenceClassification

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B")
    config = Qwen3Config(
        vocab_size=len(tok),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=512,
        num_labels=1,
        pad_token_id=tok.pad_token_id,
    )
    torch.manual_seed(0)
    path = tmp_path_factory.mktemp("tiny-qwen3")
    Qwen3ForSequenceClassification(config).save_pretrained(path)
    tok.save_pretrained(path)
    return str(path)


def toy_pairs(n: int, seed: int = 0) -> pd.DataFrame:
    """A learnable rule: the chosen answer says 'good', the rejected one says 'bad'."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        q = f"question {rng.integers(1000)}"
        rows.append(
            {
                "id": f"t{seed}-{i}",
                "conv_id": f"c{seed}-{i}",
                "domain": "general",
                "prompt": [{"role": "user", "content": q}],
                "chosen": "good " * 3,
                "rejected": "bad " * 3,
                "chosen_position": 1 + i % 2,
            }
        )
    return pd.DataFrame(rows)


def test_train_learns_a_simple_rule_and_merged_model_scores_the_same(tiny_model, tmp_path):
    cfg = TrainConfig(
        learning_rate=5e-3,
        epochs=3,
        per_device_batch=8,
        grad_accumulation=1,
        eval_every_steps=5,
        early_stopping_patience=10,
        max_length=128,
        gradient_checkpointing=False,
        lora_r=8,
        lora_alpha=16,
    )
    result = train(toy_pairs(64), toy_pairs(16, seed=1), tmp_path, base_model=tiny_model, cfg=cfg)
    assert (result.adapter_dir / "adapter_config.json").exists()
    assert (result.merged_dir / "config.json").exists()
    assert result.metrics["steps"] > 0

    judge = HFJudge(result.merged_dir, device="cpu", max_length=128)
    test = toy_pairs(16, seed=2)
    good = judge.score_many(list(test["prompt"]), list(test["chosen"]))
    bad = judge.score_many(list(test["prompt"]), list(test["rejected"]))
    assert np.mean(np.array(good) > np.array(bad)) == 1.0

    # Warm start continues from the saved adapter.
    warm = train(
        toy_pairs(16, seed=3),
        toy_pairs(8, seed=4),
        tmp_path / "warm",
        base_model=tiny_model,
        cfg=cfg,
        warm_start_adapter=result.adapter_dir,
    )
    assert warm.metrics["warm_start"] is True
    warm_judge = HFJudge(warm.merged_dir, device="cpu", max_length=128)
    g = warm_judge.score_many(list(test["prompt"]), list(test["chosen"]))
    b = warm_judge.score_many(list(test["prompt"]), list(test["rejected"]))
    assert np.mean(np.array(g) > np.array(b)) == 1.0


def test_loop_training_data_uses_latest_batches_and_a_capped_sample_of_older():
    def loader(k):
        rows = []
        for role, n in (("train", 100), ("gate", 20), ("early_stop", 10)):
            rows += [
                {"id": f"b{k}-{role}-{i}", "domain": "general", "role": role} for i in range(n)
            ]
        return pd.DataFrame(rows).assign(batch=k)

    data = loop_training_data(
        4, latest_batches=2, older_sample_fraction=0.3, max_pairs=250, seed=0, loader=loader
    )
    by_batch = data.train["batch"].value_counts().to_dict()
    assert by_batch[3] == by_batch[4] == 100
    assert by_batch.get(1, 0) + by_batch.get(2, 0) == 50  # capped by max_pairs
    assert set(data.train["role"]) == {"train"}
    assert set(data.early_stop["batch"]) == {3, 4}
    first = loop_training_data(
        1, latest_batches=2, older_sample_fraction=0.3, max_pairs=250, seed=0, loader=loader
    )
    assert len(first.train) == 100 and first.batches == [1]


def test_trl_tokenizes_training_text_exactly_like_serving(tiny_model, tmp_path):
    """TRL appends an end-of-sequence token when missing; `render` already ends with it, so the
    token IDs TRL trains on must equal a plain tokenization of the same text (what HFJudge and
    vLLM receive)."""
    from transformers import AutoTokenizer, Qwen3ForSequenceClassification
    from trl import RewardConfig, RewardTrainer

    from quantjudge.train.data import to_text_dataset

    tok = AutoTokenizer.from_pretrained(tiny_model)
    pairs = toy_pairs(8)
    multi_turn = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "Hello!"},
        {"role": "user", "content": "Explain recursion in Python."},
    ]
    pairs["prompt"] = [multi_turn, *pairs["prompt"].iloc[1:]]
    dataset = to_text_dataset(pairs, tok)
    trainer = RewardTrainer(
        model=Qwen3ForSequenceClassification.from_pretrained(tiny_model),
        args=RewardConfig(
            output_dir=str(tmp_path), max_length=None, use_cpu=True, bf16=False, report_to="none"
        ),
        train_dataset=dataset,
        processing_class=tok,
    )
    processed = trainer.train_dataset
    for i in range(len(dataset)):
        for side in ("chosen", "rejected"):
            plain = tok(dataset[i][side], add_special_tokens=False)["input_ids"]
            assert processed[i][f"{side}_ids"] == plain
