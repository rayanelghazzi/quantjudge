"""Train a reward model with TRL's RewardTrainer and LoRA, then merge it for serving.

Outputs, under `out_dir`:
- `adapter/`: the LoRA adapter plus the trained score head (used to warm-start the next retrain);
- `merged/`: a full `...ForSequenceClassification` model with the adapter merged in, which is
  what gets quantized and served.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from quantjudge.formatting import render
from quantjudge.train.data import to_text_dataset


@dataclass
class TrainConfig:
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    learning_rate: float = 1e-4
    epochs: float = 1
    per_device_batch: int = 2
    grad_accumulation: int = 8
    warmup: float = 0.03
    eval_every_steps: int = 50
    early_stopping_patience: int = 3
    center_rewards_coefficient: float | None = 0.01
    max_length: int = 3072
    seed: int = 2701
    gradient_checkpointing: bool = True

    @classmethod
    def from_params(cls, p: dict[str, Any]) -> TrainConfig:
        names = set(cls.__dataclass_fields__)
        values = {k: v for k, v in p["train"].items() if k in names}
        return cls(**values, max_length=p["data"]["max_length"], seed=p["data"]["seed"])


@dataclass
class TrainResult:
    adapter_dir: Path
    merged_dir: Path
    metrics: dict[str, Any]
    log_history: list[dict[str, Any]] = field(default_factory=list)


def load_scoring_model(base_model: str, tokenizer: Any, dtype: Any) -> Any:
    from transformers import AutoModelForSequenceClassification

    model = AutoModelForSequenceClassification.from_pretrained(
        base_model, num_labels=1, dtype=dtype
    )
    model.config.pad_token_id = tokenizer.pad_token_id
    return model


def build_model(
    base_model: str, tokenizer: Any, cfg: TrainConfig, warm_start_adapter: Path | None
) -> Any:
    import torch
    from peft import LoraConfig, PeftModel, TaskType, get_peft_model

    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    base = load_scoring_model(base_model, tokenizer, dtype)
    if warm_start_adapter is not None:
        return PeftModel.from_pretrained(base, str(warm_start_adapter), is_trainable=True)
    lora = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules="all-linear",
        modules_to_save=["score"],
        task_type=TaskType.SEQ_CLS,
    )
    return get_peft_model(base, lora)


def fits_without_checkpointing(
    model: Any, tokenizer: Any, pairs: pd.DataFrame, cfg: TrainConfig, headroom: float = 0.9
) -> bool:
    """Run one training micro-batch made of the longest pair, without gradient checkpointing,
    and report whether it fits in GPU memory with some headroom. Checkpointing recomputes
    activations (about 30% slower), so it is only switched on when this fails."""
    import torch

    try:
        # The longest pair by characters, among the 20 longest by a cheap estimate.
        chars = pairs["prompt"].map(str).str.len() + pairs[["chosen", "rejected"]].map(len).max(1)
        rows = [pairs.index.get_loc(i) for i in chars.nlargest(20).index]
        texts = {
            i: [
                render(pairs["prompt"].iloc[i], pairs[c].iloc[i], tokenizer)
                for c in ("chosen", "rejected")
            ]
            for i in rows
        }
        longest = max(rows, key=lambda i: max(map(len, texts[i])))
        batch = tokenizer(
            texts[longest] * cfg.per_device_batch,
            add_special_tokens=False,
            truncation=True,
            max_length=cfg.max_length,
            padding=True,
            return_tensors="pt",
        ).to("cuda")
    except Exception as err:  # never let the probe itself break training
        print(f"memory probe could not run ({err}) -> gradient checkpointing on")
        return False
    model.to("cuda").train()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    try:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(**batch).logits
        out.float().sum().backward()
        peak = torch.cuda.max_memory_allocated()
        total = torch.cuda.get_device_properties(0).total_memory
        ok = peak < headroom * total
        print(
            f"memory probe: {batch['input_ids'].shape[1]} tokens, peak {peak / 1e9:.1f} GB "
            f"of {total / 1e9:.1f} GB -> gradient checkpointing {'off' if ok else 'on'}"
        )
    except torch.OutOfMemoryError:
        print("memory probe: out of memory -> gradient checkpointing on")
        ok = False
    except Exception as err:
        print(f"memory probe failed ({err}) -> gradient checkpointing on")
        ok = False
    finally:
        model.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
    return ok


def train(
    train_pairs: pd.DataFrame,
    early_stop_pairs: pd.DataFrame,
    out_dir: Path,
    *,
    base_model: str,
    cfg: TrainConfig,
    warm_start_adapter: Path | None = None,
) -> TrainResult:
    import torch
    from transformers import AutoTokenizer, EarlyStoppingCallback
    from trl import RewardConfig, RewardTrainer

    out_dir = Path(out_dir)
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = build_model(base_model, tokenizer, cfg, warm_start_adapter)
    on_gpu = torch.cuda.is_available()
    checkpointing = cfg.gradient_checkpointing
    if (
        on_gpu
        and not checkpointing
        and not fits_without_checkpointing(model, tokenizer, train_pairs, cfg)
    ):
        checkpointing = True

    args = RewardConfig(
        output_dir=str(out_dir / "checkpoints"),
        per_device_train_batch_size=cfg.per_device_batch,
        per_device_eval_batch_size=cfg.per_device_batch,
        gradient_accumulation_steps=cfg.grad_accumulation,
        learning_rate=cfg.learning_rate,
        num_train_epochs=cfg.epochs,
        lr_scheduler_type="cosine",
        warmup_steps=cfg.warmup,
        max_length=cfg.max_length,
        center_rewards_coefficient=cfg.center_rewards_coefficient,
        bf16=on_gpu,
        use_cpu=not on_gpu,
        gradient_checkpointing=checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        eval_strategy="steps",
        eval_steps=cfg.eval_every_steps,
        save_strategy="steps",
        save_steps=cfg.eval_every_steps,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        logging_steps=10,
        report_to="none",
        seed=cfg.seed,
    )
    trainer = RewardTrainer(
        model=model,
        args=args,
        train_dataset=to_text_dataset(train_pairs, tokenizer),
        eval_dataset=to_text_dataset(early_stop_pairs, tokenizer),
        processing_class=tokenizer,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=cfg.early_stopping_patience)],
    )
    output = trainer.train()
    final_eval = trainer.evaluate()

    adapter_dir, merged_dir = out_dir / "adapter", out_dir / "merged"
    trainer.model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    merged = trainer.model.merge_and_unload()
    merged.config.pad_token_id = tokenizer.pad_token_id
    merged.save_pretrained(merged_dir)
    tokenizer.save_pretrained(merged_dir)

    metrics = {
        "train_pairs": len(train_pairs),
        "early_stop_pairs": len(early_stop_pairs),
        "steps": output.global_step,
        "train_loss": output.training_loss,
        **{k: v for k, v in final_eval.items() if isinstance(v, int | float)},
        "warm_start": warm_start_adapter is not None,
        "gradient_checkpointing": checkpointing,
        "config": asdict(cfg),
    }
    (out_dir / "train_metrics.json").write_text(json.dumps(metrics, indent=2, default=str) + "\n")
    return TrainResult(adapter_dir, merged_dir, metrics, trainer.state.log_history)
