"""Quantize a merged scoring model with llm-compressor, in formats vLLM runs fast.

- int8: SmoothQuant, then GPTQ with W8A8 (8-bit weights and activations).
- int4: GPTQ with W4A16 (4-bit weights, 16-bit activations; group size 128).

The scoring head (`score`) stays in full precision: it is one small matrix and every score
passes through it.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

PRECISIONS = ("int8", "int4")


def recipe(precision: str, smoothquant_strength: float = 0.8) -> list[Any]:
    from llmcompressor.modifiers.quantization import GPTQModifier

    ignore = ["score"]
    if precision == "int8":
        from llmcompressor.modifiers.smoothquant import SmoothQuantModifier

        return [
            SmoothQuantModifier(smoothing_strength=smoothquant_strength),
            GPTQModifier(targets="Linear", scheme="W8A8", ignore=ignore),
        ]
    if precision == "int4":
        return [GPTQModifier(targets="Linear", scheme="W4A16", ignore=ignore)]
    raise ValueError(f"unknown precision {precision!r}")


def calibration_dataset(texts: Sequence[str], tokenizer: Any, max_length: int):
    from datasets import Dataset

    enc = tokenizer(list(texts), add_special_tokens=False, truncation=True, max_length=max_length)
    return Dataset.from_dict(
        {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]}
    )


def quantize(
    merged_dir: Path,
    out_dir: Path,
    precision: str,
    calibration_texts: Sequence[str],
    *,
    max_length: int = 2048,
    smoothquant_strength: float = 0.8,
) -> Path:
    import torch
    from llmcompressor import oneshot
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(merged_dir)
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForSequenceClassification.from_pretrained(merged_dir, dtype=dtype)
    oneshot(
        model=model,
        dataset=calibration_dataset(calibration_texts, tokenizer, max_length),
        recipe=recipe(precision, smoothquant_strength),
        max_seq_length=max_length,
        num_calibration_samples=len(calibration_texts),
    )
    out_dir = Path(out_dir)
    model.save_pretrained(out_dir, save_compressed=True)
    tokenizer.save_pretrained(out_dir)
    return out_dir
