# Tables 1 and 2: the offline judge

Final test set: 2,000 pairs, never used for training or gating.
Generated from `results/offline.json` (written 2026-11-29T18:54:42Z),
commit `d7289b0`, MLflow run `2845835f924943379eadf05dd0ade3ba`.

The judge is Qwen3-1.7B with LoRA, trained on 18,344 replay-pool pairs; early stopping on 500 held-out pairs ended training at step 1000 (epoch 0.87).

## Table 1: accuracy on the final test set

Accuracy is the share of pairs where the judge prefers the answer people preferred.
Brackets give the 95% bootstrap interval.

| Judge | All (n=2,000) | General (n=499) | STEM (n=501) | Code (n=500) | Multilingual (n=500) |
| --- | --- | --- | --- | --- | --- |
| Our judge (FP16) | 73.8% (71.9% to 75.7%) | 67.1% | 69.1% | 77.6% | 81.4% |
| Skywork-Reward-V2-Qwen3-1.7B (upper bound) | 74.9% (72.9% to 76.8%) | 66.5% | 69.9% | 78.8% | 84.2% |
| Pick the longer answer | 58.2% (56.1% to 60.4%) | 56.6% | 54.5% | 67.0% | 54.8% |
| Pick the first answer | 49.1% (46.9% to 51.3%) | 46.5% | 47.7% | 54.6% | 47.6% |
| Random | 49.8% (47.6% to 52.0%) | 52.3% | 47.9% | 49.6% | 49.4% |

Skywork's training data may overlap with HelpSteer3, so its row is a reference point, not a fair competitor.

## Table 2: the effect of quantization

| Judge | All (n=2,000) | General (n=499) | STEM (n=501) | Code (n=500) | Multilingual (n=500) |
| --- | --- | --- | --- | --- | --- |
| FP16 | 73.8% (71.9% to 75.7%) | 67.1% | 69.1% | 77.6% | 81.4% |
| INT8 W8A8 | 74.0% (72.0% to 75.8%) | 68.3% | 68.3% | 78.0% | 81.2% |
| INT4 W4A16 | 72.9% (70.9% to 74.8%) | 66.7% | 67.1% | 76.6% | 81.2% |

| | Change vs FP16 (95% interval) | Pairs where the winner changes | Size on disk | p50 latency | p95 latency | Requests/s |
| --- | --- | --- | --- | --- | --- | --- |
| FP16 | — | — | 3.45 GB | 0.264 s | 0.456 s | 3.8 |
| INT8 W8A8 | +0.1 pts (-0.5 to +0.9) | 71 | 2.04 GB | 0.194 s | 0.344 s | 5.0 |
| INT4 W4A16 | -0.9 pts (-1.8 to +0.0) | 122 | 1.36 GB | 0.235 s | 0.411 s | 4.2 |

Latency: 150 requests, each scoring 8 candidate answers to one prompt, sent 1 at a time on one NVIDIA L4 with vLLM.
GPU memory is not listed separately: vLLM reserves a fixed share of the GPU, and the weights take about the size on disk.

## Table 3: best-of-N with our judge

500 prompts, 8 candidates each from Qwen/Qwen2.5-1.5B-Instruct; quality is the score Skywork/Skywork-Reward-V2-Llama-3.1-8B gives the picked answer (higher is better; only differences mean anything). MLflow run `5e2e3520917d4dbda234e8f13af301f6`.

| N | Random pick | Our pick | Reference judge's pick | Our gain (95% interval) | Share of the possible gain |
| --- | --- | --- | --- | --- | --- |
| 1 | +0.68 | +0.68 | +0.68 | +0.00 (+0.00 to +0.00) | — |
| 2 | +0.70 | +0.77 | +0.81 | +0.07 (+0.06 to +0.09) | 69.2% |
| 4 | +0.70 | +0.80 | +0.87 | +0.10 (+0.08 to +0.12) | 57.9% |
| 8 | +0.70 | +0.84 | +0.92 | +0.14 (+0.12 to +0.16) | 64.2% |

Our gain at N = 8 by domain, and with each version of the judge:

| Judge | All | General | STEM | Code | Multilingual |
| --- | --- | --- | --- | --- | --- |
| FP16 | +0.14 | +0.15 | +0.14 | +0.09 | +0.18 |
| INT8 W8A8 | +0.13 | +0.15 | +0.13 | +0.09 | +0.17 |
| INT4 W4A16 | +0.13 | +0.15 | +0.12 | +0.09 | +0.16 |

| N | p50 latency | p95 latency | GPU-seconds per request | $ per 1,000 requests |
| --- | --- | --- | --- | --- |
| 1 | 4.17 s | 14.05 s | 0.80 | $0.157 |
| 2 | 5.58 s | 14.33 s | 1.00 | $0.197 |
| 4 | 6.17 s | 14.76 s | 1.23 | $0.242 |
| 8 | 6.29 s | 15.38 s | 1.60 | $0.315 |

The reference judge is a model too, so quality here means what a much larger judge prefers, not a human verdict.

![Best-of-N quality by N](figures/bon.png)
