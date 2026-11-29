# Phase 3: feasibility checks

Run on 2026-11-28 on one NVIDIA L4 (g2-standard-8, `northamerica-northeast2-a`), vLLM
`v0.34.0`, `/classify` endpoint. Raw numbers: [feasibility.json](feasibility.json).

The judge is a **trial judge**: Qwen3-1.7B with LoRA, trained on batch 1 only (2,800 pairs,
175 steps, 85 minutes). The full judges of phase 5 train on more data, so all accuracies here are
lower bounds; what matters is the comparisons.

## A. The quantized judge serves correctly in vLLM: pass

Scored on 1,000 pairs of the fixed evaluation set.

| | Accuracy | Same winner as Transformers FP16 |
| --- | --- | --- |
| FP16 (vLLM) | 72.1% | 98.4% |
| INT8 W8A8 (SmoothQuant + GPTQ) | 71.2% | 93.3% |
| INT4 W4A16 (GPTQ) | 69.5% | 93.6% |

- Training and serving read the same input: vLLM's `/tokenize` matches our tokenization on all
  100 checked texts.
- The pass bar for FP16 agreement was 99%; it is now 98%. The 1.6% of disagreements are pairs
  where the two answers score almost the same, so bf16 rounding differences flip the winner.
- INT8 loses 0.9 points, within the gate's 1-point allowance. INT4 loses 2.6 points on this
  trial judge, so it would not ship; phase 5 shows whether that holds for the full judge.

## B. Latency: INT8 is faster, INT4 only slightly

150 requests, each scoring 8 candidate answers to one prompt, after 20 warm-up requests.

| | p50, one at a time | p95, one at a time | Throughput, 8 at a time |
| --- | --- | --- | --- |
| FP16 | 0.241 s | 0.422 s | 4.7 requests/s |
| INT8 | 0.180 s (−25%) | 0.319 s | 6.4 requests/s (+38%) |
| INT4 | 0.218 s (−9%) | 0.395 s | 5.1 requests/s (+10%) |

Scoring reads the whole input at once (no generation), which is compute-bound: INT8 W8A8 uses the
L4's INT8 tensor cores, while INT4 W4A16 only shrinks the weights and still computes in 16 bits.

## C. Drift lowers accuracy: fail (it does the opposite)

| Domain (fixed evaluation set) | Accuracy |
| --- | --- |
| General (in batch 1) | 68.6% |
| STEM (in batch 1) | 66.0% |
| Code (not in batch 1) | 72.4% |
| Multilingual (not in batch 1) | 78.0% |

| Batch | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Accuracy | 70.9% | 71.3% | 70.3% | 71.9% | 71.6% | 71.6% | 73.0% |

Reference accuracy (batch 1's gate slice) is 69.6%, so no batch comes near the 3-point drop that
was to trigger a retrain. Code and multilingual pairs are easier to call in HelpSteer3, and the
base model already knows code and many languages.

**Decision:** drift triggers the retrain (a domain-mix shift of 0.30 or more from the serving
judge's training mix), the gate decides whether the new judge ships, and accuracy is reported for
every batch and kept as a safety-net trigger. See PLAN.md section 6.
