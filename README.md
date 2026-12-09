# quantjudge

A cheap judge for best-of-N. A small reward model (Qwen3-1.7B with LoRA) is trained on human
preferences ([HelpSteer3](https://huggingface.co/datasets/nvidia/HelpSteer3)) and quantized to
INT8 and INT4. It picks the best of N chat answers. An MLOps loop around it watches the traffic
for drift, retrains the judge when the traffic has moved away from what it learned from, and
deploys a new version only if it passes a quality gate.

CSC2701H course project.

- [TEAM_GUIDE.md](TEAM_GUIDE.md): the whole project in a 15-minute read, for presenting it.
- [PLAN.md](PLAN.md): what we built and why (data, the gate, monitoring, decisions).
- [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md): how, phase by phase, with the status of each.

## Results

All numbers are generated from the jobs' results by `qj report tables` and `qj report replay`,
with the commit and MLflow run they came from.

**Table 1, the judge** ([reports/tables.md](reports/tables.md)): 73.8% accuracy on a final test
set of 2,000 pairs, against 74.9% for Skywork-Reward-V2-Qwen3-1.7B (an upper bound that may have
seen HelpSteer3) and 58.2% for picking the longer answer.

**Table 2, quantization:** INT8 (W8A8) is +0.1 points against FP16 (interval −0.5 to +0.9) and
the fastest (p50 0.194 s against 0.264 s for 8 answers); INT4 (W4A16) is −0.9 points
(−1.8 to +0.0) and the smallest (1.36 GB against 3.45 GB).

**Table 3, best-of-N:** for 500 prompts with 8 candidates from Qwen2.5-1.5B-Instruct, our pick at
N = 8 gains +0.14 reference score over a random pick (+0.12 to +0.16), 64% of what the reference
judge (Skywork-Reward-V2-Llama-3.1-8B) gains by picking itself. INT8 and INT4 keep almost all of
it (+0.13 each). Serving costs $0.157 per 1,000 requests at N = 1 and $0.315 at N = 8 on one L4.

![Best-of-N quality by N](reports/figures/bon.png)

**The loop** ([reports/replay.md](reports/replay.md)): the controller replayed batches 2 to 8
(7,000 best-of-4 requests, 19 failed) with no one stepping in. The domain-mix shift rose from 0.18
to 0.61 and crossed the 0.30 threshold at batch 4, so batches 4 to 7 each started a retrain.
Accuracy never fell (70.6% to 72.4% against version 1's reference of 69.7%), as the feasibility
checks predicted. The gate rejected the first three new judges: their gains on the newest batch
(+1.6, −1.2 and +0.6 points) were not confirmed by the paired test. Batch 7's judge was +4.4
points better (90% lower bound +2.4) and no worse elsewhere, and its INT4 version was within 0.5
points of FP16 and faster, so it shipped as version 2 in INT4. On batch 8 the mix shift against
version 2's training mix was 0.23 (no retrain), and version 2 scored 76.5%.

![Replay: mix shift and accuracy per batch](reports/figures/replay.png)

Other reports: [data checks](reports/eda.md), [feasibility checks](reports/feasibility.md) (which
showed that drifted traffic does not lower this judge's accuracy, so the retrain trigger is the
shift in the traffic's domain mix, with an accuracy drop as a safety net), and the
[Grafana service dashboard during a judge swap under load](reports/figures/grafana-service-swap.jpg)
(500 requests, 0 failed).

## How it works

```mermaid
flowchart LR
  subgraph serve["qj-serve (1x L4)"]
    API["best-of-N API"] --> Chat["vLLM: chat model"]
    API --> Judge["vLLM: judge (blue/green)"]
    Ctl["controller"] -- replays traffic --> API
    Ctl -- drift report, accuracy check --> Prom["Prometheus, Grafana"]
  end
  Ctl -- "retrain batch k" --> GH["GitHub Actions: retrain workflow"]
  GH -- "start job: cycle k" --> Pipe["qj-pipeline (1x L4): train, gate, quantize"]
  Pipe -- "new version, champion alias" --> ML["qj-mlflow: tracking and registry"]
  Ctl -- polls the champion --> ML
  Pipe & Ctl --- B[("bucket: data (DVC), results, artifacts")]
```

1. The data pipeline (DVC) turns HelpSteer3 into preference pairs and cuts a replay pool into
   eight batches whose domain mix moves from general and STEM toward code and multilingual.
2. The controller on the serving VM replays each batch's prompts through the API, compares the
   traffic with the serving judge's reference traffic (Evidently, plus the domain-mix shift), and
   checks the judge's accuracy on the batch's labels.
3. When the mix has shifted by 0.30 or more (or accuracy dropped more than 3 points), it starts
   the GitHub retrain workflow. The pipeline VM warm-starts from the champion, trains on the
   batches so far, and runs the gate: the new judge must be confirmed better on the newest data
   and not worse elsewhere (paired bootstrap), then the gate picks the cheapest precision that
   stays within 1 point of FP16 and is not slower.
4. A judge that passes becomes the champion in the MLflow registry; the controller swaps it in
   with no failed requests (blue/green with request draining) and rebuilds its drift reference.

The project's GPU quota is one GPU, so the retrain workflow stops the serving VM during a
retrain and starts it again afterwards; the controller saves the retrain in progress and resumes.

## Running it

Requires [uv](https://docs.astral.sh/uv/) and, for the GPU parts, a GCP project set up as in
[OWNER_CHECKLIST.md](OWNER_CHECKLIST.md) (`infra/gcp_bootstrap.sh`, `infra/mlflow_setup.sh`,
`infra/create_vms.sh`). CPU-only work runs on a laptop.

```bash
uv sync --extra train --extra serve --extra monitor --extra data --extra classify
uv run pytest                      # CPU only; GPU code is tested with stand-ins and tiny models
uv run dvc repro                   # rebuild the data pipeline (data is cached in the bucket)
uv run qj --help
```

| To reproduce | Run |
| --- | --- |
| Data and EDA | `uv run dvc repro` |
| Feasibility checks | `infra/run_job.sh feasibility --wait --relocate` |
| Tables 1 and 2 | `infra/run_job.sh offline --wait --relocate`, then `uv run qj report tables` |
| Table 3 (quality) | `infra/run_job.sh bestofn --wait --relocate`, then `uv run qj report tables` |
| Table 3 (cost) | on `qj-serve`: `qj serve cost --usd-per-hour <price>` |
| One retrain cycle | GitHub Actions "retrain" workflow, or `infra/run_job.sh cycle --args "--batch k" --result cycle-k --wait` |
| The full replay | `infra/start_replay.sh --reset`, then `uv run qj report replay` when it ends |
| The one-cycle demo | `scripts/demo_one_cycle.sh` (after the replay; `--restore` afterwards) |

Dashboards and tools, through IAP tunnels (no VM accepts traffic from the internet):

```bash
infra/tunnel.sh serve      # Grafana http://localhost:3000, API :8080, Prometheus :9090
infra/tunnel.sh mlflow     # MLflow http://localhost:5000
uv run qj model champion   # the served judge and the one before it
uv run qj model rollback   # serve the previous judge again
```

L4 GPUs are often sold out in a zone. `run_job.sh --relocate` rebuilds the pipeline VM in another
zone (it only holds caches); `infra/relocate_serve.sh` moves the serving VM with its disk.

| Folder | What it holds |
| --- | --- |
| `src/quantjudge/data` | Data pipeline stages (DVC) |
| `src/quantjudge/train`, `quantize` | Reward model training, INT8/INT4 quantization |
| `src/quantjudge/evaluate` | Accuracy, paired tests, latency, the gate |
| `src/quantjudge/pipeline` | GPU jobs: retrain cycle, offline judge, best-of-N, feasibility |
| `src/quantjudge/serve` | Best-of-N API |
| `src/quantjudge/monitor`, `controller`, `loadgen` | Drift, accuracy checks, the replay loop |
| `src/quantjudge/report` | Tables, figures and the replay record |
| `deploy/` | Serving VM: Docker Compose, Prometheus, Grafana |
| `infra/`, `.github/workflows/` | GCP setup, job scripts, CI and the retrain workflow |

## Costs

The whole project billed $241.45 (Nov 25 to Dec 3), 91% of it persistent disk, all covered by
credits; see [infra/cost_log.md](infra/cost_log.md). GPU work ran on on-demand L4s (about $0.71 an
hour for the serving VM, a `g2-standard-4`), and VMs stopped when their job ended. After the final
presentation the Google Cloud project was shut down, so nothing runs and the bucket, registry and
images are gone: rerunning the GPU parts needs a new project set up as in
[OWNER_CHECKLIST.md](OWNER_CHECKLIST.md).

## Limitations

- **Simulated drift.** The batches are cut from one dataset with a scheduled domain mix; real
  traffic drifts in ways a domain classifier does not see.
- **Drift did not hurt accuracy.** The feasibility checks found this judge no worse on the new
  domains, so retraining is triggered by the mix shift (the judge should learn from the traffic
  it serves), and the accuracy check is only a safety net.
- **The quality measure is a model.** Table 3 scores answers with a larger reward model, not
  people; Skywork's training data may overlap with HelpSteer3.
- **One GPU.** With the project's quota, serving stops during each retrain: 11.4 hours over the
  replay's four retrains, out of 29.9 hours of wall clock.
- **A strict gate on small slices.** Each batch's gate slice is 500 pairs, so the paired test can
  only confirm gains of about 3 points; smaller real gains are rejected (batches 4 to 6).

## License

Code: [MIT](LICENSE). Data: [HelpSteer3](https://huggingface.co/datasets/nvidia/HelpSteer3) by NVIDIA,
CC-BY-4.0.
