# quantjudge

A cheap judge for best-of-N: a small reward model trained on human preferences
([HelpSteer3](https://huggingface.co/datasets/nvidia/HelpSteer3)), quantized to INT8 and INT4,
picks the best of N chat answers. An MLOps pipeline watches for drift, retrains the judge, and
only deploys a version that passes a quality gate.

CSC2701H course project, The Quantizers. Work in progress.

- [PLAN.md](PLAN.md): what we are building and why.
- [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md): how, phase by phase.

## Development

Requires [uv](https://docs.astral.sh/uv/). GPU code runs on GCP; everything else runs locally.

```bash
uv sync --extra train --extra serve --extra monitor --extra data --extra classify
uv run pytest                      # CPU only; GPU code is tested with stand-ins and tiny models
uv run dvc repro                   # rebuild the data pipeline (data is cached in the bucket)
uv run qj --help
```

Running on GCP (see [OWNER_CHECKLIST.md](OWNER_CHECKLIST.md) for access):

```bash
infra/run_job.sh feasibility --wait                       # phase 3 checks on the GPU VM
infra/run_job.sh cycle --args "--batch 1" --result cycle-1 --wait
infra/start_replay.sh                                     # the automated loop on the serving VM
infra/tunnel.sh serve                                     # Grafana on http://localhost:3000
infra/tunnel.sh mlflow                                    # MLflow on http://localhost:5000
```

| Folder | What it holds |
| --- | --- |
| `src/quantjudge/data` | Data pipeline stages (DVC) |
| `src/quantjudge/train`, `quantize` | Reward model training, INT8/INT4 quantization |
| `src/quantjudge/evaluate` | Accuracy, paired tests, latency, the gate |
| `src/quantjudge/pipeline` | GPU jobs: retrain cycle, offline judge, feasibility checks |
| `src/quantjudge/serve` | Best-of-N API |
| `src/quantjudge/monitor`, `controller`, `loadgen` | Drift, accuracy checks, the replay loop |
| `deploy/` | Serving VM: Docker Compose, Prometheus, Grafana |
| `infra/` | GCP setup and job scripts |
