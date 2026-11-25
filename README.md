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
uv sync --extra serve --extra monitor
uv run pytest
uv run qj --help
```
