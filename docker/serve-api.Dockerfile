# The API and the controller on the serving VM. No GPU code here: the chat model and the judge
# run in separate vLLM containers. The prompt classifier's embedding model runs on CPU, so this
# image installs the CPU-only PyTorch build instead of the CUDA one in uv.lock.
FROM ghcr.io/astral-sh/uv:0.13.10-python3.12-trixie-slim

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    HF_HOME=/cache/huggingface \
    VIRTUAL_ENV=/app/.venv

WORKDIR /app

COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv export --frozen --no-dev --no-hashes --no-emit-project \
        --extra serve --extra monitor --extra classify -o /tmp/requirements.txt \
    && grep -v -E '^(torch|triton|nvidia-)' /tmp/requirements.txt > /tmp/requirements-cpu.txt \
    && uv venv /app/.venv \
    && uv pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu \
    && uv pip install -r /tmp/requirements-cpu.txt

COPY src ./src
# DVC metadata, so the services can `qj data pull` the classifier and batches from the bucket.
COPY params.yaml dvc.yaml dvc.lock ./
COPY .dvc/config .dvc/config
# Compose file, Prometheus and Grafana config; infra/serve_startup.sh copies them out.
COPY deploy ./deploy
RUN --mount=type=cache,target=/root/.cache/uv uv pip install --no-deps .

ENV PATH="/app/.venv/bin:$PATH" \
    QJ_ROOT=/app
ENTRYPOINT ["qj"]
CMD ["--help"]
