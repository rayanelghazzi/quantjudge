# The FastAPI service and the controller on the serving VM. No GPU code: the chat model and the
# judge run in separate vLLM containers.
FROM ghcr.io/astral-sh/uv:0.13.10-python3.12-bookworm-slim

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    HF_HOME=/cache/huggingface

WORKDIR /app

COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-install-project --no-dev --extra serve --extra monitor

COPY src ./src
COPY params.yaml ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --extra serve --extra monitor

ENV PATH="/app/.venv/bin:$PATH"
ENTRYPOINT ["qj"]
CMD ["--help"]
