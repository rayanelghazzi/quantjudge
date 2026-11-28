# Training, merging, quantization and evaluation jobs on the GPU pipeline VM.
# The CUDA runtime comes with the PyTorch wheels; the VM provides the NVIDIA driver.
FROM ghcr.io/astral-sh/uv:0.13.10-python3.12-trixie-slim

# gcc: Triton compiles small GPU kernel launchers at run time (GPTQ in llm-compressor needs it).
RUN apt-get update && apt-get install -y --no-install-recommends git gcc libc6-dev \
    && rm -rf /var/lib/apt/lists/*

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    HF_HOME=/cache/huggingface

WORKDIR /app

# Dependencies first, so code changes reuse the cached layer.
COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-install-project --no-dev --extra train --extra monitor

COPY src ./src
# DVC metadata, so jobs can `qj data pull` the data stages' outputs from the bucket.
COPY params.yaml dvc.yaml dvc.lock ./
COPY .dvc/config .dvc/config
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --extra train --extra monitor

ENV PATH="/app/.venv/bin:$PATH"
ENTRYPOINT ["qj"]
CMD ["--help"]
