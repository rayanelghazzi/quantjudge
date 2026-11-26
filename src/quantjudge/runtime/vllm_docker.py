"""Start and stop vLLM servers as sibling Docker containers.

vLLM needs its own PyTorch build, so it never shares an image with our training code. Instead,
our container gets the host's Docker socket and starts the official vLLM image next to itself,
on the host network, with the model directory mounted at the same path. The pipeline jobs use
this to score models; the serving controller uses it to swap judges.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx


@dataclass
class VLLMSpec:
    model: str  # a host path or a Hugging Face id
    port: int
    image: str
    name: str
    pooling: bool = True
    max_model_len: int = 3072
    gpu_memory_utilization: float = 0.85
    extra_args: list[str] = field(default_factory=list)
    hf_cache: str = "/cache/huggingface"

    def command(self) -> list[str]:
        args = [
            "--model",
            self.model,
            "--served-model-name",
            self.name,
            "--port",
            str(self.port),
            "--max-model-len",
            str(self.max_model_len),
            "--gpu-memory-utilization",
            str(self.gpu_memory_utilization),
        ]
        if self.pooling:
            args += ["--runner", "pooling"]
        else:
            args += ["--enable-prefix-caching"]
        return args + self.extra_args


def wait_healthy(
    url: str, timeout_s: float = 900, poll_s: float = 5, is_alive=lambda: True
) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if not is_alive():
            raise RuntimeError(f"vLLM container for {url} exited before becoming healthy")
        try:
            if httpx.get(f"{url}/health", timeout=5).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(poll_s)
    raise TimeoutError(f"vLLM at {url} not healthy after {timeout_s:.0f}s")


class DockerVLLM:
    """Manages vLLM containers through the Docker socket."""

    def __init__(self, client: Any = None) -> None:
        if client is None:
            import docker

            client = docker.from_env()
        self.client = client

    def start(self, spec: VLLMSpec) -> Any:
        import docker

        self.stop(spec.name)
        mounts = {spec.hf_cache: {"bind": spec.hf_cache, "mode": "rw"}}
        if Path(spec.model).is_absolute():
            mounts[spec.model] = {"bind": spec.model, "mode": "ro"}
        return self.client.containers.run(
            spec.image,
            command=spec.command(),
            name=spec.name,
            detach=True,
            network_mode="host",
            ipc_mode="host",
            volumes=mounts,
            environment={"HF_HOME": spec.hf_cache},
            device_requests=[docker.types.DeviceRequest(count=-1, capabilities=[["gpu"]])],
            labels={"quantjudge": "vllm"},
        )

    def stop(self, name: str) -> None:
        import docker

        try:
            container = self.client.containers.get(name)
        except docker.errors.NotFound:
            return
        container.remove(force=True)

    def logs(self, name: str, tail: int = 50) -> str:
        return self.client.containers.get(name).logs(tail=tail).decode(errors="replace")

    def is_running(self, name: str) -> bool:
        import docker

        try:
            container = self.client.containers.get(name)
        except docker.errors.NotFound:
            return False
        container.reload()
        return container.status in {"created", "running", "restarting"}

    @contextmanager
    def serving(self, spec: VLLMSpec, timeout_s: float = 900) -> Iterator[str]:
        """Start a server, yield its URL once healthy, and always remove it afterwards."""
        self.start(spec)
        url = f"http://127.0.0.1:{spec.port}"
        try:
            wait_healthy(url, timeout_s, is_alive=lambda: self.is_running(spec.name))
            yield url
        except Exception:
            with suppress(Exception):
                print(self.logs(spec.name))
            raise
        finally:
            self.stop(spec.name)
