"""Swap the served judge without dropping requests (blue/green on two ports).

Start the new version on the idle port, wait until it is healthy and scores sensibly, point the
API at it, then stop the old one.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from quantjudge.runtime.vllm_docker import VLLMSpec, wait_healthy

COLORS = {"blue": 8101, "green": 8102}
SMOKE = [
    ([{"role": "user", "content": "What is 2 + 2?"}], ["2 + 2 = 4.", "It is 5."]),
    ([{"role": "user", "content": "Say hello in French."}], ["Bonjour !", "Goodbye."]),
]


class JudgeSwapper:
    def __init__(
        self,
        manager: Any,
        registry: Any,
        judge_for: Callable[[str, str], Any],
        *,
        api_url: str,
        models_dir: Path,
        image: str,
        max_model_len: int,
        gpu_memory_utilization: float = 0.22,
        drain_timeout_s: float = 300.0,
        start_attempts: int = 3,
        retry_wait_s: float = 60.0,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.start_attempts, self.retry_wait_s, self.sleep = start_attempts, retry_wait_s, sleep
        self.manager, self.registry, self.judge_for = manager, registry, judge_for
        self.api_url = api_url
        self.models_dir = Path(models_dir)
        self.image, self.max_model_len = image, max_model_len
        self.gpu_memory_utilization = gpu_memory_utilization
        self.drain_timeout_s = drain_timeout_s
        self.color: str | None = None
        self.url: str | None = None
        self.model_dir: str | None = None

    def _fetch(self, version: Any) -> Path:
        target = self.models_dir / f"v{version.version}"
        done = target / ".complete"
        if not done.exists():
            path = self.registry.download(version.source, target)
            (target / ".path").write_text(str(path))
            done.touch()
        return Path((target / ".path").read_text())

    def deploy(self, version: Any) -> tuple[str, str]:
        model_dir = self._fetch(version)
        new_color = "green" if self.color == "blue" else "blue"
        port = COLORS[new_color]
        spec = VLLMSpec(
            model=str(model_dir),
            port=port,
            image=self.image,
            name=f"qj-judge-{new_color}",
            max_model_len=self.max_model_len,
            gpu_memory_utilization=self.gpu_memory_utilization,
        )
        url = f"http://127.0.0.1:{port}"
        self._start(spec, url)
        try:
            judge = self.judge_for(url, str(model_dir))
            scores = [judge.score(c, a) for c, a in SMOKE]
            if not np.isfinite(np.asarray(scores, dtype=float)).all():
                raise RuntimeError("new judge returned non-finite scores")
            old_version = httpx.get(f"{self.api_url}/admin/status", timeout=30).json()[
                "judge_version"
            ]
            resp = httpx.post(
                f"{self.api_url}/admin/judge",
                json={"url": url, "version": f"v{version.version}", "model_dir": str(model_dir)},
                timeout=120,
            )
            resp.raise_for_status()
        except Exception:
            self.manager.stop(spec.name)
            raise
        if self.color is not None:
            self._drain(old_version)
            self.manager.stop(f"qj-judge-{self.color}")
        self.color, self.url, self.model_dir = new_color, url, str(model_dir)
        return url, str(model_dir)

    def _start(self, spec: VLLMSpec, url: str) -> None:
        """Start the judge's vLLM container, retrying if it exits while starting. Right after the
        VM boots, the chat model's vLLM is still claiming GPU memory, and the judge's vLLM exits
        on its startup memory check (seen 2026-12-02; it crashed the controller after a retrain)."""
        for attempt in range(1, self.start_attempts + 1):
            self.manager.start(spec)
            try:
                wait_healthy(url, is_alive=lambda: self.manager.is_running(spec.name))
                return
            except Exception:
                self.manager.stop(spec.name)
                if attempt == self.start_attempts:
                    raise
                self.sleep(self.retry_wait_s)

    def _drain(self, version: str, poll_s: float = 1.0) -> None:
        """Wait until no request started on the old judge is still running (or time out)."""
        deadline = time.monotonic() + self.drain_timeout_s
        while time.monotonic() < deadline:
            status = httpx.get(f"{self.api_url}/admin/status", timeout=30).json()
            if not status.get("in_flight", {}).get(version):
                return
            time.sleep(poll_s)
