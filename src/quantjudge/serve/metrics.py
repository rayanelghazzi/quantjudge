"""Prometheus metrics exported by the API (and scraped into Grafana)."""

from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

LATENCY_BUCKETS = (0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8, 16, 32, 64)


class Metrics:
    def __init__(self, registry: CollectorRegistry | None = None) -> None:
        self.registry = registry or CollectorRegistry()
        r = self.registry
        self.requests = Counter(
            "qj_requests", "Best-of-N requests", ["judge_version", "status"], registry=r
        )
        self.request_latency = Histogram(
            "qj_request_seconds",
            "End-to-end request latency",
            ["judge_version"],
            buckets=LATENCY_BUCKETS,
            registry=r,
        )
        self.generate_latency = Histogram(
            "qj_generate_seconds",
            "Time to generate the N candidates",
            ["n"],
            buckets=LATENCY_BUCKETS,
            registry=r,
        )
        self.judge_latency = Histogram(
            "qj_judge_seconds",
            "Time for the judge to score the N candidates",
            ["judge_version", "n"],
            buckets=LATENCY_BUCKETS,
            registry=r,
        )
        self.prompts = Counter(
            "qj_prompts",
            "Requests by predicted domain and language group",
            ["domain", "language_group"],
            registry=r,
        )
        self.best_score = Histogram(
            "qj_best_score",
            "Judge score of the chosen answer",
            ["judge_version"],
            buckets=(-8, -4, -2, -1, 0, 1, 2, 4, 8),
            registry=r,
        )
        self.judge_info = Gauge(
            "qj_judge_info",
            "The judge version currently serving (value 1)",
            ["judge_version"],
            registry=r,
        )

    def set_judge(self, version: str) -> None:
        self.judge_info.clear()
        self.judge_info.labels(judge_version=version).set(1)
