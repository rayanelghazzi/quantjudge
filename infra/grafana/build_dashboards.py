"""Generate deploy/grafana/dashboards/*.json. Run: uv run python infra/grafana/build_dashboards.py"""

import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[2] / "deploy" / "grafana" / "dashboards"
DS = {"type": "prometheus", "uid": "prometheus"}


def panel(pid, title, kind, targets, x, y, w=12, h=8, unit=None, extra=None):
    p = {
        "id": pid,
        "title": title,
        "type": kind,
        "datasource": DS,
        "gridPos": {"x": x, "y": y, "w": w, "h": h},
        "targets": [{"datasource": DS, "refId": chr(65 + i), **t} for i, t in enumerate(targets)],
        "fieldConfig": {"defaults": {"unit": unit} if unit else {}, "overrides": []},
        "options": {},
    }
    if extra:
        p.update(extra)
    return p


def q(expr, legend="", instant=False):
    return {"expr": expr, "legendFormat": legend, "instant": instant, "range": not instant}


def dashboard(uid, title, panels, refresh="30s", time_from="now-6h"):
    return {
        "uid": uid,
        "title": title,
        "tags": ["quantjudge"],
        "schemaVersion": 39,
        "version": 1,
        "editable": False,
        "refresh": refresh,
        "time": {"from": time_from, "to": "now"},
        "panels": panels,
    }


service = dashboard(
    "qj-service",
    "quantjudge: service",
    [
        panel(
            1,
            "Requests per second, by judge version",
            "timeseries",
            [
                q(
                    'sum by (judge_version) (rate(qj_requests_total{status="ok"}[1m]))',
                    "{{judge_version}}",
                )
            ],
            0,
            0,
            unit="reqps",
        ),
        panel(
            2,
            "Errors per second",
            "timeseries",
            [q('sum(rate(qj_requests_total{status="error"}[5m]))', "errors")],
            12,
            0,
            unit="reqps",
        ),
        panel(
            3,
            "Request latency (end to end)",
            "timeseries",
            [
                q(
                    "histogram_quantile(0.5, sum by (le) (rate(qj_request_seconds_bucket[5m])))",
                    "p50",
                ),
                q(
                    "histogram_quantile(0.95, sum by (le) (rate(qj_request_seconds_bucket[5m])))",
                    "p95",
                ),
            ],
            0,
            8,
            unit="s",
        ),
        panel(
            4,
            "Judge scoring latency, by judge version (p95)",
            "timeseries",
            [
                q(
                    "histogram_quantile(0.95, sum by (le, judge_version) (rate(qj_judge_seconds_bucket[5m])))",
                    "{{judge_version}}",
                )
            ],
            12,
            8,
            unit="s",
        ),
        panel(
            5,
            "Candidate generation latency (p50, by N)",
            "timeseries",
            [
                q(
                    "histogram_quantile(0.5, sum by (le, n) (rate(qj_generate_seconds_bucket[5m])))",
                    "N={{n}}",
                )
            ],
            0,
            16,
            unit="s",
        ),
        panel(
            6,
            "GPU memory used",
            "timeseries",
            [
                q("nvidia_smi_memory_used_bytes", "used"),
                q("nvidia_smi_memory_total_bytes", "total"),
            ],
            12,
            16,
            unit="bytes",
        ),
        panel(
            7,
            "Judge being served",
            "stat",
            [q("qj_judge_info", "{{judge_version}}", instant=True)],
            0,
            24,
            w=6,
            h=4,
            extra={"options": {"textMode": "name", "reduceOptions": {"calcs": ["lastNotNull"]}}},
        ),
        panel(
            8,
            "Live traffic by predicted domain",
            "timeseries",
            [q("sum by (domain) (rate(qj_prompts_total[5m]))", "{{domain}}")],
            6,
            24,
            w=18,
            h=8,
            unit="reqps",
        ),
    ],
)

loop = dashboard(
    "qj-loop",
    "quantjudge: replay loop",
    [
        panel(1, "Batch", "stat", [q("qj_loop_batch", instant=True)], 0, 0, w=4, h=4),
        panel(
            2,
            "Judge version",
            "stat",
            [q("qj_loop_champion_version", instant=True)],
            4,
            0,
            w=4,
            h=4,
        ),
        panel(
            3,
            "Reference accuracy",
            "stat",
            [q("qj_loop_reference_accuracy", instant=True)],
            8,
            0,
            w=4,
            h=4,
            unit="percentunit",
        ),
        panel(
            4,
            "Retrain at mix shift",
            "stat",
            [q("qj_loop_mix_shift_threshold", instant=True)],
            12,
            0,
            w=4,
            h=4,
            unit="percentunit",
        ),
        panel(
            5,
            "Retrains",
            "stat",
            [q("sum by (status) (qj_loop_retrains_total)", "{{status}}", instant=True)],
            16,
            0,
            w=8,
            h=4,
        ),
        panel(
            10,
            "Domain-mix shift from the judge's training mix (retrain at the threshold)",
            "bargauge",
            [q("qj_loop_mix_shift", "batch {{batch}}", instant=True)],
            0,
            4,
            w=12,
            h=8,
            extra={
                "options": {
                    "orientation": "vertical",
                    "displayMode": "basic",
                    "reduceOptions": {"calcs": ["lastNotNull"]},
                },
                "fieldConfig": {
                    "defaults": {
                        "min": 0,
                        "max": 0.6,
                        "thresholds": {
                            "mode": "absolute",
                            "steps": [
                                {"color": "green", "value": None},
                                {"color": "red", "value": 0.30},
                            ],
                        },
                    },
                    "overrides": [],
                },
            },
        ),
        panel(
            6,
            "Serving judge's accuracy on each batch (safety net: retrain if it drops 3 points)",
            "bargauge",
            [q("qj_loop_batch_accuracy", "batch {{batch}}", instant=True)],
            12,
            4,
            w=12,
            h=8,
            unit="percentunit",
            extra={
                "options": {
                    "orientation": "vertical",
                    "displayMode": "basic",
                    "reduceOptions": {"calcs": ["lastNotNull"]},
                },
                "fieldConfig": {
                    "defaults": {
                        "unit": "percentunit",
                        "min": 0.5,
                        "max": 0.85,
                        "thresholds": {
                            "mode": "absolute",
                            "steps": [
                                {"color": "red", "value": None},
                                {"color": "green", "value": 0.68},
                            ],
                        },
                    },
                    "overrides": [],
                },
            },
        ),
        panel(
            7,
            "Drifted features (share), by batch",
            "bargauge",
            [q("qj_loop_drift_share", "batch {{batch}}", instant=True)],
            0,
            12,
            unit="percentunit",
            extra={
                "options": {"orientation": "vertical", "reduceOptions": {"calcs": ["lastNotNull"]}}
            },
        ),
        panel(
            8,
            "Embedding drift AUC, by batch (0.5 = same as reference)",
            "bargauge",
            [q("qj_loop_embedding_auc", "batch {{batch}}", instant=True)],
            12,
            12,
            extra={
                "options": {"orientation": "vertical", "reduceOptions": {"calcs": ["lastNotNull"]}}
            },
        ),
        panel(
            9,
            "Predicted domain mix of each batch's traffic",
            "barchart",
            [q("qj_loop_domain_share", "batch {{batch}} {{domain}}", instant=True)],
            0,
            20,
            w=24,
            h=9,
            unit="percentunit",
        ),
    ],
    refresh="15s",
    time_from="now-24h",
)

OUT.mkdir(parents=True, exist_ok=True)
for name, d in (("service", service), ("loop", loop)):
    (OUT / f"{name}.json").write_text(json.dumps(d, indent=2) + "\n")
    print("wrote", OUT / f"{name}.json")
