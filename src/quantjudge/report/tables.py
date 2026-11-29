"""Tables 1 and 2 (phase 5) from `results/offline.json`."""

from __future__ import annotations

from typing import Any

DOMAINS = ["all", "general", "stem", "code", "multilingual"]
DOMAIN_LABELS = {
    "all": "All",
    "general": "General",
    "stem": "STEM",
    "code": "Code",
    "multilingual": "Multilingual",
}
TABLE1_ROWS = [
    ("fp16", "Our judge (FP16)"),
    ("upper_bound", "Skywork-Reward-V2-Qwen3-1.7B (upper bound)"),
    ("length", "Pick the longer answer"),
    ("first", "Pick the first answer"),
    ("random", "Random"),
]
PRECISION_LABELS = {"fp16": "FP16", "int8": "INT8 W8A8", "int4": "INT4 W4A16"}


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def _cell(row: dict[str, Any], interval: bool) -> str:
    text = _pct(row["accuracy"])
    if interval:
        text += f" ({_pct(row['low'])} to {_pct(row['high'])})"
    return text


def _by_domain(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {r["domain"]: r for r in rows}


def _accuracy_table(named_rows: list[tuple[str, list[dict[str, Any]]]]) -> list[str]:
    first = _by_domain(named_rows[0][1])
    head = ["Judge"] + [f"{DOMAIN_LABELS[d]} (n={first[d]['n']:,})" for d in DOMAINS]
    lines = ["| " + " | ".join(head) + " |", "|" + " --- |" * len(head)]
    for label, rows in named_rows:
        by = _by_domain(rows)
        cells = [_cell(by[d], interval=(d == "all")) for d in DOMAINS]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return lines


def offline_tables(report: dict[str, Any], *, commit: str, run_id: str | None) -> str:
    t1, t2 = report["table1"], report["table2"]
    tm = report["train_metrics"]
    out = [
        "# Tables 1 and 2: the offline judge",
        "",
        f"Final test set: {report['test_pairs']:,} pairs, never used for training or gating.",
        f"Generated from `results/offline.json` (written {report.get('written_at', '?')}),",
        f"commit `{commit}`, MLflow run `{run_id or 'not logged'}`.",
        "",
        f"The judge is Qwen3-1.7B with LoRA, trained on {tm.get('train_pairs', 0):,} replay-pool "
        f"pairs; early stopping on {tm.get('early_stop_pairs', 0):,} held-out pairs ended training "
        f"at step {tm.get('steps', '?')} (epoch {tm.get('epoch', 0):.2f}).",
        "",
        "## Table 1: accuracy on the final test set",
        "",
        "Accuracy is the share of pairs where the judge prefers the answer people preferred.",
        "Brackets give the 95% bootstrap interval.",
        "",
    ]
    out += _accuracy_table([(label, t1[key]) for key, label in TABLE1_ROWS if key in t1])
    out += [
        "",
        "Skywork's training data may overlap with HelpSteer3, so its row is a reference point, "
        "not a fair competitor.",
        "",
        "## Table 2: the effect of quantization",
        "",
    ]
    out += _accuracy_table([(PRECISION_LABELS[p], t2[p]["accuracy"]) for p in PRECISION_LABELS])
    out += [
        "",
        "| | Change vs FP16 (95% interval) | Pairs where the winner changes | Size on disk "
        "| p50 latency | p95 latency | Requests/s |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for p, label in PRECISION_LABELS.items():
        row = t2[p]
        v, lat = row.get("vs_fp16"), row["latency"]
        change = (
            f"{100 * v['diff']:+.1f} pts ({100 * v['low']:+.1f} to {100 * v['high']:+.1f})"
            if v
            else "—"
        )
        changed = str(v["disagreements"]) if v else "—"
        out.append(
            f"| {label} | {change} | {changed} | {row['size_gb']:.2f} GB | "
            f"{lat['p50_s']:.3f} s | {lat['p95_s']:.3f} s | {lat['requests_per_s']:.1f} |"
        )
    lat = t2["fp16"]["latency"]
    out += [
        "",
        f"Latency: {lat['requests']} requests, each scoring {lat['candidates']} candidate answers "
        f"to one prompt, sent {lat['concurrency']} at a time on one NVIDIA L4 with vLLM.",
        "GPU memory is not listed separately: vLLM reserves a fixed share of the GPU, and the "
        "weights take about the size on disk.",
        "",
    ]
    return "\n".join(out)
