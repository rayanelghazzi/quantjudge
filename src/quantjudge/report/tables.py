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


def _score(x: dict[str, float]) -> str:
    return f"{x['mean']:+.2f}"


def bestofn_table(
    report: dict[str, Any],
    *,
    judge: str = "fp16",
    run_id: str | None = None,
    cost: dict[str, Any] | None = None,
) -> str:
    """Table 3: best-of-N quality by N for one version of the offline judge."""
    rows = report["tables"][judge]
    out = [
        "## Table 3: best-of-N with our judge",
        "",
        f"{report['prompts']} prompts, {report['candidates_per_prompt']} candidates each from "
        f"{report['chat_model']}; quality is the score {report['reference_judge']} gives the "
        "picked answer (higher is better; only differences mean anything). "
        f"MLflow run `{run_id or report.get('run_id') or 'not logged'}`.",
        "",
        "| N | Random pick | Our pick | Reference judge's pick | Our gain (95% interval) "
        "| Share of the possible gain |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        if r["domain"] != "all":
            continue
        share = r["share_of_upper_bound"]
        out.append(
            f"| {r['n']} | {_score(r['random'])} | {_score(r['ours'])} | {_score(r['reference'])} "
            f"| {r['gain']['mean']:+.2f} ({r['gain']['low']:+.2f} to {r['gain']['high']:+.2f}) "
            f"| {'—' if share is None else _pct(share)} |"
        )
    out += [
        "",
        "Our gain at N = 8 by domain, and with each version of the judge:",
        "",
        "| Judge | " + " | ".join(DOMAIN_LABELS[d] for d in DOMAINS) + " |",
        "|" + " --- |" * (len(DOMAINS) + 1),
    ]
    for p in [x for x in PRECISION_LABELS if x in report["tables"]]:
        by = {r["domain"]: r for r in report["tables"][p] if r["n"] == 8}
        cells = [f"{by[d]['gain']['mean']:+.2f}" if d in by else "—" for d in DOMAINS]
        out.append(f"| {PRECISION_LABELS[p]} | " + " | ".join(cells) + " |")
    if cost:
        out += [
            "",
            "| N | p50 latency | p95 latency | GPU-seconds per request | $ per 1,000 requests |",
            "| --- | --- | --- | --- | --- |",
        ]
        for n, c in sorted(cost["by_n"].items(), key=lambda kv: int(kv[0])):
            out.append(
                f"| {n} | {c['p50_s']:.2f} s | {c['p95_s']:.2f} s | {c['gpu_s']:.2f} "
                f"| ${c['usd_per_1000']:.3f} |"
            )
    out += [
        "",
        "The reference judge is a model too, so quality here means what a much larger judge "
        "prefers, not a human verdict.",
        "",
    ]
    return "\n".join(out)


def bestofn_figure(report: dict[str, Any], path: str, judge: str = "fp16") -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [r for r in report["tables"][judge] if r["domain"] == "all"]
    ns = [r["n"] for r in rows]
    fig, ax = plt.subplots(figsize=(5.5, 3.6), dpi=150)
    styles = [
        ("reference", "Reference judge's pick", "#9aa0a6", "--"),
        ("ours", "Our judge's pick", "#1a73e8", "-"),
        ("random", "Random pick", "#5f6368", ":"),
    ]
    for key, label, color, ls in styles:
        mean = [r[key]["mean"] for r in rows]
        ax.plot(ns, mean, ls, marker="o", color=color, label=label, linewidth=2)
        ax.fill_between(
            ns,
            [r[key]["low"] for r in rows],
            [r[key]["high"] for r in rows],
            color=color,
            alpha=0.15,
            linewidth=0,
        )
    ax.set_xscale("log", base=2)
    ax.set_xticks(ns, [str(n) for n in ns])
    ax.set_xlabel("N (candidates the judge picks from)")
    ax.set_ylabel("Reference score of the picked answer")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
