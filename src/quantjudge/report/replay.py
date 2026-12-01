"""The replay record (phase 10): `reports/replay.md`, `reports/replay.json` and the timeline figure.

Everything comes from the controller's event log (its state file, mirrored to
`results/replay-state.json` in the bucket) and the cycles' results (`results/cycle-k.json`), which
hold the gate's checks. `replay.json` keeps both, because a later run of a batch (the one-cycle
demo) overwrites that batch's cycle result.
"""

from __future__ import annotations

from typing import Any

DEFAULT_PRECISION = "?"
DASH = "\N{EN DASH}"  # an empty table cell


def _failed_checks(part: dict | None) -> list[str]:
    if not part:
        return []
    return [f"{c['name']}: {c['detail']}" for c in part.get("checks", []) if not c["passed"]]


def gate_summary(cycle: dict | None) -> dict[str, Any] | None:
    """What the gate decided for one cycle and why, in a few lines."""
    if not cycle:
        return None
    part1, part2 = cycle.get("part1"), cycle.get("part2")
    if part1 and not part1.get("passed"):
        failed, stage = _failed_checks(part1), "part 1 (new judge vs deployed)"
    elif part2 and not part2.get("passed"):
        failed, stage = _failed_checks(part2), "part 2 (precision)"
    else:
        failed, stage = [], None
    acc = cycle.get("accuracy", {})
    return {
        "status": cycle.get("status"),
        "chosen": cycle.get("chosen"),
        "version": cycle.get("version"),
        "run_id": cycle.get("run_id"),
        "batches": cycle.get("batches"),
        "failed_stage": stage,
        "failed_checks": failed,
        # Precisions that part 2 turned down, though part 1 passed (e.g. INT4 lost too much).
        "precision_checks_failed": _failed_checks(part2) if part2 and part2.get("passed") else [],
        "new_gate_accuracy": acc.get("fp16_gate_accuracy"),
        "champion_gate_accuracy": acc.get("champion_gate_accuracy"),
    }


def batch_rows(events: list[dict], cycles: dict[int, dict] | None = None) -> list[dict[str, Any]]:
    """One row per batch the controller finished (or is waiting on), in order."""
    cycles = cycles or {}
    served: dict[str, Any] = {"version": None, "precision": DEFAULT_PRECISION}
    rows: dict[int, dict[str, Any]] = {}
    for e in events:
        kind, k = e["type"], e.get("batch")
        if kind == "deployed":
            served = {"version": e["version"], "precision": e.get("precision", DEFAULT_PRECISION)}
            continue
        if k is None or kind in ("reference_built",):
            continue
        if k not in rows and kind == "traffic":
            rows[k] = {
                "batch": k,
                "served_version": served["version"],
                "served_precision": served["precision"],
                "started": e["time"],
            }
        row = rows.get(k)
        if row is None:  # e.g. the first cycle (batch 1), before any traffic
            continue
        row["ended"] = e["time"]
        if kind == "traffic":
            row["traffic"] = {x: e.get(x) for x in ("sent", "ok", "failed", "p50_s", "p95_s")}
        elif kind == "drift":
            row |= {
                "mix_shift": e["mix_shift"],
                "mix_shift_threshold": e.get("mix_shift_threshold"),
                "drift_share": e["drift_share"],
                "embedding_auc": e.get("embedding_auc"),
                "drifted": e.get("drifted", []),
            }
        elif kind == "accuracy":
            row |= {
                "accuracy": e["accuracy"],
                "reference_accuracy": e["reference"],
                "drop": e["drop"],
                "per_domain": e.get("per_domain", {}),
            }
        elif kind == "decision":
            row["retrain_reasons"] = e.get("reasons", [])
        elif kind == "retrain_requested":
            row["retrain_requested"] = e["time"]
        elif kind == "resumed":
            row["resumed"] = e["time"]
        elif kind == "retrain_finished":
            row["retrain"] = {
                "status": e.get("status"),
                "chosen": e.get("chosen"),
                "version": e.get("version"),
                "hours": (e["time"] - row.get("retrain_requested", e["time"])) / 3600,
            }
    for k, row in rows.items():
        if "retrain_requested" in row:
            row["gate"] = gate_summary(cycles.get(k))
    return [rows[k] for k in sorted(rows)]


def summary(rows: list[dict], events: list[dict]) -> dict[str, Any]:
    retrains = [r for r in rows if "retrain_requested" in r]
    finished = [r["retrain"] for r in retrains if "retrain" in r]
    deployed = [r for r in finished if r["status"] == "deployed"]
    versions = [e["version"] for e in events if e["type"] == "deployed"]
    times = [e["time"] for e in events]
    return {
        "batches": [r["batch"] for r in rows],
        "retrains": len(retrains),
        "deployed": len(deployed),
        "rejected": sum(r["status"] == "rejected" for r in finished),
        "unfinished": len(retrains) - len(finished),
        "first_version": versions[0] if versions else None,
        "last_version": versions[-1] if versions else None,
        "hours": (max(times) - min(times)) / 3600 if times else 0.0,
        "retrain_hours": sum(r["hours"] for r in finished),
        "finished": any(e["type"] == "replay_finished" for e in events),
        "requests": sum((r.get("traffic") or {}).get("sent") or 0 for r in rows),
        "failed_requests": sum((r.get("traffic") or {}).get("failed") or 0 for r in rows),
    }


def _pct(x: float | None) -> str:
    return DASH if x is None else f"{100 * x:.1f}%"


def _num(x: float | None, fmt: str = ".2f") -> str:
    return DASH if x is None else format(x, fmt)


def _reasons(r: dict) -> str:
    names = {"mix_shift": "mix shift", "accuracy_drop": "accuracy drop"}
    reasons = r.get("retrain_reasons")
    if reasons is None:
        return DASH
    return ", ".join(names.get(x, x) for x in reasons) or "no"


def _outcome(r: dict) -> str:
    if "retrain_requested" not in r:
        return ""
    t = r.get("retrain")
    if t is None:
        return "running"
    if t["status"] == "deployed":
        return f"deployed v{t['version']} ({t['chosen']})"
    return t["status"] or "?"


def replay_markdown(
    rows: list[dict], events: list[dict], *, commit: str = "", figure: str | None = None
) -> str:
    s = summary(rows, events)
    first, last = (s["batches"][0], s["batches"][-1]) if s["batches"] else (DASH, DASH)
    out = [
        f"# Replay: batches {first} to {last}",
        "",
        "Generated by `qj report replay` from the controller's event log and the cycles' gate "
        f"results{f' (commit `{commit}`)' if commit else ''}. Numbers here are the record; the "
        "discussion is written by hand below.",
        "",
        f"- **Batches:** {len(rows)}"
        + ("" if s["finished"] else " (the replay had not finished when this was generated)"),
        f"- **Retrains:** {s['retrains']}: {s['deployed']} deployed, {s['rejected']} rejected by "
        f"the gate" + (f", {s['unfinished']} still running" if s["unfinished"] else ""),
        f"- **Judge:** v{s['first_version']} at the start, v{s['last_version']} at the end",
        f"- **Traffic:** {s['requests']:,} best-of-4 requests, {s['failed_requests']} failed",
        f"- **Wall clock:** {s['hours']:.1f} h, of which {s['retrain_hours']:.1f} h waiting for "
        "retrains (serving is stopped during a retrain: the project has one GPU)",
        "",
        "| Batch | Judge | Mix shift | Drift share | Embedding AUC | Accuracy | Reference | "
        "Retrain | Outcome |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        out.append(
            f"| {r['batch']} | v{r['served_version']} ({r['served_precision']}) | "
            f"{_num(r.get('mix_shift'))} | {_pct(r.get('drift_share'))} | "
            f"{_num(r.get('embedding_auc'))} | {_pct(r.get('accuracy'))} | "
            f"{_pct(r.get('reference_accuracy'))} | {_reasons(r)} | {_outcome(r)} |"
        )
    threshold = next((r["mix_shift_threshold"] for r in rows if r.get("mix_shift_threshold")), None)
    out += [
        "",
        f"Mix shift: total variation distance between the batch's predicted domain mix and the "
        f"serving judge's reference traffic; a retrain starts at {_num(threshold)}. Drift share: "
        "share of the monitored features Evidently flags. Accuracy: the serving judge on the "
        "batch's labelled pairs; reference: its accuracy when it was deployed.",
        "",
    ]
    if figure:
        out += [f"![Replay timeline]({figure})", ""]
    out += ["## Batch by batch", ""]
    for r in rows:
        line = f"- **Batch {r['batch']}** (v{r['served_version']}):"
        if r.get("drifted"):
            line += f" drifted features: {', '.join(r['drifted'])}."
        if r.get("retrain_reasons"):
            line += f" Retrain on {_reasons(r)}."
            g = r.get("gate")
            if g and g["failed_checks"]:
                line += f" Gate {g['failed_stage']} failed: " + "; ".join(g["failed_checks"]) + "."
            if g and g["precision_checks_failed"]:
                line += " Precisions turned down: " + "; ".join(g["precision_checks_failed"]) + "."
            if r.get("retrain"):
                line += f" Outcome: {_outcome(r)}, after {r['retrain']['hours']:.1f} h."
            if g and g.get("run_id"):
                line += f" MLflow run `{g['run_id']}`."
        elif r.get("retrain_reasons") == []:
            line += " No retrain."
        out.append(line)
    out += ["", "## Discussion", "", "_To be written from the record above._", ""]
    return "\n".join(out)


def replay_figure(rows: list[dict], path: str) -> None:
    """Mix shift and accuracy per batch, with the threshold, the judge served and each retrain."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    rows = [r for r in rows if "mix_shift" in r and "accuracy" in r]
    ks = [r["batch"] for r in rows]
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(6.5, 4.8), dpi=150, sharex=True)
    top.plot(ks, [r["mix_shift"] for r in rows], "-o", color="#1a73e8", label="Mix shift")
    top.plot(ks, [r["drift_share"] for r in rows], ":s", color="#5f6368", label="Drift share")
    threshold = rows[0].get("mix_shift_threshold") if rows else None
    if threshold is not None:
        top.axhline(threshold, color="#d93025", ls="--", lw=1, label="Retrain threshold")
    top.set_ylabel("Shift from training mix")
    top.set_ylim(bottom=0)

    bottom.plot(ks, [r["accuracy"] for r in rows], "-o", color="#1a73e8", label="Accuracy")
    bottom.step(
        ks,
        [r["reference_accuracy"] for r in rows],
        where="mid",
        color="#9aa0a6",
        ls="--",
        label="Judge's reference accuracy",
    )
    bottom.set_ylabel("Accuracy on the batch")
    bottom.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    bottom.set_xlabel("Batch")
    bottom.set_xticks(ks)

    for r in rows:
        if "retrain_requested" not in r:
            continue
        t = r.get("retrain") or {}
        ok = t.get("status") == "deployed"
        color = "#188038" if ok else "#d93025"
        label = f"v{t['version']} {t.get('chosen', '')}" if ok else (t.get("status") or "running")
        for ax in (top, bottom):
            ax.axvline(r["batch"], color=color, alpha=0.25, lw=6)
        top.annotate(
            label,
            (r["batch"], 1.0),
            xycoords=("data", "axes fraction"),
            ha="center",
            va="bottom",
            fontsize=7,
            color=color,
        )
    for ax in (top, bottom):
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def demo_state(state: dict[str, Any], batch: int) -> dict[str, Any]:
    """The controller's state just before batch `batch`'s traffic, for the one-cycle demo."""
    events = state["events"]
    cut = next(
        (i for i, e in enumerate(events) if e["type"] == "traffic" and e.get("batch") == batch),
        None,
    )
    if cut is None:
        raise ValueError(f"batch {batch} never ran in this replay")
    before = events[:cut]
    deployed = [e for e in before if e["type"] == "deployed"]
    refs = [e for e in before if e["type"] == "reference_built"]
    if not deployed:
        raise ValueError(f"no judge was deployed before batch {batch}")
    return {
        "next_batch": batch,
        "served_version": deployed[-1]["version"],
        "reference_tag": refs[-1]["tag"] if refs else None,
        "pending": None,
        "events": before,
    }


def retrained_batches(state: dict[str, Any]) -> list[int]:
    return [e["batch"] for e in state["events"] if e["type"] == "retrain_requested"]
