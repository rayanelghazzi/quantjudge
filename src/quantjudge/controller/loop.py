"""The replay loop (PLAN.md sections 5 and 6; IMPLEMENTATION_PLAN.md phase 8).

For each batch k:
  1. replay a sample of batch k's prompts through the API (tag "bk");
  2. drift report: batch k's traffic against the serving judge's reference traffic, which looks
     like the judge's training data;
  3. accuracy check: the serving judge on batch k's labels, against its reference accuracy;
  4. retrain when the domain mix has moved far enough from the training mix (the trigger), or, as
     a safety net, when accuracy has dropped: start the retrain workflow and wait for
     `results/cycle-k.json`. Whether the new judge ships is the gate's decision, not ours;
  5. if a new champion appeared: swap it in and rebuild the reference traffic.

All state lives in a JSON file, so a restarted controller resumes where it stopped.

With one GPU (the project's quota), serving pauses during a retrain: the retrain workflow stops
this VM, runs the cycle on the pipeline VM, then starts this VM again. The retrain in progress is
saved in the state (`pending`), so the restarted controller waits for that cycle's result and
finishes the batch instead of replaying it.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from quantjudge.monitor.accuracy import accuracy_check
from quantjudge.monitor.drift import drift_report


@dataclass
class ControllerConfig:
    end_batch: int = 8
    traffic_per_batch: int = 1000
    reference_prompts: int = 500
    mix_shift_threshold: float = 0.30
    accuracy_threshold: float = 0.03
    latest_batches: int = 2
    older_sample_fraction: float = 0.30
    # Up to ~2 h waiting for an L4, the ~3 h cycle, and restarting this VM afterwards.
    retrain_timeout_s: float = 6 * 3600
    poll_s: float = 60


@dataclass
class ControllerDeps:
    registry: Any  # champion() -> JudgeVersion | None
    swapper: Any  # deploy(version) -> (url, model_dir)
    judge_for: Callable[[str, str], Any]
    replay: Callable[[pd.DataFrame, str, int], Any]  # (prompts, tag, limit) -> stats
    read_log: Callable[[str], pd.DataFrame]
    load_labels: Callable[[int], pd.DataFrame]
    load_prompts: Callable[[int], pd.DataFrame]
    dispatch: Callable[[int], None]
    read_result: Callable[[str], dict | None]
    log_batch: Callable[[int, dict], None] = lambda k, report: None
    on_event: Callable[[dict], None] = lambda event: None
    sleep: Callable[[float], None] = time.sleep
    now: Callable[[], float] = time.time


@dataclass
class State:
    next_batch: int = 2
    served_version: int | None = None
    reference_tag: str | None = None
    # A retrain that was requested and has not finished: {"batch", "requested_at", "dispatched",
    # "report"} (the batch's report so far; None for the first cycle).
    pending: dict[str, Any] | None = None
    events: list[dict[str, Any]] = field(default_factory=list)

    @classmethod
    def load(cls, path: Path) -> State:
        if path.exists():
            return cls(**json.loads(path.read_text()))
        return cls()

    def save(self, path: Path) -> None:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.__dict__, indent=2, default=float))
        tmp.replace(path)


class Controller:
    def __init__(self, deps: ControllerDeps, cfg: ControllerConfig, state_path: Path) -> None:
        self.deps, self.cfg, self.state_path = deps, cfg, Path(state_path)
        self.state = State.load(self.state_path)
        self.url: str | None = None
        self.model_dir: str | None = None

    # -- bookkeeping ------------------------------------------------------------------------------

    def _event(self, kind: str, **data: Any) -> None:
        event = {"time": self.deps.now(), "type": kind, **data}
        self.state.events.append(event)
        self.state.save(self.state_path)
        self.deps.on_event(event)

    # -- steps ------------------------------------------------------------------------------------

    def wait_for_cycle(self, batch: int, requested_at: float | None = None) -> dict:
        """The cycle's result, ignoring one written before this retrain was requested (an
        earlier manual run of the same batch leaves `results/cycle-k.json` behind)."""
        start = self.deps.now()
        deadline = start + self.cfg.retrain_timeout_s
        while self.deps.now() < deadline:
            result = self.deps.read_result(f"cycle-{batch}")
            if result is not None and _written_after(result, requested_at):
                return result
            self.deps.sleep(self.cfg.poll_s)
        raise TimeoutError(f"no result for cycle {batch} after {self.cfg.retrain_timeout_s:.0f}s")

    def retrain(self, batch: int, report: dict[str, Any] | None = None) -> dict:
        pending = self.state.pending
        if pending is None or pending["batch"] != batch:
            pending = {
                "batch": batch,
                "requested_at": self.deps.now(),
                "dispatched": False,
                "report": report,
            }
            self.state.pending = pending
            self._event("retrain_requested", batch=batch)
        if not pending["dispatched"]:
            # The workflow may stop this VM soon after; everything needed to resume is saved.
            self.deps.dispatch(batch)
            pending["dispatched"] = True
            self.state.save(self.state_path)
        result = self.wait_for_cycle(batch, pending["requested_at"])
        self.state.pending = None
        self._event(
            "retrain_finished",
            batch=batch,
            status=result.get("status"),
            chosen=result.get("chosen"),
            version=result.get("version"),
        )
        return result

    def build_reference(self, champion: Any) -> str:
        """Replay held-out prompts from the batches the champion trained on, weighted like its
        training data (the latest batches in full, a sample of older ones): traffic that looks like
        what it learned from, through exactly the same path as live traffic."""
        frames = []
        batches = sorted(champion.batches)
        latest = set(batches[-self.cfg.latest_batches :])
        for b in batches:
            labels = self.deps.load_labels(b)
            held_out = set(labels.loc[labels["role"] == "gate", "conv_id"])
            prompts = self.deps.load_prompts(b)
            prompts = prompts[prompts["conv_id"].isin(held_out)]
            if b not in latest:
                prompts = prompts.sample(frac=self.cfg.older_sample_fraction, random_state=b)
            frames.append(prompts)
        tag = f"ref-v{champion.version}"
        self.deps.replay(pd.concat(frames, ignore_index=True), tag, self.cfg.reference_prompts)
        self.state.reference_tag = tag
        self._event("reference_built", tag=tag, version=champion.version)
        return tag

    def sync_judge(self) -> Any:
        """Serve the registry's champion; on a change, swap it in and rebuild the reference."""
        champion = self.deps.registry.champion()
        if champion is None:
            raise RuntimeError("no champion registered; run the first cycle first")
        if self.state.served_version != champion.version or self.url is None:
            self.url, self.model_dir = self.deps.swapper.deploy(champion)
            changed = self.state.served_version != champion.version
            self.state.served_version = champion.version
            self._event("deployed", version=champion.version, precision=champion.precision)
            if changed or self.state.reference_tag != f"ref-v{champion.version}":
                self.build_reference(champion)
        return champion

    def run_batch(self, k: int) -> dict[str, Any]:
        champion = self.sync_judge()
        stats = self.deps.replay(self.deps.load_prompts(k), f"b{k}", self.cfg.traffic_per_batch)
        self._event("traffic", batch=k, **_stats_dict(stats))

        drift = drift_report(
            self.deps.read_log(self.state.reference_tag), self.deps.read_log(f"b{k}")
        )
        self._event(
            "drift",
            batch=k,
            mix_shift=drift["mix_shift"],
            mix_shift_threshold=self.cfg.mix_shift_threshold,
            drift_share=drift["drift_share"],
            embedding_auc=drift["embedding_auc"],
            drifted=[c for c, v in drift["columns"].items() if v["drifted"]],
        )

        judge = self.deps.judge_for(self.url, self.model_dir)
        check = accuracy_check(
            judge,
            self.deps.load_labels(k),
            champion.reference_accuracy,
            self.cfg.accuracy_threshold,
        )
        self._event(
            "accuracy",
            batch=k,
            accuracy=check["accuracy"],
            reference=check["reference_accuracy"],
            drop=check["drop"],
            retrain=check["retrain"],
            per_domain=check["per_domain"],
        )
        reasons = []
        if drift["mix_shift"] >= self.cfg.mix_shift_threshold:
            reasons.append("mix_shift")
        if check["retrain"]:
            reasons.append("accuracy_drop")
        report = {
            "batch": k,
            "champion": champion.version,
            "traffic": _stats_dict(stats),
            "drift": drift,
            "accuracy": check,
            "retrain_reasons": reasons,
        }
        self._event("decision", batch=k, retrain=bool(reasons), reasons=reasons)
        if reasons:
            return self.finish_retrain(k, report)
        self.deps.log_batch(k, report)
        return report

    def finish_retrain(self, k: int, report: dict[str, Any]) -> dict[str, Any]:
        report["retrain"] = self.retrain(k, report)
        self.sync_judge()
        self.deps.log_batch(k, report)
        return report

    def _skip_finished_batches(self) -> None:
        """Never replay a batch the event log shows as finished (its decision was "no retrain", or
        its retrain finished). Guards the resume paths: on 2026-12-01 a restarted controller
        finished batch 4's retrain, then replayed batch 4 and started a second retrain."""
        done = {
            e["batch"]
            for e in self.state.events
            if e.get("batch") is not None
            and (
                e["type"] == "retrain_finished"
                or (e["type"] == "decision" and not e.get("retrain"))
            )
        }
        start = self.state.next_batch
        while self.state.next_batch in done:
            self.state.next_batch += 1
        if self.state.next_batch != start:
            self._event("skipped_finished", batches=list(range(start, self.state.next_batch)))

    def run(self) -> list[dict[str, Any]]:
        reports = []
        pending = self.state.pending
        if pending is not None:  # restarted while a retrain was running (serving was paused)
            self._event("resumed", batch=pending["batch"])
            if pending["report"] is None:
                self.retrain(pending["batch"])
            else:
                reports.append(self.finish_retrain(pending["batch"], pending["report"]))
                self.state.next_batch = pending["batch"] + 1
                self.state.save(self.state_path)
        if self.deps.registry.champion() is None:
            self.retrain(1)
        self._skip_finished_batches()
        while self.state.next_batch <= self.cfg.end_batch:
            k = self.state.next_batch
            reports.append(self.run_batch(k))
            self.state.next_batch = k + 1
            self.state.save(self.state_path)
        self._event("replay_finished", batches=self.cfg.end_batch)
        return reports


def _written_after(result: dict, requested_at: float | None, slack_s: float = 120) -> bool:
    written = result.get("written_at")
    if requested_at is None or not written:
        return True
    when = datetime.fromisoformat(str(written).replace("Z", "+00:00")).timestamp()
    return when >= requested_at - slack_s


def _stats_dict(stats: Any) -> dict[str, Any]:
    return stats.as_dict() if hasattr(stats, "as_dict") else dict(stats)
