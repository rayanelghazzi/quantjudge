"""`qj`: one entry point for every quantjudge command. Later phases add their commands here."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer

from quantjudge import __version__
from quantjudge.config import params, settings

app = typer.Typer(no_args_is_help=True, help="quantjudge command line.")
data_app = typer.Typer(no_args_is_help=True, help="Data stages, run by DVC (dvc.yaml).")
app.add_typer(data_app, name="data")
job_app = typer.Typer(no_args_is_help=True, help="GPU jobs, run on the pipeline VM.")
app.add_typer(job_app, name="job")
model_app = typer.Typer(no_args_is_help=True, help="The model registry: champion and rollback.")
app.add_typer(model_app, name="model")
serve_app = typer.Typer(no_args_is_help=True, help="Services on the serving VM.")
app.add_typer(serve_app, name="serve")
report_app = typer.Typer(no_args_is_help=True, help="Tables for reports/, from the jobs' results.")
app.add_typer(report_app, name="report")


@serve_app.command("controller")
def serve_controller(
    state: Annotated[Path, typer.Option(help="State file; the loop resumes from it")] = Path(
        "/work/controller-state.json"
    ),
    end_batch: Annotated[int, typer.Option(help="Last batch to replay")] = 8,
) -> None:
    """Run the replay loop: traffic, drift, accuracy checks, retrains, judge swaps."""
    from quantjudge.controller.main import main

    main(state, end_batch)


@serve_app.command("cost")
def serve_cost(
    url: Annotated[str, typer.Option(help="The best-of-N API")] = "http://localhost:8080",
    prompts: Annotated[Path, typer.Option(help="Prompts (Parquet with a `prompt` column)")] = Path(
        "data/splits/bestofn_prompts.parquet"
    ),
    requests: Annotated[int, typer.Option(help="Requests per N and concurrency")] = 100,
    usd_per_hour: Annotated[
        float, typer.Option(help="Hourly price of the serving VM (on-demand)")
    ] = 0.0,
    bucket: Annotated[str | None, typer.Option(help="Where results/bestofn-cost.json goes")] = None,
) -> None:
    """Table 3's cost columns: latency and GPU cost per request for N = 1, 2, 4, 8."""
    import pandas as pd

    from quantjudge.loadgen.cost import measure_cost
    from quantjudge.runtime import results

    if usd_per_hour <= 0:
        raise typer.BadParameter("give --usd-per-hour (the serving VM's on-demand price)")
    report = measure_cost(
        pd.read_parquet(prompts), url, requests=requests, usd_per_hour=usd_per_hour
    )
    typer.echo(results.write(bucket or settings().bucket, "bestofn-cost", report))
    typer.echo(json.dumps(report["by_n"], indent=2))


@serve_app.command("judge")
def serve_judge(
    source: Annotated[str, typer.Argument(help="Model URI, e.g. runs:/<run id>/model")],
    label: Annotated[str, typer.Option(help="Version label the API reports, e.g. 1-int8")],
    api: Annotated[str, typer.Option(help="The best-of-N API")] = "http://127.0.0.1:8080",
    models_dir: Annotated[Path, typer.Option()] = Path("/work/models"),
) -> None:
    """Swap the served judge to a given model (blue/green), outside the replay loop.

    For the phase 6 swap test and manual deploys; the controller does the same from the registry.
    """
    from types import SimpleNamespace

    from quantjudge.controller.main import judge_for
    from quantjudge.controller.swap import JudgeSwapper
    from quantjudge.runtime.registry import Registry
    from quantjudge.runtime.vllm_docker import DockerVLLM

    p, s = params(), settings()
    manager = DockerVLLM()
    swapper = JudgeSwapper(
        manager,
        Registry(s.mlflow_tracking_uri, s.registered_model),
        judge_for,
        api_url=api,
        models_dir=models_dir,
        image=p["serve"]["vllm_image"],
        max_model_len=p["serve"]["judge_max_model_len"],
    )
    running = [c for c in ("blue", "green") if manager.is_running(f"qj-judge-{c}")]
    swapper.color = running[0] if running else None
    url, model_dir = swapper.deploy(SimpleNamespace(version=label, source=source))
    typer.echo(f"serving v{label} from {model_dir} at {url} ({swapper.color})")


@serve_app.command("api")
def serve_api(
    host: Annotated[str, typer.Option()] = "0.0.0.0",
    port: Annotated[int, typer.Option()] = 8080,
) -> None:
    """Run the best-of-N API (configured by environment variables; see serve/main.py)."""
    import uvicorn

    from quantjudge.serve.main import build_app

    uvicorn.run(build_app(), host=host, port=port, log_level="info")


def _print_summary(report: dict) -> None:
    keys = ("status", "chosen", "version", "reference_accuracy", "run_id")
    typer.echo(json.dumps({k: report[k] for k in keys if k in report}, indent=2, default=str))


@job_app.command("cycle")
def job_cycle(
    batch: Annotated[int, typer.Option(help="The batch that just arrived")],
    max_train_pairs: Annotated[
        int | None,
        typer.Option(help="Forced gate test: train from scratch on this many pairs; never deploys"),
    ] = None,
) -> None:
    """Retrain after a batch, gate the result, deploy it if it passes."""
    from quantjudge.pipeline import jobs

    _print_summary(jobs.cycle(batch, max_train_pairs))


@job_app.command("offline")
def job_offline() -> None:
    """Train the offline judge on the whole replay pool; evaluate for tables 1 and 2."""
    from quantjudge.pipeline import jobs

    _print_summary(jobs.offline())


@job_app.command("bestofn")
def job_bestofn() -> None:
    """Phase 9: best-of-N quality for N = 1, 2, 4, 8 with the offline judge (table 3)."""
    from quantjudge.pipeline import jobs

    report = jobs.bestofn()
    typer.echo(json.dumps({"prompts": report["prompts"], "run_id": report.get("run_id")}))


@job_app.command("feasibility")
def job_feasibility() -> None:
    """Phase 3 go/no-go checks A, B and C."""
    from quantjudge.pipeline import jobs

    report = jobs.feasibility()
    typer.echo(json.dumps({k: report[k].get("passed") for k in ("A", "C")}, indent=2))


@report_app.command("tables")
def report_tables(
    source: Annotated[
        str | None, typer.Option(help="Results base (bucket or folder); default: the bucket")
    ] = None,
    out: Annotated[Path, typer.Option(help="Markdown file to write")] = Path("reports/tables.md"),
    commit: Annotated[
        str | None, typer.Option(help="Commit the job's image was built from; default: HEAD")
    ] = None,
) -> None:
    """Write tables 1 and 2 from results/offline.json, with the commit and MLflow run ID."""
    import subprocess

    from quantjudge.report.tables import offline_tables
    from quantjudge.runtime import results

    report = results.read(source or settings().bucket, "offline")
    if report is None or "table1" not in report:
        raise typer.BadParameter("no finished results/offline.json")
    commit = (
        commit
        or subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True
        ).stdout.strip()
    )
    text = offline_tables(report, commit=commit, run_id=report.get("run_id"))
    bon = results.read(source or settings().bucket, "bestofn")
    if bon and "tables" in bon:
        from quantjudge.report.tables import bestofn_figure, bestofn_table

        cost = results.read(source or settings().bucket, "bestofn-cost")
        text += "\n" + bestofn_table(bon, cost=cost)
        text += "\n![Best-of-N quality by N](figures/bon.png)\n"
        (out.parent / "figures").mkdir(parents=True, exist_ok=True)
        bestofn_figure(bon, str(out.parent / "figures" / "bon.png"))
    out.write_text(text)
    typer.echo(f"wrote {out}")


def _replay_state(source: str | None, state: Path | None) -> dict:
    from quantjudge.runtime import results

    if state is not None:
        return json.loads(state.read_text())
    found = results.read(source or settings().bucket, "replay-state")
    if found is None:
        raise typer.BadParameter("no results/replay-state.json; give --state")
    return found


@report_app.command("replay")
def report_replay(
    source: Annotated[
        str | None, typer.Option(help="Results base (bucket or folder); default: the bucket")
    ] = None,
    state: Annotated[
        Path | None,
        typer.Option(help="Controller state file; default: results/replay-state.json"),
    ] = None,
    out: Annotated[Path, typer.Option(help="Markdown file to write")] = Path("reports/replay.md"),
) -> None:
    """Phase 10's record: replay.md, replay.json and figures/replay.png from the event log."""
    import subprocess

    from quantjudge.report import replay
    from quantjudge.runtime import results

    st = _replay_state(source, state)
    events = st["events"]
    batches = sorted({e["batch"] for e in events if e["type"] == "retrain_requested"})
    base = source or settings().bucket
    cycles = {k: c for k in batches if (c := results.read(base, f"cycle-{k}"))}
    rows = replay.batch_rows(events, cycles)
    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    (out.parent / "figures").mkdir(parents=True, exist_ok=True)
    replay.replay_figure(rows, str(out.parent / "figures" / "replay.png"))
    out.write_text(replay.replay_markdown(rows, events, commit=commit, figure="figures/replay.png"))
    record = {"summary": replay.summary(rows, events), "batches": rows, "events": events}
    out.with_suffix(".json").write_text(json.dumps(record, indent=2, default=str))
    typer.echo(f"wrote {out}, {out.with_suffix('.json')} and figures/replay.png")


@report_app.command("demo-state")
def report_demo_state(
    out: Annotated[Path, typer.Option(help="State file to write")],
    batch: Annotated[
        int | None, typer.Option(help="Batch to run live; default: the first that retrained")
    ] = None,
    source: Annotated[str | None, typer.Option()] = None,
    state: Annotated[Path | None, typer.Option(help="Default: results/replay-state.json")] = None,
) -> None:
    """The controller state just before one batch of the finished replay (the one-cycle demo).

    Prints `<batch> <judge version>`: the demo makes that version the champion again.
    """
    from quantjudge.report import replay

    st = _replay_state(source, state)
    if batch is None:
        retrained = replay.retrained_batches(st)
        if not retrained:
            raise typer.BadParameter("no batch retrained in this replay; give --batch")
        batch = retrained[0]
    demo = replay.demo_state(st, batch)
    out.write_text(json.dumps(demo, indent=2))
    typer.echo(f"{batch} {demo['served_version']}")


@data_app.command("pull")
def data_pull(
    target: Annotated[list[str] | None, typer.Option(help="DVC stage to fetch; repeatable")] = None,
) -> None:
    """Fetch data stage outputs from the bucket (works without a git checkout)."""
    from quantjudge.pipeline import jobs

    jobs.pull_data(tuple(target) if target else ("split", "batches"))


def _registry():
    from quantjudge.runtime.registry import Registry

    s = settings()
    return Registry(s.mlflow_tracking_uri, s.registered_model)


@model_app.command("champion")
def model_champion() -> None:
    """Show the deployed judge and the one before it."""
    reg = _registry()
    for alias in ("champion", "previous"):
        v = reg.get(alias)
        if v is None:
            typer.echo(f"{alias:9s} none")
            continue
        typer.echo(
            f"{alias:9s} v{v.version} ({v.precision}, batches {v.batches}, "
            f"reference {v.reference_accuracy})"
        )


@model_app.command("promote")
def model_promote(version: Annotated[int, typer.Argument(help="Registered version")]) -> None:
    """Make a version the champion (the current one becomes `previous`); for the demo."""
    _registry().promote(version)
    typer.echo(f"champion is now v{version}")


@model_app.command("rollback")
def model_rollback() -> None:
    """Make the previous judge the champion again; the controller swaps it in before its next
    batch."""
    v = _registry().rollback()
    typer.echo(f"champion is now v{v.version} ({v.precision})")


@data_app.command("download")
def data_download() -> None:
    """Download HelpSteer3 `preference` at the pinned revision."""
    from quantjudge.data import download

    download.run()


@data_app.command("transform")
def data_transform() -> None:
    """Rows to deduplicated preference pairs with metadata and token lengths."""
    from quantjudge.data import transform

    transform.run()


@data_app.command("eda")
def data_eda() -> None:
    """Data checks; writes reports/eda.md."""
    from quantjudge.data import eda

    eda.run()


@data_app.command("split")
def data_split() -> None:
    """Length cut, evaluation set, final test set, best-of-N prompts, replay pool."""
    from quantjudge.data import split

    split.run()


@data_app.command("batches")
def data_batches() -> None:
    """Cut the replay pool into the drift batches."""
    from quantjudge.data import batches

    batches.run()


@data_app.command("domain-clf")
def data_domain_clf() -> None:
    """Train and evaluate the prompt language and domain classifier."""
    from quantjudge.data import domain_clf

    domain_clf.run()


@app.command()
def demo(
    api: Annotated[str, typer.Option(help="The best-of-N API, through the tunnel")] = (
        "http://127.0.0.1:8080"
    ),
    port: Annotated[int, typer.Option(help="Local port for the demo page")] = 8765,
    tunnel: Annotated[bool, typer.Option(help="Open the IAP tunnel if the API is not up")] = True,
    browser: Annotated[bool, typer.Option(help="Open the page in the browser")] = True,
    background: Annotated[
        bool, typer.Option(help="Send a small request every 10 s, so Grafana has live lines")
    ] = True,
    background_hours: Annotated[float, typer.Option(help="Stop the background traffic after")] = 3,
) -> None:
    """Live demo: one best-of-N request, every candidate and its score, on a local page."""
    import threading
    import time
    import webbrowser

    from quantjudge.demo import server

    procs: list = []
    if not server.api_up(api):
        if not tunnel:
            raise typer.Exit(f"API not reachable at {api}")
        typer.echo("Opening the IAP tunnel to qj-serve…")
        procs.append(server.open_tunnel())
    httpd = server.serve(api, port)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{port}"
    typer.echo(f"Demo page: {url}  (Ctrl+C to stop)")
    if browser:
        webbrowser.open(url)
    stop = threading.Event()
    if background:
        threading.Thread(
            target=server.background_traffic,
            args=(api, stop),
            kwargs={"duration_s": background_hours * 3600},
            daemon=True,
        ).start()
        typer.echo(f"Background traffic: one request every 10 s for {background_hours:g} h")
    typer.echo("Grafana: http://127.0.0.1:3000/d/qj-service")
    try:
        # IAP tunnels drop now and then; reopen ours whenever it has exited and the API is gone.
        while True:
            time.sleep(10)
            if procs and procs[-1].poll() is not None and not server.api_up(api):
                typer.echo("The tunnel closed; reopening it…")
                try:
                    procs.append(server.open_tunnel())
                except Exception as exc:  # a gcloud or network blip must not end the demo
                    typer.echo(f"  {exc}; retrying in 10 s")
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        httpd.shutdown()
        httpd.server_close()
        for p in procs:
            p.terminate()


@app.command()
def version() -> None:
    """Print the package version."""
    typer.echo(__version__)


@app.command()
def info() -> None:
    """Print the settings and models in use."""
    typer.echo(settings().model_dump_json(indent=2))
    typer.echo(json.dumps(params()["models"], indent=2))


@app.command()
def render(
    conversation_file: Annotated[
        Path, typer.Argument(help="JSON list of {role, content} messages")
    ],
    answer: Annotated[str, typer.Argument(help="The assistant answer to append")],
    tokenizer: Annotated[
        str | None, typer.Option(help="Tokenizer to use; defaults to the judge base")
    ] = None,
) -> None:
    """Show exactly what the judge reads for one conversation and answer."""
    from transformers import AutoTokenizer

    from quantjudge.formatting import render as render_text

    conversation = json.loads(conversation_file.read_text())
    tok = AutoTokenizer.from_pretrained(tokenizer or params()["models"]["judge_base"])
    typer.echo(render_text(conversation, answer, tok))


if __name__ == "__main__":
    app()
