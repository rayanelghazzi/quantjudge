"""`qj`: one entry point for every quantjudge command. Later phases add their commands here."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer

from quantjudge import __version__
from quantjudge.config import params, settings

app = typer.Typer(no_args_is_help=True, help="quantjudge command line.")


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
