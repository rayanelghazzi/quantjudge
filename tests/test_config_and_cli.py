from typer.testing import CliRunner

from quantjudge import __version__
from quantjudge.cli import app
from quantjudge.config import DOMAINS, params, settings


def test_params_batches_are_consistent():
    p = params()
    sizes, mix = p["batches"]["sizes"], p["batches"]["mix"]
    assert len(sizes) == len(mix) == 8
    for shares in mix:
        assert len(shares) == len(DOMAINS)
        assert abs(sum(shares) - 1.0) < 1e-9


def test_settings_reads_environment(monkeypatch):
    settings.cache_clear()
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://example:5000")
    try:
        assert settings().mlflow_tracking_uri == "http://example:5000"
    finally:
        settings.cache_clear()


def test_cli_version():
    result = CliRunner().invoke(app, ["version"])
    assert result.exit_code == 0
    assert result.stdout.strip() == __version__
