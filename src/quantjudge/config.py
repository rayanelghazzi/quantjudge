"""Settings from the environment, and decision parameters from params.yaml."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel

# The checkout (an editable install), or QJ_ROOT where an image copies params.yaml and data/ but
# installs the package into site-packages (the serving image).
REPO_ROOT = Path(os.environ.get("QJ_ROOT") or Path(__file__).resolve().parents[2])
DOMAINS = ("general", "stem", "code", "multilingual")


class Settings(BaseModel):
    """Where things live. Non-secret; overridable with environment variables or `.env`."""

    gcp_project: str = "quantjudge"
    gcp_region: str = "us-central1"
    gcp_zone: str = "us-central1-c"
    bucket: str = "gs://quantjudge-555719984034"
    mlflow_tracking_uri: str = "http://localhost:5000"
    image_repo: str = "us-central1-docker.pkg.dev/quantjudge/quantjudge"
    registered_model: str = "quantjudge-judge"


@lru_cache
def settings() -> Settings:
    load_dotenv(REPO_ROOT / ".env")
    overrides = {
        field: os.environ[field.upper()]
        for field in Settings.model_fields
        if field.upper() in os.environ
    }
    return Settings(**overrides)


@lru_cache
def params(path: Path | None = None) -> dict[str, Any]:
    with open(path or REPO_ROOT / "params.yaml") as f:
        return yaml.safe_load(f)
