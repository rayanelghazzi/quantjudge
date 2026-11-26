"""The MLflow model registry: which judge is deployed, and every version's provenance.

Registered model `quantjudge-judge`. Each version points at one served precision of one training
run, with tags for its precision, the batches it trained on, and its reference accuracy. Aliases:
- `champion`: the version the serving VM runs;
- `previous`: the champion before it, for one-command rollback.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

CHAMPION, PREVIOUS = "champion", "previous"


@dataclass
class JudgeVersion:
    version: int
    run_id: str
    source: str
    precision: str
    reference_accuracy: float | None
    batches: list[int]
    tags: dict[str, str]

    @property
    def adapter_uri(self) -> str:
        return f"runs:/{self.run_id}/adapter"


class Registry:
    def __init__(self, tracking_uri: str, model_name: str, client: Any = None) -> None:
        import mlflow
        from mlflow import MlflowClient

        mlflow.set_tracking_uri(tracking_uri)
        self.mlflow = mlflow
        self.client = client or MlflowClient(tracking_uri)
        self.name = model_name

    def _ensure_model(self) -> None:
        from mlflow.exceptions import MlflowException

        try:
            self.client.get_registered_model(self.name)
        except MlflowException:
            self.client.create_registered_model(self.name)

    def _version(self, mv: Any) -> JudgeVersion:
        tags = dict(mv.tags or {})
        ref = tags.get("reference_accuracy")
        return JudgeVersion(
            version=int(mv.version),
            run_id=mv.run_id,
            source=mv.source,
            precision=tags.get("precision", "fp16"),
            reference_accuracy=float(ref) if ref not in (None, "") else None,
            batches=json.loads(tags.get("batches", "[]")),
            tags=tags,
        )

    def get(self, alias: str) -> JudgeVersion | None:
        from mlflow.exceptions import MlflowException

        try:
            return self._version(self.client.get_model_version_by_alias(self.name, alias))
        except MlflowException:
            return None

    def champion(self) -> JudgeVersion | None:
        return self.get(CHAMPION)

    def register(
        self,
        run_id: str,
        artifact_path: str,
        *,
        precision: str,
        reference_accuracy: float,
        batches: list[int],
        extra_tags: dict[str, str] | None = None,
    ) -> JudgeVersion:
        self._ensure_model()
        run = self.client.get_run(run_id)
        tags = {
            "precision": precision,
            "reference_accuracy": f"{reference_accuracy:.6f}",
            "batches": json.dumps(batches),
            **(extra_tags or {}),
        }
        mv = self.client.create_model_version(
            self.name, f"{run.info.artifact_uri}/{artifact_path}", run_id=run_id, tags=tags
        )
        return self._version(mv)

    def promote(self, version: int) -> None:
        """Make `version` the champion; the old champion becomes `previous`."""
        current = self.champion()
        if current is not None and current.version != version:
            self.client.set_registered_model_alias(self.name, PREVIOUS, current.version)
        self.client.set_registered_model_alias(self.name, CHAMPION, version)

    def rollback(self) -> JudgeVersion:
        """Swap champion and previous."""
        previous, current = self.get(PREVIOUS), self.champion()
        if previous is None:
            raise RuntimeError("no previous version to roll back to")
        self.client.set_registered_model_alias(self.name, CHAMPION, previous.version)
        if current is not None:
            self.client.set_registered_model_alias(self.name, PREVIOUS, current.version)
        return previous

    def download(self, uri: str, dest: Path) -> Path:
        dest.mkdir(parents=True, exist_ok=True)
        return Path(self.mlflow.artifacts.download_artifacts(artifact_uri=uri, dst_path=str(dest)))
