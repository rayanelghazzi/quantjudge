"""Small JSON results that jobs leave in the bucket, for GitHub Actions and the controller.

`results/<job>.json`, e.g. `results/cycle-3.json`. Works with `gs://` and local paths.
"""

from __future__ import annotations

import json
import time
from typing import Any


def _uri(base: str, name: str) -> str:
    return f"{base.rstrip('/')}/results/{name}.json"


def write(base: str, name: str, payload: dict[str, Any]) -> str:
    import fsspec

    uri = _uri(base, name)
    body = {"written_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **payload}
    with fsspec.open(uri, "w") as f:
        json.dump(body, f, indent=2, default=str)
    return uri


def read(base: str, name: str) -> dict[str, Any] | None:
    import fsspec

    uri = _uri(base, name)
    fs, path = fsspec.core.url_to_fs(uri)
    if not fs.exists(path):
        return None
    with fsspec.open(uri) as f:
        return json.load(f)
