"""Append-only log of served requests: the drift monitor's view of production traffic.

One JSON line per request in `<dir>/<tag>.jsonl`. The load generator tags each request with its
batch (`b3`); the reference traffic after a deploy is tagged `ref-v<version>`.
"""

from __future__ import annotations

import json
import re
import threading
from pathlib import Path
from typing import Any

import pandas as pd

_SAFE = re.compile(r"[^A-Za-z0-9_.-]")


class RequestLog:
    def __init__(self, directory: Path) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def path(self, tag: str) -> Path:
        return self.directory / f"{_SAFE.sub('_', tag) or 'untagged'}.jsonl"

    def append(self, tag: str, record: dict[str, Any]) -> None:
        line = json.dumps(record, ensure_ascii=False, default=float)
        with self._lock, self.path(tag).open("a") as f:
            f.write(line + "\n")

    def read(self, tag: str) -> pd.DataFrame:
        path = self.path(tag)
        if not path.exists():
            return pd.DataFrame()
        return pd.read_json(path, lines=True)
