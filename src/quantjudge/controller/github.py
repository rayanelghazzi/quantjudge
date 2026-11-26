"""Start the retrain workflow in GitHub Actions.

The token (fine-grained, this repository only, Contents: write) is read from Secret Manager with
the serving VM's own Google credentials, kept in memory, and never logged.
"""

from __future__ import annotations

import base64

import httpx


def read_secret(project: str, name: str) -> str:
    import google.auth
    from google.auth.transport.requests import AuthorizedSession

    credentials, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
    session = AuthorizedSession(credentials)
    resp = session.get(
        f"https://secretmanager.googleapis.com/v1/projects/{project}/secrets/{name}"
        "/versions/latest:access",
        timeout=30,
    )
    resp.raise_for_status()
    return base64.b64decode(resp.json()["payload"]["data"]).decode().strip()


def dispatch_retrain(repo: str, token: str, batch: int, client: httpx.Client | None = None) -> None:
    client = client or httpx.Client(timeout=30)
    resp = client.post(
        f"https://api.github.com/repos/{repo}/dispatches",
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        },
        json={"event_type": "retrain", "client_payload": {"batch": batch}},
    )
    if resp.status_code != 204:
        raise RuntimeError(f"GitHub dispatch failed: HTTP {resp.status_code}")
