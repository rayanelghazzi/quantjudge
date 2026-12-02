# Cost log

Budget: $100 without asking the owner. Rates are on-demand estimates for us-central1.

| Resource | Started | Stopped | Hours | Est. cost | Notes |
| --- | --- | --- | --- | --- | --- |
| `qj-mlflow` (e2-micro, always on) | 2026-11-25 | running | | $0 (free tier) | MLflow server |
| Bucket `quantjudge-555719984034` | 2026-11-25 | | | < $1 | DVC, MLflow artifacts, results |

**Running total:** see the wrap-up below (billing console).

## Wrap-up (2026-12-02)

**Total spend:** not available from the command line (no billing export is set up). Read it in
the Cloud console under Billing → Reports, for both billing accounts the project used: the
education account (closed 2026-12-01 when its credit ran out) and the account linked after it
(upgraded from a free trial on 2026-12-01, because free-trial accounts get no GPUs).

**State after the replay:** `qj-serve` (g2-standard-4) and `qj-pipeline` (g2-standard-8) are
stopped, so they cost nothing for compute; `qj-mlflow` (e2-micro, free tier) keeps running so
MLflow stays reachable through `infra/tunnel.sh mlflow`.

**What still costs money while idle** (rough on-demand estimates, per month):

| Resource | Size | Est. per month | Needed for |
| --- | --- | --- | --- |
| `qj-serve` boot disk (pd-balanced, `asia-northeast3-a`) | 150 GB | ~$18 | Restarting serving, Grafana history |
| `qj-pipeline` boot disk (pd-balanced, `asia-northeast3-a`) | 150 GB | ~$18 | Image and model caches only; rebuilt on demand |
| Snapshot `qj-serve-move-20261202-004018` | 47 GB stored | ~$2.50 | Latest copy of the serving disk |
| Snapshots `qj-serve-move-20261130-212121`, `qj-serve-move-20261201-071536`, `qj-pipeline-phase5` | 151 GB stored | ~$8 | Nothing: older copies |
| Artifact Registry `quantjudge` | ~29 GB | ~$3 | The serving and pipeline images |
| Bucket `quantjudge-555719984034` | 14 GiB | ~$0.30 | DVC data, MLflow artifacts, results |
| `qj-mlflow` (e2-micro + 20 GB pd-standard, `us-central1-a`) | | ~$0 (free tier) | MLflow server |

**Safe to delete now** (nothing depends on them): the three older snapshots, about $8 a month.
The owner chose to keep them for now (2026-12-02), so nothing has been deleted.
**After the course** (deleting these ends the project's ability to rerun): both GPU VMs and
their disks, the latest snapshot, the Artifact Registry images, `qj-mlflow`, and the bucket
(export anything you want to keep first; a copy of `results/` is in
`results/bucket-backup/final/`, which is not committed). Deleting the project itself removes
everything at once.
