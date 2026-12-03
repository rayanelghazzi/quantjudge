# Cost log

Budget: $100 without asking the owner. Rates are on-demand estimates for us-central1.

| Resource | Started | Stopped | Hours | Est. cost | Notes |
| --- | --- | --- | --- | --- | --- |
| `qj-mlflow` (e2-micro, always on) | 2026-11-25 | running | | $0 (free tier) | MLflow server |
| Bucket `quantjudge-555719984034` | 2026-11-25 | | | < $1 | DVC, MLflow artifacts, results |

**Running total:** see the wrap-up below (billing console).

## Wrap-up (2026-12-02)

**Total spend: $241.45 of usage, all covered by credits ($0.00 paid).** From Billing → Reports
(read by the owner on 2026-12-02; the console can lag by up to a day):

| Product (console name) | Education account, Nov 25 – Dec 1 | Trial account, Dec 1 – 2 | Total |
| --- | ---: | ---: | ---: |
| Persistent Disk | $33.56 | $185.14 | $218.70 |
| Compute Engine | $16.06 | $5.32 | $21.38 |
| Artifact Registry | $0.38 | $0.47 | $0.85 |
| Network Analyzer, Network Topology, Performance Dashboards | $0.44 | $0.08 | $0.52 |
| Cloud Interconnect | $0.00 | $0.00 | $0.00 |
| **Usage** | **$50.44** | **$191.01** | **$241.45** |
| Credits | −$50.44 | −$191.01 | −$241.45 |
| **Paid** | **$0.00** | **$0.00** | **$0.00** |

The education account ("Billing Account for Education") held a $50 credit, which ran out on
2026-12-01 and closed the account. The project then moved to the owner's other account, which had
the $300 free-trial credit (upgraded to paid the same day, because free-trial accounts get no
GPUs). Persistent Disk is 91% of the total; the console's product grouping can't be split further
without a billing export, which isn't set up. The deck's backup cost slide charts this table.

**Held for the live demo (from 2026-12-02 19:15 UTC):** `qj-serve` is running with judge v2 and a
keep-alive request every 40 minutes (`infra/hold_serve.sh`), at about $0.71 an hour, until
2026-12-03 06:00 UTC (1 AM Eastern, after the talk) unless ended earlier with `infra/hold_serve.sh off --stop`.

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

**Shut down (2026-12-03), after the talk.** The owner asked for nothing to keep billing. The
`quantjudge` GCP project was shut down with `gcloud projects delete quantjudge`, which removes
every resource above (VMs, disks, snapshots, Artifact Registry, bucket, secrets, Workload
Identity) and stops all charges. Google keeps the project restorable for 30 days
(`gcloud projects undelete quantjudge`, until about 2027-01-02); after that it is gone for good.
No local copy of the bucket was taken. GitHub Actions jobs that use Google Cloud will fail from now on.
