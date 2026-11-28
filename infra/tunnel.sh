#!/usr/bin/env bash
# Open the dashboards from the Mac through Google's IAP tunnel (nothing is exposed publicly).
#
#   infra/tunnel.sh serve    Grafana http://localhost:3000, API http://localhost:8080,
#                            Prometheus http://localhost:9090
#   infra/tunnel.sh mlflow   MLflow http://localhost:5000
set -euo pipefail
GPU_ZONE="${GPU_ZONE:-$(gcloud storage cat gs://quantjudge-555719984034/config/qj-serve-zone 2>/dev/null || echo us-central1-c)}"
MLFLOW_ZONE="${MLFLOW_ZONE:-us-central1-a}"
case "${1:-serve}" in
  serve)
    exec gcloud compute ssh qj-serve --zone "$GPU_ZONE" --tunnel-through-iap -- -N \
      -L 3000:127.0.0.1:3000 -L 8080:127.0.0.1:8080 -L 9090:127.0.0.1:9090 ;;
  mlflow)
    exec gcloud compute ssh qj-mlflow --zone "$MLFLOW_ZONE" --tunnel-through-iap -- -N \
      -L 5000:127.0.0.1:5000 ;;
  *) echo "usage: tunnel.sh [serve|mlflow]" >&2; exit 2 ;;
esac
