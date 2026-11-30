#!/usr/bin/env bash
# Start (or resume) the replay loop on the serving VM. It resumes from
# /work/controller-state.json; pass --reset to start again from batch 2 with the batch-1 judge.
# --end-batch k stops after batch k (default 8). It also marks the replay active (and its last
# batch), so the VM resumes it after the retrain workflow restarts it.
set -euo pipefail
ZONE="${ZONE:-$(gcloud storage cat gs://quantjudge-555719984034/config/qj-serve-zone 2>/dev/null || echo us-central1-c)}"
RESET="" END_BATCH=8
while [[ $# -gt 0 ]]; do
  case "$1" in
    --reset) RESET="sudo rm -f /work/controller-state.json && "; shift ;;
    --end-batch) END_BATCH="$2"; shift 2 ;;
    *) echo "usage: start_replay.sh [--reset] [--end-batch k]" >&2; exit 2 ;;
  esac
done

gcloud compute instances start qj-serve --zone "$ZONE" >/dev/null 2>&1 || true
gcloud compute ssh qj-serve --zone "$ZONE" --tunnel-through-iap --command \
  "${RESET}echo ${END_BATCH} | sudo tee /work/replay-active >/dev/null && cd /opt/quantjudge/deploy \
   && sudo END_BATCH=${END_BATCH} docker compose --profile replay up -d controller \
   && sudo docker compose logs --tail 20 controller"
echo "follow it: gcloud compute ssh qj-serve --zone $ZONE --tunnel-through-iap --command \
'cd /opt/quantjudge/deploy && sudo docker compose logs -f controller'"
