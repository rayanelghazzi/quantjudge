#!/usr/bin/env bash
# Start (or resume) the replay loop on the serving VM. It resumes from
# /work/controller-state.json; pass --reset to start again from batch 2 with the batch-1 judge.
# It also marks the replay active, so the VM resumes it after the retrain workflow restarts it.
set -euo pipefail
ZONE="${ZONE:-$(gcloud storage cat gs://quantjudge-555719984034/config/qj-serve-zone 2>/dev/null || echo us-central1-c)}"
RESET=""
[[ "${1:-}" == "--reset" ]] && RESET="sudo rm -f /work/controller-state.json && "

gcloud compute instances start qj-serve --zone "$ZONE" >/dev/null 2>&1 || true
gcloud compute ssh qj-serve --zone "$ZONE" --tunnel-through-iap --command \
  "${RESET}sudo touch /work/replay-active && cd /opt/quantjudge/deploy \
   && sudo docker compose --profile replay up -d controller \
   && sudo docker compose logs --tail 20 controller"
echo "follow it: gcloud compute ssh qj-serve --zone $ZONE --tunnel-through-iap --command \
'cd /opt/quantjudge/deploy && sudo docker compose logs -f controller'"
