#!/usr/bin/env bash
# Start (or resume) the replay loop on the serving VM. It resumes from
# /work/controller-state.json; pass --reset to start again from batch 2 with the batch-1 judge.
set -euo pipefail
ZONE="${ZONE:-us-central1-c}"   # GPU VMs; L4s were sold out in -a
RESET=""
[[ "${1:-}" == "--reset" ]] && RESET="sudo rm -f /work/controller-state.json && "

gcloud compute instances start qj-serve --zone "$ZONE" >/dev/null 2>&1 || true
gcloud compute ssh qj-serve --zone "$ZONE" --tunnel-through-iap --command \
  "${RESET}cd /opt/quantjudge/deploy && sudo docker compose --profile replay up -d controller \
   && sudo docker compose logs --tail 20 controller"
echo "follow it: gcloud compute ssh qj-serve --zone $ZONE --tunnel-through-iap --command \
'cd /opt/quantjudge/deploy && sudo docker compose logs -f controller'"
