#!/usr/bin/env bash
# Run one GPU job on the qj-pipeline VM: write the job into the instance metadata, start the VM,
# and (with --wait) wait for it to stop and print the job's result.
#
#   infra/run_job.sh feasibility --wait
#   infra/run_job.sh cycle --args "--batch 3" --result cycle-3 --wait
#   infra/run_job.sh offline --image us-central1-docker.pkg.dev/quantjudge/quantjudge/pipeline:<sha>
#
# Used from the Mac and by the retrain workflow in GitHub Actions.
set -euo pipefail

PROJECT="${PROJECT:-quantjudge}"
ZONE="${ZONE:-us-central1-c}"   # GPU VMs; L4s were sold out in -a
VM="${VM:-qj-pipeline}"
BUCKET="${BUCKET:-gs://quantjudge-555719984034}"
IMAGE="us-central1-docker.pkg.dev/${PROJECT}/quantjudge/pipeline:latest"
ARGS="" RESULT="" WAIT=0 TIMEOUT=10800

JOB="${1:?usage: run_job.sh <cycle|offline|feasibility> [--args ...] [--result name] [--image ...] [--wait]}"
shift
while [[ $# -gt 0 ]]; do
  case "$1" in
    --args) ARGS="$2"; shift 2 ;;
    --result) RESULT="$2"; shift 2 ;;
    --image) IMAGE="$2"; shift 2 ;;
    --wait) WAIT=1; shift ;;
    --timeout) TIMEOUT="$2"; shift 2 ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
done
RESULT="${RESULT:-$JOB}"
JOB_ID="${RESULT}-$(date -u +%Y%m%dT%H%M%SZ)"
gc() { gcloud --project "$PROJECT" --quiet "$@"; }

state() { gc compute instances describe "$VM" --zone "$ZONE" --format='value(status)'; }
if [[ "$(state)" != "TERMINATED" ]]; then
  echo "$VM is $(state); another job may be running" >&2
  exit 1
fi

# Remove any stale result so waiting cannot pick up an old one.
gcloud storage rm "$BUCKET/results/$RESULT.json" --quiet >/dev/null 2>&1 || true
gc compute instances add-metadata "$VM" --zone "$ZONE" --metadata \
  "qj-job=$JOB,qj-args=$ARGS,qj-image=$IMAGE,qj-result=$RESULT,qj-job-id=$JOB_ID,qj-bucket=$BUCKET"
# L4s are often sold out for a while; keep retrying the start instead of failing on the first try.
start_deadline=$(( $(date +%s) + ${START_RETRY_MIN:-120} * 60 ))
until out=$(gc compute instances start "$VM" --zone "$ZONE" 2>&1); do
  if ! grep -q "RESOURCE_POOL_EXHAUSTED\|STOCKOUT" <<<"$out"; then echo "$out" >&2; exit 1; fi
  if (( $(date +%s) > start_deadline )); then
    echo "no L4 free in $ZONE for ${START_RETRY_MIN:-120} minutes; try again later" >&2
    exit 1
  fi
  echo "$(date -u +%H:%M) no L4 free in $ZONE yet; retrying in 3 minutes"
  sleep 180
done
echo "started $JOB on $VM (job id $JOB_ID)"
echo "log: $BUCKET/logs/$JOB_ID.log (written when the job ends)"

[[ $WAIT -eq 1 ]] || exit 0
deadline=$(( $(date +%s) + TIMEOUT ))
sleep 60
while [[ "$(state)" != "TERMINATED" ]]; do
  if (( $(date +%s) > deadline )); then
    echo "timed out after ${TIMEOUT}s; stopping $VM" >&2
    gc compute instances stop "$VM" --zone "$ZONE" || true
    exit 1
  fi
  sleep 120
done
echo "$VM stopped"
if ! gcloud storage cat "$BUCKET/results/$RESULT.json"; then
  echo "no result found for $RESULT" >&2
  exit 1
fi
gcloud storage cat "$BUCKET/results/$RESULT.json" | grep -q '"status": "failed"' && exit 1
exit 0
