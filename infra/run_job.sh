#!/usr/bin/env bash
# Run one GPU job on the qj-pipeline VM: write the job into the instance metadata, start the VM,
# and (with --wait) wait for it to stop and print the job's result.
#
#   infra/run_job.sh feasibility --wait
#   infra/run_job.sh cycle --args "--batch 3" --result cycle-3 --wait
#   infra/run_job.sh offline --image us-central1-docker.pkg.dev/quantjudge/quantjudge/pipeline:<sha>
#   infra/run_job.sh feasibility --relocate --wait
#
# --relocate: if no L4 is free in the VM's zone, rebuild the VM (it only holds caches) in the
# first zone (Canada, US, Europe, Asia) that has one. Needs rights to create VMs, so it is for the Mac, not GitHub.
#
# Used from the Mac and by the retrain workflow in GitHub Actions.
set -euo pipefail

PROJECT="${PROJECT:-quantjudge}"
VM="${VM:-qj-pipeline}"
BUCKET="${BUCKET:-gs://quantjudge-555719984034}"
# L4 capacity moves the VM around, so look up where it is now (the zone create_vms.sh keeps in
# the bucket is the fallback).
ZONE="${ZONE:-$(gcloud --project "$PROJECT" compute instances list --filter="name=$VM" \
  --format='value(zone.basename())' 2>/dev/null | head -1)}"
ZONE="${ZONE:-$(gcloud storage cat "$BUCKET/config/$VM-zone" 2>/dev/null || echo us-central1-c)}"
# Canada first (closest to the data and MLflow), then the US, Europe and Asia.
CANDIDATE_ZONES="${CANDIDATE_ZONES:-northamerica-northeast2-a northamerica-northeast2-b \
northamerica-northeast1-b northamerica-northeast1-c us-central1-a us-central1-b us-central1-c \
us-east4-a us-east4-c us-east1-b us-east1-c us-east1-d us-west1-a us-west1-b us-west1-c \
us-west4-a us-west4-c europe-west4-a europe-west4-b europe-west4-c europe-west1-b europe-west1-c \
europe-west2-a europe-west2-b europe-west3-a europe-west3-b europe-west6-b europe-west6-c \
asia-east1-a asia-east1-b asia-east1-c asia-northeast1-a asia-northeast1-b asia-northeast1-c \
asia-northeast3-a asia-northeast3-b asia-southeast1-a asia-southeast1-b asia-southeast1-c}"
IMAGE="us-central1-docker.pkg.dev/${PROJECT}/quantjudge/pipeline:latest"
ARGS="" RESULT="" WAIT=0 TIMEOUT=10800 RELOCATE=0

JOB="${1:?usage: run_job.sh <cycle|offline|feasibility> [--args ...] [--result name] [--image ...] [--wait]}"
shift
while [[ $# -gt 0 ]]; do
  case "$1" in
    --args) ARGS="$2"; shift 2 ;;
    --result) RESULT="$2"; shift 2 ;;
    --image) IMAGE="$2"; shift 2 ;;
    --wait) WAIT=1; shift ;;
    --relocate) RELOCATE=1; shift ;;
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

# Move any old result aside (kept as <name>.prev.json) so waiting cannot pick it up, and a job
# that never starts does not lose it.
gcloud storage mv "$BUCKET/results/$RESULT.json" "$BUCKET/results/$RESULT.prev.json" \
  >/dev/null 2>&1 || true
gc compute instances add-metadata "$VM" --zone "$ZONE" --metadata "qj-job=$JOB,qj-args=$ARGS,\
qj-image=$IMAGE,qj-result=$RESULT,qj-job-id=$JOB_ID,qj-bucket=$BUCKET"
JOB_METADATA="qj-job=$JOB,qj-args=$ARGS,qj-image=$IMAGE,qj-result=$RESULT,qj-job-id=$JOB_ID,qj-bucket=$BUCKET"

# Rebuild the VM in another zone with the job already in its metadata, so the GPU is never let go.
relocate() {
  local here="$(cd "$(dirname "$0")" && pwd)" z m
  for z in $CANDIDATE_ZONES; do
    [[ "$z" == "$ZONE" ]] && continue
    for m in g2-standard-8 g2-standard-4; do
      echo "trying $m in $z"
      if ZONE=$z MACHINE=$m ONLY=$VM NO_STOP=1 EXTRA_METADATA="$JOB_METADATA" \
          "$here/create_vms.sh" >/dev/null 2>&1 \
          && gc compute instances describe "$VM" --zone "$z" >/dev/null 2>&1; then
        echo "created $VM in $z ($m); deleting the old one in $ZONE"
        gc compute instances delete "$VM" --zone "$ZONE" || true
        ZONE=$z
        return 0
      fi
    done
  done
  return 1
}

# L4s are often sold out for a while; keep retrying (and, with --relocate, look in other zones).
start_deadline=$(( $(date +%s) + ${START_RETRY_MIN:-120} * 60 ))
until out=$(gc compute instances start "$VM" --zone "$ZONE" 2>&1); do
  if ! grep -q "RESOURCE_POOL_EXHAUSTED\\|STOCKOUT" <<<"$out"; then echo "$out" >&2; exit 1; fi
  if [[ $RELOCATE -eq 1 ]] && relocate; then break; fi
  if (( $(date +%s) > start_deadline )); then
    echo "no L4 free for ${START_RETRY_MIN:-120} minutes; try again later" >&2
    exit 1
  fi
  echo "$(date -u +%H:%M) no L4 free yet; retrying in 3 minutes"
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
