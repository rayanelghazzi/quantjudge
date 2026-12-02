#!/usr/bin/env bash
# Move the serving VM to a zone with a free L4, keeping its disk (replay state, Prometheus data,
# model cache): snapshot the disk, then try each zone in turn with a copy of it. The old VM and
# its disk are deleted only once the new one runs; the snapshot is kept (delete it by hand).
#
#   infra/relocate_serve.sh                 try the default zone list
#   CANDIDATE_ZONES="us-east4-a us-east4-c" infra/relocate_serve.sh
set -euo pipefail

PROJECT="${PROJECT:-quantjudge}"
VM=qj-serve
BUCKET="${BUCKET:-gs://quantjudge-555719984034}"
MACHINE="${MACHINE:-g2-standard-4}"
HERE="$(cd "$(dirname "$0")" && pwd)"
gc() { gcloud --project "$PROJECT" --quiet "$@"; }

OLD_ZONE="$(gc compute instances list --filter="name=$VM" --format='value(zone.basename())' | head -1)"
[[ -n "$OLD_ZONE" ]] || { echo "$VM not found" >&2; exit 1; }
[[ "$(gc compute instances describe $VM --zone "$OLD_ZONE" --format='value(status)')" == TERMINATED ]] \
  || { echo "$VM must be stopped first" >&2; exit 1; }
# The US first: the bucket, MLflow and the image registry are in us-central1. Asia last: the
# replay's traffic starts on this VM, so the region does not change request latency.
CANDIDATE_ZONES="${CANDIDATE_ZONES:-us-central1-a us-central1-b us-east4-a us-east4-c us-east1-b \
us-east1-c us-east1-d us-west1-a us-west1-b us-west1-c us-west4-a us-west4-c \
northamerica-northeast2-a northamerica-northeast2-b northamerica-northeast1-b \
northamerica-northeast1-c europe-west4-a europe-west4-b europe-west4-c europe-west1-b \
europe-west1-c europe-west2-a europe-west2-b europe-west3-a europe-west3-b \
asia-northeast3-a asia-northeast3-b asia-northeast1-a asia-northeast1-b asia-northeast1-c \
asia-east1-a asia-east1-b asia-east1-c asia-southeast1-a asia-southeast1-b asia-southeast1-c \
asia-south1-a asia-south1-b asia-south1-c}"

# SNAP=<name>: reuse a snapshot made by an earlier run (the old disk must not have changed since).
# PASSES / PASS_GAP_MIN: L4s often sell out everywhere for hours; also retry the old zone each pass.
PASSES="${PASSES:-1}" PASS_GAP_MIN="${PASS_GAP_MIN:-15}"
if [[ -z "${SNAP:-}" ]]; then
  SNAP="$VM-move-$(date -u +%Y%m%d-%H%M%S)"
  echo "snapshot $SNAP of the $VM disk in $OLD_ZONE"
  gc compute snapshots create "$SNAP" --source-disk "$VM" --source-disk-zone "$OLD_ZONE" >/dev/null
fi

for (( pass = 1; pass <= PASSES; pass++ )); do
  echo "$(date -u +%H:%M) pass $pass: $OLD_ZONE"
  if gc compute instances start "$VM" --zone "$OLD_ZONE" >/dev/null 2>&1; then
    echo "done: an L4 came free in $OLD_ZONE; $VM started there (snapshot $SNAP kept)"
    exit 0
  fi
  for z in $CANDIDATE_ZONES; do
    [[ "$z" == "$OLD_ZONE" ]] && continue
    # The boot disk is made with the VM, so a VM that cannot be made leaves no disk behind.
    if out=$(gc compute instances create "$VM" --zone "$z" --machine-type "$MACHINE" \
        --accelerator type=nvidia-l4,count=1 --maintenance-policy TERMINATE \
        --source-snapshot "$SNAP" --boot-disk-type pd-balanced --boot-disk-auto-delete \
        --service-account "$VM@$PROJECT.iam.gserviceaccount.com" --scopes cloud-platform \
        --metadata install-nvidia-driver=True,enable-oslogin=TRUE \
        --metadata-from-file startup-script="$HERE/serve_startup.sh" 2>&1); then
      echo "created $VM in $z; deleting the old VM and disk in $OLD_ZONE"
      gc compute instances delete "$VM" --zone "$OLD_ZONE" --delete-disks all
      echo "$z" | gcloud storage cp - "$BUCKET/config/$VM-zone" --quiet
      echo "done: $VM runs in $z (snapshot $SNAP kept)"
      exit 0
    fi
    grep -q 'RESOURCE_POOL_EXHAUSTED\|STOCKOUT\|does not have enough resources' <<<"$out" \
      || echo "  $z: $(tail -1 <<<"$out")"
  done
  (( pass < PASSES )) && sleep $(( PASS_GAP_MIN * 60 ))
done
echo "no zone had an L4; $VM is unchanged in $OLD_ZONE" >&2
exit 1
