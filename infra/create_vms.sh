#!/usr/bin/env bash
# Create the two GPU VMs (stopped afterwards) and the permissions they need. Safe to run again.
# Needs GPU quota: "GPUs (all regions)" and "NVIDIA L4 GPUs" in the region (OWNER_CHECKLIST.md).
#
#   ./infra/create_vms.sh               both VMs
#   ONLY=qj-pipeline ./infra/create_vms.sh
set -euo pipefail

PROJECT="${PROJECT:-quantjudge}"
ZONE="${ZONE:-us-central1-c}"   # GPU VMs; L4s were sold out in -a
MACHINE="${MACHINE:-g2-standard-4}"       # 4 vCPU, 16 GB RAM, 1x NVIDIA L4 (-8 was sold out)
IMAGE_FAMILY="${IMAGE_FAMILY:-common-cu129-ubuntu-2204-nvidia-580}"
DISK_GB="${DISK_GB:-150}"
ONLY="${ONLY:-}"
NO_STOP="${NO_STOP:-}"            # 1: leave the new VM running (run_job.sh --relocate)
EXTRA_METADATA="${EXTRA_METADATA:-}" # e.g. the job to run on first boot
HERE="$(cd "$(dirname "$0")" && pwd)"

gc() { gcloud --project "$PROJECT" --quiet "$@"; }
sa() { echo "$1@${PROJECT}.iam.gserviceaccount.com"; }

create() {  # name, startup script
  local name=$1 startup=$2
  [[ -n "$ONLY" && "$ONLY" != "$name" ]] && return
  if gc compute instances describe "$name" --zone "$ZONE" >/dev/null 2>&1; then
    echo "$name exists; updating its startup script"
    gc compute instances add-metadata "$name" --zone "$ZONE" \
      --metadata-from-file startup-script="$startup"
    return
  fi
  gc compute instances create "$name" --zone "$ZONE" --machine-type "$MACHINE" \
    --accelerator type=nvidia-l4,count=1 --maintenance-policy TERMINATE \
    --image-family "$IMAGE_FAMILY" --image-project deeplearning-platform-release \
    --boot-disk-size "${DISK_GB}GB" --boot-disk-type pd-balanced \
    --service-account "$(sa "$name")" --scopes cloud-platform \
    --metadata "install-nvidia-driver=True,enable-oslogin=TRUE${EXTRA_METADATA:+,$EXTRA_METADATA}" \
    --metadata-from-file startup-script="$startup"
  # The first boot would run the startup script with no job; stop it (unless it was given one).
  [[ -n "$NO_STOP" ]] || gc compute instances stop "$name" --zone "$ZONE"
}

create qj-pipeline "$HERE/pipeline_runner.sh"
create qj-serve "$HERE/serve_startup.sh"

# GitHub Actions may manage VMs project-wide (gcp_bootstrap.sh), so run_job.sh --relocate can
# rebuild the pipeline VM in another zone from the retrain workflow.
# Where each GPU VM lives, a fallback for run_job.sh (which lists VMs first). GitHub Actions can
# only read the bucket, so from there this is skipped.
for name in qj-pipeline qj-serve; do
  [[ -n "$ONLY" && "$ONLY" != "$name" ]] && continue
  if gc compute instances describe "$name" --zone "$ZONE" >/dev/null 2>&1; then
    echo "$ZONE" | gcloud storage cp - "${BUCKET:-gs://quantjudge-555719984034}/config/$name-zone" \
      --quiet 2>/dev/null || echo "could not record $name's zone in the bucket (fine: run_job.sh lists VMs)"
  fi
done
gc compute instances list --filter="name~^qj-" --format="table(name,zone.basename(),status,machineType.basename())"
