#!/bin/bash
# Startup script of the qj-pipeline VM: run the one job named in the instance metadata, leave its
# log and (on failure) a result file in the bucket, then shut the VM down.
#
# Metadata set by infra/run_job.sh (or the retrain workflow):
#   qj-job      job name: cycle | offline | feasibility | bestofn
#   qj-args     extra arguments, e.g. "--batch 3"
#   qj-image    pipeline image to run
#   qj-result   result name in the bucket, e.g. cycle-3
#   qj-job-id   unique id; a job id that already ran is skipped (e.g. after a reboot)
set -uo pipefail

META=http://metadata.google.internal/computeMetadata/v1/instance/attributes
get() { curl -sf -H "Metadata-Flavor: Google" "$META/$1" || true; }

JOB=$(get qj-job); ARGS=$(get qj-args); IMAGE=$(get qj-image)
RESULT=$(get qj-result); JOB_ID=$(get qj-job-id)
BUCKET=$(get qj-bucket); MLFLOW=$(get qj-mlflow)
BUCKET=${BUCKET:-gs://quantjudge-555719984034}
MLFLOW=${MLFLOW:-http://qj-mlflow.us-central1-a.c.quantjudge.internal:5000}

# The Deep Learning VM image has the NVIDIA driver but not Docker. Install Docker, its compose
# plugin and NVIDIA's container toolkit from their official repositories on first boot.
ensure_docker() {
  if command -v docker >/dev/null && docker compose version >/dev/null 2>&1 \
      && command -v nvidia-ctk >/dev/null; then return 0; fi
  export DEBIAN_FRONTEND=noninteractive
  install -m 0755 -d /etc/apt/keyrings
  curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
  echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] \
https://download.docker.com/linux/ubuntu $(. /etc/os-release && echo "$VERSION_CODENAME") stable" \
    > /etc/apt/sources.list.d/docker.list
  curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
    | gpg --dearmor --yes -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
  curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
    | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#' \
    > /etc/apt/sources.list.d/nvidia-container-toolkit.list
  apt-get update -q
  apt-get install -y -q docker-ce docker-ce-cli containerd.io docker-compose-plugin \
    nvidia-container-toolkit
  nvidia-ctk runtime configure --runtime=docker
  systemctl restart docker
}

mkdir -p /work/logs /work/done /cache/huggingface
LOG=/work/logs/${JOB_ID:-none}.log

finish() {
  gcloud storage cp "$LOG" "$BUCKET/logs/${JOB_ID:-none}.log" --quiet || true
  shutdown -h now
}

if [[ -z "$JOB" || -z "$IMAGE" || -z "$JOB_ID" ]]; then
  echo "no job in metadata" >> "$LOG"; finish; exit 0
fi
if [[ -e /work/done/$JOB_ID ]]; then
  echo "job $JOB_ID already ran" >> "$LOG"; finish; exit 0
fi

{
  echo "== $(date -u +%FT%TZ) job=$JOB args=$ARGS image=$IMAGE id=$JOB_ID"
  # Wait for the NVIDIA driver (installed on first boot of the Deep Learning VM image).
  for _ in $(seq 1 60); do nvidia-smi >/dev/null 2>&1 && break; sleep 10; done
  nvidia-smi
  ensure_docker
  gcloud auth configure-docker us-central1-docker.pkg.dev --quiet
  docker pull "$IMAGE"
} >> "$LOG" 2>&1

# shellcheck disable=SC2086 # ARGS is a list of words on purpose
docker run --rm --gpus all --network host --ipc host \
  -v /var/run/docker.sock:/var/run/docker.sock \
  -v /work:/work -v /cache:/cache \
  -e QJ_WORK=/work -e HF_HOME=/cache/huggingface \
  -e MLFLOW_TRACKING_URI="$MLFLOW" -e BUCKET="$BUCKET" \
  "$IMAGE" job "$JOB" $ARGS >> "$LOG" 2>&1
STATUS=$?
echo "== $(date -u +%FT%TZ) exit status $STATUS" >> "$LOG"
touch "/work/done/$JOB_ID"

# A job that crashed never wrote its result; write one so waiters do not hang.
if [[ $STATUS -ne 0 && -n "$RESULT" ]]; then
  if ! gcloud storage ls "$BUCKET/results/$RESULT.json" >/dev/null 2>&1; then
    printf '{"status": "failed", "exit_status": %d, "job_id": "%s", "log": "%s/logs/%s.log"}\n' \
      "$STATUS" "$JOB_ID" "$BUCKET" "$JOB_ID" \
      | gcloud storage cp - "$BUCKET/results/$RESULT.json" --quiet
  fi
fi
finish
