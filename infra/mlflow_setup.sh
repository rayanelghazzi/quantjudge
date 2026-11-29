#!/usr/bin/env bash
# Storage bucket, network lock-down and the always-on MLflow server for quantjudge.
# Safe to run again. Run after gcp_bootstrap.sh.
#
#   ./infra/mlflow_setup.sh                 bucket, service account, IAP SSH rule, MLflow VM
#   TIGHTEN_DEFAULTS=1 ./infra/mlflow_setup.sh
#                                           also deletes the default rules that open SSH (22)
#                                           and RDP (3389) to the whole internet
set -euo pipefail

PROJECT="${PROJECT:-quantjudge}"
REGION="${REGION:-us-central1}"
ZONE="${ZONE:-us-central1-a}"
MACHINE="${MLFLOW_MACHINE:-e2-micro}"
MLFLOW_VERSION="${MLFLOW_VERSION:-3.18.0}"

gc() { gcloud --project "$PROJECT" --quiet "$@"; }
log() { printf '\n== %s\n' "$*"; }
sa() { echo "$1@${PROJECT}.iam.gserviceaccount.com"; }

PROJECT_NUMBER="$(gc projects describe "$PROJECT" --format='value(projectNumber)')"
BUCKET="gs://quantjudge-${PROJECT_NUMBER}"

log "Service account qj-mlflow"
if ! gc iam service-accounts describe "$(sa qj-mlflow)" >/dev/null 2>&1; then
  gc iam service-accounts create qj-mlflow --display-name "quantjudge mlflow"
fi
gc projects add-iam-policy-binding "$PROJECT" --member "serviceAccount:$(sa qj-mlflow)" \
  --role roles/logging.logWriter --condition=None >/dev/null

log "Bucket ${BUCKET}"
if ! gc storage buckets describe "$BUCKET" >/dev/null 2>&1; then
  gc storage buckets create "$BUCKET" --location "$REGION" \
    --uniform-bucket-level-access --public-access-prevention
fi
bucket_role() {  # service account name, role
  gc storage buckets add-iam-policy-binding "$BUCKET" \
    --member "serviceAccount:$(sa "$1")" --role "$2" >/dev/null
}
for name in qj-pipeline qj-serve qj-mlflow; do bucket_role "$name" roles/storage.objectAdmin; done
bucket_role qj-github roles/storage.objectViewer

log "Firewall: SSH only through Google's IAP tunnel"
if ! gc compute firewall-rules describe qj-allow-iap-ssh >/dev/null 2>&1; then
  gc compute firewall-rules create qj-allow-iap-ssh --network default --direction INGRESS \
    --allow tcp:22 --source-ranges 35.235.240.0/20 --description "SSH via IAP only"
fi
if [[ "${TIGHTEN_DEFAULTS:-0}" == "1" ]]; then
  for rule in default-allow-ssh default-allow-rdp; do
    if gc compute firewall-rules describe "$rule" >/dev/null 2>&1; then
      gc compute firewall-rules delete "$rule"
    fi
  done
fi
# Port 5000 between project machines is already allowed by default-allow-internal.

log "MLflow VM (${MACHINE})"
STARTUP="$(cat <<EOF
#!/bin/bash
set -e
if [ ! -f /var/lib/mlflow/.installed-${MLFLOW_VERSION} ]; then
  if [ ! -f /swapfile ]; then
    fallocate -l 2G /swapfile && chmod 600 /swapfile && mkswap /swapfile && swapon /swapfile
    echo '/swapfile none swap sw 0 0' >> /etc/fstab
  fi
  apt-get update -y && apt-get install -y python3-venv sqlite3
  mkdir -p /var/lib/mlflow
  python3 -m venv /opt/mlflow
  /opt/mlflow/bin/pip install --upgrade pip
  /opt/mlflow/bin/pip install "mlflow==${MLFLOW_VERSION}" google-cloud-storage
  cat > /etc/cron.d/mlflow-backup <<'CRON'
15 3 * * * root sqlite3 /var/lib/mlflow/mlflow.db ".backup /tmp/mlflow.db" && gcloud storage cp /tmp/mlflow.db ${BUCKET}/backups/mlflow-\$(date +\%F).db
CRON
  touch /var/lib/mlflow/.installed-${MLFLOW_VERSION}
fi
# Written on every boot so changes here reach an existing VM.
# --allowed-hosts: MLflow rejects Host headers it does not know (DNS-rebinding protection); the
# jobs use the full internal name, the laptop uses localhost through the IAP tunnel.
cat > /etc/systemd/system/mlflow.service <<'UNIT'
[Unit]
Description=MLflow tracking server
After=network-online.target
[Service]
# MLflow 3.x starts ~7 background job workers by default; they fill the e2-micro's 1 GB and
# requests time out. We use no server-side jobs.
Environment=MLFLOW_SERVER_ENABLE_JOB_EXECUTION=false
ExecStart=/opt/mlflow/bin/mlflow server --host 0.0.0.0 --port 5000 --workers 1 \
  --backend-store-uri sqlite:////var/lib/mlflow/mlflow.db \
  --default-artifact-root ${BUCKET}/mlflow --no-serve-artifacts \
  --allowed-hosts qj-mlflow.${ZONE}.c.${PROJECT}.internal:5000,qj-mlflow:5000,localhost:5000,127.0.0.1:5000
Restart=always
[Install]
WantedBy=multi-user.target
UNIT
systemctl daemon-reload && systemctl enable mlflow
systemctl restart mlflow
EOF
)"
if ! gc compute instances describe qj-mlflow --zone "$ZONE" >/dev/null 2>&1; then
  gc compute instances create qj-mlflow --zone "$ZONE" --machine-type "$MACHINE" \
    --image-family debian-12 --image-project debian-cloud --boot-disk-size 20GB \
    --service-account "$(sa qj-mlflow)" --scopes cloud-platform \
    --metadata enable-oslogin=TRUE --metadata-from-file startup-script=<(printf '%s' "$STARTUP")
else
  gc compute instances add-metadata qj-mlflow --zone "$ZONE" \
    --metadata-from-file startup-script=<(printf '%s' "$STARTUP")
fi

log "Done"
echo "  Bucket:            ${BUCKET}"
echo "  MLflow (internal): http://qj-mlflow.us-central1-a.c.quantjudge.internal:5000"
echo "  MLflow from Mac:   gcloud compute ssh qj-mlflow --zone ${ZONE} --tunnel-through-iap -- -N -L 5000:localhost:5000"
