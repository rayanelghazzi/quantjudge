#!/usr/bin/env bash
# One-time Google Cloud setup for quantjudge. Safe to run again: every step skips what exists.
# Creates: APIs, Artifact Registry repo, service accounts and their roles, the GitHub Actions
# Workload Identity Federation link, and empty Secret Manager secrets. Does NOT create VMs
# (see create_vms.sh) and never writes secret values.
set -euo pipefail

PROJECT="${PROJECT:-quantjudge}"
REGION="${REGION:-us-central1}"
GITHUB_REPO="${GITHUB_REPO:-rayanelghazzi/quantjudge}"
AR_REPO="quantjudge"
POOL="github"
PROVIDER="github"
SECRETS=(github-dispatch-token hf-token)

gc() { gcloud --project "$PROJECT" --quiet "$@"; }
log() { printf '\n== %s\n' "$*"; }

PROJECT_NUMBER="$(gc projects describe "$PROJECT" --format='value(projectNumber)')"
sa() { echo "$1@${PROJECT}.iam.gserviceaccount.com"; }

log "Enabling APIs"
gc services enable compute.googleapis.com artifactregistry.googleapis.com \
  secretmanager.googleapis.com iam.googleapis.com iamcredentials.googleapis.com \
  sts.googleapis.com cloudresourcemanager.googleapis.com logging.googleapis.com

log "Artifact Registry repo ${AR_REPO} (${REGION})"
if ! gc artifacts repositories describe "$AR_REPO" --location "$REGION" >/dev/null 2>&1; then
  gc artifacts repositories create "$AR_REPO" --repository-format=docker \
    --location "$REGION" --description "quantjudge container images"
fi

log "Service accounts"
for name in qj-serve qj-pipeline qj-github; do
  if ! gc iam service-accounts describe "$(sa "$name")" >/dev/null 2>&1; then
    gc iam service-accounts create "$name" --display-name "quantjudge ${name#qj-}"
  fi
done

log "Project-level roles for the VM accounts (logs only)"
for name in qj-serve qj-pipeline; do
  gc projects add-iam-policy-binding "$PROJECT" --member "serviceAccount:$(sa "$name")" \
    --role roles/logging.logWriter --condition=None >/dev/null
done

log "Artifact Registry roles"
for name in qj-serve qj-pipeline; do
  gc artifacts repositories add-iam-policy-binding "$AR_REPO" --location "$REGION" \
    --member "serviceAccount:$(sa "$name")" --role roles/artifactregistry.reader >/dev/null
done
gc artifacts repositories add-iam-policy-binding "$AR_REPO" --location "$REGION" \
  --member "serviceAccount:$(sa qj-github)" --role roles/artifactregistry.writer >/dev/null

log "Secrets (empty; values are added by the owner)"
for s in "${SECRETS[@]}"; do
  if ! gc secrets describe "$s" >/dev/null 2>&1; then
    gc secrets create "$s" --replication-policy=automatic
  fi
done
grant_secret() {  # secret, service account name
  gc secrets add-iam-policy-binding "$1" --member "serviceAccount:$(sa "$2")" \
    --role roles/secretmanager.secretAccessor >/dev/null
}
grant_secret hf-token qj-serve
grant_secret hf-token qj-pipeline
grant_secret github-dispatch-token qj-serve

log "GitHub Actions may manage VMs (start the pipeline VM, or rebuild it in another zone)"
gc projects add-iam-policy-binding "$PROJECT" --member "serviceAccount:$(sa qj-github)" \
  --role roles/compute.instanceAdmin.v1 --condition=None >/dev/null

log "GitHub Actions may act as qj-pipeline when starting that VM"
gc iam service-accounts add-iam-policy-binding "$(sa qj-pipeline)" \
  --member "serviceAccount:$(sa qj-github)" --role roles/iam.serviceAccountUser >/dev/null

log "Workload Identity Federation for ${GITHUB_REPO}"
if ! gc iam workload-identity-pools describe "$POOL" --location global >/dev/null 2>&1; then
  gc iam workload-identity-pools create "$POOL" --location global \
    --display-name "GitHub Actions"
fi
if ! gc iam workload-identity-pools providers describe "$PROVIDER" --location global \
    --workload-identity-pool "$POOL" >/dev/null 2>&1; then
  gc iam workload-identity-pools providers create-oidc "$PROVIDER" --location global \
    --workload-identity-pool "$POOL" --display-name "GitHub OIDC" \
    --issuer-uri "https://token.actions.githubusercontent.com" \
    --attribute-mapping "google.subject=assertion.sub,attribute.repository=assertion.repository" \
    --attribute-condition "assertion.repository == '${GITHUB_REPO}'"
fi
gc iam service-accounts add-iam-policy-binding "$(sa qj-github)" \
  --role roles/iam.workloadIdentityUser \
  --member "principalSet://iam.googleapis.com/projects/${PROJECT_NUMBER}/locations/global/workloadIdentityPools/${POOL}/attribute.repository/${GITHUB_REPO}" \
  >/dev/null

log "Done. Values for GitHub Actions (not secret):"
echo "  WIF_PROVIDER=projects/${PROJECT_NUMBER}/locations/global/workloadIdentityPools/${POOL}/providers/${PROVIDER}"
echo "  WIF_SERVICE_ACCOUNT=$(sa qj-github)"
echo "  IMAGE_REPO=${REGION}-docker.pkg.dev/${PROJECT}/${AR_REPO}"
