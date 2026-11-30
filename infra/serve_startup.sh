#!/bin/bash
# Startup script of the qj-serve VM: pull the images, start the serving stack (chat model, API,
# Prometheus, Grafana), and install the idle shutdown. The replay controller is started by
# infra/start_replay.sh, which marks the replay active (/work/replay-active); after that a reboot
# resumes it until it finishes. That is how a retrain pauses serving with one GPU: the retrain
# workflow stops this VM and starts it again afterwards. Stop a replay for good with
# `sudo rm /work/replay-active` and `docker compose --profile replay stop controller`.
set -uo pipefail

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

REGISTRY=us-central1-docker.pkg.dev/quantjudge/quantjudge
META=http://metadata.google.internal/computeMetadata/v1/instance/attributes
SERVE_TAG=$(curl -sf -H "Metadata-Flavor: Google" "$META/qj-serve-tag" || echo latest)
SERVE_IMAGE="$REGISTRY/serve-api:$SERVE_TAG"
DIR=/opt/quantjudge
mkdir -p "$DIR" /work /logs /cache/huggingface

for _ in $(seq 1 60); do nvidia-smi >/dev/null 2>&1 && break; sleep 10; done
ensure_docker
gcloud auth configure-docker us-central1-docker.pkg.dev --quiet
docker pull "$SERVE_IMAGE"

# Compose and monitoring config come from the image, so they always match the code.
rm -rf "$DIR/deploy"
CID=$(docker create "$SERVE_IMAGE")
docker cp "$CID:/app/deploy" "$DIR/deploy"
docker rm "$CID" >/dev/null
VLLM_IMAGE=$(docker run --rm --entrypoint python "$SERVE_IMAGE" \
  -c "from quantjudge.config import params; print(params()['serve']['vllm_image'])")

# A Grafana admin password nobody needs (dashboards are viewable without logging in).
[[ -f "$DIR/.grafana-password" ]] || head -c 24 /dev/urandom | base64 > "$DIR/.grafana-password"
cat > "$DIR/deploy/.env" <<EOF
SERVE_IMAGE=$SERVE_IMAGE
VLLM_IMAGE=$VLLM_IMAGE
GRAFANA_ADMIN_PASSWORD=$(cat "$DIR/.grafana-password")
EOF
chmod 600 "$DIR/deploy/.env"

cd "$DIR/deploy" && docker compose up -d

if [[ -f /work/replay-active ]] && ! python3 - <<'PY'
import json, sys
s = json.load(open("/work/controller-state.json"))
sys.exit(0 if s["events"] and s["events"][-1]["type"] == "replay_finished" else 1)
PY
then
  echo "resuming the replay"
  END_BATCH=$(cat /work/replay-active) docker compose --profile replay up -d controller
fi

# Idle shutdown: stop the VM after 60 minutes without requests, unless a replay is running.
cat > /usr/local/bin/qj-idle-check <<'EOF'
#!/bin/bash
[[ $(cut -d. -f1 /proc/uptime) -lt 1800 ]] && exit 0
docker ps --format '{{.Names}}' | grep -q controller && exit 0
last=$(curl -sf 127.0.0.1:8080/admin/status | python3 -c "import json,sys; print(int(json.load(sys.stdin)['last_request']))" 2>/dev/null || echo 0)
started=$(stat -c %Y /proc/1)
ref=$(( last > started ? last : started ))
(( $(date +%s) - ref > 3600 )) && shutdown -h now
exit 0
EOF
chmod +x /usr/local/bin/qj-idle-check
echo "*/10 * * * * root /usr/local/bin/qj-idle-check" > /etc/cron.d/qj-idle
