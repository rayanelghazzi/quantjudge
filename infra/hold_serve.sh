#!/usr/bin/env bash
# Keep qj-serve up for a live demo, so its L4 GPU isn't given back.
#
#   infra/hold_serve.sh on [HOURS]   start qj-serve if needed, load the champion judge, and send a
#                                    small request every 40 minutes for HOURS (default 48), which
#                                    keeps the 60-minute idle shutdown from stopping the VM
#   infra/hold_serve.sh off          stop the keep-alive; the idle shutdown stops the VM within an
#                                    hour (add --stop to stop it now)
#   infra/hold_serve.sh status       show the hold, the served judge and the last request
#
# A running VM keeps its GPU; a stopped one may not get it back if L4s are sold out. The VM costs
# about $0.71 an hour while held (see infra/cost_log.md).
set -euo pipefail
ZONE="${GPU_ZONE:-$(gcloud storage cat gs://quantjudge-555719984034/config/qj-serve-zone)}"
on_vm() { gcloud compute ssh qj-serve --zone "$ZONE" --tunnel-through-iap --command "$1" 2>/dev/null; }

case "${1:-status}" in
  on)
    HOURS="${2:-48}"
    if [[ $(gcloud compute instances describe qj-serve --zone "$ZONE" --format='value(status)') != RUNNING ]]; then
      echo "starting qj-serve in $ZONE"
      gcloud compute instances start qj-serve --zone "$ZONE"
    fi
    echo "waiting for the API"
    for _ in $(seq 1 60); do on_vm "curl -sf -m5 127.0.0.1:8080/healthz >/dev/null" && break; sleep 20; done
    on_vm "$(cat <<EOF
set -e
echo \$(( \$(date +%s) + $HOURS * 3600 )) | sudo tee /work/keepalive-until >/dev/null
sudo tee /usr/local/bin/qj-keepalive >/dev/null <<'SH'
#!/bin/bash
# Installed by infra/hold_serve.sh: one tiny request, so the idle shutdown leaves the VM up.
until=\$(cat /work/keepalive-until 2>/dev/null || echo 0)
(( \$(date +%s) < until )) || exit 0
curl -s -m 120 -X POST 127.0.0.1:8080/v1/best_of_n -H 'Content-Type: application/json' \\
  -d '{"messages":[{"role":"user","content":"Say OK."}],"n":1,"max_tokens":8,"tag":"keepalive"}' >/dev/null
SH
sudo chmod +x /usr/local/bin/qj-keepalive
echo "*/40 * * * * root /usr/local/bin/qj-keepalive" | sudo tee /etc/cron.d/qj-keepalive >/dev/null
if curl -s 127.0.0.1:8080/admin/status | grep -q '"judge_version":"none"'; then
  echo "loading the champion judge"
  cd /opt/quantjudge/deploy && sudo docker compose --profile replay run --rm --no-deps controller \
    'qj serve judge models:/quantjudge-judge@champion --label 2'
fi
/usr/local/bin/qj-keepalive
curl -s 127.0.0.1:8080/admin/status; echo
EOF
)"
    echo "held for $HOURS hours (until $(date -r $(( $(date +%s) + HOURS * 3600 )) '+%Y-%m-%d %H:%M %Z'))"
    ;;
  off)
    on_vm "sudo rm -f /etc/cron.d/qj-keepalive /work/keepalive-until" || true
    echo "keep-alive removed"
    if [[ "${2:-}" == --stop ]]; then gcloud compute instances stop qj-serve --zone "$ZONE"; fi
    ;;
  status)
    gcloud compute instances describe qj-serve --zone "$ZONE" --format='value(status)'
    on_vm 'u=$(cat /work/keepalive-until 2>/dev/null || echo 0); echo "held until: $( (( u > 0 )) && date -d @$u || echo not held)"; curl -s 127.0.0.1:8080/admin/status; echo' || true
    ;;
  *) echo "usage: hold_serve.sh on [HOURS] | off [--stop] | status" >&2; exit 2 ;;
esac
