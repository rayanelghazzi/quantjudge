#!/usr/bin/env bash
# One batch of the loop, live, for the presentation (IMPLEMENTATION_PLAN.md phase 10).
#
# From the finished replay's saved state, roll the loop back to just before a batch that
# retrained, and run that batch again on the serving VM: the judge it served then is swapped in,
# the batch's traffic is replayed, the drift report and accuracy check run, and the controller
# decides to retrain and starts the GitHub workflow. Each step is printed with the time it took.
#
#   scripts/demo_one_cycle.sh                 the first batch that retrained in the replay
#   scripts/demo_one_cycle.sh --batch 4
#   scripts/demo_one_cycle.sh --restore       afterwards: put the replay's end state back
#
# The retrain itself takes ~3 hours, and with one GPU the workflow stops the serving VM for it, so
# the demo stops following once the retrain is dispatched (show the recorded outcome instead;
# reports/replay.md). The new cycle overwrites results/cycle-<k>.json and registers a new judge
# version: generate and commit reports/replay.md before the first demo.
set -euo pipefail

BUCKET="${BUCKET:-gs://quantjudge-555719984034}"
ZONE="${ZONE:-$(gcloud storage cat "$BUCKET/config/qj-serve-zone" 2>/dev/null || echo us-central1-c)}"
HERE="$(cd "$(dirname "$0")/.." && pwd)"
BATCH="" RESTORE=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --batch) BATCH="$2"; shift 2 ;;
    --restore) RESTORE=1; shift ;;
    *) echo "usage: demo_one_cycle.sh [--batch k] [--restore]" >&2; exit 2 ;;
  esac
done
vm() { gcloud compute ssh qj-serve --zone "$ZONE" --tunnel-through-iap --command "$1"; }
compose="cd /opt/quantjudge/deploy && sudo"
t0=$(date +%s)
say() { printf '[%3d:%02d] %s\n' $(( ($(date +%s) - t0) / 60 )) $(( ($(date +%s) - t0) % 60 )) "$*"; }

if [[ $RESTORE -eq 1 ]]; then
  final=$(gcloud storage cat "$BUCKET/results/replay-state.json" | python3 -c \
    'import json,sys; e=[x for x in json.load(sys.stdin)["events"] if x["type"]=="deployed"]; print(e[-1]["version"])')
  vm "$compose docker compose stop controller; sudo rm -f /work/replay-active; \
      sudo cp /work/controller-state.replay.json /work/controller-state.json && \
      $compose docker compose --profile replay run --rm --no-deps controller 'qj model promote $final'"
  echo "restored: replay end state, champion v$final (the controller is stopped)"
  exit 0
fi

[[ -f "$HERE/reports/replay.json" ]] || {
  echo "reports/replay.json is missing: run 'qj report replay' and commit it first" >&2; exit 1; }

say "preparing the state before the batch"
STATE="$(mktemp -d)/demo-state.json"
read -r BATCH VERSION < <(cd "$HERE" && uv run --no-sync qj report demo-state --out "$STATE" \
  ${BATCH:+--batch "$BATCH"} | tail -1) || true
[[ -n "${VERSION:-}" ]] || { echo "could not build the demo state" >&2; exit 1; }
say "batch $BATCH, served by judge v$VERSION at the time"

say "starting the serving VM (if stopped) and waiting for the API"
gcloud compute instances start qj-serve --zone "$ZONE" >/dev/null 2>&1 || true
until vm "curl -sf http://127.0.0.1:8080/admin/status >/dev/null" 2>/dev/null; do sleep 20; done
say "API up"

gcloud compute scp "$STATE" qj-serve:/tmp/demo-state.json --zone "$ZONE" --tunnel-through-iap >/dev/null
vm "set -e; $compose docker compose stop controller >/dev/null 2>&1 || true
    [ -f /work/controller-state.replay.json ] || sudo cp /work/controller-state.json /work/controller-state.replay.json
    [ ! -f /logs/requests/b$BATCH.jsonl ] || sudo mv /logs/requests/b$BATCH.jsonl /logs/requests/b$BATCH.replay-\$(date +%s).jsonl
    sudo cp /tmp/demo-state.json /work/controller-state.json
    echo $BATCH | sudo tee /work/replay-active >/dev/null
    $compose docker compose --profile replay run --rm --no-deps controller 'qj model promote $VERSION'
    $compose END_BATCH=$BATCH docker compose --profile replay up -d controller" >/dev/null
say "controller started on batch $BATCH with judge v$VERSION as champion"

# Follow the controller's events (one JSON line each) until it dispatches the retrain or ends.
FILTER="$(mktemp)"
cat > "$FILTER" <<'PY'
import json, sys
for line in sys.stdin:
    if not line.startswith("{"):
        continue
    try:
        e = json.loads(line)
    except ValueError:
        continue
    t, k = e.get("type"), e.get("batch")
    if t == "deployed":
        msg = "judge v%s (%s) swapped in" % (e["version"], e["precision"])
    elif t == "traffic":
        msg = "batch %s: %s/%s requests served, p50 %.1f s" % (k, e["ok"], e["sent"], e["p50_s"])
    elif t == "reference_built":
        msg = "drift reference rebuilt for v%s" % e["version"]
    elif t == "drift":
        msg = "drift: mix shift %.2f (threshold %.2f), drifted: %s" % (
            e["mix_shift"], e["mix_shift_threshold"], ", ".join(e["drifted"]) or "none")
    elif t == "accuracy":
        msg = "accuracy %.1f%% vs reference %.1f%%" % (100 * e["accuracy"], 100 * e["reference"])
    elif t == "decision":
        msg = ("decision: retrain (%s)" % ", ".join(e["reasons"])) if e["retrain"] else "decision: no retrain"
    elif t == "retrain_requested":
        print("RETRAIN", flush=True)
        break
    elif t == "replay_finished":
        print("END", flush=True)
        break
    else:
        continue
    print(msg, flush=True)
PY
vm "$compose docker compose logs -f --since 1s --no-log-prefix controller" 2>/dev/null \
  | python3 -u "$FILTER" | while IFS= read -r msg; do
  case "$msg" in
    RETRAIN) say "retrain dispatched: GitHub Actions now stops this VM and runs the cycle (~3 h)"
             say "follow it: gh run watch, or the Actions tab; recorded outcome in reports/replay.md"
             break ;;
    END) say "batch finished without a retrain"; break ;;
    *) say "$msg" ;;
  esac
done
say "demo done; afterwards run: scripts/demo_one_cycle.sh --restore"
