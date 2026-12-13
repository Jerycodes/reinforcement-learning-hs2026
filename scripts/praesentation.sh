#!/usr/bin/env bash
# Präsentation starten: Arcade-Server mit KI-Rennen und Präsentationsseite auf einem HTTP-Server,
# dazu das Experiment-Dashboard (Training), beide gegenseitig verlinkt.
#   scripts/praesentation.sh              # Ports 8000 (HTTP), 8765 (WebSocket), 8080 (Dashboard)
#   HTTP=8031 WS=8796 DASH=8090 scripts/praesentation.sh
#   DASH=0 scripts/praesentation.sh       # ohne Dashboard
# Vorher einmal: python scripts/build_show.py
set -euo pipefail
cd "$(dirname "$0")/.."
HTTP="${HTTP:-8000}"
WS="${WS:-8765}"
DASH="${DASH:-8080}"
POLICY="${POLICY:-runs/phase1_v2/best.zip}"
PY="${PY:-.venv/bin/python}"
[ -x "$PY" ] || PY=python3
[ -f viewer/show/data/summary.json ] || echo "Hinweis: viewer/show/data fehlt, zuerst: $PY scripts/build_show.py"
URL="http://localhost:${HTTP}/viewer/show/?ws=${WS}&dash=${DASH}"
"$PY" -m kart_rl.game --arcade --http "$HTTP" --ws "$WS" --ki-policy "$POLICY" &
SERVER=$!
PIDS="$SERVER"
if [ "$DASH" != "0" ]; then
  if curl -sf -o /dev/null "http://localhost:${DASH}/api/runs"; then
    echo "Dashboard läuft schon auf Port ${DASH}."
  else
    "$PY" -m kart_rl.dashboard --no-open --port "$DASH" --show-url "$URL" &
    PIDS="$PIDS $!"
  fi
fi
trap 'kill $PIDS 2>/dev/null' EXIT INT TERM
for _ in $(seq 1 40); do
  curl -sf -o /dev/null "$URL" && break
  sleep 0.25
done
echo "Präsentation: $URL"
[ "$DASH" != "0" ] && echo "Training (Dashboard): http://localhost:${DASH}/"
open "$URL" 2>/dev/null || xdg-open "$URL" 2>/dev/null || true
wait $SERVER
