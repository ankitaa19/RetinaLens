#!/usr/bin/env bash
# Stop only processes whose PIDs were recorded by start-local.sh.
set -euo pipefail
PIDS_FILE="${TMPDIR:-/tmp}/retinalens-${USER}/pids"
[[ -f "$PIDS_FILE" ]] || { echo "No RetinaLens launcher PID record found."; exit 0; }
read -r backend frontend < "$PIDS_FILE"
for pid in "$frontend" "$backend"; do
  if kill -0 "$pid" 2>/dev/null; then
    echo "Stopping RetinaLens process $pid"
    kill "$pid"
  fi
done
rm -f "$PIDS_FILE"
