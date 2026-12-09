#!/usr/bin/env bash
# Start the complete local-only RetinaLens application without touching other projects.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HOST="${RETINA_HOST:-127.0.0.1}"
API_PORT="${RETINA_PORT:-8000}"
WEB_PORT="${RETINA_WEB_PORT:-3000}"
API_URL="http://${HOST}:${API_PORT}"
WEB_URL="http://${HOST}:${WEB_PORT}"
LOG_DIR="${TMPDIR:-/tmp}/retinalens-${USER}"
mkdir -p "$LOG_DIR"
BACKEND_PID=""
FRONTEND_PID=""

describe_listener() {
  local port="$1"
  lsof -nP -iTCP:"$port" -sTCP:LISTEN 2>/dev/null || true
}

require_free_port() {
  local port="$1" service="$2"
  if lsof -nP -iTCP:"$port" -sTCP:LISTEN >/dev/null 2>&1; then
    echo "Cannot start RetinaLens: ${service} port ${port} is already in use." >&2
    describe_listener "$port" >&2
    echo "This launcher will not stop another application's process." >&2
    echo "Stop the confirmed RetinaLens process yourself, or set RETINA_PORT/RETINA_WEB_PORT to a free port." >&2
    exit 1
  fi
}

stop_children() {
  local pid="$1"
  [[ -n "$pid" ]] || return 0
  local child
  for child in $(pgrep -P "$pid" 2>/dev/null || true); do
    stop_children "$child"
  done
  kill "$pid" 2>/dev/null || true
}

cleanup() {
  echo "Stopping RetinaLens local services…"
  stop_children "$FRONTEND_PID"
  stop_children "$BACKEND_PID"
  FRONTEND_PID=""
  BACKEND_PID=""
  rm -f "$LOG_DIR/pids"
}
trap cleanup INT TERM EXIT

if [[ ! -x "$ROOT/.venv/bin/python" ]]; then
  echo "Missing $ROOT/.venv/bin/python. Create the documented virtual environment first." >&2
  exit 1
fi
if [[ ! -d "$ROOT/frontend/node_modules" ]]; then
  echo "Missing frontend/node_modules. Run npm --prefix frontend ci first." >&2
  exit 1
fi
require_free_port "$API_PORT" "Backend"
require_free_port "$WEB_PORT" "Frontend"

echo "Starting RetinaLens API at ${API_URL} (log: $LOG_DIR/api.log)"
(cd "$ROOT" && exec "$ROOT/.venv/bin/python" -m uvicorn backend.main:app --host "$HOST" --port "$API_PORT") >"$LOG_DIR/api.log" 2>&1 &
BACKEND_PID=$!
for _ in $(seq 1 30); do
  if curl --fail --silent --show-error "$API_URL/ready" >"$LOG_DIR/ready.json" 2>/dev/null; then break; fi
  if ! kill -0 "$BACKEND_PID" 2>/dev/null; then
    echo "Backend exited unexpectedly:" >&2; cat "$LOG_DIR/api.log" >&2; exit 1
  fi
  sleep 1
done
if ! grep -q '"status":"ready"' "$LOG_DIR/ready.json"; then
  echo "Backend did not become model-ready within 30 seconds:" >&2
  cat "$LOG_DIR/api.log" >&2
  exit 1
fi

echo "Starting RetinaLens frontend at ${WEB_URL} (log: $LOG_DIR/web.log)"
(cd "$ROOT/frontend" && NEXT_PUBLIC_RETINA_API="$API_URL" exec npm run dev -- --hostname "$HOST" --port "$WEB_PORT") >"$LOG_DIR/web.log" 2>&1 &
FRONTEND_PID=$!
for _ in $(seq 1 30); do
  if curl --fail --silent "$WEB_URL" >/dev/null 2>&1; then break; fi
  if ! kill -0 "$FRONTEND_PID" 2>/dev/null; then
    echo "Frontend exited unexpectedly:" >&2; cat "$LOG_DIR/web.log" >&2; exit 1
  fi
  sleep 1
done
if ! curl --fail --silent "$WEB_URL" >/dev/null; then
  echo "Frontend did not become ready within 30 seconds:" >&2
  cat "$LOG_DIR/web.log" >&2
  exit 1
fi

printf '%s %s\n' "$BACKEND_PID" "$FRONTEND_PID" >"$LOG_DIR/pids"
echo "RetinaLens is ready: ${WEB_URL}"
echo "API documentation: ${API_URL}/docs"
if [[ "${RETINA_OPEN:-1}" == "1" ]] && command -v open >/dev/null 2>&1; then open "$WEB_URL"; fi
wait "$BACKEND_PID" "$FRONTEND_PID"
