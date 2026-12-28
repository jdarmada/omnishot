#!/usr/bin/env bash
# Starts everything needed to run Omnishot locally:
# Elasticsearch (Docker, only if ES_URL is local), backend (uvicorn) and frontend (Vite).
# Press Ctrl+C to stop the backend and the frontend (the ES container is left running).
#
# Usage: ./start.sh [--clean] [--logs]
#   --logs   also print the backend's INFO log lines (by default only warnings
#            and errors scroll above the live progress panel; the full log is
#            always in .logs/backend.log).
#   --clean  delete every Omnishot index (<BROLL_INDEX>-*) on the configured
#            Elasticsearch (local, Cloud or Serverless) before starting. Only those
#            indexes are removed. The local embed cache is kept, so the backend
#            re-indexes from it without calling Jina again.
set -euo pipefail

cd "$(dirname "$0")"

BACKEND_PORT=8001
FRONTEND_PORT=5173
FRONTEND_URL="http://localhost:${FRONTEND_PORT}"
LOG_DIR=".logs"
mkdir -p "$LOG_DIR"

log() { echo "$*"; }
fail() { echo "❌ $*" >&2; exit 1; }

# Wait until a command succeeds, up to $1 seconds.
wait_for() {
  local timeout=$1; shift
  local i=0
  until "$@" >/dev/null 2>&1; do
    i=$((i + 1))
    [ "$i" -ge "$timeout" ] && return 1
    sleep 1
  done
}

CLEAN=0
LOG_LEVEL=WARNING
for arg in "$@"; do
  case "$arg" in
    --clean) CLEAN=1 ;;
    --logs) LOG_LEVEL=INFO ;;
    -h|--help) sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) fail "Unknown option: $arg (try --help)" ;;
  esac
done

# --- Config -----------------------------------------------------------------
[ -f .env ] || fail ".env not found (copy .env.example and fill it in)"
ES_URL=$(grep -E '^ES_URL=' .env | tail -1 | cut -d= -f2- || true)
ES_CLOUD_ID=$(grep -E '^ES_CLOUD_ID=' .env | tail -1 | cut -d= -f2- || true)
ES_URL=${ES_URL:-http://localhost:9200}

# --- Elasticsearch ----------------------------------------------------------
if [ -z "$ES_CLOUD_ID" ] && [[ "$ES_URL" == *localhost* || "$ES_URL" == *127.0.0.1* ]]; then
  if curl -sf "$ES_URL" >/dev/null 2>&1; then
    log "Elasticsearch ✅ (already running)"
  else
    docker info >/dev/null 2>&1 || fail "Docker is not running"
    log "Elasticsearch ⚙️  starting container"
    docker compose up -d elasticsearch >"$LOG_DIR/docker.log" 2>&1 \
      || fail "docker compose failed, see $LOG_DIR/docker.log"
    wait_for 120 curl -sf "$ES_URL" || fail "Elasticsearch did not become ready"
    log "Elasticsearch ✅"
  fi
else
  log "Elasticsearch ✅ (remote: ${ES_CLOUD_ID:-$ES_URL})"
fi

# --- Python environment -----------------------------------------------------
[ -d .venv ] || { log "Python venv ⚙️  creating"; python3 -m venv .venv; }
# shellcheck disable=SC1091
source .venv/bin/activate
if ! python -c "import uvicorn, rich" >/dev/null 2>&1; then
  log "Backend dependencies ⚙️  installing"
  pip install -q -r backend/requirements.txt >"$LOG_DIR/pip.log" 2>&1 \
    || fail "pip install failed, see $LOG_DIR/pip.log"
fi

# --- Clean (needs the venv and a reachable Elasticsearch) ---------------------
if [ "$CLEAN" = 1 ]; then
  log "Indexes 🧹 deleting broll indexes"
  python scripts/clean_indexes.py 2>"$LOG_DIR/clean.log" | sed 's/^/Indexes ✅ /' \
    || fail "index cleanup failed, see $LOG_DIR/clean.log"
fi

# --- Frontend dependencies --------------------------------------------------
if [ ! -d frontend/node_modules ]; then
  log "Frontend dependencies ⚙️  installing"
  (cd frontend && npm install >"../$LOG_DIR/npm-install.log" 2>&1) \
    || fail "npm install failed, see $LOG_DIR/npm-install.log"
fi

# --- Cleanup ----------------------------------------------------------------
PIDS=()
cleanup() {
  trap - EXIT INT TERM
  echo
  log "Stopping backend and frontend 👋"
  for pid in "${PIDS[@]:-}"; do
    [ -n "$pid" ] && kill "$pid" 2>/dev/null || true
  done
  wait 2>/dev/null || true
}
trap cleanup EXIT INT TERM

# --- Backend ----------------------------------------------------------------
if curl -sf "http://127.0.0.1:${BACKEND_PORT}/api/health" >/dev/null 2>&1; then
  fail "Port ${BACKEND_PORT} is already in use (backend already running?)"
fi
log "Backend ⚙️  starting"
uvicorn backend.app:app --reload --no-access-log --port "$BACKEND_PORT" >"$LOG_DIR/backend.log" 2>&1 &
PIDS+=($!)
wait_for 60 curl -sf "http://127.0.0.1:${BACKEND_PORT}/api/health" \
  || fail "Backend did not start, see $LOG_DIR/backend.log"
log "Backend started ✅ (http://localhost:${BACKEND_PORT})"

# --- Frontend ---------------------------------------------------------------
log "Frontend compilation ⚙️"
(cd frontend && npm run dev -- --port "$FRONTEND_PORT" --strictPort >"../$LOG_DIR/frontend.log" 2>&1) &
PIDS+=($!)
wait_for 60 curl -sf "$FRONTEND_URL" || fail "Frontend did not start, see $LOG_DIR/frontend.log"
log "Frontend running at ${FRONTEND_URL} ✅"

# --- Open browser -----------------------------------------------------------
if command -v open >/dev/null 2>&1; then
  open "$FRONTEND_URL"
elif command -v xdg-open >/dev/null 2>&1; then
  xdg-open "$FRONTEND_URL" >/dev/null 2>&1 || true
fi
log "Ready 🚀 (Ctrl+C to stop, full logs in $LOG_DIR/)"

python scripts/monitor.py --log "$LOG_DIR/backend.log" --url "http://127.0.0.1:${BACKEND_PORT}" --level "$LOG_LEVEL"
