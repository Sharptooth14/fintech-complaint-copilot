#!/usr/bin/env bash
# Bring up what the safety and agent evals need, on top of a running Postgres and Qdrant
# (the GitHub Actions services, or `make up` locally), and wait until it is healthy.
#
#   scripts/ci_start_stack.sh                # migrate, fixture seed, ingest, MCP server
#   scripts/ci_start_stack.sh --with-api     # also the API on :8000 (smoke /health)
#   scripts/ci_start_stack.sh --with-model   # also llama-server for triage (Phase 6)
#   scripts/ci_start_stack.sh --stop         # stop the servers started from this checkout
#
# The evals run the agent and the API in-process, so only the MCP server must be up; triage
# stays on Gemini (cached) until Phase 6 switches it to the local model. Servers run in the
# background with pid and log files in .run/. Every step is timed; the whole script fails if
# the stack is not healthy within STACK_WAIT_S (default 120 s) per server.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUN_DIR="$ROOT/.run"
WAIT_S="${STACK_WAIT_S:-120}"
MCP_PORT="${MCP_PORT:-8765}"
API_PORT="${API_PORT:-8000}"
mkdir -p "$RUN_DIR"
cd "$ROOT"

stop() {
  local name
  for name in mcp api; do
    if [[ -f "$RUN_DIR/$name.pid" ]]; then
      kill "$(cat "$RUN_DIR/$name.pid")" 2>/dev/null || true
      rm -f "$RUN_DIR/$name.pid"
      echo "stopped $name"
    fi
  done
  scripts/start_model_server.sh --stop >/dev/null 2>&1 || true
}

if [[ "${1:-}" == --stop ]]; then
  stop
  exit 0
fi

WITH_API=0
WITH_MODEL=0
for arg in "$@"; do
  case "$arg" in
    --with-api) WITH_API=1 ;;
    --with-model) WITH_MODEL=1 ;;
    *) echo "unknown option: $arg" >&2; exit 2 ;;
  esac
done

T0=$SECONDS
step() {
  local label="$1"; shift
  local t=$SECONDS
  "$@"
  echo "[$((SECONDS - T0)) s] $label ($((SECONDS - t)) s)"
}

# start NAME HEALTH_URL CMD...: run CMD in the background, then poll HEALTH_URL.
start() {
  local name="$1" url="$2"; shift 2
  local log="$RUN_DIR/$name.log"
  "$@" >"$log" 2>&1 &
  echo $! >"$RUN_DIR/$name.pid"
  local deadline=$((SECONDS + WAIT_S))
  until curl -fsS "$url" >/dev/null 2>&1; do
    if ! kill -0 "$(cat "$RUN_DIR/$name.pid")" 2>/dev/null; then
      echo "$name exited during start-up; last log lines:" >&2
      tail -n 40 "$log" >&2
      exit 1
    fi
    if ((SECONDS > deadline)); then
      echo "$name not healthy after $WAIT_S s; last log lines:" >&2
      tail -n 40 "$log" >&2
      exit 1
    fi
    sleep 1
  done
}

step "migrations" uv run alembic upgrade head
step "fixture seed" uv run python scripts/seed.py --fixtures
step "policy ingest" uv run python scripts/ingest_policies.py
step "MCP server healthy" start mcp "http://127.0.0.1:$MCP_PORT/health" \
  uv run python -m mcp_server.server
if ((WITH_MODEL)); then
  step "model server healthy" scripts/start_model_server.sh
fi
if ((WITH_API)); then
  step "API healthy" start api "http://127.0.0.1:$API_PORT/health" \
    uv run uvicorn api.main:app --port "$API_PORT"
fi
echo "stack up in $((SECONDS - T0)) s"
