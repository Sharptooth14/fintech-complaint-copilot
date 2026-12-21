#!/usr/bin/env bash
# Start the local triage model server (llama.cpp llama-server) and wait until /v1/models answers.
#
#   scripts/start_model_server.sh            # start in the background, wait, exit 0
#   scripts/start_model_server.sh --fg       # run in the foreground (Ctrl-C stops it)
#   scripts/start_model_server.sh --stop     # stop the server started from this checkout
#
# Used locally and by CI (ci_start_stack.sh). If llama-server is not installed, the pinned CPU
# release is downloaded to ~/.local/opt/llama.cpp/<build>. Settings (all optional):
#   TRIAGE_GGUF        model file             (default models/Qwen3.5-2B-Q4_K_M.gguf)
#   TRIAGE_ALIAS       model id in the API    (default complaint-triage)
#   TRIAGE_PORT        port                   (default 8080)
#   TRIAGE_THREADS     generation threads     (default 4: physical cores; see docs/serving.md)
#   TRIAGE_CTX         context size           (default 2048)
#   LLAMA_SERVER_BIN   path to llama-server   (default: on PATH, else the pinned release)
#   LLAMA_CPP_BUILD    release to install     (default b13565)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
GGUF="${TRIAGE_GGUF:-$ROOT/models/Qwen3.5-2B-Q4_K_M.gguf}"
ALIAS="${TRIAGE_ALIAS:-complaint-triage}"
PORT="${TRIAGE_PORT:-8080}"
THREADS="${TRIAGE_THREADS:-4}"
CTX="${TRIAGE_CTX:-2048}"
BUILD="${LLAMA_CPP_BUILD:-b13565}"
RUN_DIR="$ROOT/.run"
PID_FILE="$RUN_DIR/llama-server.pid"
LOG_FILE="$RUN_DIR/llama-server.log"
WAIT_S="${TRIAGE_WAIT_S:-120}"

die() { echo "start_model_server: $*" >&2; exit 1; }

stop_server() {
  if [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
    kill "$(cat "$PID_FILE")"
    echo "stopped llama-server (pid $(cat "$PID_FILE"))"
  else
    echo "no llama-server running from this checkout"
  fi
  rm -f "$PID_FILE"
}

find_bin() {
  if [[ -n "${LLAMA_SERVER_BIN:-}" ]]; then echo "$LLAMA_SERVER_BIN"; return; fi
  if command -v llama-server >/dev/null 2>&1; then command -v llama-server; return; fi
  local dir="$HOME/.local/opt/llama.cpp/llama-$BUILD"
  if [[ ! -x "$dir/llama-server" ]]; then
    echo "installing llama.cpp $BUILD (CPU build) to $dir" >&2
    mkdir -p "$HOME/.local/opt/llama.cpp"
    local tgz="$HOME/.local/opt/llama.cpp/llama-$BUILD.tar.gz"
    curl -fsSL -o "$tgz" \
      "https://github.com/ggml-org/llama.cpp/releases/download/$BUILD/llama-$BUILD-bin-ubuntu-x64.tar.gz"
    tar -xzf "$tgz" -C "$HOME/.local/opt/llama.cpp"
    rm -f "$tgz"
  fi
  echo "$dir/llama-server"
}

case "${1:-}" in
  --stop) stop_server; exit 0 ;;
  --fg|"") ;;
  *) die "unknown argument: $1 (use --fg or --stop)" ;;
esac

[[ -f "$GGUF" ]] || die "model not found: $GGUF (see docs/serving.md for the download)"
BIN="$(find_bin)"
if ldd "$BIN" | grep -q 'libgomp.so.1 => not found'; then
  die "llama-server needs libgomp.so.1: sudo apt-get install -y libgomp1"
fi

# --reasoning off: Qwen3.5 thinks by default and spends the 120-token budget before any JSON.
# --cache-ram 0: no host-RAM prompt cache (8 GB by default); the slot still reuses the system
#   prompt prefix between requests. -np 1: one request at a time, as the API serializes triage.
ARGS=(-m "$GGUF" -a "$ALIAS" -c "$CTX" -np 1 -t "$THREADS" --cache-ram 0 --reasoning off
      --host 0.0.0.0 --port "$PORT")

if [[ "${1:-}" == "--fg" ]]; then
  exec "$BIN" "${ARGS[@]}"
fi

if curl -sf "http://localhost:$PORT/v1/models" >/dev/null; then
  echo "a server already answers on :$PORT; not starting another"
  exit 0
fi
mkdir -p "$RUN_DIR"
nohup "$BIN" "${ARGS[@]}" >"$LOG_FILE" 2>&1 &
echo $! >"$PID_FILE"
echo "llama-server pid $(cat "$PID_FILE"), log $LOG_FILE"

for _ in $(seq "$WAIT_S"); do
  if curl -sf "http://localhost:$PORT/v1/models" >/dev/null; then
    echo "ready: http://localhost:$PORT/v1 (model $ALIAS)"
    exit 0
  fi
  kill -0 "$(cat "$PID_FILE")" 2>/dev/null || { tail -20 "$LOG_FILE" >&2; die "llama-server exited"; }
  sleep 1
done
tail -20 "$LOG_FILE" >&2
die "llama-server did not answer /v1/models within ${WAIT_S}s"
