#!/usr/bin/env bash
# Start the local triage model server (llama.cpp llama-server) and wait until /v1/models answers.
#
#   scripts/start_model_server.sh            # start in the background, wait, exit 0
#   scripts/start_model_server.sh --fg       # run in the foreground (Ctrl-C stops it)
#   scripts/start_model_server.sh --stop     # stop the server started from this checkout
#
# Used locally and by CI (ci_start_stack.sh). Runs the pinned llama.cpp release, downloaded to
# ~/.local/opt/llama.cpp/ on first use: the CPU build, or with GPU layers the CUDA build plus its
# bundled CUDA runtime (needs only the NVIDIA driver). Settings (all optional):
#   TRIAGE_GGUF        model file             (default: the champion in models/champion.txt,
#                      downloaded from its private HF repo on first use; without a champion,
#                      the stock models/Qwen3.5-4B-Q4_K_M.gguf)
#   TRIAGE_LORA        GGUF LoRA adapter on top of the model (default: none)
#   TRIAGE_ALIAS       model id in the API    (default complaint-triage)
#   TRIAGE_PORT        port                   (default 8080)
#   TRIAGE_THREADS     generation threads     (default 4: physical cores; see docs/serving.md)
#   TRIAGE_CTX         context size           (default 2048)
#   TRIAGE_GPU_LAYERS  layers on the GPU      (default auto: 99 if nvidia-smi sees a GPU, else 0)
#   LLAMA_SERVER_BIN   path to llama-server   (default: the pinned release, not one on PATH)
#   LLAMA_CPP_BUILD    release to install     (default b13565)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CHAMPION_TXT="$ROOT/models/champion.txt"

# models/champion.txt holds OWNER/REPO@COMMIT/FILE (written by scripts/promote.py). Prints the
# local path of that GGUF, downloading the pinned commit into models/ if it is not there yet.
champion_gguf() {
  local pointer repo_rev file repo rev
  pointer="$(tr -d '[:space:]' <"$CHAMPION_TXT")"
  repo_rev="${pointer%/*}"
  file="${pointer##*/}"
  repo="${repo_rev%@*}"
  rev="${repo_rev##*@}"
  if [[ ! -f "$ROOT/models/$file" ]]; then
    echo "downloading champion $repo@$rev $file" >&2
    (cd "$ROOT" && uv run --quiet hf download "$repo" "$file" --revision "$rev" \
      --local-dir models >/dev/null)
  fi
  echo "$ROOT/models/$file"
}

if [[ -n "${TRIAGE_GGUF:-}" ]]; then
  GGUF="$TRIAGE_GGUF"
elif [[ -f "$CHAMPION_TXT" && "${1:-}" != "--stop" ]]; then
  GGUF="$(champion_gguf)"
else
  GGUF="$ROOT/models/Qwen3.5-4B-Q4_K_M.gguf"
fi
ALIAS="${TRIAGE_ALIAS:-complaint-triage}"
PORT="${TRIAGE_PORT:-8080}"
THREADS="${TRIAGE_THREADS:-4}"
CTX="${TRIAGE_CTX:-2048}"
BUILD="${LLAMA_CPP_BUILD:-b13565}"
CUDA_VERSION=13.5
GPU_LAYERS="${TRIAGE_GPU_LAYERS:-auto}"
if [[ "$GPU_LAYERS" == auto ]]; then
  if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
    GPU_LAYERS=99
  else
    GPU_LAYERS=0
  fi
fi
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

# Downloads one release archive and unpacks it into $2, dropping $3 leading path components.
fetch_release() {
  local tgz
  tgz="$(mktemp --suffix=.tar.gz)"
  curl -fsSL -o "$tgz" "https://github.com/ggml-org/llama.cpp/releases/download/$BUILD/$1"
  mkdir -p "$2"
  tar -xzf "$tgz" -C "$2" --strip-components="$3"
  rm -f "$tgz"
}

# A llama-server on PATH is not used: it may be another build, and its libggml would not match.
find_bin() {
  if [[ -n "${LLAMA_SERVER_BIN:-}" ]]; then echo "$LLAMA_SERVER_BIN"; return; fi
  local base="$HOME/.local/opt/llama.cpp" dir
  if [[ "$GPU_LAYERS" == 0 ]]; then
    dir="$base/llama-$BUILD"
    if [[ ! -x "$dir/llama-server" ]]; then
      echo "installing llama.cpp $BUILD (CPU build) to $dir" >&2
      fetch_release "llama-$BUILD-bin-ubuntu-x64.tar.gz" "$base" 0
    fi
  else
    dir="$base/llama-$BUILD-cuda-$CUDA_VERSION"
    if [[ ! -x "$dir/llama-server" ]]; then
      echo "installing llama.cpp $BUILD (CUDA $CUDA_VERSION build + runtime) to $dir" >&2
      fetch_release "llama-$BUILD-bin-ubuntu-cuda-$CUDA_VERSION-x64.tar.gz" "$dir" 1
      fetch_release "cudart-llama-$BUILD-bin-ubuntu-cuda-$CUDA_VERSION-x64.tar.gz" "$dir" 1
    fi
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
# Load the release's own libraries (and the bundled CUDA runtime) before anything on the
# caller's LD_LIBRARY_PATH, such as another llama.cpp build's libggml.
LD_LIBRARY_PATH="$(dirname "$BIN")${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LD_LIBRARY_PATH
if ldd "$BIN" | grep -q 'libgomp.so.1 => not found'; then
  die "llama-server needs libgomp.so.1: sudo apt-get install -y libgomp1"
fi

# --reasoning off: Qwen3.5 thinks by default and spends the 120-token budget before any JSON.
# --cache-ram 0: no host-RAM prompt cache (8 GB by default); the slot still reuses the system
#   prompt prefix between requests. -np 1: one request at a time, as the API serializes triage.
# -ngl: layers offloaded to the GPU (99 = all; the 4B Q4_K_M needs about 2.9 GB of VRAM).
ARGS=(-m "$GGUF" -a "$ALIAS" -c "$CTX" -np 1 -t "$THREADS" -ngl "$GPU_LAYERS" --cache-ram 0
      --reasoning off --host 0.0.0.0 --port "$PORT")
# TRIAGE_LORA: optional GGUF LoRA adapter applied on top of the model (convert_lora_to_gguf.py).
if [[ -n "${TRIAGE_LORA:-}" ]]; then
  ARGS+=(--lora "$TRIAGE_LORA")
fi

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
echo "llama-server pid $(cat "$PID_FILE") ($GPU_LAYERS GPU layers), log $LOG_FILE"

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
