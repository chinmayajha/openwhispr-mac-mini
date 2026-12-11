#!/usr/bin/env bash
set -euo pipefail
export PATH="$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin"
CONFIG_FILE="$HOME/.config/openwhispr-server/secrets.env"
if [ -f "$CONFIG_FILE" ]; then
  set -a
  # shellcheck source=/dev/null
  source "$CONFIG_FILE"
  set +a
fi

MODEL_PATH="${OPENWHISPR_SUMMARIZER_GGUF:?OPENWHISPR_SUMMARIZER_GGUF must be set in secrets.env}"
PORT="${OPENWHISPR_SUMMARIZER_PORT:-8767}"
CTX="${OPENWHISPR_SUMMARIZER_CTX:-24576}"
KV_TYPE="${OPENWHISPR_SUMMARIZER_KV_TYPE:-q8_0}"
IDLE_SLEEP="${OPENWHISPR_SUMMARIZER_SLEEP_IDLE_SEC:-300}"

ARGS=(
  -m "$MODEL_PATH"
  --host 127.0.0.1
  --port "$PORT"
  -ngl 99
  -c "$CTX"
  -np 1
  -fa on
  -ctk "$KV_TYPE"
  -ctv "$KV_TYPE"
  --reasoning off
  --jinja
  --no-warmup
)
if [ "$IDLE_SLEEP" -gt 0 ] 2>/dev/null; then
  ARGS+=(--sleep-idle-seconds "$IDLE_SLEEP")
fi

exec "$HOME/openwhispr-server/bin/llama-server" "${ARGS[@]}"
