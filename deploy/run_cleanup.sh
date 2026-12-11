#!/usr/bin/env bash
set -euo pipefail
export PATH="$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin"
MODEL_PATH="${OPENWHISPR_CLEANUP_GGUF:-$HOME/openwhispr-server/models/openwhispr-text-edit-0.8b-v1-Q8_0.gguf}"
PORT="${OPENWHISPR_CLEANUP_PORT:-8766}"
exec "$HOME/openwhispr-server/bin/llama-server" \
  -m "$MODEL_PATH" \
  --host 127.0.0.1 \
  --port "$PORT" \
  -ngl 99 \
  -c 4096 \
  -np 1 \
  --reasoning-budget 0
