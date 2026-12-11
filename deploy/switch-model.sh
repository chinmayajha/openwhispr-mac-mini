#!/usr/bin/env bash
set -euo pipefail
if [ "$#" -ne 1 ]; then
  echo "Usage: $0 <cohere-transcribe-2.0-6bit|cohere-transcribe-2.0-nano-6bit|qwen3-asr-1.7b-6bit|cohere-transcribe-2.0-6bit-clean>" >&2
  exit 1
fi
MODEL="$1"
CFG="$HOME/.config/openwhispr-server/secrets.env"
tmp=$(mktemp)
grep -v '^OPENWHISPR_ASR_MODEL_ID=' "$CFG" > "$tmp"
printf 'OPENWHISPR_ASR_MODEL_ID=%s\n' "$MODEL" >> "$tmp"
mv "$tmp" "$CFG"
chmod 600 "$CFG"
launchctl kickstart -k "gui/$(id -u)/com.openwhispr.api"
echo "Switched default ASR model to $MODEL and restarted com.openwhispr.api."
