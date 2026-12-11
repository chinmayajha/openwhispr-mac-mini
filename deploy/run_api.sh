#!/usr/bin/env bash
set -euo pipefail
export PATH="$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin"
CONFIG_FILE="$HOME/.config/openwhispr-server/secrets.env"
if [ ! -f "$CONFIG_FILE" ]; then
  echo "Missing $CONFIG_FILE" >&2
  exit 1
fi
set -a
# shellcheck source=/dev/null
source "$CONFIG_FILE"
set +a
exec "$HOME/openwhispr-server/.venv/bin/python" -m openwhispr_server.cli
