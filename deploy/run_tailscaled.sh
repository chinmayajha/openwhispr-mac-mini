#!/usr/bin/env bash
set -euo pipefail
STATE_DIR="$HOME/.config/openwhispr-server/tailscale"
mkdir -p "$STATE_DIR"
chmod 700 "$STATE_DIR"
exec "$HOME/openwhispr-server/bin/tailscaled" \
  --tun=userspace-networking \
  --state="$STATE_DIR/tailscaled.state" \
  --socket="$STATE_DIR/tailscaled.sock"
