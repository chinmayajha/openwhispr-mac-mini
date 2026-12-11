#!/usr/bin/env bash
# Update OpenWhispr Desktop on macOS to point to a new Mac mini HTTPS URL (e.g., after upgrading to a permanent domain).
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
if [ "$#" -ne 1 ]; then
  echo "Usage: $0 <https://your-endpoint-url>" >&2
  exit 1
fi
NEW_URL="${1%/}"
CRED="$HOME/.config/openwhispr-client/credentials.env"
tmp=$(mktemp)
grep -v '^OPENWHISPR_HTTPS_URL=' "$CRED" > "$tmp"
printf 'OPENWHISPR_HTTPS_URL=%s\n' "$NEW_URL" >> "$tmp"
mv "$tmp" "$CRED"
chmod 600 "$CRED"

pkill -f "/Applications/OpenWhispr.app/Contents/MacOS/OpenWhispr" 2>/dev/null || true
sleep 1
/Applications/OpenWhispr.app/Contents/MacOS/OpenWhispr --remote-debugging-port=9229 >/dev/null 2>&1 &
for _ in $(seq 1 20); do
  if curl -sf -A "OpenAI File Downloader, XaiImageApiFetch/1.0" http://127.0.0.1:9229/json/list >/dev/null 2>&1; then
    break
  fi
  sleep 0.5
done
"$SCRIPT_DIR/../server/.venv/bin/python" \
  "$SCRIPT_DIR/configure_openwhispr_mac.py" 9229
pkill -f "/Applications/OpenWhispr.app/Contents/MacOS/OpenWhispr" 2>/dev/null || true
sleep 1
open -a OpenWhispr
echo "Updated OpenWhispr Desktop to $NEW_URL/v1 and relaunched cleanly."
