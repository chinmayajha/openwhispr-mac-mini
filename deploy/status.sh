#!/usr/bin/env bash
set -euo pipefail
UID_NUM=$(id -u)
echo "=== LaunchAgents ==="
for svc in com.openwhispr.tailscaled com.openwhispr.cleanup com.openwhispr.summarizer com.openwhispr.api; do
  state=$(launchctl print "gui/$UID_NUM/$svc" 2>/dev/null | grep -E "^\s*(state|pid) =" | tr '\n' ' ' | xargs || echo "not loaded")
  printf "  %-28s %s\n" "$svc" "$state"
done
echo ""
echo "=== Local Health ==="
printf "  API (8765):        "; curl -sf -A "OpenAI File Downloader, XaiImageApiFetch/1.0" http://127.0.0.1:8765/health && echo "" || echo "unhealthy"
printf "  Cleanup (8766):    "; curl -sf -A "OpenAI File Downloader, XaiImageApiFetch/1.0" http://127.0.0.1:8766/health && echo "" || echo "unhealthy"
printf "  Summarizer (8767): "; curl -sf -A "OpenAI File Downloader, XaiImageApiFetch/1.0" http://127.0.0.1:8767/health && echo "" || echo "not configured / sleeping"
echo ""
echo "=== Tailscale Funnel (Permanent Static HTTPS) ==="
"$HOME/openwhispr-server/deploy/ts" funnel status 2>&1 || true
echo ""
echo "=== Unified Memory Footprint ==="
for pair in "openwhispr_server.cli:openwhispr_server" "8766:llama-cleanup(8766)" "8767:llama-summarizer(8767)" "tailscaled:tailscaled"; do
  pat="${pair%%:*}"
  lbl="${pair##*:}"
  pid=$(pgrep -f "$pat" | head -n 1 || true)
  if [ -n "$pid" ]; then
    fp=$(vmmap -summary "$pid" 2>/dev/null | grep "Physical footprint:" | head -n 1 | xargs || true)
    printf "  %-26s (pid %s): %s\n" "$lbl" "$pid" "$fp"
  fi
done
