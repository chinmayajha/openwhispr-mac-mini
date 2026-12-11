#!/usr/bin/env bash
set -euo pipefail

SECRETS_FILE="${OPENWHISPR_SECRETS_FILE:-$HOME/.config/openwhispr-server/secrets.env}"
MODE="add"
ACCOUNT=""

if [ "${1:-}" = "--remove" ]; then
  MODE="remove"
  ACCOUNT="${2:-}"
elif [ "${1:-}" = "--list" ]; then
  MODE="list"
else
  ACCOUNT="${1:-}"
fi

if [ "$MODE" != "list" ] && [ -z "$ACCOUNT" ]; then
  echo "Usage: $0 <account_name> | --remove <account_name> | --list" >&2
  exit 1
fi

if [ ! -f "$SECRETS_FILE" ]; then
  echo "Missing $SECRETS_FILE" >&2
  exit 1
fi

PYTHON_BIN="${OPENWHISPR_PYTHON:-$HOME/openwhispr-server/.venv/bin/python}"
[ -x "$PYTHON_BIN" ] || PYTHON_BIN="$(command -v python3)"

"$PYTHON_BIN" - "$SECRETS_FILE" "$MODE" "$ACCOUNT" << 'PY'
import os, re, secrets, sys

secrets_file, mode, raw_acct = sys.argv[1], sys.argv[2], sys.argv[3]
acct = re.sub(r"[^a-zA-Z0-9_-]+", "-", raw_acct.strip()).strip("-_").lower()[:48]
if mode != "list" and not acct:
    raise SystemExit("Invalid account name")

lines = open(secrets_file, encoding="utf-8").read().splitlines()
pairs: list[tuple[str, str]] = []
other_lines: list[str] = []
for line in lines:
    if line.startswith("OPENWHISPR_API_KEYS="):
        val = line.split("=", 1)[1].strip().strip("'\"")
        for item in val.split(","):
            a, sep, k = item.strip().partition(":")
            if sep and k.strip():
                pairs.append((a.strip(), k.strip()))
    else:
        other_lines.append(line)

if mode == "list":
    print("Configured multi-account keys:", [a for a, _ in pairs])
    raise SystemExit(0)

pairs = [(a, k) for a, k in pairs if a != acct]
new_key = None
if mode == "add":
    new_key = f"owk_{secrets.token_urlsafe(24)}"
    pairs.append((acct, new_key))

if pairs:
    other_lines.append("OPENWHISPR_API_KEYS=" + ",".join(f"{a}:{k}" for a, k in pairs))

tmp = secrets_file + ".tmp"
with open(tmp, "w", encoding="utf-8") as fh:
    fh.write("\n".join(other_lines) + "\n")
os.chmod(tmp, 0o600)
os.replace(tmp, secrets_file)

if mode == "add":
    print(f"Account:  {acct}")
    print(f"API Key:  {new_key}")
    print(f"Vault:    accounts/{acct}/YYYY-MM-DD.md")
else:
    print(f"Removed account key: {acct}")
PY

if [ "$MODE" != "list" ] && command -v launchctl >/dev/null 2>&1; then
  UID_NUM="$(id -u)"
  launchctl kickstart -k "gui/$UID_NUM/com.openwhispr.api" >/dev/null 2>&1 || true
  echo "Restarted com.openwhispr.api"
fi
