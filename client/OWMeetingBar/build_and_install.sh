#!/usr/bin/env bash
set -euo pipefail

SRC_DIR="$(cd "$(dirname "$0")" && pwd)"
APP_DIR="/Applications/OWMeetingBar.app"
BIN_DIR="$APP_DIR/Contents/MacOS"
PLIST_PATH="$HOME/Library/LaunchAgents/com.openwhispr.meetingbar.plist"

echo "==> Running RightOptionDoubleTapDetector unit tests..."
TMP_TEST="$(mktemp -t ow_dt_test)"
trap 'rm -f "$TMP_TEST"' EXIT
swiftc -O "$SRC_DIR/DoubleTapDetector.swift" "$SRC_DIR/test_double_tap.swift" -o "$TMP_TEST"
"$TMP_TEST"

echo "==> Stopping existing OWMeetingBar (if running)..."
launchctl bootout "gui/$(id -u)/com.openwhispr.meetingbar" 2>/dev/null || true
pkill -x OWMeetingBar 2>/dev/null || true

echo "==> Compiling OWMeetingBar.app..."
mkdir -p "$BIN_DIR"
swiftc -O \
  -framework AppKit \
  -framework CoreGraphics \
  -framework UserNotifications \
  "$SRC_DIR/DoubleTapDetector.swift" \
  "$SRC_DIR/MeetingPipeline.swift" \
  "$SRC_DIR/AppDelegate.swift" \
  "$SRC_DIR/main.swift" \
  -o "$BIN_DIR/OWMeetingBar"

cp "$SRC_DIR/Info.plist" "$APP_DIR/Contents/Info.plist"
codesign --force --deep --sign - "$APP_DIR"

echo "==> Installing auto-start LaunchAgent..."
mkdir -p "$HOME/Library/LaunchAgents"
cat > "$PLIST_PATH" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>com.openwhispr.meetingbar</string>
    <key>ProgramArguments</key>
    <array>
        <string>$BIN_DIR/OWMeetingBar</string>
    </array>
    <key>RunAtLoad</key>
    <true/>
    <key>KeepAlive</key>
    <true/>
    <key>StandardOutPath</key>
    <string>$HOME/Library/Logs/ow-meeting-bar.log</string>
    <key>StandardErrorPath</key>
    <string>$HOME/Library/Logs/ow-meeting-bar.log</string>
</dict>
</plist>
EOF

launchctl bootstrap "gui/$(id -u)" "$PLIST_PATH"
sleep 1
ps -o pid,rss,vsz,command -p "$(pgrep -x OWMeetingBar)"
echo "==> Installed /Applications/OWMeetingBar.app cleanly!"
