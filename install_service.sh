#!/bin/zsh
# Run the web UI automatically on this Mac: starts at login, restarts if it crashes,
# and stops the Mac idle-sleeping while it runs.   Usage: ./install_service.sh [port]
# Remove with:  launchctl bootout gui/$(id -u)/local.video-enhancer && rm ~/Library/LaunchAgents/local.video-enhancer.plist
set -e
cd "$(dirname "$0")"
DIR=$PWD; PORT=${1:-8080}
LABEL=local.video-enhancer
PLIST=$HOME/Library/LaunchAgents/$LABEL.plist
mkdir -p logs "$HOME/Library/LaunchAgents"
cat > "$PLIST" <<PL
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>Label</key><string>$LABEL</string>
  <key>ProgramArguments</key><array>
    <string>/usr/bin/caffeinate</string><string>-i</string>
    <string>$DIR/.venv/bin/python</string><string>-u</string><string>$DIR/server.py</string>
    <string>--host</string><string>0.0.0.0</string><string>--port</string><string>$PORT</string>
  </array>
  <key>WorkingDirectory</key><string>$DIR</string>
  <key>EnvironmentVariables</key><dict>
    <key>PATH</key><string>/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin</string>
  </dict>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><true/>
  <key>StandardOutPath</key><string>$DIR/logs/server.log</string>
  <key>StandardErrorPath</key><string>$DIR/logs/server.log</string>
</dict></plist>
PL
launchctl bootout gui/$(id -u)/$LABEL 2>/dev/null || true
launchctl bootstrap gui/$(id -u) "$PLIST"
echo "Installed. Logs: $DIR/logs/server.log"
echo "On first start the login password is printed there:  grep -A3 'password' logs/server.log"
