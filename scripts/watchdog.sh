#!/bin/zsh
# Periodic watchdog (run every 60s via launchd com.local.baremetal-watchdog)
# Ensures:
#   1. baremetal (:8081) is running and healthy; restarts it even if quit/booted-out.
#   2. pi-slack-bridge is running with a live, fresh Slack Socket Mode connection.

set -u

UID_NUM=$(id -u)
BM_LABEL="com.local.qwen4flash-server"
BM_PLIST="$HOME/Library/LaunchAgents/${BM_LABEL}.plist"
SLACK_LABEL="com.local.pi-slack-bridge"
SLACK_PLIST="$HOME/Library/LaunchAgents/${SLACK_LABEL}.plist"
SLACK_HEALTH="$HOME/.pi/agent/slack-bridge/health.json"
SWITCH_LOCK="/tmp/baremetal-switching.lock"
NO_AUTORESTART_FLAG="$HOME/.baremetal-no-autorestart"
LOG_FILE="$HOME/Library/Logs/baremetal-watchdog.log"

ts() { date -u +"%Y-%m-%dT%H:%M:%SZ"; }
log() { echo "[$(ts)] $*" >> "$LOG_FILE"; }

# Keep log file bounded (~500 lines)
if [ -f "$LOG_FILE" ] && [ "$(wc -l < "$LOG_FILE" 2>/dev/null || echo 0)" -gt 1000 ]; then
  tail -n 400 "$LOG_FILE" > "${LOG_FILE}.tmp" && mv "${LOG_FILE}.tmp" "$LOG_FILE"
fi

# --- 1. Check baremetal (:8081) ---
SKIP_BM=0
if [ -f "$NO_AUTORESTART_FLAG" ]; then
  SKIP_BM=1
fi
if [ "$SKIP_BM" -eq 0 ] && [ -f "$SWITCH_LOCK" ]; then
  LOCK_AGE=$(( $(date +%s) - $(stat -f %m "$SWITCH_LOCK" 2>/dev/null || echo 0) ))
  if [ "$LOCK_AGE" -lt 90 ]; then
    SKIP_BM=1
  else
    rm -f "$SWITCH_LOCK"
  fi
fi

check_baremetal() {
  local body
  body=$(curl -sf --max-time 3 http://127.0.0.1:8081/health 2>/dev/null || true)
  [ -n "$body" ] && echo "$body" | grep -q '"engine":"baremetal"' && echo "$body" | grep -qE '"status":"(ready|loading|warming)"'
}

if [ "$SKIP_BM" -eq 0 ]; then
  if ! check_baremetal; then
    sleep 3
    if ! check_baremetal; then
      log "baremetal unhealthy/stopped on :8081 — restarting ${BM_LABEL}"
      if [ -f "$BM_PLIST" ]; then
        launchctl enable "gui/${UID_NUM}/${BM_LABEL}" 2>/dev/null || true
        if launchctl print "gui/${UID_NUM}/${BM_LABEL}" >/dev/null 2>&1; then
          launchctl kickstart -k "gui/${UID_NUM}/${BM_LABEL}" >> "$LOG_FILE" 2>&1 || true
        else
          # Free :8081 if a stale non-launchd listener holds it
          PIDS=$(lsof -ti tcp:8081 -sTCP:LISTEN 2>/dev/null || true)
          [ -n "$PIDS" ] && echo "$PIDS" | xargs kill 2>/dev/null && sleep 1
          launchctl bootstrap "gui/${UID_NUM}" "$BM_PLIST" >> "$LOG_FILE" 2>&1 || true
        fi
      else
        log "ERROR: missing $BM_PLIST"
      fi
    fi
  fi
fi

# --- 2. Check pi-slack-bridge + live Slack connection ---
SLACK_OK=0
if [ -f "$SLACK_HEALTH" ]; then
  SLACK_STATUS=$(python3 - "$SLACK_HEALTH" <<'PY' 2>/dev/null
import json, os, sys, time
from datetime import datetime, timezone

try:
    with open(sys.argv[1]) as f:
        h = json.load(f)
    pid = int(h.get("pid") or 0)
    if pid <= 0:
        print("NO_PID"); sys.exit(0)
    os.kill(pid, 0)  # raises OSError if process dead
    connected = bool(h.get("connected"))
    now = time.time()
    ts_str = h.get("lastHeartbeatAt") or h.get("updatedAt") or h.get("startedAt")
    age = 999999
    if ts_str:
        dt = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
        age = now - dt.timestamp()
    if connected and age < 180:
        print(f"OK pid={pid} age={int(age)}s")
    else:
        print(f"STALE connected={connected} age={int(age)}s pid={pid}")
except ProcessLookupError:
    print("DEAD_PID")
except Exception as e:
    print(f"ERR:{e}")
PY
)
  case "$SLACK_STATUS" in
    OK*) SLACK_OK=1 ;;
    *) log "pi-slack-bridge unhealthy (${SLACK_STATUS}) — restarting ${SLACK_LABEL}" ;;
  esac
else
  log "pi-slack-bridge missing health.json — ensuring ${SLACK_LABEL} is running"
fi

if [ "$SLACK_OK" -eq 0 ]; then
  if [ -f "$SLACK_PLIST" ]; then
    launchctl enable "gui/${UID_NUM}/${SLACK_LABEL}" 2>/dev/null || true
    if launchctl print "gui/${UID_NUM}/${SLACK_LABEL}" >/dev/null 2>&1; then
      launchctl kickstart -k "gui/${UID_NUM}/${SLACK_LABEL}" >> "$LOG_FILE" 2>&1 || true
    else
      launchctl bootstrap "gui/${UID_NUM}" "$SLACK_PLIST" >> "$LOG_FILE" 2>&1 || true
    fi
  else
    log "ERROR: missing $SLACK_PLIST"
  fi
fi

exit 0
