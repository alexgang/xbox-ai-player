#!/usr/bin/env bash
set -euo pipefail

export DISPLAY="${DISPLAY:-:99}"
SCREEN_RES="${VNC_RESOLUTION:-960x540x16}"
WEB_PORT="${WEB_PORT:-8080}"
VNC_PORT="${VNC_PORT:-6080}"
VIEWPORT_W="${XBOX_VIEWPORT_WIDTH:-960}"
VIEWPORT_H="${XBOX_VIEWPORT_HEIGHT:-540}"
CONTROL_HZ="${XBOX_CONTROL_HZ:-30}"

mkdir -p "${XBOX_PROFILE_DIR:-/data/browser-profile}" "${XBOX_CUSTOM_BOTS_DIR:-/data/custom_bots}"

# Clean up any stale X lock left after an ungraceful NAS reboot
rm -f /tmp/.X99-lock /tmp/.X11-unix/X99

echo "[NAS-Boot] Starting virtual display Xvfb (${SCREEN_RES})..."
Xvfb "${DISPLAY}" -screen 0 "${SCREEN_RES}" -ac +extension GLX +render -noreset &
XVFB_PID=$!
sleep 1

echo "[NAS-Boot] Starting fluxbox window manager..."
fluxbox >/dev/null 2>&1 &

VNC_AUTH_ARGS="-nopw"
if [[ -n "${VNC_PASSWORD:-}" ]]; then
    mkdir -p /root/.vnc
    x11vnc -storepasswd "${VNC_PASSWORD}" /root/.vnc/passwd >/dev/null
    VNC_AUTH_ARGS="-rfbauth /root/.vnc/passwd"
fi

echo "[NAS-Boot] Starting x11vnc + noVNC on port ${VNC_PORT}..."
# shellcheck disable=SC2086
x11vnc -display "${DISPLAY}" -forever -shared -rfbport 5900 ${VNC_AUTH_ARGS} >/dev/null 2>&1 &
websockify --web /usr/share/novnc "${VNC_PORT}" localhost:5900 >/dev/null 2>&1 &

cleanup() {
    echo "[NAS-Shutdown] Stopping services cleanly..."
    kill "${XVFB_PID}" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

echo "[NAS-Boot] Starting Xbox AI Mobile Web Console on http://0.0.0.0:${WEB_PORT} ..."
exec xbox-ai-player \
    --browser chromium \
    --profile-dir "${XBOX_PROFILE_DIR:-/data/browser-profile}" \
    serve \
    --host 0.0.0.0 \
    --port "${WEB_PORT}" \
    --vnc-port "${VNC_PORT}" \
    --viewport-width "${VIEWPORT_W}" \
    --viewport-height "${VIEWPORT_H}" \
    --control-hz "${CONTROL_HZ}"
