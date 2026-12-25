# Xbox AI Partner — Synology NAS (星际蜗牛 D 款 / J1900 x86_64 & ARM64) Docker Image
FROM python:3.12-slim-bookworm

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    DISPLAY=:99 \
    XBOX_BROWSER_CHANNEL=chromium \
    XBOX_PROFILE_DIR=/data/browser-profile \
    XBOX_CUSTOM_BOTS_DIR=/data/custom_bots \
    PLAYWRIGHT_BROWSERS_PATH=/ms-playwright

# Lightweight Xvfb + noVNC (for one-time Microsoft login) + VA-API libs (optional Intel iGPU)
RUN apt-get update && apt-get install -y --no-install-recommends \
    xvfb \
    x11vnc \
    novnc \
    websockify \
    fluxbox \
    dbus-x11 \
    fonts-noto-cjk \
    libva2 \
    libva-drm2 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python package + Playwright Chromium
COPY pyproject.toml requirements.txt README.md ./
COPY src/ ./src/
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir . \
    && playwright install --with-deps chromium \
    && rm -rf /var/lib/apt/lists/*

COPY docker/entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh \
    && mkdir -p /data/browser-profile /data/custom_bots

# 8080: Mobile Web Console | 6080: noVNC (one-time Microsoft login)
EXPOSE 8080 6080

ENTRYPOINT ["/entrypoint.sh"]
