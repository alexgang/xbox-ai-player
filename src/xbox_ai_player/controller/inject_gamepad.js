(() => {
  if (window.__AI_GAMEPAD_INSTALLED__) {
    return;
  }
  window.__AI_GAMEPAD_INSTALLED__ = true;

  const cfg = Object.assign(
    {
      slot: 0,
      preservePhysical: true,
      showHud: true,
    },
    window.__AI_GAMEPAD_CONFIG__ || {}
  );

  function createEmptyButtons() {
    return Array.from({ length: 17 }, () => ({
      pressed: false,
      touched: false,
      value: 0.0,
    }));
  }

  const state = {
    connected: true,
    axes: [0.0, 0.0, 0.0, 0.0],
    buttons: createEmptyButtons(),
    timestamp: performance.now(),
  };

  // W3C Standard Gamepad compatible object
  const virtualGamepad = {
    id: "Xbox 360 Controller (XInput STANDARD GAMEPAD)",
    get index() {
      return cfg.slot;
    },
    get connected() {
      return state.connected;
    },
    mapping: "standard",
    get axes() {
      return state.axes;
    },
    get buttons() {
      return state.buttons;
    },
    get timestamp() {
      return state.timestamp;
    },
    hapticActuators: [],
    vibrationActuator: null,
  };

  // Patch navigator.getGamepads in MAIN world
  const proto = Object.getPrototypeOf(navigator);
  const origGetGamepads =
    (proto && typeof proto.getGamepads === "function"
      ? proto.getGamepads
      : navigator.getGamepads
    )?.bind(navigator) || (() => []);

  function patchedGetGamepads() {
    const nativePads = origGetGamepads ? Array.from(origGetGamepads() || []) : [];
    const maxLen = Math.max(4, nativePads.length, cfg.slot + 1);
    const out = new Array(maxLen).fill(null);

    if (cfg.preservePhysical) {
      for (let i = 0; i < nativePads.length; i++) {
        if (nativePads[i]) {
          out[i] = nativePads[i];
        }
      }
    }

    if (state.connected) {
      // Keep timestamp fresh so Xbox Remote Play WebRTC loop never treats pad as stale
      state.timestamp = performance.now();
      out[cfg.slot] = virtualGamepad;
    } else if (out[cfg.slot] === virtualGamepad) {
      out[cfg.slot] = null;
    }

    return out;
  }

  try {
    Object.defineProperty(proto, "getGamepads", {
      value: patchedGetGamepads,
      configurable: true,
      writable: true,
    });
  } catch (_) {
    // Fallback to instance property
  }
  try {
    Object.defineProperty(navigator, "getGamepads", {
      value: patchedGetGamepads,
      configurable: true,
      writable: true,
    });
  } catch (_) {
    navigator.getGamepads = patchedGetGamepads;
  }

  function dispatchPadEvent(eventName) {
    let evt;
    try {
      evt = new GamepadEvent(eventName, { gamepad: virtualGamepad });
    } catch (_) {
      evt = new Event(eventName);
      Object.defineProperty(evt, "gamepad", {
        value: virtualGamepad,
        enumerable: true,
      });
    }
    window.dispatchEvent(evt);
  }

  // Optional lightweight non-interactive overlay HUD for debugging & co-op callouts
  let hudEl = null;
  let hudMeta = {
    status: "READY",
    tactic: "-",
    callout: "-",
    latency: "-",
  };

  function ensureHud() {
    if (!cfg.showHud || !document.body) {
      return null;
    }
    if (hudEl && document.body.contains(hudEl)) {
      return hudEl;
    }
    hudEl = document.createElement("div");
    hudEl.id = "__xbox_ai_hud__";
    Object.assign(hudEl.style, {
      position: "fixed",
      left: "12px",
      bottom: "12px",
      zIndex: "2147483647",
      pointerEvents: "none",
      background: "rgba(10, 14, 22, 0.78)",
      color: "#e6f4ea",
      border: "1px solid rgba(52, 168, 83, 0.65)",
      borderRadius: "8px",
      padding: "8px 10px",
      fontFamily: "Consolas, Menlo, monospace",
      fontSize: "12px",
      lineHeight: "1.35",
      maxWidth: "360px",
      backdropFilter: "blur(4px)",
      whiteSpace: "pre-wrap",
    });
    document.body.appendChild(hudEl);
    renderHud();
    return hudEl;
  }

  const BTN_LABELS = [
    "A", "B", "X", "Y", "LB", "RB", "LT", "RT",
    "VIEW", "MENU", "LS", "RS", "UP", "DN", "LT_D", "RT_D", "GUIDE",
  ];

  function renderHud() {
    if (!cfg.showHud) return;
    const el = hudEl || ensureHud();
    if (!el) return;
    const pressed = [];
    for (let i = 0; i < state.buttons.length; i++) {
      if (state.buttons[i] && state.buttons[i].pressed) {
        pressed.push(BTN_LABELS[i] || String(i));
      }
    }
    const [lx, ly, rx, ry] = state.axes.map((v) => Number(v).toFixed(2));
    el.textContent =
      `[Xbox AI Pad #${cfg.slot}] ${hudMeta.status} (${hudMeta.latency})\n` +
      `L(${lx},${ly}) R(${rx},${ry}) BTN: ${pressed.length ? pressed.join("+") : "none"}\n` +
      `Tactic: ${hudMeta.tactic}\n` +
      `Order:  ${hudMeta.callout}`;
  }

  window.__AI_GAMEPAD__ = {
    setState(payload) {
      if (!payload) return;
      if (Array.isArray(payload.axes) && payload.axes.length === 4) {
        state.axes = payload.axes.map((v) => Math.max(-1, Math.min(1, Number(v) || 0)));
      }
      if (Array.isArray(payload.buttons) && payload.buttons.length === 17) {
        state.buttons = payload.buttons.map((b) => ({
          pressed: Boolean(b && b.pressed),
          touched: Boolean(b && (b.touched || b.pressed)),
          value: Math.max(0, Math.min(1, Number(b && b.value) || 0)),
        }));
      }
      state.timestamp = performance.now();
      renderHud();
    },
    reset() {
      state.axes = [0.0, 0.0, 0.0, 0.0];
      state.buttons = createEmptyButtons();
      state.timestamp = performance.now();
      renderHud();
    },
    connect() {
      state.connected = true;
      state.timestamp = performance.now();
      dispatchPadEvent("gamepadconnected");
      renderHud();
    },
    disconnect() {
      state.connected = false;
      state.timestamp = performance.now();
      dispatchPadEvent("gamepaddisconnected");
      renderHud();
    },
    setOverlay(info) {
      if (info && typeof info === "object") {
        hudMeta = Object.assign({}, hudMeta, info);
        renderHud();
      }
    },
    getState() {
      return {
        slot: cfg.slot,
        connected: state.connected,
        axes: state.axes.slice(),
        buttons: state.buttons.map((b) => Object.assign({}, b)),
        timestamp: state.timestamp,
      };
    },
  };

  // Fast <video> frame grabber for Xbox Remote Play WebRTC stream
  let cachedCanvas = null;
  let cachedCtx = null;

  function findPrimaryVideo() {
    const videos = Array.from(document.querySelectorAll("video"));
    let best = null;
    let bestArea = 0;
    for (const v of videos) {
      if (v.readyState >= 2 && v.videoWidth > 0 && v.videoHeight > 0) {
        const area = v.videoWidth * v.videoHeight;
        if (area > bestArea) {
          bestArea = area;
          best = v;
        }
      }
    }
    return best;
  }

  window.__AI_FRAME_GRABBER__ = {
    hasVideo() {
      return Boolean(findPrimaryVideo());
    },
    grab(targetWidth = 640, targetHeight = 360, quality = 0.68) {
      const video = findPrimaryVideo();
      if (!video) {
        return null;
      }
      if (!cachedCanvas) {
        cachedCanvas = document.createElement("canvas");
        cachedCtx = cachedCanvas.getContext("2d", { willReadFrequently: false });
      }
      if (cachedCanvas.width !== targetWidth || cachedCanvas.height !== targetHeight) {
        cachedCanvas.width = targetWidth;
        cachedCanvas.height = targetHeight;
      }
      try {
        cachedCtx.drawImage(video, 0, 0, targetWidth, targetHeight);
        const dataUrl = cachedCanvas.toDataURL("image/jpeg", quality);
        return {
          base64: dataUrl.split(",")[1],
          videoWidth: video.videoWidth,
          videoHeight: video.videoHeight,
          width: targetWidth,
          height: targetHeight,
        };
      } catch (err) {
        return { error: String(err) };
      }
    },
  };

  // Notify listeners once DOM is ready
  const announce = () => {
    ensureHud();
    dispatchPadEvent("gamepadconnected");
  };
  if (document.readyState === "loading") {
    window.addEventListener("DOMContentLoaded", announce, { once: true });
  } else {
    setTimeout(announce, 0);
  }
})();
