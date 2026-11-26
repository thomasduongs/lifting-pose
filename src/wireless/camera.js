// Phone camera client for the LAN pose receiver.
// Dependency-free. Loaded as /camera.js (no inline script, CSP script-src 'self').
//
// Pairing: the page is opened as /#token=<token>[&camera=<id>].
// The token is read once from the fragment, the fragment is removed from the
// address bar, and the token is sent as "Authorization: Bearer <token>" to
// the same origin only.

(function () {
  "use strict";

  const CAMERA_ID_RE = /^[A-Za-z0-9_-]{1,32}$/;
  const MAX_JPEG_BYTES = 2 * 1024 * 1024;
  const JPEG_QUALITIES = [0.85, 0.75, 0.65, 0.5];
  const CLOCK_INTERVAL_MS = 5000;
  const CLOCK_TIMEOUT_MS = 2000;
  const FRAME_TIMEOUT_MS = 4000;
  const SAMPLE_CAPACITY = 8;
  const CLOCK_MAX_AGE_MS = 30000;
  const FAILURES_BEFORE_BACKOFF = 3;
  const BACKOFF_BASE_MS = 1000;
  const BACKOFF_MAX_MS = 8000;

  const $ = (id) => document.getElementById(id);
  const video = $("preview");
  const cameraInput = $("cameraId");
  const startBtn = $("startBtn");
  const stopBtn = $("stopBtn");
  const statusEl = $("status");

  // Off-DOM canvas used only for JPEG encoding.
  const canvas = document.createElement("canvas");
  const ctx = canvas.getContext("2d", { alpha: false });

  let token = "";
  let running = false;
  let generation = 0;
  let timestampSource = "";
  let stream = null;
  let rvfcHandle = 0;
  let clockTimer = 0;
  let clockCtrl = null;
  let clockSamples = [];
  let clock = null; // { offset, uncertainty } in ms, receiver = performance.now() + offset
  let streamId = "";
  let sequence = 0;
  let uploadInFlight = false;
  let frameCtrl = null;
  let consecutiveFailures = 0;
  let backoffUntil = 0;
  let stats = { sent: 0, backpressure: 0, dropped: 0, failed: 0 };
  let lastError = "";

  // ---------- helpers ----------

  function setStatus(text, kind) {
    statusEl.textContent = text;
    statusEl.className = kind || "";
  }

  function randomHex32() {
    const bytes = new Uint8Array(16);
    crypto.getRandomValues(bytes);
    let out = "";
    for (const b of bytes) out += b.toString(16).padStart(2, "0");
    return out;
  }

  function authHeaders(extra) {
    return Object.assign({ Authorization: "Bearer " + token }, extra || {});
  }

  function readPairing() {
    const params = new URLSearchParams(location.hash.replace(/^#/, ""));
    token = params.get("token") || "";
    const cam = params.get("camera");
    if (cam && CAMERA_ID_RE.test(cam)) {
      cameraInput.value = cam;
      cameraInput.readOnly = true;
    }
    // Drop the fragment so the token is not left in the address bar.
    if (location.hash) {
      history.replaceState(null, "", location.pathname + location.search);
    }
  }

  function cameraId() {
    return cameraInput.value.trim();
  }

  function statsLine() {
    const off = clock
      ? "clock ±" + clock.uncertainty.toFixed(1) + " ms"
      : "clock: syncing";
    return (
      "sent " + stats.sent +
      " | backpressure " + stats.backpressure +
      " | dropped " + stats.dropped +
      " | failed " + stats.failed +
      "\n" + off + (timestampSource ? " | " + timestampSource + " timing" : "") +
      (lastError ? "\nlast error: " + lastError : "")
    );
  }

  // ---------- clock sync (NTP four timestamps) ----------

  async function syncClockOnce() {
    if (!running || clockCtrl) return;
    const session = generation;
    const ctrl = new AbortController();
    clockCtrl = ctrl;
    const timer = setTimeout(() => ctrl.abort(), CLOCK_TIMEOUT_MS);
    try {
      const t0 = performance.now();
      const res = await fetch("/api/v1/clock", {
        method: "GET",
        headers: authHeaders(),
        cache: "no-store",
        signal: ctrl.signal,
      });
      if (!res.ok) throw new Error("clock HTTP " + res.status);
      const body = await res.json();
      const t3 = performance.now();
      if (session !== generation) return;
      const receive = Number(body.receive_ms); // server t1
      const send = Number(body.send_ms); // server t2
      if (!Number.isFinite(receive) || !Number.isFinite(send)) {
        throw new Error("clock response malformed");
      }
      // NTP: offset = server - client, delay = round trip minus server hold time.
      const offset = ((receive - t0) + (send - t3)) / 2;
      const delay = Math.max(0, (t3 - t0) - (send - receive));
      clockSamples = clockSamples.filter((s) => t3 - s.time < CLOCK_MAX_AGE_MS);
      clockSamples.push({ offset, delay, time: t3 });
      if (clockSamples.length > SAMPLE_CAPACITY) clockSamples.shift();
      let best = clockSamples[0];
      for (const s of clockSamples) if (s.delay < best.delay) best = s;
      clock = { offset: best.offset, uncertainty: best.delay / 2, time: best.time };
    } catch (err) {
      if (session === generation) {
        lastError = "clock sync: " + (err.name === "AbortError" ? "timeout" : err.message);
        if (res401(err)) return stop("token rejected", "error");
        if (!clock || performance.now() - clock.time >= CLOCK_MAX_AGE_MS) {
          setStatus("Waiting for clock sync\n" + lastError, "error");
        }
      }
    } finally {
      clearTimeout(timer);
      if (clockCtrl === ctrl) clockCtrl = null;
    }
  }

  function res401(err) {
    return /HTTP 401/.test(err.message || "");
  }

  // ---------- frame pipeline ----------

  function scheduleFrame() {
    if (!running) return;
    rvfcHandle = video.requestVideoFrameCallback(onVideoFrame);
  }

  function targetSize(vw, vh) {
    // Keep native aspect, no crop. Fit into 1920x1080 or 1080x1920 (rotated).
    const box = vw >= vh ? [1920, 1080] : [1080, 1920];
    const s = Math.min(1, box[0] / vw, box[1] / vh);
    return {
      w: Math.max(1, Math.round(vw * s)),
      h: Math.max(1, Math.round(vh * s)),
    };
  }

  function encodeJpeg(quality) {
    return new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", quality));
  }

  async function encodeWithinLimit(w, h) {
    canvas.width = w;
    canvas.height = h;
    ctx.drawImage(video, 0, 0, w, h);
    for (const q of JPEG_QUALITIES) {
      const blob = await encodeJpeg(q);
      if (blob && blob.size <= MAX_JPEG_BYTES) return blob;
    }
    return null;
  }

  function onVideoFrame(now, metadata) {
    // Re-arm first so the loop keeps running regardless of this frame's outcome.
    scheduleFrame();
    if (!running) return;

    const nowMs = performance.now();
    if (uploadInFlight || !clock || nowMs - clock.time >= CLOCK_MAX_AGE_MS
        || nowMs < backoffUntil || video.videoWidth === 0) {
      stats.dropped++;
      return;
    }

    // Capture timestamp in client monotonic time, then mapped to receiver time.
    let captureClient;
    let source;
    if (metadata && Number.isFinite(metadata.captureTime)) {
      captureClient = metadata.captureTime;
      source = "capture";
    } else {
      captureClient = Number.isFinite(now) ? now : nowMs;
      source = "callback";
    }
    timestampSource = source;
    const captureReceiver = captureClient + clock.offset;
    const uncertainty = clock.uncertainty;
    const seq = sequence++;

    uploadInFlight = true;
    const session = generation;
    uploadFrame(session, seq, captureReceiver, uncertainty, source)
      .catch((err) => {
        if (session === generation) stop(err.message, "error");
      })
      .finally(() => {
        uploadInFlight = false;
      });
  }

  async function uploadFrame(session, seq, captureReceiver, uncertainty, source) {
    const size = targetSize(video.videoWidth, video.videoHeight);
    const blob = await encodeWithinLimit(size.w, size.h);
    if (session !== generation) return;
    if (!blob) {
      stats.dropped++;
      return;
    }

    const ctrl = new AbortController();
    frameCtrl = ctrl;
    const timer = setTimeout(() => ctrl.abort(), FRAME_TIMEOUT_MS);
    try {
      const res = await fetch(
        "/api/v1/cameras/" + encodeURIComponent(cameraId()) + "/frames",
        {
          method: "POST",
          headers: authHeaders({
            "Content-Type": "image/jpeg",
            "x-frame-sequence": String(seq),
            "x-stream-id": streamId,
            "x-capture-ms": captureReceiver.toFixed(3),
            "x-clock-uncertainty-ms": uncertainty.toFixed(3),
            "x-timestamp-source": source,
          }),
          body: blob,
          cache: "no-store",
          signal: ctrl.signal,
        }
      );
      if (session !== generation) return;
      if (res.status === 204) {
        stats.sent++;
        consecutiveFailures = 0;
        lastError = "";
      } else if (res.status === 429) {
        // Backpressure: the server asked us to drop this frame. Do not retry.
        stats.backpressure++;
        consecutiveFailures = 0;
        lastError = "receiver dropped frame (timing or load)";
      } else if (res.status === 401 || res.status === 403 || res.status === 404) {
        stop("open the current pairing link for this camera", "error");
        return;
      } else if (res.status === 422) {
        stop("camera dimensions changed. Use the same lens and orientation as calibration.", "error");
        return;
      } else {
        throw new Error("frame HTTP " + res.status);
      }
    } catch (err) {
      if (session !== generation) return;
      stats.failed++;
      consecutiveFailures++;
      lastError = "frame: " + (err.name === "AbortError" ? "timeout" : err.message);
      if (consecutiveFailures >= FAILURES_BEFORE_BACKOFF) {
        const step = consecutiveFailures - FAILURES_BEFORE_BACKOFF;
        const wait = Math.min(BACKOFF_BASE_MS * Math.pow(2, step), BACKOFF_MAX_MS);
        backoffUntil = performance.now() + wait;
      }
    } finally {
      clearTimeout(timer);
      frameCtrl = null;
    }

    if (session === generation) {
      const reconnecting = backoffUntil > performance.now();
      setStatus(
        (reconnecting ? "Connection problem, retrying…\n" : "Streaming\n") + statsLine(),
        reconnecting ? "error" : "ok"
      );
    }
  }

  // ---------- start / stop ----------

  async function start() {
    if (running) return;
    const id = cameraId();
    if (!token) {
      setStatus("No pairing token. Open the link shown on the receiver.", "error");
      return;
    }
    if (!CAMERA_ID_RE.test(id)) {
      setStatus("Camera ID must be 1-32 characters: letters, digits, _ or -.", "error");
      return;
    }
    if (!window.isSecureContext || !navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      setStatus("Camera needs HTTPS and a supported browser.", "error");
      return;
    }
    if (typeof video.requestVideoFrameCallback !== "function") {
      setStatus("This browser cannot schedule per-frame callbacks.", "error");
      return;
    }

    const session = ++generation;
    setStatus("Opening camera…");
    startBtn.disabled = true;
    stopBtn.disabled = false;
    cameraInput.disabled = true;
    let cameraStream;
    try {
      cameraStream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: {
          facingMode: { ideal: "environment" },
          width: { ideal: 1280 },
          height: { ideal: 720 },
          frameRate: { ideal: 30 },
        },
      });
    } catch (err) {
      if (session === generation) stop("camera: " + err.message, "error");
      return;
    }

    if (session !== generation) {
      for (const track of cameraStream.getTracks()) track.stop();
      return;
    }
    stream = cameraStream;
    video.srcObject = stream;
    try {
      await video.play();
    } catch (err) {
      if (session === generation) stop("preview: " + err.message, "error");
      return;
    }
    if (session !== generation) return;
    const track = stream.getVideoTracks()[0];
    if (track) {
      track.onended = () => stop("camera track ended", "error");
    }

    running = true;
    streamId = randomHex32();
    sequence = 0;
    consecutiveFailures = 0;
    backoffUntil = 0;
    clockSamples = [];
    clock = null;
    stats = { sent: 0, backpressure: 0, dropped: 0, failed: 0 };
    lastError = "";
    timestampSource = "";

    cameraInput.disabled = true;
    stopBtn.disabled = false;
    setStatus("Syncing clock…");

    syncClockOnce();
    clockTimer = setInterval(syncClockOnce, CLOCK_INTERVAL_MS);
    scheduleFrame();
  }

  function stop(reason, kind) {
    const wasRunning = running;
    generation++;
    running = false;
    if (rvfcHandle && typeof video.cancelVideoFrameCallback === "function") {
      video.cancelVideoFrameCallback(rvfcHandle);
    }
    rvfcHandle = 0;
    clearInterval(clockTimer);
    clockTimer = 0;
    if (clockCtrl) clockCtrl.abort();
    clockCtrl = null;
    if (frameCtrl) frameCtrl.abort();
    if (stream) {
      for (const t of stream.getTracks()) {
        t.onended = null;
        t.stop();
      }
    }
    stream = null;
    video.srcObject = null;
    clock = null;
    clockSamples = [];
    cameraInput.disabled = false;
    startBtn.disabled = !token;
    stopBtn.disabled = true;
    setStatus(
      (reason ? "Stopped. " + reason : "Stopped") +
      (wasRunning ? "\n" + statsLine() : ""),
      kind || ""
    );
  }

  // ---------- wiring ----------

  startBtn.addEventListener("click", start);
  stopBtn.addEventListener("click", () => stop("", ""));
  window.addEventListener("pagehide", () => stop("page closed", ""));
  window.addEventListener("online", () => {
    if (running) syncClockOnce();
  });

  readPairing();
  if (!token) {
    startBtn.disabled = true;
    setStatus("No pairing token. Open the link shown on the receiver.", "error");
  }
})();
