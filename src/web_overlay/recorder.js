// Axiom Web HUD - Mouse Profile recorder (see core/remote_recorder.py).
//
// When Axiom's Record dialog opens a web session, the WebSocket snapshot carries `rec.state === "waiting"`. This page
// then shows a "click to start" screen; a click makes it full screen, locks the pointer (Pointer Lock, unadjusted
// movement = raw counts) and joins. From then on the page only draws, captures and timestamps: it posts the mouse events
// (microseconds since joining, from the browser's own clock) and draws the state Axiom sends back. Axiom owns the
// target loop, the hit test and the timer.
//
// app.js calls: AxiomRec.onSnapshot(state), AxiomRec.active(), AxiomRec.draw(ctx, w, h).

(() => {
  "use strict";

  const canvas = document.getElementById("esp");
  const FLUSH_MS = 25;

  let phase = "idle";        // idle | ready | joining | live | done
  let ann = null;            // latest announcement from the WebSocket (rec)
  let sess = null;           // join response
  let key = "";
  let t0 = 0;                // performance.now() at join
  let queue = [];            // events not yet sent
  let inFlight = false, failures = 0, lastRtt = null;
  let srv = null;            // latest state from Axiom
  let srvAt = 0;             // performance.now() when srv arrived
  let cur = [0, 0];          // local virtual cursor (drawn instantly; Axiom keeps the authoritative one)
  let remX = 0, remY = 0;    // sub-count carry when the browser reports fractional movement
  let useRaw = false, rawLast = 0, unadjusted = true;
  let nSeen = 0, nMoves = 0, nClicks = 0;   // diagnostics: events that reached the page / moved / clicked
  let note = "", doneAt = 0, flushTimer = 0;
  let tw = 0, th = 0;        // canvas size sent at join (CSS px)
  let makcu = false;         // movement comes from the MAKCU (read by Axiom); the page only draws
  let stopSent = false;
  let lockHeld = false;      // the pointer really is locked (optional when the MAKCU supplies the movement)
  let autoTries = 0, autoAt = 0;   // MAKCU input starts by itself; retries are spaced and bounded

  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

  // The recorder owns the whole page while it is up: hide the connection badge and the HUD settings button.
  let chromeHidden = false;
  function chrome(hide) {
    if (hide === chromeHidden) return;
    chromeHidden = hide;
    for (const id of ["status", "cfg-toggle", "cfg-panel"]) {
      const el = document.getElementById(id);
      if (el) el.style.display = hide ? "none" : "";
    }
  }

  // ── hooks used by app.js ────────────────────────────────────────
  function onSnapshot(st) {
    ann = st && st.rec ? st.rec : null;
    if (ann && ann.state === "waiting" && phase === "idle") { phase = "ready"; note = ""; autoTries = 0; autoAt = 0; }
    else if (phase === "ready" && !(ann && ann.state === "waiting")) { phase = "idle"; chrome(false); }
    // With MAKCU input Axiom reads the mouse itself, so the page needs no click (the mouse may not even reach this PC):
    // it joins by itself, a few times at most if Axiom cannot read the device yet.
    if (phase === "ready" && ann && ann.state === "waiting" && ann.input === "makcu" && autoTries < 5
        && performance.now() >= autoAt) {
      autoTries++; autoAt = performance.now() + 3000;
      start(true);
    }
  }
  function active() { return phase !== "idle"; }

  // ── network ─────────────────────────────────────────────────────
  async function post(path, body) {
    const t = performance.now();
    const res = await fetch(path, { method: "POST", headers: { "Content-Type": "application/json" },
                                    body: JSON.stringify(body), cache: "no-store" });
    const data = await res.json();
    lastRtt = Math.round((performance.now() - t) * 10) / 10;
    return data;
  }

  async function flush() {
    if (phase !== "live" || inFlight) return;
    inFlight = true;
    const ev = queue; queue = [];
    try {
      const data = await post("/api/rec/events", {
        k: key, now: Math.round((performance.now() - t0) * 1000), ev, rtt: lastRtt,
      });
      failures = 0;
      if (!data.ok) { finish(data.reason === "forbidden" ? "Another page owns this recording." : ""); return; }
      srv = data; srvAt = performance.now();
      if (data.ph === "finished") finish(data.reason);
    } catch (e) {
      queue = ev.concat(queue);                 // keep them for the next try
      if (++failures >= 40) { finish("Lost the connection to Axiom."); }
    } finally { inFlight = false; }
  }

  function finish(reason) {
    if (phase === "done" || phase === "idle") return;
    phase = "done"; doneAt = performance.now();
    note = reason === "timer" || !reason ? "" : ({
      esc: "Stopped early.", abort: "Stopped.", focus_lost: "Stopped: this page lost focus.",
      disconnected: "Stopped: Axiom stopped hearing from this page.", overflow: "Stopped: too many events.",
    }[reason] || reason);
    clearInterval(flushTimer);
    canvas.style.cursor = "";
    lockHeld = false;
    detach();
    try { if (document.pointerLockElement) document.exitPointerLock(); } catch (e) { /* ignore */ }
    try { if (document.fullscreenElement) document.exitFullscreen(); } catch (e) { /* ignore */ }
  }

  function stop(reason) {
    if (phase !== "live" || stopSent) return;
    stopSent = true;
    post("/api/rec/stop", { k: key, reason }).then((d) => { if (d && d.ph) srv = d; }).catch(() => {}).finally(() => {
      finish(reason);
    });
  }

  // ── input ───────────────────────────────────────────────────────
  // Browsers may report a fractional movement (display scaling); carry the remainder so no distance is lost.
  function pushMove(e) {
    if (phase !== "live" || makcu) return;     // with MAKCU input Axiom reads the movement itself; the page only draws
    nSeen++;
    let vx = e.movementX + remX, vy = e.movementY + remY;
    const dx = Math.round(vx), dy = Math.round(vy);
    remX = vx - dx; remY = vy - dy;
    if (dx === 0 && dy === 0) return;
    nMoves++;
    const t = Math.round((e.timeStamp - t0) * 1000);
    queue.push([t, dx, dy, e.buttons & 31, 0]);
    if (t >= sess.countdown_s * 1e6) {          // the cursor only starts moving when the recording does, as in Axiom
      cur[0] = Math.min(Math.max(cur[0] + dx * sess.px_per_count, 0), tw - 1);
      cur[1] = Math.min(Math.max(cur[1] + dy * sess.px_per_count, 0), th - 1);
    }
  }
  // pointerrawupdate delivers every report, but only trust it once it has actually carried movement: some
  // browsers/devices fire it with movementX/Y = 0 under pointer lock, and ignoring pointermove then recorded nothing.
  function onRawUpdate(e) {
    if (e.movementX || e.movementY) { useRaw = true; rawLast = performance.now(); }
    pushMove(e);
  }
  function onPointerMove(e) {
    if (useRaw && performance.now() - rawLast < 250) return;   // raw updates are flowing: they already cover this
    const list = e.getCoalescedEvents ? e.getCoalescedEvents() : [];
    if (list.length) for (const c of list) pushMove(c); else pushMove(e);
  }
  function onButton(down) {
    return (e) => {
      if (phase !== "live") return;
      e.preventDefault();
      if (makcu) return;
      if (down) nClicks++;
      queue.push([Math.round((e.timeStamp - t0) * 1000), 0, 0, e.buttons & 31, down ? 1 : 2]);
    };
  }
  const onDown = onButton(true), onUp = onButton(false);
  const onContext = (e) => e.preventDefault();
  function onLockChange() { if (phase === "live" && lockHeld && !document.pointerLockElement) stop("esc"); }
  // The page need not have focus when the MAKCU supplies the movement (the mouse may not be on this PC at all).
  function onVisibility() { if (phase === "live" && !makcu && document.hidden) stop("focus_lost"); }
  function onBlur() { if (phase === "live" && !makcu) stop("focus_lost"); }
  function onKey(e) { if (phase === "live" && e.key === "Escape") stop("esc"); }
  function onResize() { if (phase === "live" && (innerWidth !== tw || innerHeight !== th)) stop("abort"); }

  function attach() {
    document.addEventListener("pointerrawupdate", onRawUpdate);
    document.addEventListener("pointermove", onPointerMove);
    document.addEventListener("pointerdown", onDown, true);
    document.addEventListener("pointerup", onUp, true);
    document.addEventListener("contextmenu", onContext, true);
    document.addEventListener("pointerlockchange", onLockChange);
    document.addEventListener("visibilitychange", onVisibility);
    window.addEventListener("blur", onBlur);
    window.addEventListener("resize", onResize);
    document.addEventListener("keydown", onKey);
  }
  function detach() {
    document.removeEventListener("keydown", onKey);
    document.removeEventListener("pointerrawupdate", onRawUpdate);
    document.removeEventListener("pointermove", onPointerMove);
    document.removeEventListener("pointerdown", onDown, true);
    document.removeEventListener("pointerup", onUp, true);
    document.removeEventListener("contextmenu", onContext, true);
    document.removeEventListener("pointerlockchange", onLockChange);
    document.removeEventListener("visibilitychange", onVisibility);
    window.removeEventListener("blur", onBlur);
    window.removeEventListener("resize", onResize);
  }

  // ── start ───────────────────────────────────────────────────────
  async function start(auto) {
    if (phase !== "ready") return;
    phase = "joining"; note = "";
    const viaMakcu = !!(ann && ann.input === "makcu");
    // Fullscreen and Pointer Lock need a click on this page. A click starts it when the mouse reaches this PC; with MAKCU
    // input an automatic start is fine without them (press F11 for full screen) and a lock is a bonus, not a requirement.
    try { if (!document.fullscreenElement) await canvas.requestFullscreen(); } catch (e) { /* windowed is fine */ }
    await sleep(300);                            // let the resize after fullscreen settle
    unadjusted = true;
    try {
      await canvas.requestPointerLock({ unadjustedMovement: true });
    } catch (e) {
      unadjusted = false;                        // some platforms refuse raw movement; plain lock still works
      try { await canvas.requestPointerLock(); } catch (e2) { /* checked below */ }
    }
    await sleep(80);
    lockHeld = document.pointerLockElement === canvas;
    if (!lockHeld && !viaMakcu) { fail("The browser did not lock the mouse. Click again."); return; }
    tw = innerWidth; th = innerHeight;
    t0 = performance.now();
    let data;
    try {
      data = await post("/api/rec/join", { w: tw, h: th, dpr: window.devicePixelRatio || 1,
                                           raw: "onpointerrawupdate" in window, unadjusted });
    } catch (e) { fail("Could not reach Axiom."); return; }
    if (!data.ok) {
      fail({ busy: "Another page is already recording.", canvas_too_small: "This window is too small.",
             no_session: "Axiom is no longer waiting." }[data.reason] ||
           (data.reason === "input_failed" ? "Axiom could not read the MAKCU" + (data.detail ? ": " + data.detail : ".") : "Axiom refused the recording."));
      return;
    }
    sess = data; key = data.k; makcu = data.input === "makcu";
    cur = [tw / 2, th / 2]; remX = remY = 0; queue = []; srv = null; stopSent = false; failures = 0; useRaw = false; rawLast = 0; nSeen = nMoves = nClicks = 0;
    phase = "live";
    canvas.style.cursor = "none";
    attach();
    flushTimer = setInterval(flush, makcu ? 10 : FLUSH_MS);   // the picture comes from Axiom, so poll it faster
  }
  function fail(msg) {
    note = msg; phase = "ready";
    try { if (document.pointerLockElement) document.exitPointerLock(); } catch (e) { /* ignore */ }
    try { if (document.fullscreenElement) document.exitFullscreen(); } catch (e) { /* ignore */ }
  }
  canvas.addEventListener("click", () => { if (phase === "ready") start(false); });

  // ── drawing ─────────────────────────────────────────────────────
  function themeColors() {
    return (sess && sess.theme) || (ann && ann.theme) || { background: "#0d1117", grid: null, grid_step: 0, fill: "#22d3ee",
                                                             ring: "#0e7490", alt: "#f5a524", radius: 26, name: "" };
  }
  function text(ctx, s, x, y, size, color, align) {
    ctx.font = `${size}px Consolas, Menlo, monospace`;
    ctx.fillStyle = color; ctx.textAlign = align || "left"; ctx.textBaseline = "middle";
    ctx.fillText(s, x, y);
  }
  function drawBackground(ctx, w, h, th_) {
    ctx.fillStyle = th_.background; ctx.fillRect(0, 0, w, h);
    if (th_.grid && th_.grid_step > 0) {
      ctx.strokeStyle = th_.grid; ctx.lineWidth = 1; ctx.beginPath();
      for (let x = 0; x < w; x += th_.grid_step) { ctx.moveTo(x + 0.5, 0); ctx.lineTo(x + 0.5, h); }
      for (let y = 0; y < h; y += th_.grid_step) { ctx.moveTo(0, y + 0.5); ctx.lineTo(w, y + 0.5); }
      ctx.stroke();
    }
  }
  function drawCentred(ctx, w, h, lines) {
    ctx.fillStyle = "rgba(0,0,0,0.55)"; ctx.fillRect(0, 0, w, h);
    let y = h / 2 - (lines.length - 1) * 20;
    for (const [s, size, color] of lines) { text(ctx, s, w / 2, y, size, color, "center"); y += size + 14; }
  }

  function draw(ctx, w, h) {
    chrome(true);
    const T = themeColors();
    if (phase === "ready" || phase === "joining") {
      drawBackground(ctx, w, h, T);
      drawCentred(ctx, w, h, phase === "joining" ? [["Starting...", 28, "#fff"]] : [
        ["Axiom is ready to record a mouse profile", 28, "#fff"],
        [`${T.name || "Mouse profile"} - ${Math.round((ann && ann.duration_s) || 0)} s`, 18, "rgba(255,255,255,0.75)"],
        (ann && ann.input === "makcu")
          ? ["Starting by itself: Axiom reads the mouse from the MAKCU. Press F11 for full screen; Esc stops.", 16, "rgba(255,255,255,0.75)"]
          : ["Click anywhere to start. The mouse is locked to this page; Esc stops.", 16, "rgba(255,255,255,0.75)"],
        ...(note ? [[note, 16, "#ff9a9a"]] : []),
      ]);
      return;
    }
    if (phase === "done") {
      drawBackground(ctx, w, h, T);
      drawCentred(ctx, w, h, [["Recording finished", 30, "#fff"],
        ["Return to Axiom to save or discard it.", 18, "rgba(255,255,255,0.8)"],
        ...(note ? [[note, 16, "#ffd27f"]] : [])]);
      if (performance.now() - doneAt > 4000) { phase = "idle"; sess = null; chrome(false); }
      return;
    }
    // live
    drawBackground(ctx, w, h, T);
    const dt = srv ? Math.min(0.25, (performance.now() - srvAt) / 1000) : 0;
    const mid = srv && srv.ph === "recording";
    for (const t of (srv ? srv.tg : [])) {
      const x = t[1] + (mid ? t[4] * dt : 0), y = t[2] + (mid ? t[5] * dt : 0), r = t[3];
      ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI * 2);
      ctx.fillStyle = (t[0] % 2) ? T.fill : T.alt; ctx.fill();
      ctx.lineWidth = 3; ctx.strokeStyle = T.ring; ctx.stroke();
      ctx.beginPath(); ctx.arc(x, y, r * 0.45, 0, Math.PI * 2);
      ctx.lineWidth = 2; ctx.strokeStyle = "rgba(0,0,0,0.6)"; ctx.stroke();
    }
    // cursor: drawn locally from the page's own mouse events, or from Axiom's state when the MAKCU supplies the movement
    if (makcu && srv && srv.cur) { cur = srv.cur; }
    ctx.strokeStyle = "rgba(255,255,255,0.92)"; ctx.lineWidth = 2; ctx.beginPath();
    ctx.moveTo(cur[0] - 11, cur[1]); ctx.lineTo(cur[0] - 3, cur[1]); ctx.moveTo(cur[0] + 3, cur[1]); ctx.lineTo(cur[0] + 11, cur[1]);
    ctx.moveTo(cur[0], cur[1] - 11); ctx.lineTo(cur[0], cur[1] - 3); ctx.moveTo(cur[0], cur[1] + 3); ctx.lineTo(cur[0], cur[1] + 11);
    ctx.stroke();
    // HUD
    const secs = srv ? Math.max(0, Math.round(srv.rem)) : 0;
    const counting = !srv || srv.ph === "countdown";
    text(ctx, T.name, 24, 28, 14, "rgba(255,255,255,0.9)");
    text(ctx, counting ? "Get ready" : `${Math.floor(secs / 60)}:${String(secs % 60).padStart(2, "0")}`, w / 2, 28, 14, "rgba(255,255,255,0.9)", "center");
    text(ctx, srv ? `Hits ${srv.hits}/${srv.clicks}   ${srv.hz ? srv.hz + " Hz" : "-- Hz"}` : "", w - 24, 28, 14, "rgba(255,255,255,0.9)", "right");
    const sinceMs = performance.now() - t0, lateMs = (sess.countdown_s + 2.5) * 1000;
    if (makcu) {
      text(ctx, "input: MAKCU (estimated)", w - 24, h - 24, 13, "rgba(255,255,255,0.55)", "right");
      if (sinceMs > lateMs && srv && !srv.hz) {
        ctx.fillStyle = "rgba(120,20,20,0.85)"; ctx.fillRect(w / 2 - 330, h / 2 + 120, 660, 70);
        text(ctx, "No movement from the MAKCU yet.", w / 2, h / 2 + 144, 18, "#fff", "center");
        text(ctx, "Move the mouse that is plugged into the MAKCU. Axiom reads it from the device.", w / 2, h / 2 + 172, 14, "rgba(255,255,255,0.85)", "center");
      }
    } else {
      text(ctx, `moves ${nMoves}   clicks ${nClicks}`, w - 24, h - 24, 13, "rgba(255,255,255,0.55)", "right");
    }
    if (!makcu && sinceMs > lateMs && nMoves === 0) {
      ctx.fillStyle = "rgba(120,20,20,0.85)"; ctx.fillRect(w / 2 - 330, h / 2 + 120, 660, 70);
      text(ctx, nSeen > 0 ? "Mouse events arrive but carry no movement." : "No mouse movement is reaching this page.", w / 2, h / 2 + 144, 18, "#fff", "center");
      text(ctx, "The mouse must be plugged into this PC (through MAKCU) and used over this window.", w / 2, h / 2 + 172, 14, "rgba(255,255,255,0.85)", "center");
    }
    text(ctx, "Esc to stop" + (unadjusted ? "" : "   |   raw movement unavailable (mouse acceleration may apply)"), 24, h - 24, 13, "rgba(255,255,255,0.55)");
    if (counting) {
      ctx.fillStyle = "rgba(0,0,0,0.47)"; ctx.fillRect(0, 0, w, h);
      text(ctx, String(srv ? Math.max(1, Math.floor(srv.rem) + 1) : 3), w / 2, h / 2, 96, "rgba(255,255,255,0.95)", "center");
      text(ctx, "The mouse is locked to this page. Click the targets. Esc stops early.", w / 2, h / 2 + 80, 16, "rgba(255,255,255,0.7)", "center");
    }
  }

  window.AxiomRec = { onSnapshot, active, draw };
})();
