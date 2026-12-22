# Visual debug and the visuals audit

Branch `better-visuals`. Two parts: the optional **Visual Debug** overlays (off by default, read-only) and the
**audit** of Axiom's drawing code that produced the fixes listed at the end.

## Visual Debug

Everything is off by default. It reads state and draws; it never writes `config`, never changes a filter result and
never reaches a device output (`tests/test_visual_debug.py::TestReadOnly` runs the builder against a config that
raises on any write).

### Where the toggles live

| Where | What |
|---|---|
| Qt app → **Visuals** page → *Visual Debug* group | Advanced settings (show them with **Show advanced settings**). The master switch is always listed; the options, the opacity slider, **Panel Positions** (*Move Panels…* / *Reset*) and **Save Snapshot** appear only while it is on. |
| Web Control → **Visuals** tab → *Visual Debug* | Same switches (Advanced), the **Panel Positions** miniature, plus **Save Snapshot** (writes on the Axiom PC). |
| Web ESP page | Drag a debug panel with the mouse (per browser, see below). |
| `config.json` | `display.debug.enabled`, `.guides`, `.readout`, `.raw_vs_final`, `.labels`, `.timing`, `.legend`, `.opacity` (20–100, default 70), `.panel_positions` (`{panel: [fx, fy]}`, default empty = the four corners). The master switch is not carried by shared config snapshots. |
| Hotkey | None. The snapshot is a button (Qt and Web Control) so a stray key can never write files. |

### What each option shows

| Option | Shows |
|---|---|
| **Reference Guides** | **Cyan solid = raw pixels**: the drawing surface's own bounds, centre, and ticks every 100 px (labelled every 500). **Orange dashed = transformed**: the configured crosshair (with a yellow line to the raw centre when they differ), the detection region (ROI, clipped exactly as the detector crops it) and the *configured* FOV when the shrunk one differs. The raw guides use only the surface's own size, nothing from the config, so a wrong transform cannot hide inside them. |
| **Coordinate Readout** | `RAW` surface numbers (view size, window position, every monitor with its origin — negative origins are highlighted — toolkit DPI ratio and the OS's real display scale), `CFG` numbers (config screen size, capture size, capture method), `XFORM` numbers (capture→screen offset, crosshair, FOV centre, configured vs effective FOV). Warnings: overlay size ≠ config size, OS scale ≠ toolkit ratio. The live MAKCU connection path (`Direct` / `Forwarding` / UDP, read from the device layer, never assumed). |
| **Raw vs Final Geometry** | Magenta dotted: the raw float detector box, its pivot and its aim point. Yellow line: raw aim point → where it is drawn (only when ≥ 0.5 px apart) and raw aim → predicted point (with the vector). Red: boxes clipped by the surface edge (`clip L/T/R/B`) and off-screen boxes (a marker on the nearest edge). |
| **Element Labels** | Per box (first 16): `#id  confidence  data age  V E C S` — **V**isible, **E**nabled (inside the FOV and selectable), **C**lipped, **S**tale (data older than 0.5 s) — and why it is skipped (`outside FOV`, `off-screen`, `invalid/NaN`, `single-target mode`, `tracking only (below min conf)`). A bottom-right line counts detections per filter stage (`det > class > semantic > conf > FOV`) and the reasons. |
| **Timing HUD** | Render FPS, frame time avg / p95 / max over the last 240 frames, data rate vs render rate, data age, stale / dropped / torn-held / expired counters, overlay queue depth, pipeline `frame_age` / loop period. |
| **Legend** | The colour key plus the live thresholds behind it — min confidence, aim part and head ratio, ROI size, stale flag / drop limits, opacity — read from the config and the code constants, not copied text. |

### Moving the panels

The four text panels can be put anywhere: **Readout** (top-left by default), **Timing** (top-right), **Filters**
(bottom-right: the filter funnel and rejected-box reasons — the *Element Labels* option) and **Legend**
(bottom-left). The labels next to each box and the guides are tied to the geometry they annotate, so they stay put.

| Surface | How to move a panel |
|---|---|
| Qt app | Visuals → Visual Debug → **Move Panels…** opens a miniature of the screen; drag a panel, the overlay / preview / Web ESP page follow live. Double-click a panel (or **Reset** / **Reset Positions**) to send it back to its corner. A dimmed dashed panel belongs to an option that is switched off. The in-game overlay itself is click-through, which is why the editor is a separate window. |
| Web Control | The same miniature on the Visuals tab (mouse, touch, or arrow keys on a focused panel; Delete/Backspace = corner; **Reset** for all). Saved to the Axiom PC through `POST /api/debug_layout`. |
| Web ESP page | Drag the panel itself. This is kept **for this browser only** (`localStorage` `axiom_dbg_layout`), because the Web ESP server is read-only and unauthenticated; it wins over the app's position. Double-click a panel to give it back to the app's position. A click without movement changes nothing. |

A position is two fractions of the **free space** (`core/debug_layout.py`): `0` puts the panel's edge 8 px from the
surface's left/top edge, `1` puts the opposite edge 8 px from the right/bottom. It therefore means the same thing on
a 1920×1080 overlay, a 640×640 preview crop and a phone-sized browser window, and a panel that grows a line can never
end up off-screen. No saved position = the old fixed corner layout, bit for bit. Garbage in a hand-edited
`config.json` (unknown panel, NaN, strings, wrong length) is dropped by `sanitize()`; out-of-range numbers are clamped.

### Surfaces

One builder (`core/visual_debug.py`) turns the live state into draw ops; three thin renderers draw them:

* **In-game overlay** (`gui/overlay.py`, mss/dxcam): Qt painter. Raw view = the overlay window itself.
* **Capture preview** (`core/screen_capture.py`, UVC/NDI/UDP): cv2, drawn on a copy and alpha-blended. Raw view = the frame.
* **Web ESP page** (`web_overlay/app.js`): the server adds a `debug` object to the snapshot **only while the master
  switch is on**; the page maps the ops like boxes and draws its own raw canvas guides, scale/letterbox numbers and
  render timing.

### Cost when off

The surfaces call `visual_debug.options(config)` once per frame; with the master switch off it is one `getattr` and
returns `None`, and nothing else runs (no strings, no ops, no timing rings, no filter counters in `ai_loop`, no
`debug` object in the web snapshot). `tests/test_visual_debug.py::TestSurfacesStayQuietWhenOff` pins this: the builder
is never called, no monitor is created, and the preview frame is pixel-identical.

### Snapshot dump

**Save Snapshot** writes `user/debug_snapshots/visual-debug-<date>-<time>-NN.json` (the newest 50 are kept):

* `config` — a whitelist of display / geometry / filter fields (never tokens, paths or credentials)
* `viewport` — capture, screen, offset, the real detection region and the last geometry each surface reported
* `raw` — detector boxes and confidences, locked box, predicted aim point, data age
* `transformed` — FOV centre, crosshair
* `filters` — per-stage counts and, per box, the aim point, flags and rejection reason
* `timing` — render statistics per surface; `makcu_link`

Non-finite numbers are written as `null`, so the file is strict JSON.

## Audit findings (all of Axiom's drawing code)

Status: **fixed** = changed and covered by a test; **kept** = deliberately not changed (see the questions below).

| # | Where | Problem | Severity | Status |
|---|---|---|---|---|
| V1 | `gui/overlay.py` `update_overlay` | Repaint only ran while Aim Toggle was on, so switching it off left the last boxes/FOV on screen | bug | fixed — one repaint on the on→off edge |
| V2 | `web_overlay/app.js` | The last frame stayed drawn after the socket closed or the host stalled | bug | fixed — state dropped on close and after 2.5 s without a packet |
| V3 | `core/screen_capture.py` tracer | Preview tracer ended at the box centre and tested "centre inside FOV"; the real filter and the in-game overlay use the aim point and box∩FOV | bug | fixed |
| V4 | `web_overlay/app.js` aim X | Page re-implemented the aim point (no X/Y offsets, adaptive ratio, posture-aware) and drew the X only with the tracer on | bug | fixed — server sends `aim_points` from the real formula |
| V5 | `core/ai_loop.py` | `detection_seq` bumped before `latest_all_confidences` was stored (web page could get new boxes with old confidences) | bug (race) | fixed |
| V6 | `gui/status_panel.py` | MAKCU hold-mode Aim Status read the left button for middle/side triggers | bug | fixed — shared `core/makcu_buttons.py` |
| V7 | `keys_page.py` | MAKCU status label only refreshed when connected flipped, not when the path (Direct/Forwarding) changed | bug | fixed |
| V8 | `core/esp_server.py` | Snapshot errors silent; non-finite floats serialised as bare `NaN` (browser drops the frame) | edge-case | fixed — `null` + throttled log |
| V9 | `web_overlay/app.js` | An exception in `render()` ended the animation loop until reload | edge-case | fixed — reschedule in `finally` |
| V10 | `gui/overlay.py`, `core/box_style.py` | `int(nan)` / `round(nan)` inside `paintEvent` aborts PyQt6 | edge-case (crash) | fixed — sanitised feed + guards |
| V11 | `gui/overlay.py` | One queue item per tick: with `max_queue_size` > 1 the overlay showed old data | edge-case | fixed — drain to newest |
| V12 | `core/ai_loop_utils.py` queues | Boxes and confidences in two queues could be paired from different frames | edge-case | fixed — held until the pair agrees (bounded) |
| V13 | `gui/overlay.py`, `app.js` | Detection Range drawn as a full square around the crosshair, not the real (edge-clipped/slid) crop | edge-case | fixed — real region from `calculate_detection_region` |
| V14 | `gui/overlay.py` | Aim X from the int-truncated box (≤ 1 px off) | cleanup | fixed |
| V15 | `gui/overlay.py` | Confidence label clipped at the top edge | cleanup | fixed |
| V16 | `core/screen_capture.py` / `capture_preview.py` | Preview frame and region published and read under separate locks | cleanup | fixed — `set_preview()` / `get_preview()` |
| V17 | `core/config.py`, `gui/overlay.py` | Overlay geometry is the primary monitor size read once at start-up; a resolution change or a game on a negative-origin monitor is not covered | risk | kept — needs a design; the debug readout now shows the mismatch |

Questions that were left open (behaviour that might have been intentional) and how they were decided:

1. **Crosshair while Aim Toggle is off — changed.** The Qt overlay and the preview draw only the crosshair (when Show
   Crosshair is on) while the toggle is off; boxes, FOV, Detection Range, tracer and markers stay hidden. The overlay
   repaints on the toggle's edges and when the crosshair changes (shown, moved, resized, recoloured), not every tick.
   The Web ESP page is unchanged (it draws everything it is sent and its HUD says `Aim Toggle: OFF`).
2. **Preview draws `latest_boxes` (FOV-filtered, single-target-reduced) while the overlay and Web ESP draw every
   detection — kept.** Decided: leave it. The Visual Debug labels still show why a box is skipped.
3. **Detection Range shape — changed.** A rectangle on every surface (the detector crops a square whatever the FOV
   shape is). The FOV itself can still be a rectangle, an ellipse or a circle (`fov_circle_filter_enabled`) and is drawn
   as such on all of them.
4. **Aim Status vs. the MAKCU disengage delay — changed.** The status panel's Aim Status is `core/aim_status.py`
   `aim_engaged()`: Aim Toggle on and the aim loop's own verdict (`config.makcu_aim_active`, which includes the
   disengage delay). It no longer re-reads the physical MAKCU button, so it stays "Aiming" for the delay window like
   the crosshair does, and matches the Keys & HW status and the web sidebar. The row now follows the loop's tick rather
   than the button edge itself.
5. **Crosshair size — changed.** One shape for every surface (`core/box_style.py` `crosshair_geometry()`): a dot of
   radius `size`, a cross arm of `3 × size` (`CROSSHAIR_ARM_FACTOR`), colour clamped to 0–255. The Web ESP page used to
   draw radius `size/2` and arm `size`, and the preview drew no crosshair at all; it does now.

## Verification

`tests/test_visual_debug.py`, `tests/test_visual_fixes.py`, `tests/test_visual_surfaces.py` cover: option gating and read-only behaviour, raw vs
transformed guides, capture offsets (UDP centred, fixed UVC even-rounded), DPI mismatch and negative-origin monitors,
clipping / off-screen / NaN / zero-size / absurd-size inputs, stale flags and expiry, rejection reasons, legend values
read from config, the snapshot (strict JSON, no secrets, pruning) and zero output when the master switch is off.
Not verified here (Windows only): real DWM compositing of the layered overlay window, multi-monitor negative origins
with the real overlay window, per-monitor DPI changes while running.
