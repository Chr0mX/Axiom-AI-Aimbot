# Mouse Profile (record, import, export)

Status: **implemented, off the aim path**. A profile is recorded, imported, stored, selected and exported; it does **not**
change how Axiom aims yet. Keys & HW page -> **Mouse Profile** tab (Qt only; the recorder is host-side).

## What it does
- **Record:** a settings dialog (duration 15 / 30 / 60 / 120 s or 5-600 s, one of three themes, cursor speed) then a
  full-screen window that locks the mouse and shows aim-training targets. Click the targets as you normally would.
  ESC, the timer, an overflow, closing the window or losing focus all end the run and show a summary
  (samples, median time between reports, measured rate, hits, accuracy, sanity flags) with **Save Profile**,
  **Re-record** and **Discard**.
- **Import:** a `.json` profile package, a standalone `.npz`, or a `.csv`. The file is validated and summarised first;
  **Load as Active Profile** stores it as a package.
- **Export for ABCurves:** writes the active profile as ABCurves-style event files (below).
- The last theme, duration and cursor speed and the active profile name persist in `config.json`
  (`mouse_profile.*`; the active name is not part of presets or shared snapshots).

## Themes
| Theme | Look | Targets |
|---|---|---|
| Range Grid | `#0d1117`, cyan / amber, grid | 1 at a time, radius 26 |
| Flick Arena | `#121212`, white / pink / yellow | 3 at a time, radius 34, spawns far from the cursor (wide flicks) |
| Track Lab | `#181a1f`, subtle grid, green / blue | 2 at a time, radius 30, slow drift (bounces inside the margins) |

Targets spawn inside margins (radius + a free band at the top for the HUD). A click inside a target is a hit and a
replacement spawns at once. A miss is counted against the nearest target. The seed is stored, so a run is reproducible.

## How the recording is made
- **Raw input (Windows):** a dedicated thread with its own message-only window registers for raw mouse input and appends
  `(perf_counter_ns, dx, dy, buttons, type)` to a preallocated buffer the moment each `WM_INPUT` arrives. It never touches
  Qt, so a slow repaint cannot delay a timestamp. The UI thread only reads the published count.
- **No hardware timestamp:** raw input carries none. `t_us` is the time the report was **received**; true 1 kHz only
  holds if the thread keeps up. `measured_hz` (median gap between moves while moving) is stored and shown, never assumed.
- **Virtual cursor:** the OS pointer is clipped to the window and hidden. The crosshair is the integrated raw counts times
  the cursor speed (px per count), clamped to the canvas. No pointer acceleration is applied, so counts-to-pixels is exact.
- **Fallback (`qt_events`):** if raw input cannot start, deltas come from Qt mouse moves around a re-centred pointer; the
  profile says so and it is lower quality.
- The pointer clip is released through one idempotent guard on every exit path (timer, ESC, close, focus loss,
  `aboutToQuit`, `atexit`).
- Nothing is smoothed, resampled, noised or interpolated. Raw values are stored as received.

## Files
`user/mouse_profiles/<name>.json` + `<name>.npz` (the JSON is written last, after the npz).

JSON: `kind` `mouse_profile`, `schema_version` 1, `name`, `created_at`, `theme`, `seed`, `duration_s`, `nominal_hz`,
`measured_hz`, `capture_mode` (`raw_input` / `qt_events` / `imported`), `px_per_count`, `canvas` {w, h, dpr, monitor},
`start_unix_ns`, `summary`, `targets`, `segments`, `skipped_segments`, `data` {file, sha256, samples}.

NPZ arrays (one entry per event): `t_us` int64 (since the session start), `dx`, `dy` int32 (raw counts, **y down as
received**), `buttons` uint8 (bit0 L, 1 R, 2 M, 3 X1, 4 X2), `event_type` uint8 (0 move, 1 down, 2 up, 3 wheel),
`cx`, `cy` float32 (virtual cursor after the event, canvas px; NaN for imports).

Targets: `target_id`, `tx`/`ty` (spawn position), `radius`, `spawn_t_us`, `hit_t_us` (-1 = never hit), `miss_flag`,
`miss_count`, `drifting`, and `hit_x`/`hit_y` for a hit.

**Segments** are index ranges into the raw arrays, so a profile builder does not have to guess boundaries. Per target
window (previous hit or spawn to this hit): `approach` (onset to the speed falling under 50 % of its peak), `decel`
(micro-adjust until the click dwell), `click_dwell` (80 ms before the click down to the click up) and `post_click`
(click up to the next onset). Imports without target data fall back to speed-only gestures (`approach` / `decel`).

## Import validation
Size <= 50 MB, <= 2 M samples, finite values, |dx|,|dy| <= 32767, timestamps non-decreasing, duration <= 1 h, moving rate
>= 20 Hz, at most 1 % unreadable CSV rows. CSV: header columns `t_us` / `t_ms` / `t_s` (also `t`, `time` = ms), `dx`, `dy`,
optional `buttons`, `event_type`; without a header 3 columns = `t_ms,dx,dy`, 2 columns = `dx,dy` at 1 kHz.
NPZ: `t_us`, `dx`, `dy` (+ optional), or an ABCurves-style `raw_dxdy` (N, 2) read as 1 ms ticks. `allow_pickle` is never
enabled. An import never overwrites an existing profile (`_2`, `_3` ...).

## ABCurves-style export
Follows the array layout of ABCurves' own example (`examples/data/static_event.npz`): per usable target window an
`event_NNNN.npz` with `raw_dxdy` int16 (N, 2) (1 ms tick sums of the raw deltas from onset to the click; timing quantised
to 1 ms), `target_rel_a` (2,) and `target_radius` in **counts** (px / `px_per_count`), `profile_raw_dxdy` and
`profile_before_a` int16 (256, 2) (the 256 ticks before onset; zero padded, and the index says how many), and
`begin_unix_ns` / `end_unix_ns`; plus `index.json`. ABCurves' units are native counts, **X right, Y up**, so the y of the
deltas and of the target vector is flipped.

Not written: `b_index`, `progress_center`, `progress_edge`, `threshold`, `current_at_b`, `target_rel_b` (ABCurves' causal
`BTrigger` derives them). Drifting targets (Track Lab) are skipped (ABCurves' static events have a fixed target); the
index lists every skipped window and why.

**What was checked:** shapes and dtypes against the example file, and ABCurves' own pure-numpy `BTrigger` run over exported
events from simulated sessions (34 of 34 Range Grid events and 36 of 38 Flick Arena events fired; 2 were rejected for a
short edge margin). **What was not:** whether the events are good ABCurves training data. ABCurves' own training data comes
from its Windows Capture tool, and this is not that format.

## Recording on the Web overlay page (two-PC setups)

With a MAKCU, UDP, NDI or UVC setup the physical mouse is normally plugged into the **game PC** (through MAKCU), so the
Axiom PC's raw input never sees it, and a full-screen window on the Axiom PC is not where you are looking. **Record on**
in the settings dialog chooses where the recorder runs: *Auto* (Web overlay page when the move method is MAKCU or the
capture method is UDP / NDI / UVC, else this PC), *This PC (full screen)* or *Web overlay page*. The choice is stored as
`mouse_profile_target`.

How it works (`core/remote_recorder.py`, `src/web_overlay/recorder.js`, routes in `core/esp_server.py`):

- Axiom's dialog opens a **waiting session** and shows the overlay address. The WebSocket snapshot carries
  `rec: {state: "waiting", theme, duration_s}`, so an already open overlay page switches to a "click anywhere to start"
  screen by itself. Without the Web ESP server running, Axiom offers to turn it on first.
- The click makes the page full screen, locks the pointer (`requestPointerLock({unadjustedMovement: true})`, raw counts,
  no OS acceleration; falls back to a plain lock and says so) and **joins**. The first page to join wins and gets a random
  key; only that page (same address, same key) may post.
- The page posts batches every 25 ms to `POST /api/rec/events`: `[t_us, dx, dy, buttons, type]` with `t_us` from
  `event.timeStamp` relative to the join (`pointerrawupdate` where available, else coalesced `pointermove`), plus its
  own "now" so the session clock is the **browser's clock**. A slow network can delay the picture, never the timestamps.
- **Axiom owns the session**: the same `RecorderSession` (virtual cursor, target loop, hit test, timer) runs on the posted
  events, and each reply carries the state the page draws (targets with velocity for drift, hits, rate, remaining time).
  The page draws its own cursor immediately (same integration and clamping) and only draws what Axiom says for targets.
  `exact_start` makes the recording begin at the countdown's end even though events arrive in batches.
- Ends: timer, Esc / pointer lock lost / focus lost / resize on the page (`esc`, `focus_lost`, `abort`), Axiom's Stop, or
  **no batch for 2.5 s** (`disconnected`). The result goes through the usual Save / Re-record / Discard dialog.
- Stored extras in the profile's `meta.remote`: browser pixel ratio, whether raw updates and unadjusted movement were
  available, median link round trip (the target appears that much later than it was spawned) and the number of rejected
  events. `capture_mode` is `browser_pointer_lock`. The summary dialog lists the caveats.
- Safety: the endpoints do nothing unless Axiom's dialog has a session open; bodies are capped (512 KB, 6000 events per
  post), every number is range checked, event times never go backwards or into the future, the clock cannot jump more
  than 10 s per post, and nothing writes config or files. The Web ESP server has no login, so the key and the
  address check are what keep a second LAN host from feeding events into your run.

Why the browser and not MAKCU itself: MAKCU V4 has **no movement stream** (only buttons, via `km.buttons`); `km.axis` and
`km.mouse` exist on V3 only, and `km.getpos` is a clamped position estimate you would have to poll. The browser sees the
mouse on the PC it is plugged into, with real timestamps.

### Movement from the MAKCU (V4) instead of the browser

MAKCU V4 has no movement stream, and a browser can only see a mouse plugged into its own PC. **Mouse movement from**
(Auto / The overlay page / MAKCU) lets Axiom read the movement from the MAKCU while the overlay page only draws.
`core/makcu_motion.py`:

- It polls `km.getpos()` (the firmware's pointer estimate, "from every mouse report the PC accepted") back to back and
  differences the answers. On a real V4 the probe (`tools/makcu_getpos_probe.py`) measured about 1,490 polls/s with a 0.65 ms
  round trip and no failures, so each mouse report is usually seen by one poll.
- It is an **estimate**: event times are the times the answers arrived (up to one poll late), the position may or may not be
  raw counts (the probe cannot tell), and the position is clamped to the virtual screen. `km.screen` is set to 32767 x 32767
  for the run and restored afterwards; the pointer is re-centred before it reaches an edge (the movement in that one poll is
  lost and counted). The profile is marked `capture_mode = "makcu_getpos"` and `meta.remote.makcu` holds the poll rate,
  round trip and re-centres.
- Buttons come from **Axiom's own aim code**: its stream reader keeps running and keeps `_btn_mask` current; the capture
  diffs that mask at every poll (a button already held at the start is state, not a click). The reader also hands the
  `km.getpos` replies to the capture (`set_reply_sink`). Only if no reader runs does the capture borrow the port itself.
- **Why the port is borrowed:** Axiom's stream reader treats `km.` plus a byte as a button frame, so a `km.getpos(...)`
  reply would look like a button press (aim engaged). `ExclusiveSerialLink` pauses that reader for the capture (the same
  mechanism `_query_info()` uses), the source parses the wire itself (`MixedParser`: binary frames + ASCII replies) and the
  button frames it saw are handed back to the reader on the way out, so a button held across the capture ends up right.
- The session clock is Axiom's (`perf_counter` since the join); the page only sends a heartbeat and draws the state it gets
  back (every 10 ms in this mode), so the cursor on the page lags by about one round trip. **The page starts by itself** (the
  announcement carries `input: "makcu"`; it joins up to 5 times, 3 s apart, if Axiom cannot read the device yet) because the
  mouse often does not reach the PC that shows the page, so a click there is impossible. Full screen and Pointer Lock need a
  click, so they are tried and optional here (press F11 for full screen); the page does not stop when it loses focus, and Esc or
  Axiom's Stop ends the run. If the lock is held it still keeps the real mouse from clicking other windows.
- Ends like the browser mode, plus `input_lost` when the MAKCU stops answering.

Not verified on a device: the end-to-end capture inside Axiom with its stream reader running (only a fake device and the
standalone probe), whether `km.getpos` is raw counts, and feel. Compare a MAKCU recording with a browser recording of the
same mouse before trusting its scaling.

Known limits: Pointer Lock with unadjusted movement is Chromium only (Firefox and Safari fall back to a plain lock and the
profile is marked). Chromium may report movement in scaled pixels at a display scaling other than 100 %, so counts can
differ from the mouse's real counts (the summary says so; use 100 % scaling and browser zoom for exact counts). Browsers
can merge mouse reports per frame (no `pointerrawupdate`), which coarsens timing.

## Not verified (Windows only)

- The web path in a real browser on the game PC: that Chromium delivers `pointerrawupdate` under Pointer Lock at the mouse's report rate, the unit of `movementX` at display scaling other than 100 %, full-screen + lock on a click, and the real link delay over Wi-Fi. Tested only against headless Chromium with the lock and full-screen calls stubbed and synthetic pointer events.
Real `WM_INPUT` delivery and a sustained ~1000 Hz, `ClipCursor` and cursor hiding and release (focus loss, Alt+Tab,
Ctrl+Alt+Del), DPI and multi-monitor geometry, the feel of the target loop, and the `qt_events` fallback.

## Privacy
Only mouse movement and buttons are read, only while the recorder window is open and only for the chosen duration, with a
visible HUD. The keyboard is not read (ESC is the window's own key event). Files go to `user/mouse_profiles/`
(git-ignored). Nothing is uploaded.
