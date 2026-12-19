# Changelog

## [Unreleased]

- **Single Target Mode now says what it does.** The label read "Lock on the nearest enemy at a time", but the setting never changed aiming: it only narrows the box list that auto-fire and the capture preview see to the target the aim picked (the aim itself, the in-game overlay and Web ESP always use every detection). The title is now just "Single Target Mode" with a description saying so, in the Inference page, the Web Control Inference tab and all ten languages (new key `single_target_mode_desc`). No behaviour change.
- **MAKCU V4.131+ firmware: "policy cleared" events and a safer click.** Newer MAKCU firmware tells the host when it clears its input masks and locks by itself (after a replug or when the `km.autorelease` lease runs out) with a `53 <kind> FE <reason>` frame. Axiom read that `FE` as a button id (mouse) or a key (keyboard, which added a phantom key `0xFE` that never went away). It is now recognised: the event is logged, the physical-movement lock is forgotten so it is sent again, and the button state is left alone. An injected click now always sends its release (even if the 30 ms wait is interrupted), and every connect releases any injected button a previous run left held. Does not claim to fix a lock-up on V4.180, which is a firmware *test* build; if the mouse locks up again, roll back to V4.122 (official) or V4.165 in Toolkit and send the support report.
- **Mouse Profile: MAKCU movement for the web recorder (V4).** MAKCU V4 has no movement stream and a browser cannot see a mouse plugged into another PC, so **Mouse movement from** (Auto / overlay page / MAKCU) lets Axiom read the movement from the MAKCU itself: it polls `km.getpos()` (about 1,500 times a second on a real V4) and differences the answers, while the overlay page only draws. The profile is marked as an estimate (`makcu_getpos`). The MAKCU stream reader is paused for the capture and handed back its button frames, so aim is never confused. With MAKCU input the overlay page starts by itself (no click needed: the mouse often does not reach that PC). Also: the web page no longer ignores `pointermove` when raw updates carry no movement, and warns when no movement arrives. Tested against a fake device only; `tools/makcu_getpos_probe.py` measured the poll rate on real hardware. See `docs/MOUSE_PROFILE.md`.
- **Mouse Profile: record on the Web overlay page for two-PC setups (MAKCU / UDP / NDI / UVC).** The recorder needed a mouse on the Axiom PC, which is not where the mouse is with MAKCU, and its full-screen window was on the wrong PC. **Record on** (Auto / This PC / Web overlay page) picks where it runs; Auto uses the web overlay when the move method is MAKCU or the capture method is UDP, NDI or UVC. The Web ESP overlay page open on the game PC switches to the target map by itself, locks the pointer (raw movement where the browser supports it) and sends timestamped mouse events back; Axiom runs the same target loop and timer. Esc, a lost page or a silent page ends the run safely. Not verified in a real browser on the game PC (headless Chromium with stubbed pointer lock only). See `docs/MOUSE_PROFILE.md`.
- **Mouse Profile tab on Keys & HW: record, import and export real mouse movement.** A new **Keys & HW | Mouse Profile** switch at the top of the page. **Record** opens a settings dialog (duration, one of three themes, cursor speed) and then a full-screen window that locks the mouse, shows aim-training targets and records raw mouse deltas with timestamps, target positions and hits (Windows raw input on its own thread); a summary lets you save, re-record or discard. **Import** reads a profile package, NPZ or CSV after validating it. Profiles are stored in `user/mouse_profiles/` (JSON + NPZ, raw data untouched, with approach / decel / click-dwell / post-click windows as index ranges), one can be selected as active, and **Export for ABCurves** writes ABCurves-style event files. The profile does not change aiming yet. Not verified on real hardware: raw-input rate, cursor locking, DPI / multi-monitor, and whether the export is useful ABCurves training data. See `docs/MOUSE_PROFILE.md`.
- **Experimental tab on the Aim page, with a Lateral Arc (off by default).** A new **Aim | Experimental** switch at the top of the Aim page; the Experimental tab holds features that may change or be removed. The first one, **Lateral Arc**, turns each aim step by a small angle that is zero at the start of a lock and at the target and largest halfway, so the approach bows slightly and still ends on the target (step length unchanged, applied after the PID and before Humanization). Settings: Arc Angle (default 15°), Arc Side (random / left / right / alternate) and Minimum Distance (default 40 px); part of aim presets (`aim.experimental.arc.*`), also in the Web Control Aim tab. See `docs/AIM_ARC.md`.
- **Custom aim part: Snap to Nearest Part First (Aim page → Target Point Tracking, Web Control Aim tab).** With Aim Part = Custom and the switch on, a fresh lock first aims at the closest part of the detection box; once the crosshair is inside the box the aim point glides to the Custom point (**Snap Glide Time**, default 150 ms; **Snap Inside Margin**, default 0 px, both Advanced). Off by default, so nothing changes until you turn it on. Settings are part of aim presets (`aim.target_area.custom_snap.*`). See `docs/TARGET_SNAP.md`.

## [6.8] – 2026-12-17

- **Data collection (Capture page → Data Collection tab).** Optionally saves a copy of the raw captured frame while aiming to `user/data_collection/<dd-mm-yy>/<name>_<HH-MM-SS>.png|jpg`, for building your own datasets. Settings: name (empty = random per run), interval, start delay after the aim key engages, skip unchanged frames (+ threshold), minimum detection confidence, only-while-aiming, PNG/JPG (+ quality), maximum images and a free-disk guard. The Enable switch is never persisted, saving runs on a background thread (frames are dropped, never the aim loop slowed) and nothing is uploaded. See `docs/DATA_COLLECTION.md`.
- **Templates and a guide for supporting other games.** `docs/ADDING_A_GAME.md` explains the recoil trajectory import, the weapon profile (names, aliases) and the attachment icon pack format, and what is still Apex-specific. `docs/templates/` holds ready-to-copy templates (`weapon_profiles.template.json`, `recoil_trajectories.template.json`, an `attachment_pack/` with a manifest and four placeholder icons). `tools/game_data.py` copies them (`init`) and checks your own files before you import (`check-profile`, `check-recoil`, `check-pack`).

## [6.7] – 2026-12-16

- **AI loop (capture, UDP receiver) starts by itself when a model appears.** Capture lives inside the AI loop, so with no loadable model nothing ran (no UDP receiver, no preview, no FPS) until Axiom was restarted. A model that is missing at start-up now shows a notice ("No model installed"), and the loop starts within a second once the selected model exists: picked on the Model page, downloaded from the Model Library, loaded from a preset or copied into `Model/`. It is not retried every second after a failure, stays stopped after **AI Stop** until the model changes, and leaves TensorRT builds to the Convert tab (`core/ai_autostart.py`).

- **The stream keeps running, and says why, when no model is loaded.** With a UVC / NDI / UDP capture method the source is now opened even while the AI loop is off (no model installed, a model that failed to load, or AI stopped), so the live preview, its FPS and the UDP stats work, and the preview carries a banner with the reason (`AI off: no model installed. Open Model > Model Library ...`). The source is handed over to the AI loop when it starts. Web Control `/api/status` adds `ai_idle_reason` (`core/idle_capture.py`).

## [6.6] – 2026-12-16

### New Features
- **FOV: Radius for Adaptive and Dynamic** (Inference → FOV: Radius, Web Control Inference tab): **Radius Control** (*Distance Adaptive* / *Fixed*), **Shrink Start Distance** and **Full Expansion Distance**, the same distance curve Anchor uses. *Distance Adaptive* keeps the FOV at its Minimum Size while the locked target is near the crosshair and widens it to the full size as the target moves away (shrink / recovery speed from the shared FOV durations). *Fixed* (the default) is the original behaviour, where the mode's own signals set the radius, so existing configs are unchanged.
- **`tools/replay_fov_detections.py`**: records a model's detections from your own gameplay clip and replays them through the real FOV / lock code of any checkout with your preset (`--mode`, `--src`), reporting FOV width stability, candidate flips, lock losses and selected-target jumps, so Adaptive/Dynamic changes can be compared on real data instead of synthetic noise.
- **Smart Centre Tracking** (Inference page → FOV: Movement, Web Control Inference tab; off by default; Anchor FOV): a steadier, lower-lag FOV centre. One adaptive follow stage replaces the two cascaded lags (calmer on a still or unreliable target, quicker on a fast one or a large error) and a small, bounded lead from the tracker's own velocity cancels the follow lag of a moving target. The lead fades at once on stops, reversals and direction changes, restarts after a target switch or reacquisition, and is zero for a stale or missing tracker, a Manual point or a closest-candidate pick. It only moves the centre: the radius is untouched. See `docs/ANCHOR_FOV.md`.
- **Apex Weapon & Optic Detector** (`src/apex_detector/`, `tools/apex_detector.py`; see `docs/APEX_DETECTOR.md`): analyses a recording (or a UDP stream) after the fact and writes a timestamped history of the equipped weapon, slot and optic as JSON and CSV. Interactive HUD calibration, PaddleOCR + template matching, confidence fusion, temporal confirmation, optic states none / unknown / unreadable, checkpoint resume and a `validate` command for labelled recordings. `install_paddleocr_local.py` now re-runs itself under Axiom's embedded Python and clears packages built for another Python version (running it with a system Python broke Axiom's numpy at start-up). If PaddleOCR is missing the detector offers to run `Install PaddleOCR.bat` (asks first; `--install-ocr` / `--no-auto-install`) and finds the AppData packages folder on its own. Read-only: no game interaction, no aiming features.
- **Recoil honours the Aim Start Delay, Recoil While On Target** (Aim page → Recoil Pattern, Web Control Aim tab): the pattern clock now runs during the Aim Start Delay (nothing is sent) so it counts from the first shot; **Recoil While On Target** (default on) can be switched off for recoil only without a target.
- **OCR / weapon scans no longer need the Capture Preview switch**: the UVC/NDI/UDP preview frame is always produced on demand, so the Capture Preview Stream switch only controls the side-panel stream. Renamed in the UI: **Capture Preview Stream** (stream section) and **Capture Preview Window ROI** (ROI section, with its Live checkbox now below the ROI image). mss/dxcam still feed no preview frame.
- **Recoil Without Target** (Aim page → Recoil Pattern, Web Control Aim tab; off by default): keeps compensating the recoil pattern while you fire with the aim engaged but no target in view (empty angle, or a target just lost); the same pattern player runs, so it stays continuous when a target appears or disappears mid-spray. Needs the aim engaged (aim key, toggle or Always Aim).
- **Recoil Scale** (Aim page → Recoil Pattern, Web Control Aim tab; default 1.0) converts pattern units to mouse counts, and the Other page's **Recoil Patterns → Import from JSON…** button (or `tools/import_recoil_trajectories.py`) imports auto/burst weapon trajectories from a JSON file into `user/weapon_profiles.json` (local only; nothing per-weapon is shipped). See `docs/RECOIL_PATTERN.md`.
- **Recoil Pattern** (Aim page → Recoil Pattern, Web Control Aim tab; off by default) replaces Projectile Lead, which was removed. While you fire, the active weapon's pull-down pattern from `user/weapon_profiles.json` is added to the aim movement (frame-rate independent, strength 0-200 %). No patterns are shipped; the starter template lists every weapon with `"recoil": null`. Old Projectile Lead settings are ignored. See `docs/RECOIL_PATTERN.md`. (The earlier Projectile Lead entry below is kept for history.)
- **Projectile Lead** (Aim page → Projectile Lead, Web Control Aim tab; off by default): for projectile weapons with travel time and bullet drop, estimates the target's range from its box size (one-time **Calibrate**), leads by latency + flight time and aims above a distant target by the drop. Projectile speed / scope zoom can be set manually or, with **Auto Weapon Profile**, taken from the weapon and optic the HUD detector sees via an editable `user/weapon_profiles.json`. New **Lead Acceleration** (noise-gated quadratic fit) for strafe starts/reversals. The starter template `weapon_profiles.example.json` (all detector weapon/optic names, empty speeds) is copied to `user/weapon_profiles.json` the first time Auto Weapon Profile is on. See `docs/PROJECTILE_LEAD.md`.
- **Target Proximity Analysis** (Aim page → Target Priority, Web Control Aim tab; off by default): for two detections beside each other it keeps the near/far order steady (hysteresis), rates each detection's confidence stability and feeds both into the Composite score, and makes the Anchor FOV's closest-target pick persistent. New **Target Link** (Visuals page / tab): a line between the two competing detections, green = closer to the crosshair, pink = the other, on the in-game overlay, the UVC/NDI/UDP preview and Web ESP. See `docs/TARGET_PROXIMITY.md`.
- **GIL Switch Interval** (Other page, Web Control Inference tab): Default 5 ms / 2 / 1 / 0.5 ms, applied immediately; smooths latency spikes on some systems (compare Pipeline Timing p99).
- **GPU Preprocessing** (Other page, Web Control Inference tab, off by default): colour swap, scaling and upload of each frame on the GPU for CUDA/TensorRT, with automatic CPU fallback. No model or TensorRT engine rebuild needed.
- **Pipeline Timing** (Other page, Qt and Web Control): per-stage latency (UDP assembly, JPEG decode, grab, preprocess, inference, postprocess, NMS, aim, frame age) with p50/p95/p99/max and a Copy report button; `AXIOM_PIPELINE_LOG=1` logs it every 10 s; extra diagnostic rows (inference run/copy split, GC pauses, GIL/OS stall `gil_lag`, Qt main-thread lag and paint time); `AXIOM_SWITCH_INTERVAL_MS` experiment knob. `tools/bench_udp.py` gained `jpeg-bench` and `preprocess-bench`.

### Fixed
- **Starting V1 OCR (or the V2 HUD detector) no longer looks like the whole app relaunching.** Their child processes re-ran `main.py`'s start-up (second splash, banner, onnxruntime and GUI imports); they are now spawned through `core/mp_spawn.py`, which skips that.

### Changed
- **Adaptive and Dynamic FOV are back to the original shrinking radius only.** The Move FOV With Target layer (Movement / Anchor / Lost groups), Smart Radius Control and the Radius Control choice were removed for them; Anchor mode keeps its own groups and Smart Centre Tracking. Old config keys for the removed settings are ignored.
- **The FOV centre controller is its own module** (`core/fov_centre.py`, `FovCentreController`): source resolution, smoothing, speed cap and lost phases moved out of `AnchorFovController`, which keeps only the Anchor radius. No behaviour change (the recorded Anchor trajectories reproduce bit for bit).
- **Aim Lead no longer drops out on fast scoped targets.** The velocity cap scales with the Scope Zoom and fast motion that is steady keeps its lead (only an inconsistent spike resets); Max Velocity range is now 300-8000 px/s.
- **Anchor FOV: Search now goes to the closest target.** While searching (and whenever there is no lock) the FOV follows the target the aim would pick - the same priority rule as target selection, measured from the crosshair instead of the old FOV position - so it no longer flips to whatever is nearest the lost anchor. The search area is now a **Search Radius** (Inference page → Anchor FOV: Lost Anchor, Web Control Inference tab; default 150 % of the FOV size, 100-400 %) instead of the fixed 300 px.
- **Status Panel opens after the pages are built**, so pressing it during start-up no longer hangs it.
- **Settings pages no longer stretch on wide windows**: the page body is centred and capped (880 px for one-column pages, 1500 px for two-column ones), so titles and their controls stay close together.
- **Start-up splash** now lists the main steps as they finish (pywin32/ONNX Runtime/CUDA/TensorRT libraries, settings, overlay, pages) with a progress bar, and the settings window is shown at its intended size once the splash closes. Set `AXIOM_NO_SPLASH=1` to disable it.

## [6.5] – 2026-12-16

- **Models are no longer bundled.** `Model/` and `Model_Hud/` ship empty; download what you need from **Model → Model Library** (the `Chr0mX/axiom-models` release). Source archives and clones are about 820 MB smaller. Models you already have in those folders keep working, and the Library marks them **Downloaded**. Dropping your own `.onnx` into `Model/` still works; `Model/*.onnx` and `Model_Hud/*.onnx` are now git-ignored.

- **Model Library: list and download models from a separate models repository.** New **Model Library** card on the Model page (and a matching module on the Web Control Model tab) lists every model in the catalogue and shows **Downloaded** when the file is already in `Model/` (or `Model_Hud/` for HUD models), otherwise a **Download** button with progress and Cancel. The catalogue is a `manifest.json` published as a release asset of `Chr0mX/axiom-models` and cached in `user/model_catalog.json`, so the list still shows offline; a stale list refreshes in the background when the page opens (never more than once per 5 minutes after a failure) and **Refresh** always fetches. Downloads are verified (size and SHA-256), written to a `.part` file and renamed only when complete, never overwrite an existing file, and only follow `https` on GitHub hosts. Web Control: `GET /api/model_catalog`, `POST /api/control/model_catalog_refresh`, `POST /api/control/model_download`, `GET /api/model_download/status`, `POST /api/control/model_download_cancel`; asset version 29. `tools/make_model_manifest.py` builds the manifest and the upload folder. See `docs/MODEL_CATALOG.md`.
- **`tools/publish_models.py`** publishes the catalogue in one command: builds the manifest, creates the `models` release (and a first README commit if the repository is empty), uploads only missing or changed assets so an interrupted run can be repeated, uploads `manifest.json` last, and verifies sizes and checksums. `make_model_manifest.py` now lists identical files once and stages with hard links instead of copies.
- **Models repository publishes itself.** `Chr0mX/axiom-models` has a **Publish models** GitHub Action: pushing `.onnx` files to `Model/` or `Model_Hud/` on `main` (or running it by hand, optionally as a dry run) builds `manifest.json` and uploads the models and manifest to the `models` release with `tools/publish_models.py`. The tool no longer trusts the repository permission probe inside Actions (the workflow token reports no push role).

## [6.4] – 2026-11-30

- **Anchor FOV: crosshair-distance adaptive radius.** New **Radius Control** (Inference page → Anchor FOV: Radius; Web Control Inference tab): **Distance Adaptive** (default) sizes the FOV from the real target's distance to the crosshair — tight when near, widening through a smoothstep between **Shrink Start Distance** (10 %) and **Full Expansion Distance** (80 %), normalised by the configured FOV so shrinking can't re-expand it, with a small jitter deadband; the shared FOV Min Size, Shrink Duration and Recovery Duration set its limits and FPS-independent speed. **Fixed** is the previous behaviour (a config without the new fields behaves as Fixed). The Manual source measures the locked target, never the offset point; a lost target recovers to full size. New settings `afov_radius_mode`, `afov_shrink_start`, `afov_expand_end` (aim-preset eligible). See `docs/ANCHOR_FOV.md`.
- **Web Control app shell for iOS Safari**: the page no longer scrolls as a document; one inner area scrolls, so Safari's translucent status bar and toolbar show a solid colour instead of content bleeding through. Studio's body now carries a solid background colour and the `theme-color` meta follows the active look. Asset version 28.
- **Web Control redesign and installable PWA**: Studio look in the desktop glass design (floating pill tabs, bottom bar on phones, dark/light theme, accent colour, animations switch, stored per browser), web app manifest + icons, a service worker (shell only; `/api` and every non-GET request are never cached), offline page, install button and "update available" banner. Needs `https://` or `http://localhost` for install/offline; plain LAN `http://` works as before.
- **Classic interface style**: Visuals → Appearance → **Interface Style** (Glass / Classic). Classic is the pre-redesign look; the choice (`ui.style`, never part of config snapshots) is read at start-up and applying it restarts Axiom (cancellable countdown, shared with the DirectML restart).
- **Glass interface (new default look)**: floating pill navigation (top or left dock), status pill with CPU % and five quick preset slots (assign from the Configs page's right-click menu), translucent setting cards, value badges, gradient sliders and switches, two-column pages on wide windows, theme/accent cross-fade, new Appearance settings (**Accent Colour**, **UI Animations**, **Navigation Position**; `ui.accent_color`, `ui.animations`, `ui.nav_dock`). Qt-only; see `docs/UI_REDESIGN.md` for the design, testing and what could only be checked off-device (Windows acrylic, snap layouts, fonts).

- **Settings clean-up (Qt app, Web Control, Web ESP)**
  - New global **Show advanced settings** switch (Aim, Inference, Capture, Keys & HW, Visuals, Other pages and the Web Control sidebar; one saved setting, `ui.show_advanced_settings`, never part of presets or snapshots). Hidden options keep their values. Existing config files load with it on, so nothing disappears on update.
  - Options now show only while they matter and are hidden, not greyed out: weapon-detection options per method, the HUD model, TensorRT-only precision, stick gauge (ViGEm Network), Anchor debug, predicted-aim marker, acrylic opacity, Web ESP / Web Control ports, preview options, Y-recoil detail, composite-only Confidence Weight, prediction / sticky-lock / Kalman / camera-compensation sub-options, Remote Mouse Buttons, MAKCU hardware.
  - Duplicate controls merged into one authoritative choice: **When Not Aiming** (full speed / reduced speed / stop; replaces the separate keep-detecting and idle switches), **DirectShow Engine** (OpenCV / Native DLL / FFmpeg; replaces two switches and their illegal combination), one click-method rule for MAKCU / ViGEm Network (also enforced by the Web Control API), one Anchor **Influence on FOV** card. Always Aim / Always Auto-Fire no longer rewrite your saved idle-detection choice; FOV Follow Mouse and CUDA IO Binding are decided at run time instead of being overwritten by the page.
  - Anchor features: removed redundant options (Disabled / Linear box-prediction modes, Custom position, manual X/Y, Prediction Strength, Radius / Minimum Radius). Anchor FOV's size is the FOV Width/Height. Old config files and presets load unchanged: every retired value is folded into its replacement.
  - Naming: Aim Lead, Anchor Box Prediction, Anchor FOV Look-ahead, Detection Range, FOV Width, Inference Interval; duplicate group titles removed; the same wording in the app, the English language pack (+270 previously missing strings) and Web Control.
  - Web Control fixes: Model/Precision/Backend picks stay put until you press Switch (and survive Refresh and the status poll), saved COM port shown immediately, preset/config loads refresh every tab, search keeps matching primary controls, 11 settings use the app's percent units, failures of action buttons are reported instead of silent, the ViGEm token is never returned by the API, labelled controls and touch-sized targets, Web ESP page allows zoom and survives blocked storage.
  - Qt fixes: rebuilding a combo or syncing a page no longer writes config; preset loads no longer re-probe capture devices; Convert's draft survives the 1 s sync; one cancellable restart countdown; first-run wizard defaults to DirectML without an NVIDIA GPU; stale-after-language-switch cards refreshed; results use one InfoBar helper (confirmations stay dialogs); empty Model / Configs lists explain what to do.
  - Removed unused code (hidden UVC width/height cards, write-only dicts, pass-through methods, import-time colour constants, GPU hotspot/voltage switches that NVML cannot serve); `lock_decay_frames` is no longer written to config files (still read to migrate old ones).

- **Anchor FOV: fit to the target box while aiming** (opt-in, Inference page / Web Control): with **Fit FOV to Target Box While Aiming** the Anchor FOV shrinks to the locked target's detection box plus an adjustable **Fit Padding** (never larger than FOV Width/Height, centred on the anchor) while aim is active, and glides back to the normal size when aim is released. No lock yet = full size; a brief anchor loss keeps the fitted size through the FOV Lost Delay. Off = identical output to before. See `docs/ANCHOR_FOV.md`.
- **Duplicated Anchor / Inference / Aim settings merged** (old configs, presets and scripts load unchanged; saved field names and JSON paths are the same except the one merge below):
  - Anchor estimator tuning (mode, strength, smoothing, acceleration, confidence, history, maximum distance) lives only in the new **Anchor Estimator** group on the Aim page (Aim tab in Web Control); the Inference page keeps Enable Box Prediction, **FOV Prediction Horizon** and the FOV influence, with a pointer.
  - Anchor FOV **FOV Look-ahead** is one slider (0 = off) instead of a switch plus a time; the old switch is folded into the time on load.
  - Lock timing moved from the Inference page to Target Tracking on the Aim page, behind Sticky Target Lock: Lost Target Timeout, Minimum Lock Duration, Target Switch Threshold, Reacquisition Radius, Tracking Confidence - together with Lock Persistence, IoU Match and Gap Extrapolation. The Inference page keeps only the lock-retention hint.
  - Clearer names: Aim Lead History, Aim Step Smoothing (was Output EMA), Estimator History / Smoothing, FOV Anchor Smoothing, FOV Lost Delay - each description names the setting it is separate from.
- **Anchor aim-lead Prediction Method** (Aim page → Advanced Aim Tuning → Prediction Method: Velocity / EMA / Rolling / **Anchor**): leads the aim point with the Anchor estimator (time-based least-squares velocity, noise-gated acceleration, confidence, gap coasting / restart) on its own track, fed the compensated box so your own mouse and camera drift never read as target velocity. Works without "Enable Box Prediction" and shares its tuning (mode, strength, smoothing, acceleration, confidence, history, max distance; to turn the lead off, turn Aim Lead off or pick another method). No extra jitter on a still target; accuracy on moving targets matches Velocity / Rolling. Default stays Velocity. See `docs/ANCHOR_PREDICTION.md`.
- **ViGEm Network** mouse method (restored from the `VigemNetwork` branch): drives a remote ViGEm virtual Xbox 360 controller over TCP, optionally uses the remote PC's mouse buttons as the aim trigger over the same connection, and draws a virtual-stick gauge on the overlays. The connection token is a credential and never travels in a full-config snapshot.
- **Anchor Prediction** (opt-in, Inference page): predicts the locked target's next box (position, size, velocity, optional acceleration, confidence) from a time-based fit over its recent history, and uses it to open/close the Adaptive and Dynamic FOV earlier and to keep a fast target's lock instead of re-locking the wrong one. Modes: Velocity, Smoothed, Adaptive. Off = exactly the previous behaviour. Optional debug overlay (predicted box, velocity, confidence) on the in-game overlay, capture preview and Web ESP. See `docs/ANCHOR_PREDICTION.md`.
- **Anchor FOV** (new FOV mode next to Fixed / Adaptive / Dynamic): the FOV centre follows an anchor (the selected detection, the tracker, or a manual point; box centre / top / bottom plus an X/Y offset) with the size taken from the FOV Width/Height. Smoothing, follow speed and a speed cap, optional look-ahead, Hold / Return to Centre / Search when the anchor is lost. Drawn live on the in-game overlay, the capture preview and Web ESP. See `docs/ANCHOR_FOV.md`.
- Fix: the aim/Always-Aim MAKCU button read errors were swallowed every frame, so a failing device silently disabled aiming; they are now logged (throttled). Other silent failures on the capture/semantic-filter/MAKCU-writer paths are reported the same way.
- Fix: importing `model_detect` (Model page, Web Control model info) put the bundled Windows `site-packages` at the front of `sys.path` and shadowed the interpreter's own packages; the path setup now only runs when the file is executed as a script.
- Security: the update page URL (from the GitHub API response) is only opened if it is an `https://github.com` URL; the NDI installer download has a timeout.
- Removed: unused code (an old Qt key-code table, a few unused helpers) and 34 obsolete translation strings of removed features. The two MAKCU debug REPLs moved from `src/` to `tools/` (`python tools/makcu_debug.py`, `python tools/makcu_debug_binary.py`).
- Development: tests no longer fake `win32api`/`cv2` for the whole run (they failed or passed for the wrong reasons depending on file order); CI lints `src tests tools` with all pyflakes rules as a blocking check; test/lint tools moved to `requirements-dev.txt` (removed from the runtime requirement files); `.gitignore` no longer hides every `*.json`.
- Web ESP with UVC fixed crop (e.g. 640x640 of a 1920x1080 device): the overlay now shows the real UVC frame and places the crop at its centre instead of stretching the crop over the whole page.
- New "Tracer From Bottom Center" toggle (Visuals, Web Control): tracer lines start at the bottom-center of the screen instead of the crosshair, on the in-game overlay, capture preview and Web ESP.
- Web Control: LAN Speed Test / Test Connection ping no longer inflated by Axiom's own threading (async ping route, 1 ms timer resolution); the result shows how long Axiom itself spent per request. New "UDP stream" line: frame interval, jitter, packet spread, lost and reordered frames of the live UDP capture stream.
- Web Control: live NVIDIA GPU tiles in the sidebar (same sensors and switches as the status panel). Model Info now shows the precision actually running (FP16/FP32 · provider · RUNNING) and what is selected but still pending.
- Web ESP overlay: HUD wording matches Web Control; the top-right badge lists the enabled Visuals (Crosshair, FOV, Boxes, Confidence, Detection Range, Tracer Line, Predicted Aim Point); draws the Predicted Aim Point; sharp on high-DPI screens; less delay (event-driven sending on new detections, 1 ms timer, per-client latest-frame sending, newest-packet-only parsing). New "Web ESP Update Rate" setting (15–240 Hz, default 60) in Visuals and Web Control; the HUD shows draw FPS and data Hz separately.
- New Line Thickness sliders (1–10 px) for FOV, Detection Range, Tracer Line and Predicted Aim Point on the in-game overlay, capture preview, Web ESP and Web Control. The Web ESP tracer is now 2 px by default (was 1 px) to match the desktop overlay.
- Web Control: LAN Speed Test on the Other tab (ping/jitter, download, upload between the browser and the Axiom host).
- Web Control client: FOV shrink mode, advanced FOV, retention and tracking settings on the Inference tab. Web ESP: retention FOV boundary and track-only lock highlight.
- Opt-in lock retention: a locked target that leaves the shrunk FOV stays tracked (not aimed) inside a retention FOV instead of being dropped or stolen; class gate for lock continuation; confidence EMA now decays during misses.
- New opt-in "Dynamic Safeguards" (FOV shrink mode Dynamic): boundary-proximity cap and settle-gated speed/turn terms.
- PID time normalisation (opt-in) now uses the exact P gain `1-(1-Kp)^k`; EMA/FOV slew ignore non-finite or stale `dt`; FOV bounds validated; radius reacquisition rejects ambiguous matches.

- MAKCU V4.103+: device-side autorelease (5 s, kept alive by a 2 s heartbeat) releases injected buttons if Axiom crashes. No effect on V3 firmware.
- MAKCU docs now point to https://makcu.com/mcp/documentation; the old k4tech Rust library docs were removed.
- Stopping inference now restores the process priority it raised to (HIGH by default); before, Axiom stayed at HIGH until it closed.
- `performance.latency_stats.enabled` now logs its per-frame timings at INFO, so they appear in the console; they were logged at DEBUG and never shown.
- FOV shrinking has three modes (Fixed, Adaptive, Dynamic) with an expansion delay and recovery duration; target tracking gained a lock state machine, time-based Lock Persistence (replaces Lock Decay Frames; old values convert), Lost Target Timeout, Reacquisition Radius, Minimum Lock Duration, Target Switch Threshold and a separate Tracking Confidence. Configs saved with FOV reduce on keep the old fixed behaviour.
- New opt-in "Frame-Rate Independent PID" (Aim → Aim Speed): scales the P and I response by elapsed time so aim speed doesn't change with the inference FPS. Off by default; identical at 60 FPS.
- The semantic filter's short deny words (`tie`, `bin`, `box`, `car`, `star`, ...) now match whole words of a class name, so names like `entities` or `cabin` are no longer dropped by accident. Longer deny words still match as substrings, and a deny word still wins over an allow word.
- Dev scripts (`bench_udp.py`, `_bench_udp_sender.py`, `obs_inspect_filters.py`) moved from `src/core/` to `tools/`; run them as `python tools/<script>.py`.

### New Features
- **Web Control:** a LAN control panel (token-protected) that mirrors every desktop tab: model/backend switching with confirmed restart, AI start/stop, MAKCU connect, TensorRT conversion with a live log, presets and full configs, Quick Preset slots, live capture preview for UVC/NDI/UDP, settings search. Two interface styles (Studio, the default, and Instrument) chosen on the Other tab; Studio uses the full window width. Presets and configs are shown as a card list with a "Loaded" tag.
- **Presets vs. configs:** presets hold only Aim-tab settings; configs are full snapshots. Both are listed on the Configs page, with a diff preview before loading. The status panel shows the active preset/config.
- **FOV:** rectangular or elliptical FOV; "Reduce FOV on Active Target" ramps the FOV down while a target is locked.
- **Targeting:** target-class multi-select; a raw-vs-predicted aim marker; opt-in prediction refinements (capture timestamps, least-squares velocity, velocity deadzone, own-mouse compensation); Aim Start Delay.
- **Humanization:** per-feature fine-tuning sliders, Reset to Defaults, optional idle Micro-Jitter.
- **MAKCU:** V4 / MAKXD binary protocol, UDP connection, device hotkeys, physical-move lock, mouse spread, Left/Right/Middle as Always Aim buttons, and a background auto-connect retry.
- **Capture:** Capture FPS Limit; a HUD UDP Stream for weapon detection on cropped 2-PC streams; frames are only decoded or previewed when something uses them.
- **Status panel:** optional NVIDIA GPU monitoring. `nvidia-ml-py` is bundled, so `Install NVML.bat` is gone; it needs an NVIDIA GPU and driver.
- **Models:** searchable model lists, a TensorRT-cached ✓/⬇ badge, automatic redirect to Convert when an engine is missing.
- **Keys page:** hotkey conflict warning.

### Changed
- **User data moved to `user/`:** config.json, state.json, language.json, model_notes.json, theme_colors.json, presets/ and configs/ are moved there automatically on first start (never overwriting).
- **Config schema v3:** new keys/inference/weapon_detection groups; the Remote Control token and other app state live in `state.json`, so `config.json` is safe to share. Older files still load.
- The desktop GUI refreshes lightly once a second without device scans, and loading settings never writes back.
- Versioned releases, CI (ruff, tests, mypy) and audit safety fixes (atomic config saves, corrupt-file quarantine, snapshot imports can't enable remote control or point at executables).

### Removed
- Anti-Recoil (Smart Jitter), the alternative movement curves, Dynamic FOV, Third Person Mask, and the Keep Detecting toggle on the Inference page.
- Unused code: hidden installer helpers on the Model and Aim pages.

---

## [6.3] – 2026-08-16

- **PID Unsafe Mode:** lets the Kp sliders go up to 1.00.
- `onnxruntime-gpu` pinned to 1.26.0 (last CUDA 12 build).
- Web ESP box scaling fixes and audit bug fixes (BUG-02/03/05/06/07), plus a MAKCU Y-axis overshoot fix.

---

## [6.2] – 2026-06-05

### New Features

#### 2D Kalman Filter (Target Tracking)
- New **Kalman Filter** aim-point smoother in the Target Tracking group
- 2D constant-velocity filter (state: position + velocity) — smoother and more predictive than EMA for fast-moving targets
- Configurable **Process Noise** and **Measurement Noise** sliders (lower = smoother / higher = more reactive)
- **Mutually exclusive with EMA** in the UI — enabling one automatically disables the other

#### Smart Jitter (Recoil Simulation)
- New **Smart Jitter** feature in the Anti-Detection group
- Fires pixel noise only when the detected bounding box is small relative to the detection range (i.e. target is far away), not on every frame
- Three strength presets: **Low (±1 px)**, **Medium (±3 px)**, **High (±6 px)**
- **LMB gate toggle** — when enabled, jitter only activates while left mouse button is physically held (uses `km.left()` on MAKCU for hardware-accurate detection)
- Configurable **box size threshold** (1–50% of detect range)

#### MAKCU LMB State Query
- `MakcuMouse.query_lmb_state()` — queries `km.left()` via the MAKCU ASCII API to detect physical button state (0=up / 1=raw physical / 2=injected / 3=both)
- Result cached for 16 ms to keep serial traffic ≤ 60 Hz
- `lmb_held` property exposes the physical state (bit 0) for use in aim logic
- *(Since removed: `query_lmb_state()`/`query_rmb_state()` duplicated the `lmb_held`/`rmb_held` properties with no external callers and were deleted in a later cleanup pass — the properties themselves remain.)*

#### MAKCU Debug Utility (`src/makcu_debug.py`)
- Standalone script for testing MAKCU serial communication
- Tests all mouse button state query methods: `km.left()`, `km.right()`, `km.middle()`, `km.catch_ml()`, `km.getpos()`, `km.mo()`, `km.silent()`
- Tests Misc API: `km.device()` (connected HID type) and `km.info()` (MAC, firmware, temperature, USB VID/PID, serial numbers, polling rates, fault flags)
- Live ~50 Hz poll loop that prints state changes while you hold/click buttons

---

### Removed / Cleaned Up

- **Auto Match FPS** toggle removed — the feature did not function as intended
- **Skip Letterbox** toggle removed — replaced by always-on letterbox preprocessing (correct aspect-ratio handling)
- **Model Input Size** UI slider removed — the underlying config field is kept for compatibility

---

### Fixes & Improvements

- Letterbox preprocessing is now always active — fixes systematic Y-axis coordinate errors when the detection region is non-square (e.g. crosshair near screen edge)
- `preprocess_image()` no longer accepts `fast_resize` parameter (removed dead code path) — *(since re-added: `fast_resize` came back as a legitimate fast-path for square-but-non-model-size captures, derived from the frame's own shape in `ai_loop.py`; see CLAUDE.md's ONNX/TensorRT section for the current preprocess behavior)*
- `ai_loop.py` screenshot interval simplified — removed conditional branch that was never correctly triggered
- All 10 language files updated with new Kalman and Smart Jitter UI strings

---

## [6.1] – Previous Release

- TensorRT FP16 acceleration support
- CUDA IO Binding zero-copy inference
- Frame skip gate (pixel-diff threshold)
- Sticky target lock with IoU matching and decay frames
- MAKCU baud rate upgrade protocol (115200 → 4 Mbaud)
- UVC / NDI capture preview thread decoupling
- EMA aim-point smoothing
- Velocity prediction with configurable horizon and history
- Target priority modes: Distance / Confidence / Composite
