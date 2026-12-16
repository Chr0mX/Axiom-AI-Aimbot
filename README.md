<div align="center">

![Version](https://img.shields.io/badge/Version-6.4-green.svg)
![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)
![License](https://img.shields.io/badge/License-PolyForm--Noncommercial%201.0.0-blueviolet.svg)
![GitHub last commit](https://img.shields.io/github/last-commit/Chr0mX/Axiom-AI-Aimbot)
![Repo Size](https://img.shields.io/github/repo-size/Chr0mX/Axiom-AI-Aimbot)

<h1>Axiom AI</h1>
<p>Adaptive aim assistance powered by computer vision to support gamers who need it most.</p>

## <a href="https://discord.gg/DpcqaQEj5b">Discord (Support)</a>

<p>
  <img src="./docs/images/ui-glass-aim.png" alt="Axiom's glass interface: floating pill navigation, translucent setting cards and the quick-preset pill" width="860">
</p>
<sub>Offscreen render of the default glass interface (Windows acrylic and fonts look slightly different on a real desktop).</sub>

<p><strong>If this project helps you, please give us a ⭐ Star!</strong></p>

</div>

## About this fork

The original Axiom AI Aimbot project (by iisHong0w0) is no longer maintained/available. This repository is a **new, "vibe coded" continuation** — rebuilt and extended largely through AI-assisted development on top of the last available codebase. Expect faster, more experimental iteration than a traditional hand-maintained project; things are actively being reworked, and some corners (see **Beta** below) are genuinely unfinished.

If you're looking for the original project, it's gone — this is what's actively developed now.

## Overview

Axiom AI is a computer vision application for real-time object detection and aim assistance. Built with Python and ONNX Runtime, it supports DirectML, CUDA, and TensorRT GPU acceleration paths with automatic fallback, and ships a modern Fluent Design UI with multi-language support and a first-run setup wizard.

## Beta features

These are early/incomplete — used at your own risk, and feedback is welcome:

- **Weapon detector (Apex Legends only, for now)** — selectable in Inference settings as `second_inference_mode` (Off / OCR / ONNX), runs in its own process so it never blocks the main aim loop.
  - **PaddleOCR-based** weapon-name reader — functional but currently not reliable/useful enough to depend on; left in the codebase but effectively unused (`src/core/ocr_inference.py`).
  - **YOLO-based** weapon HUD detector — trained models are downloaded into `Model_Hud/` from the Model Library, selected from the Model page's HUD Model dropdown (the Game Profile there sets where the HUD is cropped from). Results show on the Capture page's Active Weapon section as a Weapon Status board: weapon, fire mode, optic, barrel, stock, mag, hop-up and turbo, with rarity colours. For a 2-PC setup whose UDP stream is cropped to the center, turn on **HUD UDP Stream** so the HUD arrives on its own port. Still beta: detections aren't used to change aiming yet.
  - Goal once this is trusted enough: automatically apply the matching recoil-control pattern for the detected weapon.

Found a feature in the code that isn't listed above? Let us know rather than assuming — some things in progress aren't ready to be called a "feature" yet.

## Key Features

- **Advanced Aim Control**
  - PID controller with separate X/Y axis tuning; an **Unsafe Mode** toggle re-maps the reaction-speed (Kp) sliders from the default safe 0–0.5 range up to a full 0–1.0 for users who want to push past the normally-capped travel.
  - Customizable FOV with independent width/height (so it can be a rectangle, not just a square) and an optional circle/ellipse shape, plus an independent detection range.
  - **Reduce FOV on Active Target** — once a target is locked the FOV shrinks gradually to a set percentage, so another target near the edge can't steal the lock. Three shrink modes: **Fixed** (always the set percentage), **Adaptive** (tightens while the target is steady, confident and central; opens when it nears the edge) and **Dynamic** (reacts to the target's speed, direction changes and detection stability), with an expansion delay, a recovery time and an optional lock-retention zone.
  - **Anchor FOV** — a fifth FOV mode (next to Off, Fixed, Adaptive and Dynamic) where the FOV *moves*: its centre follows an anchor (the selected detection, the tracker, or a manual point; box centre / top / bottom plus an X/Y offset) with adjustable smoothing and speed limit, optional look-ahead, and a Hold / Return to Centre / Search behaviour when the anchor is lost. Its size is the FOV Width/Height, or - with **Fit FOV to Target Box While Aiming** - the padded box of the locked target while aim is active (released again when aim is not). **Radius Control: Distance Adaptive** (default) keeps the FOV tight while the target is near your crosshair and widens it smoothly as the target moves away (a smoothstep between **Shrink Start Distance** and **Full Expansion Distance**, measured against your configured FOV so it can't oscillate), using the shared FOV Min Size, Shrink Duration and Recovery settings for its limits and speed; **Fixed** keeps the old always-FOV-Width behaviour. See [docs/ANCHOR_FOV.md](docs/ANCHOR_FOV.md).

<p><img src="./docs/images/ui-anchor-fov-radius.png" alt="Inference page in Anchor FOV mode with the Radius group" width="760"></p>
  - **Target class filter** — pick which model classes count as targets (e.g. enemies only on a model that also detects teammates).
  - **Aim Start Delay** — wait a set number of milliseconds after aim engages before moving.
  - Single-target mode for focusing on the nearest threat.
  - FOV follows mouse cursor for dynamic aiming.
  - Configurable head/body region ratios, plus manual fine-tune for the exact aim point; the head ratio can also scale automatically with target distance (box height).
  - Aim deadzone to reduce over-travel on tiny corrections.

- **Humanization**
  - Master enable + intensity slider that scales every effect at once, plus a per-feature on/off toggle and fine-tuning sub-slider for each: micro-jitter, motion variation, speed shaping, micro-stutter, and reaction-time variability.
  - Optional **Apply While Aiming Idle** — extends Micro-Jitter's tremor to frames where the aim key is held but no target is currently locked, so a held-but-idle aim isn't perfectly still.
  - One-click **Reset to Defaults** for the whole block.

- **Y-Axis Recoil Suppression**
  - Dedicated Y-axis reduction with configurable delay, ramp, floor, settle threshold, and velocity-restore.
  - Automatically scales down upward correction to compensate for in-game weapon recoil.

- **Smart Tracker (Prediction System)**
  - Velocity-based (constant-velocity extrapolation) and 2D Kalman-filter-based motion prediction for leading moving targets — independent toggles, so both can run together (prediction extrapolates ahead, Kalman then smooths the result).
  - Configurable prediction horizon, history length, and a velocity sanity cap that discards history and resets cleanly on a sudden detection jump (e.g. a new target acquired far from the last one) instead of extrapolating garbage.
  - Optional refinements: capture timestamps, least-squares velocity, a velocity deadzone, and own-mouse compensation; a second overlay marker shows the predicted aim point next to the raw one.
  - Both predictors also reset on true target loss so stale velocity never carries into whatever's acquired next.
  - **Anchor Box Prediction** (opt-in) — predicts the locked target's next *box* (not just the aim point) from a time-based fit over its recent history, and uses it to open or tighten the Adaptive/Dynamic FOV ahead of time and to keep a fast target's lock instead of switching to the wrong one. Velocity / Smoothed / Adaptive modes, with an optional debug overlay. The same estimator is also available as an **Anchor** Aim Lead Method on the Aim page (Velocity / EMA / Rolling / Anchor), which works without the FOV layer's switch and shares its tuning (the **Anchor Estimator** group on the Aim page). See [docs/ANCHOR_PREDICTION.md](docs/ANCHOR_PREDICTION.md).
  - Sticky lock with IOU-based target persistence across frames — tolerates a few bad detection frames without dropping the target; the IOU threshold adapts to FOV size.
  - Smart center-mass aim point that adapts to crouching targets.
  - Weighted target-priority modes — distance-only, confidence-only, or a composite of both.
  - Optional semantic false-positive filter (class allow/deny lists, geometry heuristics, min box size) to drop vegetation/vehicle/HUD misdetections before target selection.

- **Auto Fire (Triggerbot)**
  - Adjustable delay and fire intervals.
  - Target priority settings (Head / Body / Both).
  - Always-on mode or key-activated toggle.

- **High Performance**
  - ONNX Runtime with DirectML, CUDA, TensorRT, or CPU inference, with automatic fallback across providers.
  - **TensorRT engine caching** — models with no cached engine yet are automatically redirected to the Convert tab to build one in the background (with a progress bar) instead of freezing the aim loop on a blocking 1–5 minute compile. The Model page also shows a ✓/⬇ badge on every entry so you know which models already have a cached engine before you even pick one.
  - Zero-copy CUDA IO binding for minimal GPU↔CPU transfer overhead.
  - Low-latency three-thread pipeline: capture → preprocess → inference, fully decoupled.
  - Idle detection throttling to reduce resource usage when not aiming.
  - **Multiple Input Methods**
    - **SendInput** (Windows API)
    - **ddxoft**
    - **Arduino Leonardo**
    - **Xbox 360 Virtual Controller**
    - **ViGEm Network** (a remote PC's virtual Xbox 360 controller over TCP; that PC's mouse buttons can act as the aim trigger on the same connection)
    - **MAKCU** (USB HID, 4 Mbaud, auto-reconnect, hardware button-state reads, Hold/Toggle aim mode with a configurable disengage delay). Connects automatically at startup or when plugged in later. V4 / MAKXD firmware adds a binary protocol, a UDP connection, device keys as hotkeys, physical-move lock while aiming, and mouse spread.

- **Live Capture Preview**
  - Collapsible side panel shows the active capture feed in real-time with FPS counter.
  - Supports pop-out mode and optional crop to detection region.
  - Works with all backends: dxcam, MSS, UVC (with an optional native DirectShow v2 capture path for lower, OBS-like latency), NDI, and UDP (an MJPEG-over-UDP stream matching OBS's `udp_stream_filter` plugin, for capturing from a second PC).
  - **Capture FPS Limit**, and frames are only decoded or drawn when something is actually using them.
  - **HUD UDP Stream** — for a 2-PC setup whose main UDP stream is a small center crop: a second OBS filter sends just the weapon HUD to its own port (default 5601) so weapon detection still works.

- **Web ESP Overlay**
  - Streams live detection boxes/state to a lightweight web page over WebSocket.
  - Point an OBS Browser Source (or any browser, on any machine on the network) at it to render ESP without capturing the main game overlay.
  - HUD wording matches Web Control: Aim Toggle, Aim Status, model, capture method, capture FPS, inference FPS, target count, and network latency with draw FPS and data rate (Hz) shown separately — draggable and stylable from the in-page settings panel.
  - The top-right badge lists which overlays are on (Crosshair, FOV, Boxes, Confidence, Detection Range, Tracer Line, Predicted Aim Point).
  - Low delay: frames are sent as soon as a new detection exists, up to **Web ESP Update Rate** (15–240 Hz, default 60, in Visuals and Web Control), and a slow client skips stale frames instead of lagging everyone. The data rate can't exceed your inference FPS.
  - Tracer Line can start at the crosshair or, with **Tracer From Bottom Center**, at the bottom-center of the screen.
  - Line Thickness sliders (1–10 px) for FOV, Detection Range, Tracer Line and Predicted Aim Point, on the in-game overlay, the capture preview, Web ESP and Web Control.

- **Web Control (remote settings from any browser on your network)**
  - Turn on in **Other → Remote Control**; open the shown address and paste the access token.
  - Every desktop tab is mirrored: switch model/backend (with a confirmed restart when needed), start/stop AI, connect MAKCU, run a TensorRT conversion with a live log, change any setting, and watch a live capture preview for UVC/NDI/UDP.
  - Presets and configs as a card list (the loaded one is marked), plus five Quick Preset shortcut slots in the sidebar.
  - Sidebar GPU tiles (temperature, load, VRAM, fan, clocks, power) when GPU Monitoring is on; Model Info shows the precision actually running (e.g. FP16 · TensorRT) and any selected-but-pending change.
  - **LAN Speed Test** and Test Connection on the Other tab: ping/jitter (with how long Axiom itself spent per request), download, upload, and — when capture is UDP — frame interval, jitter, loss and reordering of the live UDP stream.
  - Two looks to choose from on its Other tab: **Studio** (default, uses the full window width) and **Instrument** (dense). Studio follows the desktop app's glass design: floating pill tabs (a bottom bar on phones), light/dark theme, an accent colour and an animations switch, all remembered per browser.
  - **Installable app (PWA)**: add it to your home screen or desktop from the Other tab. Install, the offline page and the service worker need a secure context (`https://` or `http://localhost`); over a plain `http://<LAN-ip>` address the page works as before without them. Settings and status are never cached. On iPhone Safari the page is an app shell (only an inner area scrolls) so the status-bar strip stays solid instead of showing content through it.

<p>
  <img src="./docs/images/web-control-desktop.png" alt="Web Control on a desktop browser" width="560">
  <img src="./docs/images/web-control-phone.png" alt="Web Control on a phone" width="180">
</p>

- **Status Panel GPU Monitoring** (optional, NVIDIA)
  - Temperature, load, VRAM, fan, clocks and power on the in-game status panel, each switchable. Needs an NVIDIA GPU and driver; the NVML bindings (`nvidia-ml-py`) are bundled.

- **Model & Config Management**
  - Searchable, filter-as-you-type model dropdown on both the Model and Convert pages.
  - Hotkey conflict warning — flags genuinely confusing rebinds (a redundant duplicate within the same key group, or the toggle key landing on the same button as a hold key) without flagging intentional "one button does two things" setups as a problem.
  - **Presets** hold only the Aim tab's settings (aim, tracking, humanization); **Configs** are full snapshots of every setting. Both live on the Configs tab.
  - Loading either shows a summary of exactly what it will change first, instead of silently overwriting your current settings. The status panel shows which one is loaded.

- **Glass interface (default) and Classic**
  - Built with PyQt6 + QFluentWidgets. A floating **pill navigation** with a sliding accent highlight sits in the title row (or dock it as a vertical rail on the left; drag it or use Visuals → Appearance), with a bottom **status pill** showing CPU load, five **quick preset slots** (assign by right-clicking a preset on the Configs tab) and the loaded preset.
  - Translucent setting cards with value badges, gradient sliders and large switches; pages use two columns on a wide window and one on a narrow one; theme and accent changes cross-fade.
  - Choose any **accent colour** and turn **UI animations** off in Visuals → Appearance. Acrylic (frosted glass) window effect with configurable transparency; Dark / Light theme toggle.
  - **Classic**: prefer the earlier look (left navigation, stock cards, one column)? Visuals → Appearance → **Interface Style** → Classic. The choice is read at start-up, so Axiom restarts to apply it (cancel the countdown to apply it on the next launch). Classic ignores the accent colour, animation and dock settings.

<p>
  <img src="./docs/images/ui-glass-left-dock.png" alt="Glass interface with the navigation docked on the left" width="420">
  <img src="./docs/images/ui-classic-aim.png" alt="The Classic interface style" width="420">
</p>

- **Other interface features**
  - Chroma visuals — cycling hue box colors for ESP-style overlays, plus named box-color theme presets.
  - First-run Setup Wizard for quick configuration.
  - Detailed Other page for debugging device/provider state.

- **Multi-Language Interface**
  - English, 中文, Français, Deutsch, हिन्दी, 日本語, 한국어, Português, Русский, Español.

## Supported Games (Pre-trained Models)

Axiom no longer bundles models. Open **Model → Model Library** and press **Download** on the ones you want; they are
fetched from the [`axiom-models`](https://github.com/Chr0mX/axiom-models) releases, verified (size and SHA-256) and saved
into `Model/` (or `Model_Hud/` for HUD models). A model you already have shows **Downloaded**.

| Game | Models in the library |
|------|------|
| Apex Legends | many variants (pick by epoch/resolution/architecture), e.g. `Apex_16.5k_ep100_Y26_640.onnx` |
| Counter-Strike 2 | `CS2_8n.onnx` |
| Fortnite | `Fornite_8n.onnx` |
| PUBG | `Pubg_8n.onnx` |
| Roblox | `Roblox_8n.onnx` |
| Valorant | `Valorant[PURPLE]_8s.onnx` |
| Delta Force | `Delta Force Hawk 640 300 epoch.onnx` |

> You can also train and import your own ONNX models.

## Why does Axiom exist?

Axiom is designed for gamers who are at a disadvantage compared to regular players, including but not limited to:
- Players grieving from parental loss
- Physical disabilities
- Intellectual disabilities
- Visual impairments
- Poor hand-eye coordination
- Poor FPS performance
- Hand tremors
- Parkinson's disease
- Neurological disorders
- Players with one arm/hand
- Players using feet due to hand loss
- Players using mouth due to limb loss
- Paralyzed players using brain-computer interfaces or eye trackers
- Colorblind players
- Blind players
- Players without glasses
- Elderly players
- Chronic fatigue syndrome
- Nystagmus sufferers
- Brain injury sequelae
- Spatial perception disorders
- Anxiety disorders
- ADHD
- Movement disorders
- Autism
- Sleep-deprived players
- Overconfident players
- Players prone to overthinking
- Emotionally volatile players
- Wrong DPI settings
- No mousepad users
- Limited mouse space
- Low-quality mouse users
- Cloud gaming users
- Mouse acceleration enabled
- No air conditioning in hot/humid areas
- Sweaty hands causing mouse slippage
- Poor posture or low chairs
- Very young child players
- Beginners or untrained players
- Unstable vision players
- Special controller users
- Lucid dreamers
- Sixth sense aiming players
- Religious players who consider aiming sinful
- Fatalists who believe fate decides everything
- Players seeking randomness and chaos
- Role-playing blind snipers
- Players who think crosshairs are decorative
- Players who think they're in third person
- Crosshair drift syndrome sufferers
- Voice navigation aiming players
- Schizophrenia
- Parallel world delay sync players
- Quantum state players
- Left-right hand fighting players
- Players who think right-click is fire
- Internal slow-motion animation players
- Moral players who wait for enemies to shoot first
- Hardware flip party
- Players who only aim at enemy weapons
- Players who only aim at enemy feet
- Players who only aim at enemy hands
- Players who only aim at enemy genitals
- Pixel-level instruction followers
- Players always aiming at the floor
- Feng shui players
- Players who chant before shooting
- Astrology-based FPS players
- Bad pixels on crosshair
- Screen reflection showing face in center
- Auto-sliding chairs
- Eyes-closed FPS challengers
- Left-hand-only announcement players
- No crosshair but forgot transparent crosshair stickers
- Noodle-eating players
- Extreme hypoglycemia sufferers
- Drunk players
- Extreme binocular disparity
- Sleep paralysis FPS players
- Players who believe enemies are illusions
- Players who can't distinguish directions
- Players who treat screen center as blind spot
- Severe choice paralysis
- Anti-authority players
- Performance anxiety players
- Players who don't want to harm virtual life
- Vibrating bed FPS players
- Low battery wireless mouse users
- 24FPS monitor users
- Slow reaction but fast movement players
- High altitude residents
- Quantum superposition enemy believers
- Mind's eye believers
- Wrong muscle memory players
- Projector users
- Cat-occupied mousepad players

> **Important Notice**: This software is licensed under the PolyForm Noncommercial License 1.0.0. Commercial use is strictly prohibited.

## System Requirements

### Minimum Requirements
- **OS**: Windows 10/11 (64-bit)
- **RAM**: 16 GB
- **Graphics**: GTX 1060 6 GB / RX 580 8 GB (DirectX 12 compatible)

### Recommended Requirements
- **OS**: Windows 11 (64-bit)
- **RAM**: 32 GB or higher
- **Graphics**: RTX 3060 or better

## Requirements / Acceleration

Axiom supports three ONNX Runtime acceleration paths on Windows, with automatic fallback:

- **DirectML (default)**
  - Package: `onnxruntime-directml`
  - Best first choice for broad hardware compatibility (NVIDIA / AMD / Intel GPUs that support DirectX 12).
  - This is the default in `requirements.txt`.

- **CUDA (optional, NVIDIA-only)**
  - Package: `onnxruntime-gpu`
  - Requires version-compatible **NVIDIA Driver + CUDA + cuDNN + ONNX Runtime GPU build**.
  - If these versions do not match, ONNX Runtime usually falls back to CPU (or fails to load the CUDA provider).

- **TensorRT (optional, NVIDIA-only, fastest)**
  - Builds a cached TensorRT engine from your ONNX model via the **Convert** tab (`src/core/convert_to_engine.py`).
  - Engines are cached in `trt_cache/` at the project root and rebuilt automatically if the source model changes. (`%LOCALAPPDATA%\AxiomAI\` is where the TensorRT pip package itself gets installed by `Install TensorRT.bat` — a separate, one-time setup step, not the engine cache.)
  - Falls back to DirectML/CUDA/CPU automatically if TensorRT isn't available or engine build fails.

### Install options

- **Default (DirectML):**
  - `pip install -r requirements.txt`
  - or `pip install -r requirements-directml.txt`

- **CUDA path (NVIDIA):**
  - `pip install -r requirements-cuda.txt`

### Runtime provider selection

At startup, Axiom logs:
- `ort.get_available_providers()`
- selected backend from config (`auto` / `cuda` / `directml` / `tensorrt` / `cpu`)
- final active provider used by the loaded model session

Use these logs to verify which provider actually ended up active, or whether runtime fell back down the chain.

## Usage

### Basic Operation

1. **Launch the Application**
   - Run `啟動Launcher.bat` or `python src/main.py`.
   - On first launch, the **Setup Wizard** will guide you through initial configuration (language, theme, acrylic effect, performance).

2. **Configure Settings**
   - **Model Tab** — Select your ONNX model (searchable dropdown, with a cached-TensorRT-engine badge per entry), pick the inference backend (Auto / DirectML / TensorRT / CPU) and precision, view model info and notes, and pick the game profile and HUD model for weapon detection.
   - **Capture Tab** — Choose and configure your screen capture backend (dxcam / MSS / UVC / NDI / UDP), Capture FPS Limit, HUD UDP Stream; live preview panel.
   - **Inference Tab** — FOV size and shape, FOV mode (Off / Fixed / Adaptive / Dynamic / Anchor, with Anchor's distance-adaptive radius), lock retention, Anchor Box Prediction, detection range, detection sensitivity and the other detection settings, and performance tuning.
   - **Aim Tab** — Mouse method, FOV, PID tuning, Aim Lead (Velocity / EMA / Rolling / Anchor, Kalman), smoothing, aim-point fine-tune, Humanization, Y-axis recoil suppression, sticky lock with all its timing (persistence, lost-target timeout, minimum lock, switch threshold, reacquisition radius, tracking confidence), Anchor Estimator, target priority; Arduino and Xbox 360 controller setup.
   - **Trigger Tab** — Configure auto-fire delay, interval, and target priority.
   - **Keys & HW Tab** — Hotkeys for aim, toggle and auto-fire (with a warning if a rebind creates a genuinely confusing conflict), plus MAKCU connection and MAKCU button settings.
   - **Visuals Tab** — Customize overlays (FOV circle, bounding boxes, crosshair, status panel incl. GPU monitoring, chroma visuals, Web ESP).
   - **Configs Tab** — Save / load full configs and aim-only presets; loading shows a summary of what will actually change first.
   - **Convert Tab** — Convert ONNX models to TensorRT engines.
   - **Other Tab** — Language, thread priority, console window, Exit & Save, Remote Control (Web Control), TensorRT / DirectML status and paths, MAKCU hardware info, Python paths, and links.

   - **Show advanced settings** — a switch at the top of the Aim, Inference, Capture, Keys & HW, Visuals and Other pages (and in Web Control's sidebar) hides the fine-tuning options (PID extras, humanization sub-sliders, tracking timings, UVC engine, line widths, ports, …). It is the same saved setting everywhere; hidden options keep their values. Existing config files keep everything visible; fresh installs start with the basics. Options also appear only while what they configure is on (for example the Weapon Detection options only with a weapon-detection method, or the stick gauge only with the ViGEm Network mouse method).

3. **Start Detection**
   - Press the configured toggle key (default: `Insert`).
   - The system will begin real-time detection and overlay.

### Configuration Files

Everything you change is saved in one folder, `user/`, inside the Axiom folder. Back it up or copy it to keep your setup; delete it to start fresh. Files that used to sit in the Axiom folder itself are moved there automatically the first time a new version starts.

| File | Contents |
|---|---|
| `user/config.json` | All tunable settings, grouped (aim, keys, inference, capture, display, hardware, …) |
| `user/state.json` | App state: disclaimer accepted, first-run complete, NDI installer flag, the Web Control token, last loaded preset/config, Quick Preset slots |
| `user/language.json` | Current UI language selection |
| `user/model_notes.json` | Your notes for each model |
| `user/presets/` | Aim presets (aim and tracking settings only; never key bindings) |
| `user/configs/` | Full config snapshots |

Save and load presets and configs on the **Configs** tab. `config.json` doesn't contain your Web Control token, so it's safe to share.

## Project Structure

```
Axiom/
├── 啟動Launcher.bat              # Quick-start launcher
├── Install TensorRT.bat          # One-time TensorRT pip-package installer
├── Install PaddleOCR.bat         # One-time PaddleOCR installer (secondary weapon-name OCR)
├── requirements.txt / requirements-directml.txt / requirements-cuda.txt / requirements-tensorrt.txt
├── CHANGELOG.md                  # Version history
├── docs/
│   ├── MAKCU_Native_API.md       # MAKCU serial wire-protocol reference
│   ├── ANCHOR_PREDICTION.md      # Anchor Prediction: algorithm, FOV interaction, measured results
│   ├── ANCHOR_FOV.md             # Anchor FOV mode: design, settings, radius control, limitations
│   ├── UI_REDESIGN.md            # Glass interface + Classic switch + Web Control PWA: design, testing, limits
│   ├── images/                   # Screenshots used by this README
│   └── ui_redesign/              # Before/after screenshots for UI_REDESIGN.md
├── Model/                        # ONNX detection models (downloaded from the Model Library, not in git)
├── Model_Hud/                    # Beta: HUD detector models (downloaded the same way)
├── trt_cache/                    # Built TensorRT engines (auto-created)
├── user/                         # Your settings: config.json, state.json, language.json,
│                                 #   model_notes.json, presets/, configs/ (see core/paths.py)
├── src/
│   ├── main.py                   # Application entry point
│   ├── version.py                # Version constant — single source of truth for app version
│   ├── model_detect.py           # Model introspection helper (shown on the Model page)
│   ├── makcu_binary_decoder.py   # MAKCU V2 binary-frame decoder (dev tooling / kept for future firmware)
│   ├── install_tensorrt_local.py # TensorRT pip package installer (invoked by the .bat)
│   ├── install_paddleocr_local.py# PaddleOCR installer (invoked by the .bat)
│   ├── install_cyndilib.py       # cyndilib (NDI) installer
│   ├── core/                     # Core inference & control logic
│   │   ├── ai_loop.py            # Three-thread pipeline (capture / preprocess / inference)
│   │   ├── ai_loop_state.py      # Shared loop state
│   │   ├── ai_loop_utils.py      # Loop utility functions (FOV filtering, target selection)
│   │   ├── ai_aiming.py          # Aiming, PID, Y-reduce, humanization dispatch
│   │   ├── aim_paths.py          # Small aim-math helpers (adaptive lead, output EMA)
│   │   ├── target_tracking.py    # Lock state machine, time-based tracking signals, IoU/clamp helpers
│   │   ├── anchor_prediction.py  # Anchor Prediction: predicted target box (feeds the Adaptive/Dynamic FOV and the Anchor aim-lead method)
│   │   ├── anchor_fov.py         # Anchor FOV mode: FOV centre follows an anchor, independent radius
│   │   ├── box_style.py          # Box / line thickness rules shared by the overlays
│   │   ├── ui_style.py           # Interface look (glass / classic), chosen once at start-up
│   │   ├── ui_accent.py / ui_motion.py / ui_layout.py / ui_status.py  # Pure UI rules: accent palette, animation timing, column layout, status pill
│   │   ├── pwa_assets.py         # Static-file headers for the installable Web Control page
│   │   ├── auto_fire.py          # Triggerbot logic
│   │   ├── config.py             # Config class + _FIELD_MAP (schema v3)
│   │   ├── paths.py              # Where user files live (user/) + one-time move from the root
│   │   ├── config_manager.py     # Load/save/preset/migration lifecycle, preset pre-load diff
│   │   ├── detection_semantics.py# Semantic target filtering
│   │   ├── dshow_capture_native.py # ctypes binding for the native DirectShow v2 capture DLL
│   │   ├── esp_server.py         # Web ESP WebSocket/HTTP server
│   │   ├── web_control_server.py # Web Control API (FastAPI/uvicorn, token-protected)
│   │   ├── web_control_settings.py # Web Control per-tab settings schema and helpers
│   │   ├── app_controller.py     # Actions shared by the GUI and Web Control (AI start/stop, model switch, convert)
│   │   ├── gpu_monitor.py        # NVML GPU sensors for the status panel
│   │   ├── hud_inference.py      # Beta: YOLO-based weapon HUD detector (process-isolated)
│   │   ├── hud_categories.py     # Beta: HUD class names -> weapon / attachment categories
│   │   ├── ocr_inference.py      # Beta: PaddleOCR weapon-name reader (process-isolated)
│   │   ├── humanization.py       # Micro-jitter, motion variation, speed shaping, micro-stutter, reaction variability
│   │   ├── inference.py          # ONNX inference wrapper, NMS, postprocessing
│   │   ├── kalman_filter.py      # Kalman filter for target smoothing
│   │   ├── key_listener.py       # Global hotkey listener
│   │   ├── language_manager.py   # Multi-language runtime support
│   │   ├── language_data/        # Per-language JSON string files
│   │   ├── presets/              # Bundled built-in presets (ships empty)
│   │   ├── screen_capture.py     # Capture backends: dxcam / MSS / UVC / NDI / UDP + preview API
│   │   ├── udp_receiver.py       # UDP JPEG stream receiver (OBS udp_stream_filter protocol)
│   │   ├── session_utils.py      # ONNX session setup, TensorRT cache detection
│   │   ├── model_runtime.py      # What precision/provider the loaded model is really running
│   │   ├── model_selection.py    # Roll the model selection back when a TensorRT build fails
│   │   ├── speedtest.py          # Web Control LAN speed-test helpers
│   │   ├── version_utils.py      # Version/tag parsing, safe release-URL check (no Qt)
│   │   ├── target_predictor.py   # Velocity-based motion prediction
│   │   ├── convert_to_engine.py  # ONNX → TensorRT engine builder
│   │   ├── logging_config.py     # Logging setup
│   │   ├── updater.py            # Auto-update checker
│   ├── web_control_client/        # Web Control page (index.html / app.js / styles.css, manifest.webmanifest, sw.js, offline.html, icons/)
│   ├── web_overlay/               # Web ESP static client (served to the browser)
│   │   ├── index.html
│   │   ├── app.js
│   │   └── styles.css
│   ├── gui/
│   │   ├── overlay.py            # Transparent click-through PyQt overlay (FOV, boxes, tracer, crosshair)
│   │   ├── status_panel.py       # In-game status panel
│   │   ├── disclaimer_dialog.py  # First-run disclaimer prompt
│   │   └── fluent_app/           # Fluent Design main window & pages
│   │       ├── window.py         # AxiomWindow: floating nav, status pill, backdrop, preview panel
│   │       ├── window_classic.py # The Classic window chrome (left navigation, bottom items)
│   │       ├── base_page.py      # Shared scrollable-page base class
│   │       ├── setup_wizard.py   # First-run Welcome/Language/Theme/Performance wizard
│   │       ├── theme_colors.py   # Centralized light/dark color tokens
│   │       ├── language_manager.py # Qt-signal wrapper around core's language manager
│   │       ├── components/       # Shared widgets: glass cards/sliders, ui_kit (widget classes per style), floating_nav, status_pill, capture preview
│   │       └── pages/            # One file per settings page
│   │           ├── aim_page.py       # Mouse method, aim parameters, Humanization, Arduino/Xbox
│   │           ├── capture_page.py   # Capture backend selection
│   │           ├── configs_page.py   # Full configs + aim-only presets
│   │           ├── convert_page.py   # ONNX → TensorRT conversion
│   │           ├── inference_page.py # Inference / model settings
│   │           ├── keys_page.py      # Hotkey bindings + MAKCU connection
│   │           ├── model_page.py     # Model selection & notes
│   │           ├── other_page.py     # Language, performance, Remote Control, environment status
│   │           ├── trigger_page.py   # Triggerbot / auto-fire
│   │           └── visuals_page.py   # Overlay display settings (incl. Web ESP)
│   └── win_utils/                # Windows-specific device backends
│       ├── __init__.py           # is_key_pressed() and shared utilities
│       ├── mouse_move.py         # SendInput mouse movement
│       ├── mouse_click.py        # Mouse click simulation
│       ├── admin.py / console.py # Administrator elevation, console window control
│       ├── makcu_mouse.py        # MAKCU USB HID device (4 Mbaud, auto-reconnect, button reads)
│       ├── makcu_protocol.py     # MAKCU V4 / MAKXD binary MAK_API frames
│       ├── makcu_mouse_binary.py # MAKCU V2 binary driver (not used in production; kept for a future firmware)
│       ├── arduino_mouse.py      # Arduino Leonardo HID driver
│       ├── arduino_spoofer.py    # Arduino Leonardo spoof path
│       ├── ddxoft_mouse.py       # ddxoft driver integration
│       ├── gamepad_input.py      # Xbox 360 virtual controller input
│       ├── xbox_controller.py    # ViGEmBus Xbox 360 emulation
│       ├── vigem_network.py      # ViGEm Network: remote Xbox controller over TCP, remote mouse buttons as aim trigger
│       ├── key_utils.py          # Key code helpers
│       └── vk_codes.py           # Virtual key code table
├── requirements-dev.txt          # Test / lint / type-check tools (not needed to run Axiom)
├── tools/                        # Standalone dev tools (offscreen UI render/stress tool, OBS filter inspector, UDP benchmark, Anchor benchmark, MAKCU debug REPLs)
└── tests/                        # Pytest test suite (see CLAUDE.md for sandbox-testability notes)
    ├── conftest.py               # Adds src/ to sys.path
    ├── test_config.py
    ├── test_config_manager.py
    ├── test_ai_aiming.py
    ├── test_ai_loop_utils.py
    ├── test_humanization.py
    ├── test_inference.py
    ├── test_makcu_mouse.py
    ├── test_mouse_methods.py
    ├── test_screen_capture.py
    ├── test_session_utils.py
    └── ...
```

## 📄 License

This project is licensed under the **PolyForm Noncommercial License 1.0.0**.

- ❌ **No Commercial Use** — This software cannot be used for any commercial purpose.
- ✅ **Personal Use** — Free for personal, educational, and research purposes.
- ✅ **Modification** — You may modify and distribute the software.
- ✅ **Attribution** — Must include original license and copyright notice.

For full license details, see [LICENSE.txt](LICENSE.txt) or visit [PolyForm Noncommercial License](https://polyformproject.org/licenses/noncommercial/1.0.0/).

## 📞 Contact & Support

- **Discord**: [Join for support](https://discord.gg/DpcqaQEj5b)
- **GitHub Issues**: [Chr0mX/Axiom-AI-Aimbot](https://github.com/Chr0mX/Axiom-AI-Aimbot/issues) — bug reports and feature requests for this fork.

The original project's Discord/contact channels are no longer affiliated with this repository and aren't listed here to avoid pointing people at stale/inactive links.

---

**Disclaimer**: This software is provided "as is" without warranty. Use at your own risk. The developers are not responsible for any consequences of using this software. See [Disclaimer.md](Disclaimer.md) for full terms.

**Original project by iisHong0w0 (2025-2026), now unmaintained/unavailable. This fork is an independent, community-driven "vibe coded" continuation.**
