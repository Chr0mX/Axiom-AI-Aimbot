# Apex Weapon & Optic Detector

Retrospective analysis of **recorded** Apex Legends gameplay: which weapon was equipped, in which slot, with which optic, and when it changed. It reads video and writes a timestamped history as JSON and CSV. It does not touch the game, send input, grab the live screen, or detect targets.

Package `src/apex_detector/` (pure Python + OpenCV/NumPy; PaddleOCR is optional). Run from the project root:

```
python tools/apex_detector.py <command> ...      # or: cd src && python -m apex_detector <command> ...
```

## Workflow

1. **Calibrate the HUD** on one frame of your recording:
   `python tools/apex_detector.py calibrate recording.mp4 --at 30`
   Draw a box for each region (weapon name text, optic icon, weapon icon, the two slot boxes, optional optic name text); Esc skips an optional one. Saved to `hud_profile.json` as fractions of the frame, so it works at any resolution of the same HUD layout. Recalibrate after a HUD scale/layout change.
2. **Build templates** (weapon/optic icons). Weapons can be bootstrapped from OCR:
   `build-templates recording.mp4 --auto-weapons` (needs PaddleOCR; saves up to 3 samples per weapon where OCR is confident).
   Optics have no text to learn from, so give one labelled frame each:
   `build-templates recording.mp4 --at 95 --kind optic --label "3x HCOG Ranger"`, and once for the empty slot: `--label none`.
   If PaddleOCR is missing, the tool offers to run `Install PaddleOCR.bat` for you (see *PaddleOCR* below).
   Templates live in `templates/weapons/` and `templates/optics/` (`none.png` = empty optic slot; extra samples `<name>__2.png`).
3. **Analyse**: `analyze recording.mp4 --out results`
   writes `results/detections.json`, `results/detections.csv` and `results/progress.json` (checkpoint).
   Re-running resumes from the checkpoint; `--restart` starts over; a checkpoint from a different file or different settings is refused (exit code 2). `udp://0.0.0.0:5600` instead of a file reads an OBS `udp_stream_filter` MJPEG stream (no resume).
4. **Validate** against your own labels: `validate results/detections.json truth.csv`
   (`ts_s,slot,weapon,optic` rows at each change; optic = catalogue name, `none`, or empty to skip scoring it).

## How a detection is made

| Stage | Module | What it does |
|---|---|---|
| Video | `video/source.py` | `FileSource` (OpenCV, ffmpeg fallback; `sample_fps` or `sample_every_n`; the sampling grid is absolute frame numbers so a resume visits the same frames) or `UdpSource` (Axiom's `UdpJpegReceiver`). |
| HUD | `hud/` | Profile (fractions), interactive calibration, crops scaled to a 1080p reference, quality measures (contrast, sharpness). |
| Recognition | `recognition/` | PaddleOCR text → fuzzy match to the catalogue; OpenCV `matchTemplate` (±4 px, 3 scales) against the template library; slot from the brighter slot box. |
| Fusion | `fusion.py` | Weapon: OCR + template agree → boosted; disagree → halved and flagged; one source → ×0.85; below `weapon_min_conf` → no weapon. Optic: see below. |
| Tracking | `tracker.py` | A value needs `confirm_samples` of the last `confirm_window` usable observations. Unusable ones are skipped (state is held). A change is back-dated to its first sample. |
| History | `history.py` | `ChangeEvent`s only when the confirmed (slot, weapon, optic) differs from the last reported one. |

### Optic states

- `known` — a catalogue optic with confidence ≥ `optic_min_conf` (template and/or optic-name OCR).
- `none` — HUD readable and the optic slot positively empty (empty-slot template, or a flat crop).
- `unknown` — a readable icon that matches nothing in the catalogue well enough.
- `unreadable` — not enough evidence: HUD hidden/faded, region missing, or a blurred icon (animation). Never reported as an optic and never clears the last confirmed state.

After a weapon switch the optic is re-confirmed, and the weapon and its optic are reported as **one** event (waiting at most `switch_holdoff_s`).

## PaddleOCR (optional, installed on demand)

PaddleOCR is not bundled. `Install PaddleOCR.bat` installs it into `%LOCALAPPDATA%\AxiomAI\site-packages`, and the detector adds that folder to `sys.path` itself, so it finds the package when run standalone too (`apex_detector/paddle_setup.py`).

When OCR is requested (`analyze` without `--no-ocr`, `build-templates --auto-weapons`) and PaddleOCR is missing:

- default: on an interactive console it asks `[y/N]` before running the installer (it needs administrator rights through a UAC prompt, network access, and takes several minutes); from a script/pipe it does **not** launch it and just says what to do;
- `--install-ocr`: run the installer without asking;
- `--no-auto-install`: never offer.

The installer runs at most once per process, Windows only.

**Run the detector with Axiom's own Python on Windows** (`src\python\python.exe tools\apex_detector.py ...`). The AppData folder holds packages built for that interpreter (3.11) and is shared with Axiom's start-up; the detector only *appends* it to `sys.path` and refuses it (with a message) when its compiled packages were built for a different Python version. `install_paddleocr_local.py` re-launches itself under the embedded Python if started by another one, and removes wrong-version packages left by an earlier run; a system-Python run used to put `numpy` for the wrong ABI there and Axiom then failed at start-up with `No module named 'numpy._core._multiarray_umath'`. If it fails, is declined or is unavailable the run continues template-only (a warning is printed if there are no weapon templates either). After a successful install the same run continues; no restart is needed.

## Configuration

`DetectorConfig` (`--config detector.json`; unknown keys ignored, values clamped): sampling (`sample_fps` 5, `sample_every_n`), thresholds (`ocr_min_ratio`, `template_min_score`, `template_margin`, `weapon_min_conf`, `optic_min_conf`, `hud_min_contrast`, `optic_empty_contrast`, `optic_min_sharpness`, `slot_margin`), confirmation (`confirm_samples` 3 / `confirm_window` 5, `switch_holdoff_s` 1), files (`template_dir`, `catalog_path`, `profile_path`), session (`checkpoint_every_s`, `udp_idle_timeout_s`).

## Updating for a game patch

- New/renamed weapon or optic: edit the catalogue JSON (`--catalog`; format in `recognition/catalog.py`) — names, aliases and optic zoom. The built-in catalogue is seeded from `core/hud_categories.py`.
- HUD layout change: `calibrate` again (`--only weapon_name optic_icon` to redo parts).
- New icon art: add samples with `build-templates`.

## Limits (be honest about them)

- No template images ship with the project; recognition quality depends on the templates and calibration you build from your own recordings. Without templates it is OCR-only and reports lower confidence.
- Default region rectangles are guesses; calibrate before trusting output.
- Verified here only on synthetic frames (decode, sampling, fusion, tracking, resume, exports, CLI). Real accuracy on Apex footage needs PaddleOCR on your machine and labelled recordings (`validate` produces the numbers).
- The attachment hop-ups, barrels and magazines are out of scope; only weapon, slot and optic are reported.
