# ABCurves in Humanization: how hard is it? (feasibility, not built)

Status: **analysis only** (branch `target-body`). Source read: `optima-manent/ABCurves` 2.0.0 at `e197441`
(shallow clone, README, `docs/INTEGRATION.md`, `docs/PERFORMANCE.md`, `pyproject.toml`, `models/`). The code was read, not run.
Scope: integration engineering only. Nothing here is a claim about how any game or third-party system would react.

## What ABCurves actually is
Not a curve formula: a **learned 1 kHz human mouse-motion generator** with three parts.

| Part | What it does | Needs |
|---|---|---|
| Continuous Planner (default) | Persistent stream. You send target observations with receipt times, it returns **absolute positions** every 1 ms. ProDMP motor (16 heads) + selector + stop/restart hazards + braking. Plans 128 ms ahead, commits 32 ms blocks. | numpy, scipy, **numba** (or `kernel_backend="numpy"`), ONNX Runtime optional |
| Static Planner | Takes a *real* A to B beginning of a movement plus a fixed target and generates only the B to C finish. | **PyTorch**, and a real human prefix |
| Renderer | Turns smooth motion into 1 kHz **integer reports** with the texture of a real mouse (GRU + delta-sigma accumulator). Needs one genuine 256-report recording of the user's own mouse. | `renderer_global_h80.bin` (45 KB) + C99 runtime / Windows DLL, or Python `PortableRendererModel` |

License: code **MIT**; datasets CC BY 4.0 (credit "ABCurves and its author, Optima Manent" if data is reused). Models are
small: continuous set about 2.6 MB, renderer 45 KB, each Static `.pt` 1.5 MB. Measured on a 9800X3D by the authors:
continuous fresh call about 0.2 ms, buffered 1 ms sample about 4 us, +Renderer about 25 us; startup about 0.5 s warm
(about 6 s with an empty Numba cache).

## Why it does not drop into Humanization
1. **Contract mismatch.** `core/humanization.py` is a stateless post-PID filter `apply_humanization(dx, dy, cfg)`:
   it sees neither the target nor the distance left, and promises "no persistent state". A path needs state per lock,
   a progress value and the error vector.
2. **Open loop vs closed loop.** Axiom's movement is a PID on the live screen error each detection frame, with the
   camera and the target both moving. ABCurves assumes *its own output is executed*; its docs say feeding back a
   different executed position needs "a controller that reconciles" pending motion, history, selector/brake state and
   Renderer state. That controller does not exist and would be the largest piece of work.
3. **Units.** The Continuous Planner works in common angular counts (X right, **Y up**); Axiom works in screen
   pixels with no calibrated gain. A pixel to count transform needs the in-game sensitivity/FOV (ABCurves has
   `CountTransform` for the fixed linear case, but Axiom has no setting for it, and zoom/ADS changes the gain).
4. **Rate.** ABCurves emits one report per millisecond; Axiom sends one move per inference frame (30 to 240 Hz). A
   1 kHz send thread is a new component, and Axiom's own pipeline stats show GIL stalls of 10 to 15 ms at p99, which
   would break the cadence the Renderer is built around (native DLL thread would be needed).
5. **Dependencies and size.** numba (+llvmlite) and scipy are not in the vendored Python; torch (Static only) is far too
   large. Repo/distribution size was just audited, so this matters. A path exists: `backend="onnx"` plus
   `kernel_backend="numpy"` reuses the onnxruntime Axiom already ships, but its speed and parity are unmeasured
   (the published numbers are for the numba kernels).
6. **Static Planner needs a human beginning.** Axiom starts movement programmatically, so there is no observed A to B
   prefix. Only a MAKCU physical-mouse passthrough could supply one. Treat Static as out of scope.

## Interaction with everything already in `_finish_aim_move()`
Whatever is added must be reconciled with: PID I/D windup from a deliberate lateral error, Aim Step Smoothing (EMA),
Y-recoil suppression, Recoil Pattern, `max_move_per_frame_px`, sub-pixel carry (`aim_carry_x/y`), camera-motion
compensation, prediction/Kalman, Anchor FOV and lock retention, Auto-Fire "on target" tests, and the idle jitter path.
Each is a place where an extra moving term can fight or double count.

## Options, with difficulty
| Option | What it is | Difficulty | Risk |
|---|---|---|---|
| **A. Own "Arc" (recommended first)** | Lateral bias: add a perpendicular component to the PID delta, shaped by progress and remaining distance, fading to zero at the target. Closed-loop safe because the PID pulls back. New module `core/aim_curve.py` + `LoopState` fields, called between the PID and `apply_humanization()`. | **Small to medium** (1 module, about 6 config fields, Qt + Web Control cards, i18n, pure tests) | Low. Capped by distance, so time-to-target barely changes. |
| **B. Renderer only** | Keep our path; render each frame's motion into 1 ms integer reports with the user's own mouse texture. | **Medium to large** | Needs a "record 256 reports" flow, a 1 kHz send thread, MAKCU/SendInput rate handling, timer resolution, and a native DLL for timing. |
| **C. Continuous Planner as a virtual hand** | Feed it the screen target and use its path as the motion (feed-forward or as the PID's virtual target), optionally through the Renderer. | **Large, high risk** | Needs the executed-vs-planned reconciliation controller, pixel to count calibration, re-planning every frame as the target and camera move, optional-dependency packaging, and extensive real-latency tuning. Many unknowns; cannot be validated in this sandbox. |
| **D. Static Planner** | B to C finish from a real prefix. | **Not feasible** here | Needs torch and a real human beginning. |

## Recommendation
1. Do **A** first as a Humanization sub-feature (off by default, Intensity-linked, hard cap relative to distance).
   It delivers the visible effect (curved approach) at a small fraction of the cost and keeps the closed-loop PID.
2. Only if A is not enough, prototype **C** behind an optional adapter (`core/abcurves_adapter.py`, lazy import, ONNX +
   numpy backend, nothing vendored by default) and **measure first**: numpy-backend call time, GIL impact, and
   whether the planner stays stable when its output is only partly executed. Gate any vendoring on those numbers.
3. Skip D. Treat B as a separate project (it is about mouse report texture, not the path shape).

## Open questions to settle before any build
- How would the user supply or calibrate sensitivity (counts per pixel, ADS multipliers)?
- ONNX/numpy backend latency and numerical parity versus the numba path (not measured by the authors in that mode).
- Whether the 1 kHz cadence can be held under Axiom's GIL (needs a native thread).
- Licensing is fine (MIT) but attribution and a `THIRD_PARTY_NOTICES.md` entry are required if code or models are bundled.
- A user-facing trade-off: more human-like paths are slower to arrive; the feature needs a clear cap and an off switch.
