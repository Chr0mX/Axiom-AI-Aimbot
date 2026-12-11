# Aim Refinements (Adaptive and Dynamic FOV modes)

Five opt-in pieces of aim math that sit around the shared per-frame aim path
(`ai_aiming.process_aiming()` / `_finish_aim_move()`). Source: `src/core/aim_refine.py` (pure Python, no numpy /
Qt / win32). Tests: `tests/test_aim_refine.py`.

## What is guaranteed

* **Every switch is off by default.** With all of them off `process_aiming()` runs exactly the code it ran
  before (`LoopState.am` stays `None`); this is checked by a harness that records the mouse deltas of the
  original tree and of this one over the same trajectories and compares them byte for byte, and by the
  "bit-identical to the same config with the switches off" tests.
* **Only the Adaptive and Dynamic FOV modes can reach it** (`aim_refine.active_params()` →
  `fov_mode.mode_from_config(config) in (ADAPTIVE, DYNAMIC)`). Fixed, Off and Anchor never enter the module, even
  with a switch on, so Anchor FOV, Anchor Prediction and their goldens are untouched. The Adaptive/Dynamic FOV
  *radius* code is not modified either: these modes only change the FOV size, and the aim math below is shared
  by all modes, which is why the gate sits in the refinement module and not in the FOV code.
* Flags are read strictly (`getattr(config, name, False) is True`) and choices are whitelisted, so a stub or
  `MagicMock` config can never switch anything on.
* The PID controller class is not modified. The overshoot guard wraps it from the outside and restores its
  state (`Kp`) in a `finally`.

Hidden settings keep their values; visibility code never writes config.

## The five pieces

All time constants are in seconds, so behaviour is the same at any frame rate; a stalled, negative or
non-finite `dt` never moves state. Noise scales come from the same `NoiseGate` the Adaptive/Dynamic FOV
signals use (`core/signal_noise.py`), not from hand-tuned pixel constants.

### 1. Aim Point Stabilisation (`refine_stabilise_mode`: off / gate / one_euro)

* `gate`: the shared `NoiseGate` soft dead-zone per axis. A still target's jitter (inside about 0.8 sigma) is
  held; once the target really moves the gate passes the input through with no added lag.
* `one_euro`: a One-Euro low-pass (`f_min` 1 Hz, `beta` 0.6, derivative cut-off 1.5 Hz) whose cut-off rises with
  the speed measured in noise units.

### 2. Vertical Aim Lead (`refine_vlead_mode`: off / shrink / kalman) — needs Aim Lead on

* `shrink`: positive-part James-Stein shrinkage of the vertical lead by its signal-to-noise ratio. The slope
  standard error comes from the least-squares fit of the predictor history; velocities under 1.5 standard
  errors get no lead, clear ones keep nearly all of it.
* `kalman`: a separate constant-acceleration Kalman filter on the vertical axis only (X stays on the normal
  predictor), with the process noise raised when the normalised innovation squared exceeds the 95 % chi-square
  threshold (jumps, crouches, slides). The acceleration term may add at most half the velocity lead.

### 3. Vertical Dead-Zone (`refine_band_enabled`)

A soft dead-zone with hysteresis on the vertical error: half-width 2.0 sigma_y while holding, 1.2 sigma_y once
the error has left the band, never wider than 6 % of the box height (range invariant), closing within
~80 ms while the target really moves. The output is continuous across the band edge (a step of at most
`alpha(dt) * (2.0 - 1.2) * sigma_y`).

### 4. Target Point Consistency (`refine_point_enabled`)

Computed from the **raw box geometry**; with a steady, confident, upright box the point equals
`calculate_aim_target()` exactly (tested for head / body / custom / center).

* The posture switch (box wider than tall) becomes a Schmitt band (+/- 6 % around the configured aspect
  threshold) with an 80 ms dwell and a 120 ms blend toward centre mass instead of a hard jump.
* Below 0.5 (smoothed) confidence the point drifts toward centre mass by at most half.

Smoothing the box height and slew-limiting the aim fraction were tried and removed. For `aim_part='head'` with the
distance-adaptive ratio on, `ratio * h` is constant, so the head point `y1 + const` is already independent of
height jitter; smoothing the height there only added a 0.6 px RMS wobble (raw: 0). `body` and `custom` do vary
with `h`, but the extra filtering was not worth lagging a real height change, so it is not built.

### 5. Overshoot Guard (`refine_guard_enabled`, Compensation Strength, Extra Latency)

* **In-flight compensation (Smith-predictor style).** The loop keeps a ring of the moves it sent (timestamps
  in the `perf_counter` domain). The error fed to the PID is `e - comp * (sum of moves sent after the frame was
  captured)`: the part of the correction the frame cannot contain yet. `Compensation Strength` scales it;
  `Extra Latency` adds display/game latency Axiom cannot measure.
* **Delay-aware P-gain bound.** `x[k+1] = x[k] + Kp * e[k-d]` is stable only while
  `Kp < 2 sin(pi / (4d + 2))`; the guard caps `Kp` at 85 % of that for the residual delay
  `d = (frame age + Extra Latency) / frame period * (1 - Compensation Strength)` (the compensation removes the
  share of the delay it covers), and restores the configured `Kp` right after the PID step. This is a
  **stability limit**, not an overshoot remover; the overshoot removal comes from the compensation.
* **Overshoot detector.** A sign flip of the error larger than 2 px right after a same-sign command run is
  recorded (count, peak) and starts a brake (output factor 0.5 relaxing to 1 with tau 0.15 s) and an integral
  reset.
* **Derivative** is low-passed (tau 30 ms) and anti-kicked on a lock change; **anti-windup** by
  back-calculation when the per-frame cap clips the output.
* **Stop collapse.** A fast-attack, slow-release (tau 0.25 s) factor that removes the Aim Lead when the target
  decelerates by more than 2.5 standard errors, so the crosshair does not run on past a target that stopped.

### Diagnostics (`refine_diag_enabled`)

Publishes runtime-only `config.aim_refine_stats` (RMS error X/Y, detector noise X/Y, overshoot count and last
peak, dead-zone occupancy, in-flight px, effective P gain) about twice a second while aiming. Shown on the Aim
page (Qt "Measured" card, Web Control Aim tab, `/api/status` field `aim_refine`) only while the switch is on and
the sample is under 3 s old.

## Where it runs in a frame

1. select target, detect a new lock → `activate()` / `begin_frame()` / `on_new_lock()`
2. **point** (4) → cam-drift compensation
3. **stabilise** (1) → `observe_target` → predictor, then **lead** (2, and the stop collapse of 5)
4. Kalman → error → `_finish_aim_move()` → **pid_step** (5, 3) → `send_mouse_move` → `after_move`

## Settings

| Field | JSON path | Default |
|---|---|---|
| `refine_stabilise_mode` | `tracking.refine.stabilise_mode` | `off` |
| `refine_point_enabled` | `tracking.refine.point.enabled` | off |
| `refine_band_enabled` | `tracking.refine.band.enabled` | off |
| `refine_vlead_mode` | `tracking.refine.vlead_mode` | `off` |
| `refine_guard_enabled` | `tracking.refine.guard.enabled` | off |
| `refine_guard_comp_pct` | `tracking.refine.guard.comp_pct` | 60 (0–100) |
| `refine_guard_latency_ms` | `tracking.refine.guard.latency_ms` | 0 (0–200) |
| `refine_diag_enabled` | `tracking.refine.diag` | off |

All are aim-preset eligible (`tracking.*`). UI: Aim page → **Aim Refinements** group (Qt) and the Aim tab
(Web Control); the group is shown only while the FOV Mode is Adaptive or Dynamic, Vertical Aim Lead only while
Aim Lead is on, Compensation Strength / Extra Latency (Advanced) only while the guard is on, the readout only
while diagnostics are on.

## Measured — synthetic only

Everything below comes from throwaway scripts on synthetic traces (detector noise sigma 1.3 px, 60 FPS). They
are **not** gameplay recordings and not a Windows run; the scripts are not part of the repository. The numbers
show what the math does under a stated model, not what a given game will feel like.

| Check | Result |
|---|---|
| Gate on a still target | RMS 1.29 → 0.30 px |
| Gate on ramp and sine | no measurable lag |
| One-Euro (beta 0.6) | still 0.91 px; ramp bias −0.35 px; sine 1.38 px (raw 1.29: One-Euro is *worse* on a sine) |
| Band on a still error | RMS 1.30 → 0.58 px |
| Shrink, still-target lead error at a 100 ms horizon | endpoint predictor 5.26 → 3.04 px; least-squares predictor 1.82 → 1.06 px |

50 ms-ahead vertical prediction error (px RMS), still / ramp / sine / 3 Hz weave / stop-and-go:

| Predictor | still | ramp | sine | weave | stop-go |
|---|---|---|---|---|---|
| Vertical Kalman | 1.24 | 2.03 | 2.85 | 22.5 | 2.42 |
| Endpoint (history 3) | 3.91 | 3.91 | 4.50 | 20.20 | 4.06 |
| Least squares (history 6) | 2.01 | 2.01 | 4.07 | 29.54 | 2.38 |

The Kalman filter is best on the still and sine traces, within 0.05 px of the least-squares predictor on the
ramp and stop-and-go traces (which are fractionally better there), and worse than the endpoint predictor on the
fast 3 Hz weave.

Overshoot of a 100 px step through a pure-delay plant (gain 1, the loop's `Kp` at its default), guard at 100 %
compensation with the latency setting equal to the true delay:

| True delay | Baseline overshoot | Guard overshoot |
|---|---|---|
| 3 frames | 8 % | 0 % |
| 4 frames | 34 % | 0 % |
| 5 frames | 60 % | 0 % |

At 60 % compensation (the default): 0 % up to 4 frames and 5 % at 5 frames.

Sensitivity (true delay 4 frames): Extra Latency 0 → 14 % overshoot (only the provable part is counted);
set to 2× the true value → 2 %; 4× → 10 %. Plant gain 0.5 → slower, no overshoot; plant gain 2.0 at 60 % →
62 % overshoot (the model assumes counts map 1:1 to pixels). With 1.3 px detector noise: 2 % vs 35 %.
For a 1–2 frame delay the guard is *slower* (0.20 s vs 0.15 s to within 5 px).

## Limits and what is not built

* The guard's benefit depends on the assumed counts-to-pixels gain and on Extra Latency; with a plant gain well
  above 1 it can still ring. It slows short-delay setups.
* Not implemented: a dt-aware Kalman for the aim point (the existing `KalmanFilter2D` keeps its fixed dt on
  purpose), an IMM with a separate vertical horizon, truncation weighting of the target point, a jerk limiter on
  the output.
* No real detector noise data and no Windows device I/O were used; nothing here was validated in a game.
