# Anchor FOV mode

The fifth choice of the **FOV Mode** selector (Off / Fixed / Adaptive / Dynamic / **Anchor**; saved as
`fov_shrink_mode == 'anchor'`, see `src/core/fov_mode.py`). The shrink modes only change the FOV's *size*;
its centre is always the crosshair. Anchor FOV moves the **centre** to follow an anchor point and controls
the **radius** independently of it. With any other mode selected nothing in this document runs and
behaviour is unchanged (the golden test in `tests/test_anchor_fov.py` still reproduces the original FOV
output).

Code: `src/core/anchor_fov.py` (pure Python). Not to be confused with *Anchor Prediction*
(`docs/ANCHOR_PREDICTION.md`), which predicts the locked target's box to improve the Adaptive/Dynamic
shrink decisions and never moves the centre.

## Where it plugs in

`ai_loop.py` computes the FOV once per detection frame. In Anchor mode it calls
`update_anchor_fov(config, state, boxes, cross_x, cross_y, region, now)` instead of
`compute_effective_fov()`, gets `(centre_x, centre_y, width, height)` and passes the centre to the unchanged
`filter_boxes_by_fov()`. Aiming (PID error, target priority distances, mouse output) still uses the real
crosshair; only *which detections are candidates* follows the FOV. Lock retention is disabled in this mode
(there is no shrink to retain against). Anchor works without the shrink switch.

## Separation of responsibilities

| Responsibility | Code |
|---|---|
| mode selection | `anchor_fov_active(config)`; the loop's `if`; `clear_anchor_fov()` on leaving the mode |
| anchor source | `resolve_detection_anchor` / `resolve_tracker_anchor` / `resolve_manual_anchor`, filling one reused `AnchorSample` (`valid`, `x`, `y`) |
| anchor position | `anchor_point(box, position, off_x, off_y)` |
| position smoothing | `AnchorFovController.step` (input low-pass, exponential follow, speed cap) |
| radius | `AnchorFovController._radius_target` |
| lost-anchor handling | the hold / return / search branch in `step` |
| visualisation | `publish_anchor_fov` writes the controller's real state to runtime-only config fields |

Nothing re-implements detection or tracking: the Detection source reads this frame's detections and the
selection `state.locked_box`; the Tracker source comes from the existing `TargetTracker`
(`expected_center`, `predicted_center`).

## Anchor source and position

* **Detection** - the detection overlapping the locked target (IoU >= 0.1). With no lock, the detection
  the aim would pick (priority from the **crosshair**, `target_priority_mode`) among those that intersect the
  FOV, so the FOV can pick a target up without aiming and agrees with the aim about the closest target. A lock
  whose box is not among this frame's detections counts as lost.
* **Tracker** - the tracker's box advanced by its own short extrapolation (it lags the detections by one
  frame; `predicted_center` while temporarily lost). Smoother and survives short detection gaps; ends with
  the tracker's own lost-target timeout. Needs a lock (aim the target once).
* **Manual** - the crosshair plus the `afov_offset_x/y` pixels. Never lost.

Position: box centre / top centre / bottom centre. `afov_offset_x/y` (px) are added in every case, for every
source (for Manual they are the distance from the crosshair), so there is one offset pair and no separate
"custom" position or manual X/Y.

## Movement

Frame-rate independent, never a jump (the first frame starts exactly at the crosshair):

1. input low-pass, time constant `SMOOTHING x 0.25 s` (`SMOOTHING` = 0.3, a fixed constant);
2. exponential follow, `1 - exp(-dt x afov_follow_speed)` of the remaining distance per step;
3. speed cap `MAX_SPEED_PX_S` (4000 px/s, a fixed constant);
4. kept inside the detection region; a gap > 1 s or non-finite/negative `dt` moves nothing.

## Lost anchor

After the anchor has been gone for `LOST_DELAY_S` (0.15 s, fixed - brief gaps are ridden out: the FOV keeps
gliding to the last anchor):

* **Hold** - stay where it is (until an anchor shows up inside the FOV).
* **Return to Centre** - glide back to the crosshair at the normal follow speed.
* **Search** - stay and expand the radius to `afov_search_radius_pct` (default 150 % of the FOV's own
  radius, 100-400 %; a config without the setting keeps the old fixed 300 px headroom) so a new target can be
  found. Among the detections touching the growing FOV it picks the one **the aim would choose**: the same
  priority rule as target selection (`target_priority_mode` - crosshair distance / confidence / composite),
  measured from the **crosshair**, not from the stale FOV centre (`resolve_closest_anchor()`, reusing
  `find_closest_target()`); the FOV then glides to it and shrinks back to its normal size. A lock that
  reappears among the detections still wins over that pick.

A new anchor is always followed at the normal speed. The radius returns to its base smoothly.

## Radius

Position and radius are independent: the anchor decides **where** the FOV is, the radius decides **how big**.
`afov_radius_mode` picks how:

* **Distance Adaptive** (default) -- the radius follows how far the real tracked target is from the real
  crosshair. Distance is the elliptical, normalised `d = hypot(dx / (fov_size/2), dy / (fov_height/2))`, always
  against the *configured* FOV (never the shrunk one, so shrinking cannot raise `d` and re-expand the FOV).
  `u = clamp((d - start) / (end - start), 0, 1)`, `s = u^2 (3 - 2u)`, `scale = min + (1 - min) * s`, with
  `min = fov_min_size_pct / 100` (never below the 25 px radius floor) and the full configured size at 1.0.
  The scale moves at a constant rate (`(1 - min) / T`) with `T = fov_min_size_duration` when shrinking and
  `fov_recovery_duration_ms` when growing (0 = instant), so it is independent of the inference FPS. The
  distance only updates when it has moved by the 0.02 deadband, which filters detector jitter. The target
  measured is the real detection / tracker box centre -- with the Manual source the locked target, never the
  manual offset point. With no target the radius recovers to the configured size; the `search` lost behaviour
  can still grow past it into the search headroom.
* **Fixed** -- the original behaviour: radius = `fov_size / 2` (floor 25 px), approached with a fixed time
  constant, widened while searching. A config that has no `afov_radius_mode` behaves like this.

Height keeps the configured `fov_height / fov_size` aspect, and the shape (rectangle or ellipse) is still the
*FOV Circle* setting. The other four modes do not use any of this.

## Visualisation

All four surfaces (in-game Qt overlay, the UVC/NDI/UDP preview overlay, Web ESP, and the box/tracer
in-FOV tests) read `fov_center()` and the published controller state, never a separate simulation:
moving FOV, the anchor point, a dotted link to the FOV centre, and an amber dashed FOV with a
`LOST / HOLD / RETURN / SEARCH` label while the anchor is lost.
Runtime-only config fields: `fov_center_x/y`, `afov_active/has_anchor/lost/phase`, `afov_anchor_x/y`.
Web ESP snapshot keys: `fov_center`, `afov` (both `null` in every other mode).

## Settings

Stored under `aim.fov_anchor.*` (aim-preset eligible). Inference page -> FOV Mode -> **Anchor** reveals
four groups (Anchor / Movement / Radius / Lost Anchor); the same in the Web Control Inference tab. With Radius
Control = Distance Adaptive the shared FOV Min Size, Min Size Duration and (advanced) Recovery cards are shown
for Anchor too and are the limits and speed of the radius.

| Setting | Default | Range |
|---|---|---|
| `afov_source` | detection | detection / tracker / manual |
| `afov_position` | center | center / top / bottom |
| `afov_offset_x/y` | 0 | -1000..1000 px |
| `afov_follow_speed` | 12 /s | 0.5..100 |
| `afov_smart_tracking` | off | on / off -- Smart Centre Tracking (see below) |
| `afov_lost_behavior` | hold | hold / return / search |
| `afov_search_radius_pct` | 150 % | 100..400 -- Search only: how far the FOV grows, as a share of its own size |
| `afov_radius_mode` | distance | distance / fixed |
| `afov_shrink_start` | 0.10 (10 %) | 0..2 -- distance below which the FOV stays at its minimum |
| `afov_expand_end` | 0.80 (80 %) | start + 0.05..2 -- distance of full size |

## How it relates to the other settings

* **Lock Persistence / Lost Target Timeout** (Aim page, Target Tracking) decide how long the *lock* survives
  missed detections. The fixed 0.15 s lost delay only delays the FOV's *own* reaction when its anchor
  disappears.
* **Aim Step Smoothing** (Aim page) smooths the mouse step; **Estimator Smoothing** (Aim page, Anchor Estimator)
  smooths the Anchor velocity estimate.
* **Aim Lead** (Aim page) leads the aim point and **FOV Prediction Horizon** (Anchor Box Prediction) leads the
  predicted box that feeds FOV size and association. The Anchor FOV centre itself does not look ahead.

## Limitations

* The FOV can only be where detections exist: it is kept inside the detection region, and a target that
  appears outside a *held* FOV is not picked up (use Search or Return to Centre).
* The Tracker source needs a lock, which is created by aiming; the Detection source also works
  without aiming.
* Lock retention and Anchor Prediction's FOV-influence settings apply to the shrink modes only.
* The Qt page, overlays and browser clients were not rendered in the development sandbox (stubbed-Qt
  wiring test and a Chromium check of the Web Control page only).

## Removed options

Removed as redundant or too fine-grained; old files, presets and scripts still load (the keys are ignored):

| Removed | Why | What replaced it |
|---|---|---|
| position `custom` | identical to `center` (offsets are added in every case) | migrated to `center` on load |
| `afov_manual_x/y` | the same job as `afov_offset_x/y` | copied into the offsets if the source is Manual and the offsets are still 0 |
| `afov_radius`, `afov_min_radius` | the size is FOV Width / 2 | radius follows FOV Width |
| Fit to target box (`afov_fit_box_enabled`, `afov_fit_padding_pct`) | opt-in, default off, a second shrink mechanism next to Fixed/Adaptive/Dynamic | removed |
| FOV Look-ahead (`afov_predict_time_ms`) | opt-in, default off; the aim point has its own Aim Lead | removed, with the predicted-anchor marker on every overlay |
| `afov_smoothing`, `afov_max_speed`, `afov_lost_delay_ms`, `afov_max_radius` | fine-tuning nobody needed to change | fixed constants (`SMOOTHING`, `MAX_SPEED_PX_S`, `LOST_DELAY_S`, `SEARCH_RADIUS_PX`) |
| `afov_reacquire` (smooth / fast), `afov_dynamic_radius` | opt-in, default off | removed |

## Centre controller and Smart Centre Tracking

The centre is its own piece, `core/fov_centre.py` (`FovCentreController`): anchor source resolution, smoothing, the
speed cap and the lost phases. It never computes a radius. `AnchorFovController` (`core/anchor_fov.py`) subclasses
it and adds only the radius (Anchor's distance / fixed radius and Search widening). Only Anchor mode runs it; Fixed, Adaptive,
Dynamic and Off keep the FOV centred on the crosshair.

`afov_smart_tracking` (Inference page → *FOV: Movement*, off by default) changes only how the centre moves:

- **Tracker data used**: the tracker's smoothed velocity (`vx/vy`), its last-step velocity (`inst_vx/vy`), `turn_ema`,
  `conf_ema/hit_ema/stab_ema`, `lock_id`, state and `last_update_t`. Every field is read defensively; a tracker
  without a field simply gives no lead. Anchor Prediction is not required and not used.
- **One adaptive follow stage** instead of the input low-pass plus fixed-rate follow: the rate is the Follow Speed
  scaled by the track's reliability and opened up (up to x3) for a fast target or a large tracking error (real
  motion, not jitter). Same 4000 px/s speed cap.
- **Bounded lead** that cancels the follow lag: smoothed velocity x lead time x reliability, never above 60 px or 35 % of
  the FOV radius. A deceleration, stop, reversal or zig-zag cuts it at once (last-step velocity along the smoothed
  direction, `turn_ema`); acceleration is only picked up as the smoothed velocity catches up. Speeds below 40 px/s
  (detector jitter) give none, a lost target's lead fades over 0.3 s, a tracker not updated for 0.5 s gives none.
- **Switch / reacquire**: a new `lock_id` restarts the lead blend at 0 (ramp 0.25 s), a reacquisition at 0 (ramp 0.15 s),
  so the old track's velocity never applies to a new target.
- Tracker source: the measured position (the lead is applied once, not on top of the tracker's own extrapolation).
  Detection source: the same lead, only while a lock exists. Manual point and closest-candidate picks: no lead.
- The radius is never touched (tested). An explicit acceleration limit was tried and dropped:
  with a proportional follow it also limits braking (10000 px/s² overshot a 400 px jump by about 115 px).

Simulation (anchor mode, detection source, Follow Speed 12, 30/60/144 FPS): lag on a 200 px/s target 25-30 px → 1-3 px,
RMS error on a reversal 31-36 px → 8-10 px, on a 0.7 Hz sweep 43-51 px → 10-14 px, jitter of a still target with 1.5 px
detector noise unchanged (within 3 %), no overshoot after a stop. Numbers are from the test harness, not a real game.

## Jitter and detector noise (core/signal_noise.py)

### The four modes, side by side

| Mode | Centre | Radius |
|---|---|---|
| Off | crosshair | constant |
| Fixed | crosshair | slews to `fov_min_size_pct` once locked, back after release (a *fixed target size*; Off is the literally constant one) |
| Adaptive | crosshair | boundary distance (`tracker.edge_ratio`) combined with confidence / stability / hit rate |
| Dynamic | crosshair | speed (`tracker.speed_ema`), direction change (`tracker.turn_ema`) combined with confidence / stability / hit rate |
| Anchor | `FovCentreController` (the only mode with a moving centre) | `AnchorFovController`: crosshair-distance rule on the target centre, or fixed |

Adaptive and Dynamic read different signals (an edge-distance term against motion terms) and are pinned as distinct by
`tests/test_fov_mode_behaviour.py`: a still target near the edge opens Adaptive (194 px) and not Dynamic (100 px); a fast
swing through the middle opens Dynamic (117-150 px) and not Adaptive (100 px).

### What jitters, measured

`tests/fov_sim.py` drives the real code in the real call order (the FOV step runs *before* the tracker update); numbers
below are for a still target and detector noise sigma 1.5 px (`python tools/bench_fov_modes.py`):

| Source | Effect before | Cause |
|---|---|---|
| Anchor radius | FOV width swung 10-17 px | the distance rule read the raw box centre; its 2 % dead-band (2 px) is below 1 sigma and the smoothstep slope turns 1 px into ~4 px of width |
| Anchor centre, white noise | 0.40 px std, 0.09 px/frame (60 FPS) | two cascaded low-passes already attenuate white noise ~4x |
| Anchor centre, correlated wander (AR(1), rho 0.9) | 1.16 px std | wander is slower than the low-passes can reject without adding lag |
| Anchor, tracker source | width 17 px, step 0.145 px/frame | the source extrapolated one frame of the last raw step (`2*x[n-1] - x[n-2]`, noise x2.2) |
| Anchor + Smart Centre Tracking | step 0.18 px/frame (2x the default) | one adaptive stage instead of two poles |
| Dynamic radius | width 100 -> up to 150 px on a **still** target, depending on the FPS | `speed_ema` / `turn_ema` came from per-frame finite differences: a still box read 107 px/s at 60 FPS and 258 px/s at 144 FPS (noise / dt), and random directions |
| Adaptive radius | 4 px pulse mid-FOV | the raw `edge_ratio` EMA (slope 2.2 per unit) |

Not sources (measured and rejected): irregular frame intervals (every filter uses the real `dt`), confidence fluctuation
(sigma 0.05 vs 0.2 gives the same centre to 0.5 px), the Smart Centre Tracking lead on white noise.

### The fix: one primitive, three places

`NoiseGate` (a robust noise-scale estimate learned only while still; an adaptive soft dead-zone that holds deviations
inside ~0.8 sigma; STILL/MOVING hysteresis; measurement passes through untouched while MOVING; continuous blend back) is
used by

1. the **Anchor centre** (`FovCentreController.advance`): the resolved anchor goes through it before the existing input
   low-pass / follow (unchanged); re-seeded on a new lock id and after the anchor was gone 0.5 s;
2. the **Anchor radius** (`AnchorFovController._step_distance_radius`): the distance uses a second gate on the target centre;
3. the **tracker** (`TargetTracker.on_match`): `speed_ema` is a windowed (100 ms) displacement minus the gate's noise floor,
   `turn_ema` is the last window's direction against the smoothed velocity (only clear of the noise), and `edge_ratio` goes
   through a scalar gate. These feed Dynamic and Adaptive (and the Anchor Prediction FOV influence).

Smart Centre Tracking also gets a noise-aware velocity dead-zone (`velocity_noise_floor`, grows with the frame rate), a
STILL gate on the tracker velocity and a rise limit on the lead (`LEAD_RISE_PX_S`; a cut on stop / reversal / switch stays
immediate). No settings were added or removed.

### Result (before = 1f774e0, after = this change; same traces, `tools/bench_fov_modes.py --compare`)

| Scenario (60 FPS unless noted) | Fixed | Adaptive | Dynamic | Anchor |
|---|---|---|---|---|
| Still, white noise, mid-FOV: width range px | 0 -> 0 | 4 -> 2 | 19 -> 0 | 13 -> 0 |
| Still, white noise, centre std / step per frame px | 0 | 0 | 0 | 0.40 / 0.09 -> 0.18 / 0.02 |
| Still, AR(1) wander: centre std px | 0 | 0 | 0 | 1.16 -> 0.69 |
| Still, centred, 144 FPS, sigma 1: mean width px | 100 | 100 | **150 -> 100** | 100 |
| Dynamic: still centred target, sigma 1-3 px, 30/60/144 FPS: width | 100 | 100 | up to 165 -> **100 at every rate** | - |
| Sustained 250 px/s: steady lag px | - | - | - | 39.9 -> 39.9 (smart 17.1 -> 16.9) |
| Reversal at 250 px/s: latency s / peak error px | - | - | - | 0.13 / 35.8 -> same (smart 0.03 / 16.4 -> 16.3) |
| Target switch 170 px: settle s | - | - | - | 0.40 -> 0.40 (smart 0.25 -> 0.25) |
| 0.8 Hz x 60 px sweep: mean width px | 100 | 133 -> 133 | 172 -> 136 | 149 -> 149 |

Fixed is bit-identical (its golden digests did not change). Genuine motion is unchanged because the gate passes MOVING
measurements through.

### Limits and trade-offs

* **Slow motion from rest** is held for a moment: worst extra lag 4.8 px at 10 px/s (was 1.9), 3.9 at 20, 8.3 at 50
  (was 7.5), none above ~120 px/s. The gate can only hide deviations inside the noise (about 1.5 sigma persistently).
* **Slow wander and box flipping** (a persistent +-3 px jump that lasts ~0.2 s) look like slow motion, so they are passed
  through, i.e. no better than before (AR(1): 1.16 -> 0.69 px; bimodal flipping: unchanged at 2.06 px). A detector that
  jitters like that needs a better model or a steadier capture, not a filter.
* **Dynamic opens less for moderately fast targets than it used to**: it no longer counts detector noise as speed (the old
  value overstated it by ~160 px/s at 60 FPS and ~380 px/s at 144 FPS). The documented rule is unchanged (a target moving
  1.5 FOV widths per second reads as rapid); a 300 px/s sweep now gives a mean width of 136 px instead of 172.
  Direction changes register about half as strongly (peak `turn_ema` 0.2-0.36 instead of 0.4-0.5) and the same at every
  frame rate. Anchor Prediction's FOV influence on Dynamic oscillates under extreme (+-25 px) flicker, which the old noisy
  speed used to mask by keeping Dynamic fully open.
* Verified on synthetic traces only; no real-game recording was available. `AXIOM_FOV_LOG=1` logs one line per second
  (raw / conditioned anchor, noise scale, state, velocity, lead, centre, radius) and `config.afov_diag` carries the same
  numbers for a debugger; `python tools/bench_fov_modes.py --trace out.csv` writes a plottable synthetic trace.
