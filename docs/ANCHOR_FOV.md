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

## Adaptive and Dynamic: detector noise and boundary flicker (core/signal_noise.py)

Scope: **only Adaptive and Dynamic** were changed for this. Anchor and Fixed run exactly the code of commit `1f774e0`
(centre controller, position filtering, velocity estimation, prediction, radius, configuration): `fov_centre.py`,
`anchor_fov.py` and `config.py` have an empty diff against it, and `tests/test_anchor_unchanged.py` pins 54 digests of
full Anchor trajectories and of every tracker field Anchor reads, recorded from that commit (see *Anchor is unchanged*).

### The four modes, side by side

| Mode | Centre | Radius |
|---|---|---|
| Off | crosshair | constant |
| Fixed | crosshair | slews to `fov_min_size_pct` once locked, back after release (a *fixed target size*; Off is the literally constant one) |
| Adaptive | crosshair | boundary distance (`tracker.edge_ratio`) combined with confidence / stability / hit rate |
| Dynamic | crosshair | speed (`tracker.speed_ema`), direction change (`tracker.turn_w_ema`) combined with confidence / stability / hit rate |
| Anchor | `FovCentreController` (the only mode with a moving centre) | `AnchorFovController`: crosshair-distance rule on the target centre, or fixed |

Adaptive and Dynamic read different signals (an edge-distance term against motion terms) and are pinned as distinct by
`tests/test_fov_mode_behaviour.py`: a still target near the edge opens Adaptive (194 px) and not Dynamic (100 px); a fast
swing through the middle opens Dynamic and not Adaptive (100 px). Both stay centred on the crosshair.

### What flickered, measured

`tests/fov_sim.py` drives the real code in the real call order (the FOV step runs *before* the tracker update); numbers
below are for a still target and detector noise sigma 1.5 px (`python tools/bench_fov_modes.py`):

| Source | Effect | Cause |
|---|---|---|
| Dynamic radius | width 100 -> up to 150 px on a **still** target, depending on the FPS | `speed_ema` / `turn_ema` came from per-frame finite differences: a still box read 107 px/s at 60 FPS and 258 px/s at 144 FPS (noise / dt), and random directions |
| Adaptive radius | 4 px pulse mid-FOV | the raw `edge_ratio` EMA (slope 2.2 per unit) |
| **Candidate list** | a detection sitting on the FOV edge enters/leaves **~28 times a second** (10-23/s a couple of px away), identically in every mode | `filter_boxes_by_fov()` is a hard geometric test; detector jitter alone moves a box edge across it. Radius smoothing cannot fix this |

There is no radius feedback loop: for a still target the width is a stable, continuous function of its distance (slope up
to ~1.3 px/px), so what is left after the noise fix is the target's own position wander passed through that slope.

### Fix 1: noise-conditioned tracker signals (Adaptive and Dynamic radius)

`NoiseGate` (a robust noise-scale estimate learned only while still; an adaptive soft dead-zone that holds deviations
inside ~0.8 sigma; STILL/MOVING hysteresis; measurement passes through untouched while MOVING; continuous blend back) is
used by the **tracker** (`TargetTracker.on_match`):

* `speed_ema`: a windowed (100 ms) displacement minus the gate's noise floor (faded out above ~4x it);
* `turn_w_ema`: the last window's direction against the smoothed velocity, only where both clear the noise;
* `edge_ratio`: through a scalar gate.

`_fov_tightness()` and the Anchor Prediction FOV influence read these. **`turn_ema` itself is unchanged**: it is the
per-frame direction signal Anchor's Smart Centre Tracking reads (`fill_motion()`), so the noise-aware direction signal got
its own field, `turn_w_ema`, that only Adaptive/Dynamic read. `speed_ema`, `edge_ratio` and `pos_sigma` are read by no
Anchor path. Per-frame `vx/vy`, `inst_vx/vy`, `conf/hit/stab_ema`, `lock_id` and the state machine are untouched.

### Fix 2: boundary hysteresis (Adaptive and Dynamic only)

`ai_loop_utils.filter_boxes_with_hysteresis()` replaces the plain `filter_boxes_by_fov()` call **only** while
`boundary_hysteresis_active(config)` (FOV Mode Adaptive or Dynamic); Fixed, Off and Anchor execute the original call
unchanged (`tests/test_fov_boundary_hysteresis.py` checks the call site structurally).

* **Inner FOV** = the unchanged test. A box inside it is always kept, and remembered (`state.fov_incl`: box, time last inside).
* **Band**: a box outside the inner FOV but within `margin` of it (same rectangle/ellipse test on a FOV `2 x margin` larger)
  is kept only if it overlaps (IoU >= 0.3) a box that was inside within the last **0.3 s**.
* A box that was **never inside** is never admitted by the band, so the FOV is not enlarged: a newcomer has to cross the
  real boundary. A box beyond the outer edge is dropped at once **and forgotten**: re-entry needs a true crossing of the
  inner boundary again.
* `margin = clamp(4 x tracker.pos_sigma + 4 % of the smaller half-axis, 3, 10) px`: it follows the detector's learned
  jitter and never exceeds 10 px.

Properties (all tested): every frame where the box is truly inside is kept; the result is a subset of the outer FOV and a
superset of the plain result; with nothing remembered it equals the plain filter exactly; and every kept stretch contains
at least one plain "inside" frame, so **it can never flip more often than the plain filter** for any noise or offset.
The constants came from a scan, not a guess: a band of ~2 sigma still flickers at its own outer edge (it doubled the flip
rate for a box 2 px outside with 1.5 px jitter), ~4 x the centre sigma holds up under independent per-corner jitter too.

### Result (same traces; before = `1f774e0`, after = this change; `python tools/bench_fov_modes.py --compare`)

| Scenario (60 FPS unless noted) | Fixed | Adaptive | Dynamic | Anchor |
|---|---|---|---|---|
| Still, white noise, mid-FOV: width range px | 0 -> 0 | 4 -> 2 | 19 -> 0 | **unchanged** (13) |
| Still, AR(1) wander: width range px | 0 | 6 -> 4 | 0 | unchanged (10) |
| Still, flipping box: width range px | 0 | 10 -> 4 | 20 -> 0 | unchanged (16) |
| Still, centred, 144 FPS, sigma 1: mean width px | 100 | 100 | **150 -> 100** | unchanged |
| Still centred target, sigma 1-3 px, 30/60/144 FPS: width | 100 | 100 | up to 165 -> **100 at every rate** | - |
| 0.8 Hz x 60 px sweep: mean width px | 100 | 133 -> 133 | 172 -> 136 | unchanged (149) |
| **Rival on the boundary, edge -1 px, sigma 1.5**: candidate-list flips/s | 21.7 -> 21.7 | 21.7 -> **0** | 21.7 -> **0** | - |
| Rival on the boundary, edge 0 px | 28.2 | 28.2 -> **0** | 28.2 -> **0** | - |
| Rival on the boundary, edge +1 px | 23.7 | 23.7 -> **0** | 23.7 -> **0** | - |
| Rival on the boundary, edge +2 px | 11.3 | 11.3 -> 1.3 | 11.3 -> 1.3 | - |

Fixed and Anchor rows are identical to `1f774e0` (every one of them, in the bench and in the digests). Genuine motion is
unchanged because the gate passes MOVING measurements through. The first six rows are the noise fix; the Adaptive and
Dynamic rows outside the boundary scenario are identical with and without the hysteresis (it never feeds back into the radius).

### Anchor is unchanged

* `git diff 1f774e0 -- src/core/fov_centre.py src/core/anchor_fov.py src/core/config.py` is empty.
* `tests/test_anchor_unchanged.py` + `tests/anchor_unchanged_golden.json`: sha256 digests of the centre and radius
  trajectories of seven Anchor configurations (default, Smart Centre Tracking, tracker source, tracker + smart, `top`
  position, fixed radius, manual) x white / AR(1) noise x 30 / 60 / 144 FPS, plus the tracker fields Anchor reads
  (`vx, vy, inst_vx, inst_vy, turn_ema, conf_ema, hit_ema, stab_ema, lock_id, state`) over noisy and gappy traces,
  recorded **from `1f774e0`**. Run against `621ed91` (the commit that changed Anchor) 53 of 55 fail, so the test does
  detect the leak it is there for (the shared `turn_ema`).
* `tests/fov_centre_golden.json`: the 33 `anchor-*` trajectories are the pre-noise-change ones again.

### Limits and trade-offs

* **A box that mostly sits just outside the boundary but pokes in every few tenths of a second stays in** while it keeps
  poking (e.g. +2 px, sigma 1.5: kept 84 % of the time, was 11 %): the band holds it for 0.3 s after each real
  contact. A steady box (no jitter) is treated exactly as before. The band never reaches further than 10 px.
* **Dynamic opens less for moderately fast targets than it used to**: it no longer counts detector noise as speed (the old
  value overstated it by ~160 px/s at 60 FPS and ~380 px/s at 144 FPS). The documented rule is unchanged (a target moving
  1.5 FOV widths per second reads as rapid); a 300 px/s sweep now gives a mean width of 136 px instead of 172. Direction
  changes register about half as strongly and the same at every frame rate.
* **Slow wander and a persistent box flip** (+-3 px for ~0.2 s) look like slow motion to the tracker gate and pass
  through: Adaptive's width still moves by 4 px on AR(1) wander and on a flipping box (sigma 1.5), and Dynamic, flat at
  sigma 1.5, can still reach 108-114 px for a box flipping at sigma 3 (worst of six seeds).
* **Anchor's own micro-jitter is not addressed** (by decision): its centre still shows 0.40 px std / 0.09 px per frame on
  white noise and 1.16 px on correlated wander at sigma 1.5.
* The in-game overlay colours a box by its own in-FOV test, which is shared with Anchor and unchanged, so a box held by the
  band can be drawn as outside for a few frames while it is still a candidate.
* Verified on synthetic traces only; no real-game recording was available. `python tools/bench_fov_modes.py` reproduces
  every number above; `--src <worktree>` runs the identical traces against another checkout.
