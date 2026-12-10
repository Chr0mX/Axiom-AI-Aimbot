# Smart Radius Control (Adaptive / Dynamic FOV)

`fov_smart_radius` (Inference page → *FOV: Radius*, Web Control Inference tab; **on for a fresh install, off for an existing config file that predates the key**, Adaptive and Dynamic
only) replaces the radius step of `ai_loop_utils.compute_effective_fov()` with `core/fov_radius.py`. Off, the original
code path runs unchanged (pinned by a golden test recorded from the code before the change).

## What it fixes

| Problem in the original radius code | Smart Radius Control |
|---|---|
| Adaptive measured the target against the *current* radius, so shrinking raised the ratio and asked for expansion again (limit cycle, chatter near the thresholds) | distances are measured against the **configured** FOV, never the radius being controlled |
| No hysteresis: a target hovering around a threshold made the radius chatter | hold / shrink / expand phases with direction-dependent dead-bands and a 0.15 s reversal inhibit |
| One missed frame decayed the confidence signals and flared the FOV open | the radius is **held** while the lock is briefly lost (`lock_persistence_ms`), then it expands |
| Dynamic used total speed: a fast target moving *toward* the centre widened the FOV; a target heading for the edge at moderate speed was left outside | Dynamic uses the **outward** radial velocity and a **time to boundary** |
| No maximum, no box awareness, a new target jumped the target scale | `FOV Max Size`, a box-size floor, a keep-inside floor, and a blend over 0.25 s after a target or mode switch |

## Policies (what radius the situation justifies)

* **Adaptive – distance based.** `dist_q` = 1 inside the *Shrink Zone*, 0 beyond the *Expand Zone* (both are shares of
  the configured FOV half-width, defaults 25 % / 75 %, linear between), combined with the smoothed confidence /
  stability / hit-rate quality exactly as before. No motion terms.
* **Dynamic – motion based.** Outward speed counts fully, tangential speed 25 %, inward motion 0, plus direction changes
  and the quality signals. `t_boundary = (radius − distance) / outward_rate` (infinite for zero, negative, non-finite or
  spiking velocity). The FOV opens as `t_boundary` falls below the *Boundary Reaction Time*, which is stretched by the
  prediction **uncertainty** (the Anchor Prediction view's confidence when that layer is on and fresh, otherwise a proxy
  from the tracker's stability / direction-change signals; a young lock is uncertain by definition). Confident outward
  acceleration from the existing Anchor Prediction view shortens `t_boundary`; there is no separate predictor.
  *Dynamic Safeguards* keep their meaning (hard boundary cap, settle blend).

## Shared stabiliser (`RadiusStabilizer`)

invalid-input guard (non-finite / negative / stale `dt` = no time passed; a NaN clock keeps the radius) → target-switch
rebase (`lock_id` or mode changed: the target blends in over 0.25 s, the radius never jumps) → independent smoothing
(`Radius Smoothing` for shrinking, a quarter of it for expanding) → hysteresis → rate limit (`fov_min_size_duration`
scaled by reliability for shrinking, `fov_recovery_duration_ms` divided by `1 + 3·urgency` for expanding) → bounds:
`floor = max(FOV Min Size, 1.25 × box extent, target distance + 0.12)` (a raised floor is approached quickly, never as a
jump) and `cap = FOV Max Size`.

## Settings (`aim.fov_reduce.*`, aim-preset eligible)

`fov_smart_radius` (on for a new install; `load_config()` keeps it off for an existing file without the key, same rule as `show_advanced_settings`; presets/snapshots never flip it), `fov_max_size_pct` (100), `fov_adaptive_shrink_pct` (25), `fov_adaptive_expand_pct` (75),
`fov_radius_smoothing_ms` (150), `fov_dynamic_horizon_ms` (350). Everything else (dead-bands, margins, time constants) is
a constant in `fov_radius.py`. The tuning cards are Advanced and only shown while the switch is on.

## Radius Control (Adaptive / Dynamic)

`fov_radius_control` (`aim.fov_reduce.radius_control`, aim-preset eligible), one choice for Adaptive and Dynamic (Automatic / Distance Adaptive / Fixed, the last two named like Anchor's Radius Control):

- **Automatic** (default): everything above, or the original radius code while Smart Radius Control is off. Bit-identical to before.
- **Distance** (shown as "Distance Adaptive"): Anchor's rule. The radius follows the locked target's elliptical distance from the crosshair (normalised by the *configured* FOV, never the shrunk one) through a smoothstep between Shrink Start Distance (`afov_shrink_start`) and Full Expansion Distance (`afov_expand_end`), from Minimum Size up to the full FOV. Speed, direction and confidence play no part. Timing is the shared Min Size Duration (shrink) and Recovery Duration (recover) through the same `slew()`, a 0.02 dead-band filters detector jitter, and an unknown crosshair or distance leaves the radius where it is. Smart Radius Control and Dynamic Safeguards do not apply in this choice (their cards are hidden; the saved values are kept), and the Follow layer still never touches the radius.

- **Fixed**: the radius never shrinks (always the full FOV Width/Height). On its own that equals FOV Mode Off; its use is with Move FOV With Target, where the FOV follows the target at a constant size. A smaller radius in effect when it is chosen eases back at the shared Recovery Duration. Smart Radius Control, Dynamic Safeguards and the Min Size / duration cards are hidden (values kept).

It is a separate field from Anchor FOV's own `afov_radius_mode`, so an Anchor config set to Fixed cannot freeze Adaptive/Dynamic.

## Move FOV With Target

The stabiliser runs inside `compute_effective_fov()`, upstream of `update_anchor_fov(..., ext_size=)`. The Follow layer only
moves the centre and takes the radius as is (only *Search* widens it; it eases back only after Search widened it), so
switching Follow on or off never changes or resets the radius state. Distances stay crosshair-centred (the aim stays on the
crosshair).

## Diagnostics

`config.fov_diag` (runtime only) is the controller's last decision. `GET /api/status` carries `fov_diag` while it is
fresh: `mode, radius, distance, radial_velocity, t_boundary, urgency, confidence, uncertainty, state
(hold/shrink/expand/grace), floor, cap`. `AXIOM_FOV_LOG=1` logs one throttled line every 2 s. No per-frame allocation or
logging otherwise.

## Centre vs radius

The Follow layer and Smart Centre Tracking (`core/fov_centre.py`) only move the FOV *centre*; the radius computed here is
handed to the controller as is and never changed by either (tested with the switch on and off).

## Tests

`tests/test_fov_radius_control.py` (Radius Control: near/far/in-between, dead-band, FPS independence, durations, bad crosshair/clock, Smart Radius and Follow independence, config/schema) and `tests/test_fov_radius.py` (time-series: stationary jitter, threshold straddling, inward / outward / rapid boundary
approach, box-size jump, flicker and occlusion, target switch, mode and switch toggling, 30/60/144 FPS and jittered
timing, bad timestamps and tracker data, min/max, Follow compatibility, config/schema) and `tests/test_fov_follow.py`.
