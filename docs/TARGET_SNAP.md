# Custom aim part: "Snap First" (design, not built yet)

Status: **implemented** (branch `better-targeting`, off by default). `src/core/aim_snap.py`, `tests/test_aim_snap.py`.

Implementation notes (differences from the first sketch):
- `aim_snap.advance(...)` returns the `(dx, dy)` **offset** to add to the Custom point and owns the phase machine
  (`SnapState` in `LoopState.snap`), instead of returning a blend.
- At the handover the offset (nearest point minus Custom point) is recorded *relative to the Custom point* and shrinks
  with a smoothstep over `glide_ms`, so the aim point follows a moving target and never steps.
- Fields: `aim_custom_snap_enabled`, `aim_custom_snap_glide_ms` (0-1000, default 150), `aim_custom_snap_inset_px`
  (0-100, default 0); the Qt cards and Web Control fields show only for Custom, glide/inset also need the switch and Advanced.
- A glide time of 0 hands over instantly; a stale clock (gap over 1 s), a non-positive `dt` or non-finite input advance nothing
  / fall back to the plain Custom point.

## Idea
Today `aim_part` is `head`, `body` or `custom`. For **Custom**, add an option that first aims at the **closest
part of the detection box** and, once the crosshair is inside the box, moves on to the Custom point.
Handover trigger (decided): **the crosshair is inside the box**. No timer to tune.

## Where the aim point comes from today
- `ai_aiming.calculate_aim_target(box, aim_part, head_height_ratio, config)` is a pure per-box function. For `custom`
  it returns `(box_center_x, y1 + box_h * aim_custom_y_pct)` plus the X/Y offset fractions.
- `process_aiming()` calls it for **every candidate** (ranking), picks one with `select_target()`, runs cam-drift
  compensation, the velocity predictor / Kalman, then `error = target - crosshair` goes to the PID in
  `_finish_aim_move()`.
- The same function is also used by `ai_loop.py` (idle detect), `overlay.py`, `screen_capture._draw_detection_overlay()`
  and `web_overlay/app.js` to draw the aim marker.

## Design
Keep `calculate_aim_target()` and the ranking exactly as they are. Apply the snap to the **selected** target only, after
prediction, as an offset that shrinks to zero.

1. New pure module `src/core/aim_snap.py` (no Qt / win32, testable on Linux):
   - `nearest_point(box, cx, cy)`: the crosshair clamped to the box rectangle (so it is the closest point of the box;
     equals the crosshair itself when it is already inside).
   - `crosshair_inside(box, cx, cy, inset_px)`: handover test, optional inset so a graze on the edge does not count.
   - `step(state, dt, glide_ms)`: moves `blend` from 0 to 1 at a rate set by elapsed time, so it is the same at any FPS
     (same style as `anchor_fov.move_towards` / `ai_loop_utils._slew`; a stalled or non-finite `dt` moves nothing).
2. `LoopState` gets `snap_phase` (`SNAPPING` / `GLIDING` / `DONE`) and `snap_blend`. They are armed on the existing
   "genuinely new target" edge (`state.lock_acquired_t`) and reset where `ai_loop.py` handles a real target loss
   (the branch that already clears `aim_prediction_active`).
3. In `process_aiming()`, after the predictor/Kalman block and before `errorX/errorY`:
   `target += (nearest - custom) * (1 - blend)`.
   - `SNAPPING`: blend = 0, so the aim point is the nearest box point.
   - Crosshair inside the box: phase becomes `GLIDING`, blend ramps to 1 over `glide_ms`.
   - `DONE`: blend = 1, the aim point is exactly the Custom point and the code path is a no-op.
   The predictor / Kalman keep seeing the **stable Custom point**, so the moving aim point is never mistaken for
   target velocity. The acquisition guard (`_ACQUISITION_GUARD_S`) is unchanged.
4. Track-only frames (lock retention) and held-lock frames do not advance the phase; a lock change restarts it.

## Edge cases
- Crosshair already inside the box at lock: skip straight to `GLIDING` (a short ramp avoids a step in the PID error).
- Posture-aware crouch fallback still returns centre-mass; the snap is then a small or zero offset, which is fine.
- Head and Body are not affected (Custom only, as requested). The same hook could serve them later.
- Only the selected target is snapped; ranking on the Custom point keeps target choice stable.
- Overlay marker stays the raw Custom point; `config.aim_predicted_x/y` already shows the live aim point.

## Settings (aim-preset eligible, `aim.target_area.custom_snap.*`)
| Field | Default | Meaning |
|---|---|---|
| `aim_custom_snap_enabled` | off | Master switch. Off = bit-identical to today. |
| `aim_custom_snap_glide_ms` | 150 (Advanced) | Time to slide from the nearest part to the Custom point. |
| `aim_custom_snap_inset_px` | 0 (Advanced) | How far inside the box edge counts as "inside". |

Visible only while Aim Part = Custom (same rule as `customYCard` in `aim_page.py:_updateTargetAreaVisibility`);
hidden options keep their saved value. Needs a validator in `config.py`, Qt cards, Web Control schema + `index.html`,
`English_English.json` keys, and a `CLAUDE.md` row when built.

## Files to change when built
`core/aim_snap.py` (new), `core/config.py`, `core/ai_loop_state.py`, `core/ai_aiming.py`, `core/ai_loop.py` (reset),
`gui/fluent_app/pages/aim_page.py`, `core/language_data/English_English.json`, `core/web_control_settings.py`,
`web_control_client/index.html` + `app.js` (bump the asset version everywhere), `tests/test_aim_snap.py`.

## Tests to write (pure, run on Linux)
Nearest point for each of the 8 outside regions and the inside case; inside/outside gate with and without inset;
blend is frame-rate independent (30/60/144 FPS reach the same value at the same time); ends exactly on the Custom
point; resets on a new lock; stalled `dt` does not move; **off = identical output to today**.

## Not verifiable without a game
Feel and overshoot on the real PID at real latency; interaction with a fast target crossing the box edge.
