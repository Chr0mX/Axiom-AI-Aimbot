# Recoil pattern (per weapon) and Aim Lead refinements

The Projectile Lead feature (range from box size, flight time, bullet drop) was removed and replaced by a
per-weapon **Recoil Pattern**. Everything below is opt-in; with Recoil Pattern off the aim output is unchanged.

## 1. Recoil Pattern (`recoil_enabled`, `recoil_strength`; `core/recoil_pattern.py`)
While you fire, the active weapon's recorded pull-down pattern is added to the aim output, after the PID and the
Y-axis recoil suppression and before Humanization and the sub-pixel carry (`ai_aiming._finish_aim_move`).

- **Where the pattern lives**: `user/weapon_profiles.json`, per weapon (nothing is shipped):

      "R-301 Carbine": {"recoil": {"pattern": [[0, 4], [1, 6], [-1, 2]], "interval_ms": 80, "loop": false}}

  Each `[dx, dy]` is the mouse counts added while that step plays (positive `dy` pulls down); a step lasts
  `interval_ms` (10-1000, default 80). After the last step the total stays as it is, unless `loop` is true.
  `"recoil": null` or a missing/malformed entry means no compensation for that weapon (bad entries are skipped,
  never raised). The starter template `weapon_profiles.example.json` (project root) lists every weapon the
  detector can emit with `"recoil": null`; it is copied to `user/weapon_profiles.json` the first time Recoil
  Pattern is on, never overwriting your file. Old `projectile_speed_mps` / `gravity_mps2` keys are ignored.
- **Which weapon**: from the weapon detector, as before. V2 ONNX (`ai_loop._hud_weapon_status()`) or V1 OCR
  (`weapon_state.status_from_state()`, only while exactly one weapon is confidently held). A reading must repeat
  3 times before the weapon switches; an unknown weapon has no pattern.
- **When it plays**: `config.fire_active` is true while the left mouse button (also pressed by Axiom's own
  spray) or an Auto-Fire key is held. A burst starts at step 0 on a firing edge or a weapon change and restarts
  after 0.25 s without firing; a shorter release keeps its position.
- **Timing**: playback is driven by elapsed time, so the total pull over a burst is the same at 30, 60 or 144
  inference FPS. One frame adds at most 60 counts per axis and a stalled frame (> 0.5 s) adds nothing.
- **Strength** scales the pattern 0-200 % (100 = as recorded).
- **Scope**: applied while the aim is engaged on a target (`process_aiming` runs). With no target in view no
  compensation is added (open question for a later version).
- Settings: `tracking.recoil.*` (aim-preset eligible). UI: Aim page and Web Control Aim tab -> Recoil Pattern
  (Enable, Strength, read-only detected weapon / "pattern loaded").

Recording a pattern: not built in. Measure the pull of the weapon (counts per interval) and write it into the
profile file. In-game feel can only be tuned in a real session.

## 2. Velocity cap fix (always on)
`VelocityPredictor` used to reset when the estimated speed exceeded `prediction_max_velocity` (default 1200 px/s),
which a strafing target easily does, so the lead vanished. Now:
- `update(..., zoom_scale)` multiplies the cap by `zoom_scale` up to a hard ceiling of 10000 px/s (the aim path
  passes 1.0 now that the optic zoom is no longer tracked);
- above the cap, motion that is *coherent* (the newest step matches the earlier samples within 50 %) keeps its
  lead; only an inconsistent spike (a different target, a box flip) resets the history;
- Max Velocity can be set up to 8000 px/s (Aim page, Web Control).

## 3. Lead Acceleration (`prediction_accel_comp`, 0 = off)
A quadratic fit over at least 5 history points adds `0.5*a*h^2`. Acceleration from a short window is mostly
detector jitter, so it only counts when the quadratic fit beats the straight line by an F-like ratio (>= 4) against
a pixel-noise floor, and it may add at most 50 % of the velocity lead. Works best with Least-Squares Velocity and
Aim Lead History 5-6.

Tests: `tests/test_recoil_pattern.py`, `tests/test_target_predictor.py`.
