# Projectile lead (scoped, projectile weapons)

Aim Lead (`prediction_*`) only leads by pipeline latency (`prediction_horizon_ms`, default 10 ms). A projectile
weapon also needs the bullet's **flight time** and **drop**, and under a scope the target's on-screen speed is
magnified. Everything below is opt-in; with it off the behaviour is unchanged.

## 1. Velocity cap fix (always on)
`VelocityPredictor` used to reset when the estimated speed exceeded `prediction_max_velocity` (default 1200 px/s),
which a strafing target under magnification easily does, so the lead vanished. Now:
- the cap is multiplied by the Scope Zoom (`zoom_scale`), up to a hard ceiling of 10000 px/s;
- above the cap, motion that is *coherent* (the newest step matches the earlier samples within 50 %) keeps its
  lead; only an inconsistent spike (a different target, a box flip) resets the history;
- Max Velocity can now be set up to 8000 px/s (Aim page, Web Control).

## 2. Lead Acceleration (`prediction_accel_comp`, 0 = off)
A quadratic fit over at least 5 history points adds `0.5*a*h^2`. Acceleration from a short window is mostly
detector jitter, so it only counts when the quadratic fit beats the straight line by an F-like ratio (>= 4) against
a pixel-noise floor, and it may add at most 50 % of the velocity lead. Works best with Least-Squares Velocity and
Aim Lead History 5-6.

## 3. Projectile Lead (`ballistics_*`, `core/ballistics.py`)
- **Range** from the box height: `range = ref_range * ref_box * zoom / box_h`. Calibrate once: lock a target at a
  known distance (Calibration Range), set the Scope Zoom, press **Calibrate**; the box height (divided by zoom) is
  stored in `ballistics_ref_box_px`. Until calibrated, projectile lead does nothing.
- **Flight time** `tof = range / projectile_speed_mps`; the lead horizon becomes `latency + tof` (capped at 1.5 s).
- **Bullet drop** `0.5*g*tof^2` metres, converted to pixels with `box_h / target_height` and applied as an upward
  shift of the aim point (clamped to 1.5 box heights). Needs no Aim Lead; Gravity is in Advanced because games
  rarely use 9.81.
- **Per-weapon speed**: with **Auto Weapon Profile** the weapon and optic read by the HUD detector (Weapon
  Detection = ONNX) select `{projectile_speed_mps, gravity_mps2}` / zoom from `user/weapon_profiles.json`
  (`{"weapons": {name: {...}}, "optics": {name: zoom}}`). No per-weapon numbers ship: add your own. The starter
  template `weapon_profiles.example.json` (project root) lists every weapon and optic name the HUD detector can
  emit, with `null` speeds; it is copied to `user/weapon_profiles.json` the first time Auto Weapon Profile is on
  (never overwriting your file). Fill in `projectile_speed_mps` (and optionally `gravity_mps2`) per gun; the
  short names (`R301`, `Hemlock`...) are what the smaller HUD models emit, so fill in the ones your model uses. A reading must
  repeat 3 times before it is trusted; an unknown weapon keeps the manual values. The optic zoom is also parsed
  from names like `4x`.

Settings: `tracking.ballistics.*` (aim-preset eligible). UI: Aim page and Web Control Aim tab -> Projectile Lead.

## Tuning
1. Set Projectile Speed (m/s) and Scope Zoom for your weapon/optic.
2. Calibrate at a known range.
3. Turn on Aim Lead (+ Least-Squares Velocity, history 5-6) and Bullet Drop.
4. Use the Predicted Aim Point marker (Visuals) to see the lead + drop result.
Real feel (speeds, gravity, calibration) can only be tuned on a real game session.

Tests: `tests/test_ballistics.py`, `tests/test_target_predictor.py`.
