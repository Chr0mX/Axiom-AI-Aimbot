# Lateral Arc (experimental)

Status: **implemented, experimental, off by default** (branch `better-targeting`). `src/core/aim_arc.py`,
`tests/test_aim_arc.py`. Aim page -> **Experimental** tab (Qt) and the Experimental module on the Aim tab (Web Control).

## What it does
Each frame the PID produces a step `(dx, dy)`. With the arc on, that step is **turned** by an angle that is 0 at the start
of a lock, largest halfway to the target and 0 again at the target:

```
progress = 1 - distance / start_distance            # distance = crosshair to aim point
angle    = max_angle * sin(pi * progress)           # 0 .. max_angle .. 0
(dx, dy) = rotate((dx, dy), angle * side)
```

The step **length is unchanged**; only its direction is. On the next frame the PID sees the real error, including the
sideways miss, and pulls back, which is what makes the path an arc that still ends on the target. Because the turn happens
after the PID, the integral term never sees it.

* `side`: +1 bows to the right of the direction of travel (screen y points down), -1 to the left. `random` picks a side per
  lock, `alternate` flips it each lock, `left` / `right` are fixed.
* Progress is distance based, so the arc looks the same at any frame rate.
* `start_distance` is the largest distance seen during the lock (it grows if the target moves away).
* A lock that starts closer than **Minimum Distance** gets no arc for its whole length.
* A zero step, a non-finite value or a zero distance returns the PID step unchanged.

## Where it sits in the pipeline
`PID -> Aim Step Smoothing (EMA) -> **Lateral Arc** -> Y-recoil suppression -> Recoil Pattern -> Humanization -> sub-pixel carry -> per-frame cap -> send`.
Recoil is added after the arc, so the recoil compensation is not turned. Humanization (jitter, variation, speed shaping)
then works on the already-bowed step. The arc is independent of Humanization: its own switch, not scaled by Humanization
Intensity, not touched by its Reset to Defaults. State (`LoopState.arc`) resets on every fresh lock, on target loss and when
detection stops (next to the Snap First state).

## Settings (`aim.experimental.arc.*`, aim-preset eligible)
| Field | Default | Meaning |
|---|---|---|
| `aim_arc_enabled` | off | Master switch. Off = identical output to before. |
| `aim_arc_max_angle_deg` | 15 (0-45) | Largest turn of a step, reached halfway. |
| `aim_arc_side` | random | `random` / `left` / `right` / `alternate`. |
| `aim_arc_min_distance_px` | 40 (0-500) | Locks that start closer than this get no arc. |

## Limits
* With a high PID gain the approach can take only a few frames, so the bow is short. A simulation with a P gain of 0.25 over
  a 400 px approach: 15 degrees bows about 30 px sideways and lengthens the path by about 2 %; 25 degrees bows about 50 px and
  lengthens it by about 6 %. It still ends on the target.
* It adds no pauses, small corrections or speed profile over time (see `docs/ABCURVES_FEASIBILITY.md`).
* Not verified: how it looks and feels in a game.
