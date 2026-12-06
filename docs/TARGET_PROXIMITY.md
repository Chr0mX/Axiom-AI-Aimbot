# Target Proximity Analysis

An opt-in layer (`proximity_enabled`, **off by default** - with it off nothing runs and behaviour is bit-identical
to before) for the case where two or more YOLO detections sit beside each other. Code: `src/core/target_relations.py`
(pure Python, no Qt/numpy).

## Why

The Composite score is `distance^2 * (1 - confidence * weight)` on the detections of a single frame. For two
neighbours a 2 px shift or a noisy confidence flips the winner from frame to frame, and the Anchor FOV (which follows
that pick when there is no lock) flips with it.

## Layers

1. YOLO detections - unchanged.
2. **Target Relationship Analysis** (`TargetRelations`) - identities, stability, the competing pair.
3. Composite Scoring - consumes one multiplier (`apply_proximity()` / `factor_for()`).
4. Anchor FOV - consumes the same analysis for a persistent closest-target pick.
5. Visualisation - tracer lines (unchanged) plus the near/far **Target Link**.

## What it does

* **A - crosshair proximity.** Two detections *compete* when their centres are within `proximity_compete_pct` % of
  the mean box width (default 150 %). Near/far is decided by the distance from the crosshair to each aim point - the
  same distance the tracer lines draw.
* **C - temporal proximity.** The near/far order has hysteresis: the rival must be closer by
  `max(6 px, 10 %)` for at least `proximity_dwell_ms` (default 120 ms) before the order swaps. The current pair is kept
  while it still competes; only the best competing pair is reported.
* **E - confidence stability.** A light multi-object tracker (IoU, then centre distance, for fast movers) gives each
  detection an id, a smoothed confidence (tau 0.3 s) and a jitter estimate. `Track.stability()` is 0..1: a new
  detection starts at 0.4 and earns the rest over 0.25 s, jumpy confidence lowers it.
* **Composite integration.** `TargetRelations.factor_for(box, strength, now, conf, weight)` returns a multiplier for the
  squared distance that (1) makes unstable detections look a little farther, (2) makes the far member of the pair look
  farther still, and (3) replaces the single-frame confidence by the smoothed one in proportion to the strength
  (`(1 - conf_ema*w) / (1 - conf*w)`). It goes into the distance-squared slot of `process_aiming`'s candidate tuples, so
  the sort, `candidate_score()` and `select_target()`'s switch threshold all see it with no change of tuple shape. Only
  while the priority mode is Composite.
* **Anchor FOV persistence.** With no lock the Anchor FOV follows the target the aim would pick (priority scored from the
  crosshair). With the layer on that pick is held until a rival's score is <= 75 % of it for `proximity_dwell_ms`.
  The FOV's existing low-pass and speed cap already provide the transition smoothing.
* **Target Link** (Visuals page, `show_target_link`, off by default). `ai_loop` publishes the runtime-only
  `config.target_link = (near_x, near_y, far_x, far_y)`; the Qt overlay (gradient line, filled dot = near, ring = far),
  the baked UVC/NDI/UDP preview and the Web ESP page (snapshot key `link`) draw it. It is a picture of the relationship,
  never a second aim point, and disappears when the pair stops competing or a target is lost.

## Settings (aim-preset eligible, `tracking.proximity.*`)

| Setting | Default | Range |
|---|---|---|
| `proximity_enabled` | off | |
| `proximity_strength` | 50 % | 0-100 (0 = no effect) |
| `proximity_compete_pct` (Advanced) | 150 % | 100-300 |
| `proximity_dwell_ms` (Advanced) | 120 ms | 40-500 |
| `show_target_link` (`display.*`, not in presets) | off | |

Aim page -> Target Priority (Qt) and the Web Control Aim tab; the link toggle is on the Visuals page / tab.

## Caveat: screen space is not depth

The tracer distance says which detection is closer to the **crosshair on the screen**. It cannot say which target is
physically closer to the camera. Nothing here claims otherwise.

## Not built (future work)

* **D - occlusion awareness**: flag a detection mostly covered by a nearer one as unreliable (the track boxes already
  allow an overlap fraction to be computed).
* **B - apparent depth** from box size / pose, as a separate, clearly-labelled, off-by-default capability.

Tests: `tests/test_target_relations.py`.
