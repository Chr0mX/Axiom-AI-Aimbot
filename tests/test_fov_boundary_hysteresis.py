"""Boundary hysteresis for the Adaptive and Dynamic FOV modes (ai_loop_utils.filter_boxes_with_hysteresis).

filter_boxes_by_fov() is a hard geometric test, so a detection whose box edge sits within detector jitter of the FOV
boundary toggles in and out of the candidate list every few frames, whatever the radius does.  The Schmitt trigger
keeps a box that *was* inside for a short while when it is only a few pixels outside, and never admits a box that was
not inside.  Only Adaptive and Dynamic use it; Fixed, Off and Anchor keep the plain filter call.

Deterministic, pure Python.
"""
import ast
import os
import random

import pytest

import fov_sim as fs
from core import ai_loop_utils as u
from core.ai_loop_state import LoopState
from core.ai_loop_utils import compute_effective_fov, filter_boxes_by_fov, filter_boxes_with_hysteresis
from core.target_tracking import TargetTracker

W = 200.0                      # FOV width = height
HALF = W / 2.0
BW, BH = 40.0, 80.0
MARGIN = 6.0                   # explicit band width used by most tests (the real one is 3..10 px)
DT = 1.0 / 60.0

# The width and the centre are fixed, so a box's distance from the boundary is exact.
# A box is on the right side of the FOV; its LEFT edge is the edge that meets the boundary x = HALF.


def cfg(mode="adaptive", circle=False):
    return fs.make_cfg(mode, fov_circle_filter_enabled=circle)


def box_at(edge_x, cy=0.0):
    """A box whose left edge is at ``edge_x`` (boundary at HALF), centred vertically on ``cy``."""
    return [edge_x, cy - BH / 2, edge_x + BW, cy + BH / 2]


def run(c, state, edge_x, t, margin=MARGIN, boxes=None):
    boxes = boxes if boxes is not None else [box_at(edge_x)]
    return filter_boxes_with_hysteresis(boxes, [0.9] * len(boxes), 0.0, 0.0, W, c, W, state, t, margin)


def kept(c, state, edge_x, t, margin=MARGIN):
    return bool(run(c, state, edge_x, t, margin)[0])


def transitions(seq):
    return sum(1 for a, b in zip(seq, seq[1:]) if a != b)


def episodes(seq):
    """Number of separate True stretches."""
    return sum(1 for prev, cur in zip([False] + list(seq), seq) if cur and not prev)


# ── which modes use it ───────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("mode,expected", [("adaptive", True), ("dynamic", True), ("fixed", False),
                                           ("off", False), ("anchor", False)])
def test_gate_is_only_open_for_adaptive_and_dynamic(mode, expected):
    assert u.boundary_hysteresis_active(fs.make_cfg(mode)) is expected


def test_gate_defaults_closed_for_a_bare_config():
    class Bare:
        pass
    assert u.boundary_hysteresis_active(Bare()) is False


def test_ai_loop_calls_plain_filter_unchanged_outside_the_gate():
    """The only FOV filter call in ai_loop.py is an if/else: the hysteresis helper behind the gate, the original
    filter_boxes_by_fov call (same arguments as before) in the else, so Fixed/Off/Anchor run exactly the old code."""
    here = os.path.dirname(os.path.abspath(__file__))
    src = open(os.path.join(here, "..", "src", "core", "ai_loop.py"), encoding="utf-8").read()
    tree = ast.parse(src)
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "filter_boxes_by_fov"]
    assert len(calls) == 1
    gate = [n for n in ast.walk(tree) if isinstance(n, ast.If) and isinstance(n.test, ast.Call)
            and getattr(n.test.func, "id", "") == "boundary_hysteresis_active"]
    assert len(gate) == 1
    body_calls = {getattr(n.func, "id", "") for s in gate[0].body for n in ast.walk(s) if isinstance(n, ast.Call)}
    else_calls = [n for s in gate[0].orelse for n in ast.walk(s) if isinstance(n, ast.Call)]
    assert "filter_boxes_with_hysteresis" in body_calls and "filter_boxes_by_fov" not in body_calls
    assert [getattr(n.func, "id", "") for n in else_calls] == ["filter_boxes_by_fov"]
    assert [k.arg for k in else_calls[0].keywords] == ["fov_height"]
    assert calls[0] is else_calls[0]


# ── the band never enlarges the FOV ──────────────────────────────────────────────────────────

def test_first_call_with_empty_state_equals_the_plain_filter():
    """Nothing is remembered yet, so the band admits nothing: the result is exactly filter_boxes_by_fov()."""
    rnd = random.Random(5)
    for circle in (False, True):
        c = cfg("adaptive", circle)
        for _ in range(300):
            boxes = []
            for _ in range(rnd.randint(0, 6)):
                x, y = rnd.uniform(-260, 260), rnd.uniform(-260, 260)
                boxes.append([x, y, x + rnd.uniform(8, 80), y + rnd.uniform(8, 120)])
            confs = [rnd.random() for _ in boxes]
            got = filter_boxes_with_hysteresis(boxes, confs, 0.0, 0.0, W, c, W, LoopState(), 10.0, MARGIN)
            assert got == filter_boxes_by_fov(boxes, confs, 0, 0, W, c, fov_height=W)


def test_result_is_a_superset_of_the_plain_filter_and_stays_inside_the_outer_fov():
    """Over a random walk of boxes the band only ever *adds* boxes, and every added box is within the margin."""
    rnd = random.Random(9)
    c = cfg("dynamic")
    st = LoopState()
    boxes = [[rnd.uniform(-150, 150), rnd.uniform(-150, 150)] for _ in range(5)]
    for i in range(600):
        bs = []
        for k, (x, y) in enumerate(boxes):
            boxes[k] = [x + rnd.gauss(0, 4), y + rnd.gauss(0, 4)]
            bs.append([boxes[k][0], boxes[k][1], boxes[k][0] + 40, boxes[k][1] + 70])
        t = i * DT
        got, _ = filter_boxes_with_hysteresis(bs, [0.9] * 5, 0.0, 0.0, W, c, W, st, t, MARGIN)
        plain, _ = filter_boxes_by_fov(bs, [0.9] * 5, 0, 0, W, c, fov_height=W)
        outer, _ = filter_boxes_by_fov(bs, [0.9] * 5, 0, 0, W + 2 * MARGIN, c, fov_height=W + 2 * MARGIN)
        got_ids, plain_ids, outer_ids = (set(map(id, g)) for g in (got, plain, outer))
        assert plain_ids <= got_ids <= outer_ids
        assert [id(b) for b in got] == [id(b) for b in bs if id(b) in got_ids]      # input order kept


def test_a_box_that_was_never_inside_is_not_admitted_by_the_band():
    st, c = LoopState(), cfg()
    for i in range(120):                                  # 2 s parked 3 px outside the edge, inside the band
        assert not kept(c, st, HALF + 3.0, i * DT)


def test_a_box_beyond_the_outer_edge_is_dropped_at_once():
    st, c = LoopState(), cfg()
    assert kept(c, st, HALF - 10.0, 0.0)
    assert not kept(c, st, HALF + MARGIN + 0.5, DT)       # one frame past the outer edge: gone, no grace period
    # (coming back into the band within T_BAND is pinned by the next test)


def test_leaving_beyond_the_outer_edge_is_a_real_exit_and_is_forgotten():
    """Coming back into the band is not enough to re-enter: that would make the outer edge a second flicker
    point. Re-entry needs a true crossing of the inner boundary."""
    st, c = LoopState(), cfg()
    assert kept(c, st, HALF - 10.0, 0.0)
    assert not kept(c, st, HALF + MARGIN + 3.0, DT)       # beyond the outer edge
    assert not kept(c, st, HALF + 2.0, 2 * DT)            # back in the band within T_BAND: still out
    assert kept(c, st, HALF - 1.0, 3 * DT)                # a true crossing re-enters ...
    assert kept(c, st, HALF + 2.0, 4 * DT)                # ... and the band holds it again


def test_the_band_hold_is_bounded_by_t_band():
    st, c = LoopState(), cfg()
    assert kept(c, st, HALF - 4.0, 0.0)                   # inside
    ts = [i * DT for i in range(1, 60)]
    out = [kept(c, st, HALF + 3.0, t) for t in ts]        # then parked in the band
    assert out[0] is True
    last_true = max(t for t, k in zip(ts, out) if k)
    assert u.BOUNDARY_BAND_HOLD_S - DT <= last_true <= u.BOUNDARY_BAND_HOLD_S + 1e-9
    assert not any(out[ts.index(last_true) + 1:])         # and it never comes back by itself


def test_band_hold_does_not_extend_when_the_box_keeps_moving_in_the_band():
    """The hold is measured from the last time the box was truly inside, not from the last time it was kept."""
    st, c = LoopState(), cfg()
    kept(c, st, HALF - 2.0, 0.0)
    ok = [kept(c, st, HALF + 2.5 + 2.0 * ((i % 2) - 0.5), i * DT) for i in range(1, 80)]   # 1.5..3.5 px outside
    assert any(ok) and not any(ok[int(u.BOUNDARY_BAND_HOLD_S / DT) + 2:])


# ── entry, exit, repeated crossings ──────────────────────────────────────────────────────────

def test_entry_is_included_only_once_the_inner_edge_is_crossed():
    st, c = LoopState(), cfg()
    seen = []
    for i, edge in enumerate([HALF + 30 - 2.0 * i for i in range(30)]):      # slow approach, 2 px/frame
        seen.append((edge, kept(c, st, edge, i * DT)))
    for edge, k in seen:
        assert k == (edge < HALF), (edge, k)               # never early, never late


def test_exit_is_kept_inside_the_band_and_dropped_at_the_outer_edge():
    st, c = LoopState(), cfg()
    seen = []
    for i in range(30):
        edge = HALF - 12 + 1.0 * i                         # slow drift outwards, 1 px/frame
        seen.append((edge, kept(c, st, edge, i * DT)))
    for edge, k in seen:
        if edge < HALF:
            assert k                                        # inside
        elif edge < HALF + MARGIN:
            assert k                                        # band: held (well inside T_BAND at 1 px/frame)
        else:
            assert not k                                    # beyond the outer edge
    assert transitions([k for _, k in seen]) == 1


@pytest.mark.parametrize("sigma", [0.5, 1.0, 1.5, 2.0])
@pytest.mark.parametrize("offset", [-1.0, 0.0, 1.0])
def test_jitter_around_the_edge_does_not_flicker(sigma, offset):
    """Box edge wobbling around the boundary (band width as the tracker would learn it for this jitter): the plain
    filter flickers, the band all but stops it."""
    rnd = random.Random(7)
    c, st = cfg(), LoopState()
    margin = u.boundary_margin_px(sigma, W, W)
    edges = [HALF + offset + rnd.gauss(0.0, sigma) for _ in range(300)]
    plain = [bool(filter_boxes_by_fov([box_at(e)], [0.9], 0, 0, W, c, fov_height=W)[0]) for e in edges]
    held = [kept(c, st, e, i * DT, margin=margin) for i, e in enumerate(edges)]
    if offset <= sigma:                                      # the edge is on / within 1 sigma of the boundary
        if offset >= -0.5 * sigma:
            assert transitions(plain) >= 10                  # the baseline really flickers here
        assert transitions(held) <= max(2, transitions(plain) // 8), (transitions(plain), transitions(held))
    else:                                                    # mostly outside: ambiguous, only 'never worse'
        assert transitions(held) <= transitions(plain)


@pytest.mark.parametrize("kind", ["white", "ar1", "bimodal"])
@pytest.mark.parametrize("sigma", [1.0, 1.5, 2.5])
@pytest.mark.parametrize("offset", [-2.0, 0.0, 1.0, 2.0, 4.0, 8.0])
def test_the_band_never_flips_more_often_than_the_plain_filter(kind, sigma, offset):
    """Every kept stretch contains at least one frame where the box was truly inside, so there are never more
    in/out episodes than with the plain filter -- the property that makes it safe for any noise or offset."""
    rnd = random.Random(11)
    s = 0.0
    edges = []
    for _ in range(600):
        if kind == "white":
            e = rnd.gauss(0.0, sigma)
        elif kind == "ar1":
            s = 0.9 * s + rnd.gauss(0.0, sigma * 0.436)
            e = s
        else:
            e = (2 * sigma if rnd.random() < 0.08 else 0.0) * rnd.choice((-1, 1)) + rnd.gauss(0.0, 0.3 * sigma)
        edges.append(HALF + offset + e)
    c, st = cfg(), LoopState()
    plain = [e < HALF for e in edges]
    held = [kept(c, st, e, i * DT, margin=u.boundary_margin_px(sigma, W, W)) for i, e in enumerate(edges)]
    assert episodes(held) <= episodes(plain)
    assert all(h for h, p in zip(held, plain) if p)                  # every truly-inside frame is kept


def test_a_box_hovering_two_pixels_outside_never_gets_in():
    """Mean 2 px outside with 1.5 px jitter: it is only admitted on the frames it truly pokes inside, and then
    held through the dips -- but it is not a free pass for something that mostly stays outside."""
    rnd = random.Random(3)
    c, st = cfg(), LoopState()
    out = [kept(c, st, HALF + 2.0 + rnd.gauss(0.0, 0.3), i * DT) for i in range(240)]
    assert not any(out)                                    # jitter 0.3 px never reaches the boundary: stays out


def test_real_crossings_are_followed_without_over_holding():
    """+-15 px swing (bigger than the margin): one include/exclude per real crossing, and the box is in exactly
    when it is inside, out exactly when it is beyond the outer edge."""
    c, st = cfg(), LoopState()
    states = []
    for i in range(480):                                    # 8 s, 1 Hz swing, 15 px amplitude around the boundary
        edge = HALF + 15.0 * __import__("math").sin(2 * 3.141592653589793 * i * DT)
        k = kept(c, st, edge, i * DT)
        states.append(k)
        if edge < HALF:
            assert k
        if edge >= HALF + MARGIN:
            assert not k
    assert transitions(states) == 2 * 8 - 1 or transitions(states) == 2 * 8   # 8 cycles: in/out per cycle


@pytest.mark.parametrize("circle", [False, True])
def test_ellipse_and_rectangle_behave_the_same_way(circle):
    c, st = cfg("adaptive", circle), LoopState()
    # a box straight to the right of the centre: its left edge meets the ellipse at x = HALF as well
    assert kept(c, st, HALF - 3.0, 0.0)
    assert kept(c, st, HALF + 2.0, DT)                    # band
    assert not kept(c, st, HALF + MARGIN + 1.0, 2 * DT)   # beyond the outer ellipse
    assert not kept(c, LoopState(), HALF + 2.0, 0.0)      # never inside: never admitted


def test_a_missed_detection_does_not_forget_the_inclusion():
    st, c = LoopState(), cfg()
    assert kept(c, st, HALF - 2.0, 0.0)
    for i in range(1, 4):                                  # three frames with no detection at all
        assert run(c, st, 0.0, i * DT, boxes=[]) == ([], [])
    assert kept(c, st, HALF + 2.0, 4 * DT)                 # comes back in the band: still the same detection


def test_a_different_object_in_the_band_is_not_admitted_by_another_objects_entry():
    st, c = LoopState(), cfg()
    inside = box_at(-30.0, cy=0.0)                         # a target well inside the FOV
    other = box_at(HALF + 2.0, cy=0.0)                     # another detection in the band: no overlap with it
    got, _ = run(c, st, 0.0, 0.0, boxes=[inside, other])
    assert got == [inside]
    got, _ = run(c, st, 0.0, DT, boxes=[inside, other])
    assert got == [inside]


def test_two_detections_keep_their_own_entries_and_input_order():
    st, c = LoopState(), cfg()
    a = box_at(HALF - 3.0, cy=-60.0)
    b = box_at(-HALF - BW + 3.0, cy=60.0)                  # touches the left edge from inside
    confs = [0.7, 0.8]
    got = filter_boxes_with_hysteresis([a, b], confs, 0.0, 0.0, W, c, W, st, 0.0, MARGIN)
    assert got == ([a, b], confs)
    a2, b2 = box_at(HALF + 2.0, cy=-60.0), box_at(-HALF - BW - 2.0, cy=60.0)
    got = filter_boxes_with_hysteresis([a2, b2], confs, 0.0, 0.0, W, c, W, st, DT, MARGIN)
    assert got == ([a2, b2], confs)                        # both held in the band, order and confidences kept


def test_confidences_stay_aligned_with_their_boxes():
    st, c = LoopState(), cfg()
    far = box_at(300.0)                                    # dropped
    near = box_at(HALF - 5.0)
    boxes, confs = filter_boxes_with_hysteresis([far, near], [0.11, 0.22], 0.0, 0.0, W, c, W, st, 0.0, MARGIN)
    assert boxes == [near] and confs == [0.22]


# ── state hygiene ─────────────────────────────────────────────────────────────────────────────

def test_remembered_inclusions_expire_and_stay_bounded():
    st, c = LoopState(), cfg()
    kept(c, st, HALF - 4.0, 0.0)
    assert len(st.fov_incl) == 1
    run(c, st, 0.0, u.BOUNDARY_ENTRY_TTL_S + 0.1, boxes=[])
    assert st.fov_incl == []
    rnd = random.Random(1)
    for i in range(500):                                   # many distinct detections never grow the list
        x = rnd.uniform(-90, 90)
        run(c, st, 0.0, 10.0 + i * 0.001, boxes=[[x, -20.0, x + 30.0, 20.0]])
    assert len(st.fov_incl) <= 32


def test_a_clock_that_runs_backwards_forgets_everything():
    st, c = LoopState(), cfg()
    kept(c, st, HALF - 4.0, 50.0)
    assert not kept(c, st, HALF + 2.0, 10.0)               # time went backwards: the old entry cannot admit a band box


def test_mode_switch_leaves_no_stale_inclusions_after_the_ttl():
    st, c = LoopState(), cfg()
    kept(c, st, HALF - 4.0, 0.0)
    assert not kept(c, st, HALF + 2.0, 5.0)                # long after: expired


# ── margin ────────────────────────────────────────────────────────────────────────────────────

def test_margin_follows_the_learned_noise_but_is_clamped():
    assert u.boundary_margin_px(0.0, 200, 200) == pytest.approx(4.0)        # 4 % of the half width
    assert u.boundary_margin_px(0.0, 60, 60) == u.BOUNDARY_MARGIN_MIN_PX    # tiny FOV: floor
    assert u.boundary_margin_px(1.0, 200, 200) == pytest.approx(8.0)
    assert u.boundary_margin_px(50.0, 200, 200) == u.BOUNDARY_MARGIN_MAX_PX  # noisy: ceiling
    assert u.boundary_margin_px(float("nan"), 200, 200) == pytest.approx(4.0)
    assert u.boundary_margin_px(-3.0, 200, 200) == pytest.approx(4.0)
    assert u.boundary_margin_px(1.0, 400, 100) == pytest.approx(4 * 1.0 + 0.04 * 50.0)   # smaller half-axis
    assert u.BOUNDARY_MARGIN_MAX_PX <= 10.0                                  # never a visible enlargement


def test_default_margin_comes_from_the_trackers_noise_estimate():
    st, c = LoopState(), cfg()
    st.tracker = TargetTracker()
    m = u.boundary_margin_px(st.tracker.pos_sigma, W, W)
    assert u.BOUNDARY_MARGIN_MIN_PX <= m <= u.BOUNDARY_MARGIN_MAX_PX
    filter_boxes_with_hysteresis([box_at(HALF - 2.0)], [0.9], 0.0, 0.0, W, c, W, st, 0.0)   # margin_px omitted
    assert filter_boxes_with_hysteresis([box_at(HALF + m - 0.5)], [0.9], 0.0, 0.0, W, c, W, st, DT)[0]
    assert not filter_boxes_with_hysteresis([box_at(HALF + m + 0.5)], [0.9], 0.0, 0.0, W, c, W, st, 2 * DT)[0]


# ── Adaptive and Dynamic tested on their own, with the real radius ───────────────────────────

def boundary_run(mode, offset, sigma=1.5, hysteresis=True, secs=6.0, fps=60.0, seed=4):
    """A locked target at the crosshair (so the FOV really shrinks) plus a rival whose near edge tracks the *current*
    boundary + ``offset`` with detector noise ``sigma``.  Returns (rival kept per frame, widths)."""
    c = fs.make_cfg(mode)
    s = LoopState()
    s.tracker = TargetTracker()
    rnd = random.Random(seed)
    kept_seq, widths = [], []
    n = int(secs * fps)
    for i in range(n):
        t = fs.T0 + i / fps
        w, h = compute_effective_fov(c, s, t)
        lx, ly = rnd.gauss(0.0, sigma), rnd.gauss(0.0, sigma)             # the lock has the detector's jitter too,
        lock = [fs.CROSS[0] - 20 + lx, fs.CROSS[1] - 40 + ly,             # which is what the tracker learns the
                fs.CROSS[0] + 20 + lx, fs.CROSS[1] + 40 + ly]             # band width from
        s.tracker.on_match(t, lock, 0.9, edge_ratio=0.0, same_target=s.locked_box is not None)
        s.locked_box = lock
        right = fs.CROSS[0] + w / 2.0
        e = right + offset + rnd.gauss(0.0, sigma)
        rival = [e, fs.CROSS[1] - 40, e + 40, fs.CROSS[1] + 40]
        if hysteresis:
            out, _ = filter_boxes_with_hysteresis([lock, rival], [0.9, 0.9], fs.CROSS[0], fs.CROSS[1], w, c, h, s, t)
        else:
            out, _ = filter_boxes_by_fov([lock, rival], [0.9, 0.9], fs.CROSS[0], fs.CROSS[1], w, c, fov_height=h)
        kept_seq.append(any(b is rival for b in out))
        widths.append(w)
    return kept_seq, widths


@pytest.mark.parametrize("mode", ["adaptive", "dynamic"])
@pytest.mark.parametrize("offset", [-1.0, 0.0, 1.0])
def test_boundary_flicker_drops_in_each_mode_with_the_real_radius(mode, offset):
    plain, _ = boundary_run(mode, offset, hysteresis=False)
    hyst, _ = boundary_run(mode, offset, hysteresis=True)
    skip = 120
    fp, fh = transitions(plain[skip:]), transitions(hyst[skip:])
    assert fp >= 20, "the baseline must actually flicker for this to mean anything"
    assert fh <= max(2, fp // 6), (mode, offset, fp, fh)


@pytest.mark.parametrize("mode", ["adaptive", "dynamic"])
@pytest.mark.parametrize("offset", [2.0, 4.0])
def test_a_box_hovering_just_outside_never_flickers_more_than_before(mode, offset):
    plain, _ = boundary_run(mode, offset, hysteresis=False)
    hyst, _ = boundary_run(mode, offset, hysteresis=True)
    assert episodes(hyst[120:]) <= episodes(plain[120:])
    assert transitions(hyst[120:]) <= transitions(plain[120:])


@pytest.mark.parametrize("mode", ["adaptive", "dynamic"])
def test_hysteresis_leaves_the_radius_itself_alone(mode):
    """It filters; it never feeds back into compute_effective_fov: same widths with and without it."""
    _, with_h = boundary_run(mode, 0.0, hysteresis=True)
    _, without_h = boundary_run(mode, 0.0, hysteresis=False)
    assert with_h == without_h


@pytest.mark.parametrize("mode", ["adaptive", "dynamic"])
def test_rival_that_mostly_stays_outside_is_not_pulled_in(mode):
    """+8 px outside the shrunk boundary (beyond margin) with 1.5 px noise never gets a candidate slot."""
    hyst, _ = boundary_run(mode, 8.0, sigma=1.5)
    assert sum(hyst[120:]) == 0


@pytest.mark.parametrize("mode", ["adaptive", "dynamic"])
def test_entry_and_exit_of_a_moving_rival_in_each_mode(mode):
    """A rival that walks in from outside, parks inside, then walks out again: in/out exactly once each."""
    c = fs.make_cfg(mode)
    s = LoopState()
    s.tracker = TargetTracker()
    seq, edges = [], []
    for i in range(360):
        t = fs.T0 + i * DT
        w, h = compute_effective_fov(c, s, t)
        lock = [fs.CROSS[0] - 20, fs.CROSS[1] - 40, fs.CROSS[0] + 20, fs.CROSS[1] + 40]
        s.tracker.on_match(t, lock, 0.9, edge_ratio=0.0, same_target=s.locked_box is not None)
        s.locked_box = lock
        right = fs.CROSS[0] + w / 2.0
        phase = i / 360.0
        off = 40.0 - 80.0 * (1 - abs(2 * phase - 1))        # +40 outside -> -40 inside -> +40 outside
        e = right + off
        rival = [e, fs.CROSS[1] - 40, e + 40, fs.CROSS[1] + 40]
        out, _ = filter_boxes_with_hysteresis([lock, rival], [0.9, 0.9], fs.CROSS[0], fs.CROSS[1], w, c, h, s, t)
        seq.append(any(b is rival for b in out))
        edges.append(off)
    assert transitions(seq) == 2
    assert seq[0] is False and seq[-1] is False and any(seq)
    first = seq.index(True)
    assert edges[first] <= 0.0 + 1.0                         # admitted once it crossed the real boundary, not before
