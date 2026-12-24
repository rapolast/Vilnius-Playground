"""Vilnius's pedestrian crossings where they really are (roads.build_tile, country LT).

junctions.find guesses a crosswalk on every junction arm with two corners, and the LT junction block painted KET 1.13.3
rows on every arm of two lanes or more: most of those are not there, and a crossing between junctions was never painted.
Here the crossings come from data/lithuania/city/vilnius_crossings.json (scripts/vilnius_crossings.py: OpenStreetMap's
crossings with paint, and those seen in street photos that the map lacks). In the map cells the file covers they replace
the guesses; anywhere else the guesses stay.

"zebra": KET 1.13.1, bars along the street. "signals": KET 1.13.3, two rows of short blocks across it.
Off: BNE_VILNIUS_CROSSINGS=off.
"""
import hashlib
import json
import logging
import math
import os
import threading

import numpy as np

ENV = "BNE_VILNIUS_CROSSINGS"
VERSION = "1"
_REL = ("data", "lithuania", "city", "vilnius_crossings.json")
REACH_M = 40.0              # m round the tile's roads a crossing is read (a leg's stop line looks for its crossing)
ONE_CROSSING_M = 5.0        # m between a zebra and a signal crossing: the same one, drawn once
ROW_GAP_M, ROW_W = 3.0, 0.40            # 1.13.3: between the two rows' middles, a block's length along the street
BLOCK_M, BLOCK_PITCH_M = 0.50, 1.0      # ... a block's width across it, and from one block to the next
STOP_GAP_M = 1.0            # m from a crossing's edge back to the stop line
STOP_W = 0.45
NODE_REACH_M, NODE_SIDE_M = 45.0, 4.0   # m along / beside its street the junction a signal crossing belongs to may be
LEG_SIDE_M, LEG_PAIR_M = 3.0, 6.0       # m beside a leg's half width its crossing may be; between a divided leg's two

_LOCK = threading.Lock()
_DATA = None


def on():
    return os.environ.get(ENV, "").strip().lower() != "off"


def path():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for base in (os.path.dirname(here), here):
        p = os.path.join(base, *_REL)
        if os.path.isfile(p):
            return p
    return ""


def key():
    """revisit.code_key part: the version and the data file's hash; "" when off or without the file."""
    p = path() if on() else ""
    if not p:
        return ""
    with open(p, "rb") as f:
        return VERSION + hashlib.sha1(f.read()).hexdigest()[:16]


def _data():
    """(lat, lon, signals bool, covered cells, zoom), read once; None without the file."""
    global _DATA
    with _LOCK:
        if _DATA is None:
            _DATA = ()
            p = path()
            if p:
                try:
                    with open(p, encoding="utf-8") as f:
                        d = json.load(f)
                    rows = d["crossings"]
                    _DATA = (np.array([r[1] for r in rows], np.float64), np.array([r[2] for r in rows], np.float64),
                             np.array([r[3] == "signals" for r in rows], bool), {tuple(c) for c in d["cells"]},
                             int(d["zoom"]))
                except (OSError, ValueError, KeyError, IndexError) as ex:
                    logging.getLogger("earthd.crossings").warning("vilnius crossings: %s: %s", type(ex).__name__, ex)
        return _DATA or None


def near(frame, box):
    """(zebras [(x, y)], signal crossings [(x, y)]) of the file within REACH_M of box (x0, y0, x1, y1), or None where
    the file does not cover the box's middle (the guesses stay)."""
    got = _data() if on() else None
    if got is None:
        return None
    la, lo, sig, cells, zoom = got
    cla, clo, _ = frame.enu_to_geodetic((box[0] + box[2]) / 2, (box[1] + box[3]) / 2, 0.0)
    cla, clo, n = float(cla), float(clo), 2 ** zoom
    cell = (int((clo + 180.0) / 360.0 * n),
            int((1.0 - math.asinh(math.tan(math.radians(cla))) / math.pi) / 2.0 * n))
    if cell not in cells:
        return None
    r = REACH_M + math.hypot(box[2] - box[0], box[3] - box[1]) / 2
    dla = r / 111000.0
    k = np.flatnonzero((np.abs(la - cla) < dla) & (np.abs(lo - clo) < dla / math.cos(math.radians(cla))))
    if not len(k):
        return [], []
    e, nn, _ = frame.geodetic_to_enu(la[k], lo[k], 0.0)
    pts = list(zip(np.asarray(e).tolist(), np.asarray(nn).tolist(), sig[k].tolist()))
    return [(x, y) for x, y, s in pts if not s], [(x, y) for x, y, s in pts if s]


def tile(frame, roads, box):
    """The tile's real crossings on roads [(fid, spec, pts, lon)], None where the guesses stay. (crosswalks for
    build_tile: {"a", "b", "w"}, a signal crossing with "paint": False, its rows painted by rows(); the kerb ramps
    {(fid, side): [...]}; the signal crossings' stop lines {"a", "b", "w", "stop"})."""
    found = near(frame, box)
    if found is None:
        return None
    import secrossings
    zebras, signals = found
    walks, _sq, ramps = secrossings.place(roads, {"crossings": [(x, y, secrossings.M15) for x, y in zebras]})
    mids = [0.5 * (w["a"] + w["b"])[:2] for w in walks]
    signals = [p for p in signals
               if all(math.hypot(p[0] - m[0], p[1] - m[1]) >= ONE_CROSSING_M for m in mids)]
    of = []
    lit, _sq, more = secrossings.place(roads, {"crossings": [(x, y, secrossings.M15) for x, y in signals]}, on=of)
    for k, v in more.items():
        ramps.setdefault(k, []).extend(v)
    lit = [dict(w, w=ROW_GAP_M + ROW_W, paint=False) for w in lit]
    return walks + lit, ramps, stop_lines(roads, lit, [spec for _fid, spec in of], walks + lit)


def stop_lines(roads, lit, specs, crosswalks):
    """KET 1.11 before each signal crossing (lit, on the roads specs), across the lanes that come to it: on the side away
    from its junction, none where a one-way street leaves the junction; both ways at a crossing between junctions."""
    import furniture
    streets = [r for r in roads if r[1].cls != "service"]
    nodes = np.array([a[0][3][:2] for a in furniture._arms(streets).values() if len(a) >= 3], np.float64).reshape(-1, 2)
    out = []
    for cw, spec in zip(lit, specs):
        a, b = np.asarray(cw["a"], np.float64), np.asarray(cw["b"], np.float64)
        half = float(np.hypot(*(a - b)[:2])) / 2
        n = (a - b) / max(2 * half, 1e-9)               # (secrossings.place: a is the left kerb along the street)
        n[2] = 0.0
        u, mid = np.array([n[1], -n[0], 0.0]), 0.5 * (a + b)
        d = nodes - mid[:2]
        along, side = d @ u[:2], np.abs(d @ n[:2])
        k = np.flatnonzero((side <= half + NODE_SIDE_M) & (np.abs(along) <= NODE_REACH_M))
        to = np.sign(along[k[np.argmin(np.abs(along[k]))]]) if len(k) else 0.0      # the junction ahead (+1) or behind
        for way in (1.0, -1.0):                         # traffic along the geometry, against it
            if to and way != to or spec.oneway and spec.dir and way != np.sign(spec.dir):
                continue
            m = mid - u * way * (cw["w"] / 2 + STOP_GAP_M + STOP_W / 2)
            if any(_within(m, c, 0.5) for c in crosswalks if c is not cw):
                continue                                # (another crossing just behind this one: its own line serves)
            right = -n * way
            out.append({"a": m + right * half, "b": m - right * half if spec.oneway else m, "w": STOP_W, "stop": True})
    return out


def _within(p, cw, grow):
    """Whether the point p lies on a crossing, grow m wider on every side."""
    a, b = np.asarray(cw["a"], np.float64)[:2], np.asarray(cw["b"], np.float64)[:2]
    span = max(float(np.hypot(*(b - a))), 1e-9)
    n, d = (b - a) / span, np.asarray(p, np.float64)[:2] - a
    return -grow <= d @ n <= span + grow and abs(d[0] * n[1] - d[1] * n[0]) <= cw["w"] / 2 + grow


def rows(cw):
    """A signal crossing's blocks [(p0, p1)] (xy), each ROW_W wide: two rows ROW_GAP_M apart, kerb to kerb."""
    a, b = np.asarray(cw["a"], np.float64)[:2], np.asarray(cw["b"], np.float64)[:2]
    span = float(np.hypot(*(b - a)))
    if span < BLOCK_M:
        return []
    n = (b - a) / span
    u = np.array([-n[1], n[0]])
    count = int((span - BLOCK_M) // BLOCK_PITCH_M) + 1
    first = (span - (count - 1) * BLOCK_PITCH_M - BLOCK_M) / 2
    out = []
    for off in (-ROW_GAP_M / 2, ROW_GAP_M / 2):
        for k in range(count):
            p = a + u * off + n * (first + k * BLOCK_PITCH_M)
            out.append((p, p + n * BLOCK_M))
    return out


def quad(cw, grow=0.0):
    """A crossing's corners (4, 2), grow m wider on every side."""
    a, b = np.asarray(cw["a"], np.float64)[:2], np.asarray(cw["b"], np.float64)[:2]
    n = (b - a) / max(float(np.hypot(*(b - a))), 1e-9)
    u = np.array([-n[1], n[0]]) * (cw["w"] / 2 + grow)
    return np.array([a - n * grow - u, b + n * grow - u, b + n * grow + u, a - n * grow + u])


def on_leg(crosswalks, x, y, ux, uy, half, reach):
    """(m from the junction's middle (x, y) to the middle, the length along the leg) of the crossing across the leg
    going out along (ux, uy), the nearest within reach (a divided leg's two: the farther), or None."""
    hits = []
    for cw in crosswalks:
        a, b = np.asarray(cw["a"], np.float64)[:2], np.asarray(cw["b"], np.float64)[:2]
        d = b - a
        if abs(d[0] * ux + d[1] * uy) > 0.6 * max(float(np.hypot(*d)), 1e-9):
            continue                    # (it lies along the leg: another street's)
        mx, my = 0.5 * (a + b) - (x, y)
        along = mx * ux + my * uy
        if 2.0 < along < reach and abs(my * ux - mx * uy) <= half + LEG_SIDE_M:
            hits.append((along, float(cw["w"])))
    if not hits:
        return None
    hits.sort()
    return [h for h in hits if h[0] <= hits[0][0] + LEG_PAIR_M][-1]
