"""Vilnius trolleybus overhead wires (Rapolas, 2026-12-09: "4 and 5 together", idea 4: the trolleybus streets have no
wires). tools_vilnius_trolley.py writes the streets the trolleybus routes drive (the city's GTFS, route_type 800) as
points with their heading to data/lithuania/city/vilnius_trolley.json (BNE_VILNIUS_TROLLEY overrides the path,
BNE_VILNIUS_TROLLEY=off turns the wires off). tile() hangs, over every drivable road those points follow:

  - a pole on each kerb every SPAN_M (the mod's catenary post, catpost: its own model, no new asset),
  - a steel span wire across the street between the two poles at SPAN_Z,
  - over the right-hand lane of each direction (one-way roads: their one direction) a pair of copper contact wires
    PAIR_M apart at CONTACT_Z over the road, with a short bronze hanger up to the span wire at each pole pair.

Placed on the carriageways as the road tile draws them (roads.build_tile's roads_out: the lane placement's shifted
centrelines and the drawn widths; ground parts only, so nothing on a bridge deck or in a tunnel). A pole stands at the
first spot POLE_CLEAR_M clear of every drawn carriageway, from POLE_OUT_M past its own road's edge outward (over a
narrow median: past the other carriageway); no room within POLE_SEARCH_M: no pole (and no span wire) there. Rapolas,
2026-12-09: the first version used the raw map line and the undrawn width, and poles stood between the lanes.
Deterministic: stations at multiples of SPAN_M along
each road feature's own length, so neighbouring tiles agree; a pole belongs to the tile it stands in, a span to the tile
of its first station. The file's hash is in revisit.code_key (road tiles rebuilt when it changes). Pure given its inputs.
"""
import hashlib
import json
import logging
import math
import os
import threading

import numpy as np

import dmath

log = logging.getLogger("earthd.vilniustrolley")

ENV = "BNE_VILNIUS_TROLLEY"
_REL = ("data", "lithuania", "city", "vilnius_trolley.json")

ROAD_CLASSES = {"trunk", "primary", "secondary", "tertiary", "residential", "unclassified", "service", "living_street",
                "unknown"}
MATCH_M = 9.0                   # m past a road's half width a route point may lie and still be on it (GTFS shapes wander)
MATCH_COS = 0.85                # |cos| between the road and the route point's heading (either direction)
SAMPLE_M = 5.0                  # m between the samples along a road tested against the route points
SPAN_M = 35.0                   # m between pole pairs (Vilnius: 30-40 m)
MIN_STATIONS = 2
END_MIN_SAMPLES = 2             # a wired end at least this many samples past the last pole pair: wires reach it
POLE_OUT_M = 0.5                # m past the carriageway's edge (the first spot tried: in the verge, round 47; was 0.8)
POLE_CLEAR_M = 0.45             # m a pole keeps off every drawn carriageway's edge (round 47: was 0.6; pole radius 0.19 m)
POLE_STEP_M = 0.5
POLE_SEARCH_M = 14.0            # m past this carriageway's edge a pole may go to find room (past a narrow median
                                # and the other carriageway); none found: no pole there
POLE_GROUP, POLE_H = "catpost", 10.4
# Round 47 (2026-12-11, Rapolas's streetscape pass: "one shared row, not two staggered rows in the median"):
# Lithuanian concrete poles (scripts/vilnius_lt_poles.py), with a curved luminaire arm where the street is lit
LT_POLES = os.environ.get("BNE_VILNIUS_LT_POLES", "on").strip().lower() not in ("off", "0", "no", "false")
LT_POLE, LT_POLE_LAMP, LT_POLE_LAMP2 = "lt_trolley_pole", "lt_trolley_pole_lamp", "lt_trolley_pole_lamp2"
POLE_GROUPS = (POLE_GROUP, "catpost_eu", "catmast", "catmast_eu", LT_POLE, LT_POLE_LAMP, LT_POLE_LAMP2)
LAMP_CLASSES = {"trunk", "primary", "secondary", "tertiary"}    # their poles carry the street lights
# divided roads (two one-way carriageways side by side, spec.median: m between their centre lines): one carriageway
# (the "lead", by heading) hangs the whole street: a pole on each OUTER kerb and one span across both carriageways
MEDIAN_MAX_M = 15.0             # m of median (edge to edge) a pair may have and still be one street
SPAN_MAX_M = 32.0               # m: a longer span hangs from a shared pole in the median instead (two spans)
MEDIAN_POLE_CLEAR_M = 0.8       # m a median pole keeps off both carriageways
# the guessed street lights and utility poles a trolleybus pole stands in for (furniture.py, citylamps.py,
# mappedpoles.py groups): none within MERGE_M of a trolleybus pole (the lamp is on the trolleybus pole now)
MERGE_M = 20.0
MERGE_GROUPS = {"streetlight", "eu_lamp_steel", "eu_lamp_concrete", "polelamp", "fr_lantern", "pole",
                "pole_concrete_recessed", "eu_wood_pole", "fr_wood_pole"}
MERGE_PREFIXES = ("eu_pole_",)
# and between any two of those left: at least THIN_M (Rapolas: "two poles cannot spawn within 20 m of each other");
# a utility pole goes before a lamp post (its arm-mounted lamp and its wires with it: furniture.assembly_drop)
THIN_M = 20.0
POLE_GAP_M = 4.0                # a pole nearer than this to a pole already placed (either kind) is not doubled
SPAN_Z = 7.0                    # m over the pole's base: the span wire's ends
SPAN_SAG_M = 0.35
CONTACT_Z = 5.9                 # m over the road
CONTACT_SAG_M = 0.10
PAIR_M = 0.30                   # m from the lane's axis to each of its two wires (0.6 m apart, + and - pole)
LANE_W = 3.3
REACH_M = SPAN_M + 20.0         # m round the tile the roads are read (a span that starts in the tile ends outside it)
SEG_M = 6.0                     # m: a wire's segments
DECK_SHIFT_M = (5.0, -5.0, 10.0, -10.0, 15.0, -15.0)    # m along its road a station moves so its poles clear a bridge
                                # over it (the first that does; none: no poles there, the span runs on to the next pair)
STEEL_R = 0.012                 # (furniture.WIRE_R: the dark power-line material)

_LOCK = threading.Lock()
_STATE = None


def _on():
    return os.environ.get(ENV, "").strip().lower() != "off"


def path():
    env = os.environ.get(ENV, "").strip()
    if env and env.lower() != "off":
        return env
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))        # BeamNG.Earth/
    for base in (os.path.dirname(here), here):
        cand = os.path.join(base, *_REL)
        if os.path.isfile(cand):
            return cand
    return os.path.join(os.path.dirname(here), *_REL)


def key():
    """A hash of the network file (revisit.code_key), '' without it."""
    if not _on():
        return ""
    try:
        with open(path(), "rb") as fh:
            return hashlib.sha1(fh.read()).hexdigest()[:16]
    except OSError:
        return ""


def _load():
    """(lat, lon, heading deg) arrays; empty without the file."""
    global _STATE
    with _LOCK:
        p = path() if _on() else ""
        stamp = None
        if p:
            try:
                stamp = os.path.getmtime(p)
            except OSError:
                stamp = None
        if _STATE is not None and _STATE[0] == (p, stamp):
            return _STATE[1]
        pts = []
        if stamp is not None:
            try:
                with open(p, encoding="utf-8") as fh:
                    pts = [q for q in (json.load(fh).get("points") or ()) if len(q) >= 3]
                log.info("vilnius trolley: %d route points from %s", len(pts), p)
            except Exception as ex:
                log.warning("vilnius trolley: %s unreadable (%s: %s)", p, type(ex).__name__, ex)
                pts = []
        a = np.asarray(pts, np.float64).reshape(-1, 3)
        data = (a[:, 0].copy(), a[:, 1].copy(), a[:, 2].copy())
        _STATE = ((p, stamp), data)
        return data


class _Grid:
    """Route points (x, y, unit heading) in frame metres, bucketed by CELL_M for the near test."""
    CELL_M = 10.0

    def __init__(self, x, y, hx, hy):
        self.x, self.y, self.hx, self.hy = x, y, hx, hy
        self.cells = {}
        for k, (a, b) in enumerate(zip((x // self.CELL_M).astype(np.int64).tolist(),
                                       (y // self.CELL_M).astype(np.int64).tolist())):
            self.cells.setdefault((a, b), []).append(k)

    def matches(self, px, py, tx, ty, r):
        """Is a route point within r of (px, py) heading along (tx, ty) (either way)?"""
        c = self.CELL_M
        n = int(math.ceil(r / c))
        cx, cy = int(px // c), int(py // c)
        r2 = r * r
        for gx in range(cx - n, cx + n + 1):
            for gy in range(cy - n, cy + n + 1):
                for k in self.cells.get((gx, gy), ()):
                    dx, dy = self.x[k] - px, self.y[k] - py
                    if dx * dx + dy * dy <= r2 and abs(self.hx[k] * tx + self.hy[k] * ty) >= MATCH_COS:
                        return True
        return False


def _route_grid(frame, box):
    lat, lon, hd = _load()
    if not len(lat):
        return None
    x0, y0, x1, y1 = box
    m = REACH_M + MATCH_M + 10.0
    la_c, lo_c, _ = frame.enu_to_geodetic(np.array([x0 - m, x1 + m, x0 - m, x1 + m], np.float64),
                                          np.array([y0 - m, y0 - m, y1 + m, y1 + m], np.float64), np.zeros(4))
    sel = np.flatnonzero((lat >= np.min(la_c)) & (lat <= np.max(la_c)) & (lon >= np.min(lo_c)) & (lon <= np.max(lo_c)))
    if not len(sel):
        return None
    e, n, _ = frame.geodetic_to_enu(lat[sel], lon[sel], np.zeros(len(sel)))
    rad = [dmath.radians(float(h)) for h in hd[sel].tolist()]
    hx = np.array([dmath.sin(a) for a in rad], np.float64)      # (heading: 0 north, clockwise; frame x east, y north)
    hy = np.array([dmath.cos(a) for a in rad], np.float64)
    return _Grid(np.asarray(e, np.float64), np.asarray(n, np.float64), hx, hy)


def _resample(line, step):
    """(s, points (k, 2), unit tangents (k, 2), total length) at multiples of step along a polyline."""
    line = np.asarray(line, np.float64)[:, :2]
    seg = np.diff(line, axis=0)
    ln = np.array([math.hypot(float(a), float(b)) for a, b in seg], np.float64)
    keep = ln > 1e-6
    if not keep.any():
        return np.zeros(0), np.zeros((0, 2)), np.zeros((0, 2)), 0.0
    cum = np.concatenate([[0.0], np.cumsum(ln)])
    total = float(cum[-1])
    s = np.arange(0.0, total + 1e-9, step)
    j = np.clip(np.searchsorted(cum, s, side="right") - 1, 0, len(seg) - 1)
    # (a zero-length segment's tangent: the next real one's)
    real = np.flatnonzero(keep)
    j = real[np.clip(np.searchsorted(real, j), 0, len(real) - 1)]
    t = (s - cum[j]) / ln[j]
    pts = line[j] + seg[j] * np.clip(t, 0.0, 1.0)[:, None]
    tan = seg[j] / ln[j][:, None]
    return s, pts, tan, total


def _off_ground(ranges, frac):
    for a, b, kind in ranges or ():
        if kind in ("bridge", "tunnel") and a - 1e-9 <= frac <= b + 1e-9:
            return True
    return False


def _sagged(a, b, sag):
    """Points of a wire from a to b (3D) hanging sag at its middle."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    span = math.hypot(float(b[0] - a[0]), float(b[1] - a[1]))
    k = max(2, int(math.ceil(span / SEG_M)))
    t = np.linspace(0.0, 1.0, k + 1)
    p = a[None] + (b - a)[None] * t[:, None]
    p[:, 2] -= 4.0 * sag * t * (1.0 - t)
    return p


def stations(line, ranges, grid, half_w):
    """Runs of pole stations along one road line: [[(point (2,), unit tangent (2,), pole), ...], ...]. pole False: a
    run's end past its last pole pair (the contact wires go on to where the wired stretch ends, e.g. into a junction,
    without a pole there)."""
    s, pts, tan, total = _resample(line, SAMPLE_M)
    if total < SPAN_M:
        return []
    r = half_w + MATCH_M
    wired = [(not _off_ground(ranges, float(si) / total))
             and grid.matches(float(p[0]), float(p[1]), float(t[0]), float(t[1]), r)
             for si, p, t in zip(s.tolist(), pts, tan)]
    every = int(round(SPAN_M / SAMPLE_M))
    runs, cur = [], []
    for k in range(0, len(s), every):
        # (a station stands where the samples round it are wired: one lone miss between two stations does not cut it)
        lo, hi = max(0, k - every // 2), min(len(s), k + every // 2 + 1)
        if wired[k] or sum(wired[lo:hi]) * 2 > (hi - lo):
            cur.append(k)
        elif cur:
            runs.append(cur)
            cur = []
    if cur:
        runs.append(cur)
    out = []
    for run in runs:
        if len(run) < MIN_STATIONS:
            continue
        items = [(pts[k].copy(), tan[k].copy(), True) for k in run]
        a = run[0]
        while a - 1 >= 0 and wired[a - 1] and a - 1 > run[0] - every:
            a -= 1
        b = run[-1]
        while b + 1 < len(s) and wired[b + 1] and b + 1 < run[-1] + every:
            b += 1
        if run[0] - a >= END_MIN_SAMPLES:
            items.insert(0, (pts[a].copy(), tan[a].copy(), False))
        if b - run[-1] >= END_MIN_SAMPLES:
            items.append((pts[b].copy(), tan[b].copy(), False))
        out.append(items)
    return out


def lane_offsets(sp, half_w):
    """Offsets (m, + to the right of the geometry's direction) of the wired lanes' axes."""
    off = max(half_w - LANE_W / 2.0, half_w / 2.0)
    if getattr(sp, "oneway", False):
        d = getattr(sp, "dir", 1) or 1
        return [off if d > 0 else -off]
    return [off, -off]


def _segments(near_roads):
    """(a (m, 2), b (m, 2), half width (m,)) of every drawn carriageway's centreline segments."""
    A, B, H = [], [], []
    for _fid, sp, pts, *_ in near_roads or ():
        if sp is None:
            continue
        xy = np.asarray(pts, np.float64)[:, :2]
        if len(xy) < 2:
            continue
        A.append(xy[:-1])
        B.append(xy[1:])
        H.append(np.full(len(xy) - 1, float(sp.width) / 2.0))
    if not A:
        return np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0)
    return np.concatenate(A), np.concatenate(B), np.concatenate(H)


def _clearance(px, py, segs):
    """m from (px, py) to the nearest drawn carriageway's edge (negative: on it); inf with none near."""
    a, b, h = segs
    if not len(h):
        return math.inf
    d = b - a
    ap = np.array([px, py]) - a
    dd = d[:, 0] * d[:, 0] + d[:, 1] * d[:, 1]
    t = np.clip(np.where(dd > 1e-12, (ap[:, 0] * d[:, 0] + ap[:, 1] * d[:, 1]) / np.where(dd > 1e-12, dd, 1.0), 0.0),
                0.0, 1.0)
    ex, ey = ap[:, 0] - t * d[:, 0], ap[:, 1] - t * d[:, 1]
    return float(np.min(np.sqrt(ex * ex + ey * ey) - h))


def _near(segs, x, y, r):
    a, b, h = segs
    if not len(h):
        return segs
    m = ((np.minimum(a[:, 0], b[:, 0]) <= x + r) & (np.maximum(a[:, 0], b[:, 0]) >= x - r)
         & (np.minimum(a[:, 1], b[:, 1]) <= y + r) & (np.maximum(a[:, 1], b[:, 1]) >= y - r))
    return a[m], b[m], h[m]


def pole_spot(p, n, half_w, segs, side, mask=None):
    """The first spot along side * n from the road's axis p, at least POLE_OUT_M past this carriageway's edge, that is
    POLE_CLEAR_M clear of every drawn carriageway (a median wide enough, else past the other carriageway's far edge),
    within POLE_SEARCH_M; None: no room (no pole there)."""
    local = _near(segs, float(p[0]), float(p[1]), half_w + POLE_SEARCH_M + 40.0)
    d = half_w + POLE_OUT_M
    while d <= half_w + POLE_SEARCH_M:
        x, y = float(p[0] + side * n[0] * d), float(p[1] + side * n[1] * d)
        if _clearance(x, y, local) >= POLE_CLEAR_M:
            if mask is not None and (mask.contains(x, y, margin_m=0.40) or mask.is_in_junction(x, y, margin_m=0.40)
                                     or mask.on_bridge_deck(x, y, margin_m=0.40)):
                d += POLE_STEP_M
                continue
            return x, y
        d += POLE_STEP_M
    return None


def _along(line, p, d):
    """(point, unit tangent) d m along the line from its point nearest p; None past its ends."""
    seg = np.diff(line, axis=0)
    ln = np.sqrt(seg[:, 0] * seg[:, 0] + seg[:, 1] * seg[:, 1])
    ap = np.asarray(p, np.float64)[None] - line[:-1]
    t = np.clip((ap[:, 0] * seg[:, 0] + ap[:, 1] * seg[:, 1]) / np.maximum(ln * ln, 1e-12), 0.0, 1.0)
    q = ap - t[:, None] * seg
    k = int(np.argmin(q[:, 0] * q[:, 0] + q[:, 1] * q[:, 1]))
    cum = np.concatenate([[0.0], np.cumsum(ln)])
    s = float(cum[k] + t[k] * ln[k]) + d
    if not 0.0 <= s <= float(cum[-1]):
        return None
    j = min(max(int(np.searchsorted(cum, s, side="right")) - 1, 0), len(seg) - 1)
    while j > 0 and ln[j] <= 1e-6:
        j -= 1
    if ln[j] <= 1e-6:
        return None
    return line[j] + seg[j] * ((s - float(cum[j])) / float(ln[j])), seg[j] / ln[j]


def _heights(frame, elev, xy):
    """The ground (frame z) at points (n, 2)."""
    xy = np.asarray(xy, np.float64).reshape(-1, 2)
    la, lo, _ = frame.enu_to_geodetic(xy[:, 0], xy[:, 1], np.zeros(len(xy)))
    return np.asarray(frame.geodetic_to_enu(la, lo, np.asarray(elev(la, lo), np.float64))[2], np.float64)


def _hits_deck(frame, elev, mask, poles, lit):
    """Does one of a station's poles, or the lamp on its arm, go through a bridge deck?"""
    import furniture
    near = [q for q in poles if mask.deck_conflict(q[0][0], q[0][1], -1e9, 1e9, pad=3.5) is not None]
    if not near:
        return False
    for ((x, y), toward, double), z in zip(near, _heights(frame, elev, [q[0] for q in near])):
        z = float(z)
        yaw = furniture._yaw(float(toward[0]) - x, float(toward[1]) - y)
        row = [pole_group(lit, double), x, y, z, yaw, 1.0, POLE_H, 0.0]
        if mask.deck_conflict(x, y, z, z + POLE_H) is not None or any(
                mask.deck_conflict(q[1], q[2], q[3] - 0.1, q[3] + 0.3) is not None for q in lamp_rows(row)):
            return True
    return False


def tile(frame, tx, ty, md, elev, props, wires, near_roads=None, decks=()):
    """Append the tile's trolleybus poles (Forest rows) to props and its wires to wires. near_roads: the drawn ground
    carriageways round the tile (roads.build_tile roads_out: (fid, spec, centreline (k, 3), lon); the lane placement's
    shifted centrelines and the widths the road is drawn with; no bridge decks, so nothing is hung on a bridge). decks:
    the bridge parts near (roads.BridgeProfiles.parts): no pole goes through one (DECK_SHIFT_M).
    Returns the poles added."""
    if props is None or wires is None or not near_roads or not _on():
        return 0
    import furniture
    import roads
    box = roads.tile_bbox(tx, ty)
    grid = _route_grid(frame, box)
    if grid is None:
        return 0
    x0, y0, x1, y1 = box
    segs = _segments(near_roads)
    work, lines = [], []        # (feature id, spec, half width, run), its road's line
    for fid, sp, pts, *_ in near_roads:
        if sp is None or sp.cls not in ROAD_CLASSES or getattr(sp, "link", False):
            continue
        line = np.asarray(pts, np.float64)[:, :2]
        if len(line) < 2:
            continue
        lx0, ly0 = np.min(line, axis=0)
        lx1, ly1 = np.max(line, axis=0)
        if lx1 < x0 - REACH_M or lx0 > x1 + REACH_M or ly1 < y0 - REACH_M or ly0 > y1 + REACH_M:
            continue
        half_w = max(1.5, float(sp.width) / 2.0)
        for run in stations(line, (), grid, half_w):
            work.append((str(fid), sp, half_w, run))
            lines.append(line)
    if not work:
        return 0
    import carriagewaymask
    mask = carriagewaymask.CarriagewayMask.from_roads(near_roads, margin_m=0.40, decks=decks or (), painted_gaps=True)

    def planned(p, t, pole, sp, hw):
        """A station's plan with every pole CarriagewayMask-clear (0.40 m margin, junctions, painted strips), or empty."""
        poles_s, spans_s = station_plan(p, t, pole, sp, hw, segs, mask)
        new_poles = []
        for (px, py), toward, double in poles_s:
            status, rx, ry = mask.relocate_to_curb(px, py, margin_m=0.40, target_offset_m=0.55, max_shift_m=3.5)
            if status == "dropped" or rx is None or ry is None:
                return [], []
            new_poles.append(((rx, ry), toward, double))
        return (new_poles, spans_s) if new_poles else ([], [])
    plans = [[planned(p, t, pole, sp, hw) for p, t, pole in run] for _fid, sp, hw, run in work]
    if mask.decks:                      # (a bridge over the street: its poles stand before or after it, 2026-12-23)
        for (_fid, sp, hw, run), plan, line in zip(work, plans, lines):
            lit = _lit(sp)
            for k, (poles_s, _spans) in enumerate(plan):
                if not poles_s or not _hits_deck(frame, elev, mask, poles_s, lit):
                    continue
                plan[k] = ([], [])
                for d in DECK_SHIFT_M:
                    at = _along(line, run[k][0], d)
                    got = planned(at[0], at[1], True, sp, hw) if at is not None else ([], [])
                    if got[0] and len(got[0]) >= len(poles_s) and not _hits_deck(frame, elev, mask, got[0], lit):
                        run[k], plan[k] = (at[0], at[1], True), got
                        break
    xy = []
    for (_fid, _sp, _hw, run), plan in zip(work, plans):
        for (p, _t, _pole), (poles, _spans) in zip(run, plan):
            xy += [(float(x), float(y)) for (x, y), *_ in poles] + [(float(p[0]), float(p[1]))]
    xy = np.asarray(xy, np.float64).reshape(-1, 2)
    la, lo, _ = frame.enu_to_geodetic(xy[:, 0], xy[:, 1], np.zeros(len(xy)))
    _, _, z = frame.geodetic_to_enu(la, lo, np.asarray(elev(la, lo), np.float64))
    z = np.asarray(z, np.float64)
    taken = [(float(r[1]), float(r[2])) for r in props if r and isinstance(r[0], str) and r[0] in POLE_GROUPS]
    anchors = []                # every trolleybus pole near the tile (this tile's or not): lamps and poles merge into them
    ours = []                   # the wires added here (the merge never culls them)
    added, q = 0, 0

    def free(x, y):
        return all((x - a) * (x - a) + (y - b) * (y - b) >= POLE_GAP_M * POLE_GAP_M for a, b in taken)

    for (fid, sp, hw, run), plan in zip(work, plans):
        offs = lane_offsets(sp, hw)
        lit = _lit(sp)
        prev = None
        for si, ((p, t, pole), (poles, spans)) in enumerate(zip(run, plan)):
            n = np.array([t[1], -t[0]])
            pz = [float(v) for v in z[q:q + len(poles)]]
            zc = float(z[q + len(poles)])
            q += len(poles) + 1
            rows_here = []
            for k, ((px, py), toward, double) in enumerate(poles):
                anchors.append((px, py))
                dx, dy = float(toward[0]) - px, float(toward[1]) - py
                yaw = furniture._yaw(dx, dy)            # (the post's local +x toward the road's axis: the arm's side)
                row = [pole_group(lit, double), round(px, 2), round(py, 2), round(pz[k], 2), round(yaw, 1), 1.0,
                       POLE_H, round(furniture._h01(f"{fid}:{si}:{k}", "trolley") * 0.3, 4)]
                rows_here.append(row)
                if furniture._owns(box, px, py) and free(px, py):
                    props.append(row)
                    props.extend(lamp_rows(row))
                    taken.append((px, py))
                    added += 1
            if furniture._owns(box, float(p[0]), float(p[1])):
                for i, j, lane_offs in spans:
                    (ax_, ay_), _, _ = poles[i]
                    (bx_, by_), _, _ = poles[j]
                    a = (ax_, ay_, pz[i] + SPAN_Z)
                    b = (bx_, by_, pz[j] + SPAN_Z)
                    lines_here = [(_sagged(a, b, SPAN_SAG_M), STEEL_R)]
                    lines_here += droppers(p, n, a, b, zc, lane_offs)
                    w = furniture.with_ends(lines_here, rows_here[i], rows_here[j])
                    ours.extend(w)
                    wires.extend(w)
            _contact_span(box, prev, p, n, zc, offs, wires)
            prev = (p, n, zc)
    merge_lamps(props, wires, anchors, ours)
    return added


def _lit(sp):
    """Do this street's trolleybus poles carry its street lights (a lit main street in town)?"""
    return getattr(sp, "cls", None) in LAMP_CLASSES and bool(getattr(sp, "urban", True))


def pole_group(lit, double=False):
    """The Forest group of a trolleybus pole."""
    if not LT_POLES:
        return POLE_GROUP
    if not lit:
        return LT_POLE
    return LT_POLE_LAMP2 if double else LT_POLE_LAMP


def lamp_rows(row):
    """The lens and glow rows under a pole's luminaires (furniture.lamp_lenses; none for an unlit pole)."""
    import furniture
    return furniture.lamp_lenses([row]) if row[0] in (LT_POLE_LAMP, LT_POLE_LAMP2) else []


def _lead(t, d):
    """Is the carriageway travelling along t * d the one of its pair that hangs the street? The one heading east (or
    due north): its partner heads the other way, so exactly one of the two is."""
    tx, ty = float(t[0]) * d, float(t[1]) * d
    return tx > 1e-3 or (abs(tx) <= 1e-3 and ty > 0.0)


def pair_at(p, t, sp, half_w, segs):
    """(lead, inner side, centre distance) when this station is on one carriageway of a divided road whose other
    carriageway runs alongside within MEDIAN_MAX_M (spec.median, checked against the drawn carriageways), else None.
    inner: the side (+1 = the geometry's right, n) toward the other carriageway: the drivers' left (right-hand traffic)."""
    d = int(getattr(sp, "dir", 0) or 0)
    med = float(getattr(sp, "median", 0.0) or 0.0)
    if not getattr(sp, "oneway", False) or d == 0 or med <= 0.0 or med - 2.0 * half_w > MEDIAN_MAX_M:
        return None
    n = np.array([t[1], -t[0]])
    inner = -float(d)
    cx, cy = float(p[0] + inner * n[0] * med), float(p[1] + inner * n[1] * med)
    local = _near(segs, cx, cy, half_w + 40.0)
    if _clearance(cx, cy, local) >= 0.0:        # (nothing drawn there: no partner)
        return None
    return _lead(t, d), inner, med


def station_plan(p, t, pole, sp, half_w, segs, mask=None):
    """One station's poles [((x, y), toward (x, y): the road axis the arm faces, double arm)] and spans [(i, j, lane
    offsets (m along n from p) whose contact wires hang from it)]. A two-way road: a pole on each kerb. A divided
    road's lead carriageway: both outer kerbs and one span over both (longer than SPAN_MAX_M: a shared median pole
    and two spans); its partner: nothing (its contact wires still run). No room: no pole there. mask: a CarriagewayMask
    whose painted strips between carriageways are no place for a pole (a kerbed median is)."""
    if not pole:
        return [], []
    n = np.array([t[1], -t[0]])
    offs = lane_offsets(sp, half_w)
    pair = pair_at(p, t, sp, half_w, segs)
    if pair is None:
        r = pole_spot(p, n, half_w, segs, 1.0, mask)
        l = pole_spot(p, n, half_w, segs, -1.0, mask)
        poles = [(s_, (float(p[0]), float(p[1])), False) for s_ in (r, l) if s_ is not None]
        return poles, ([(0, 1, offs)] if len(poles) == 2 else [])
    lead, inner, med = pair
    if not lead:
        return [], []
    a = pole_spot(p, n, half_w, segs, -inner, mask)
    b = pole_spot(p, n, med + half_w, segs, inner, mask)       # (past the partner's outer edge; same width assumed)
    cb = (float(p[0] + inner * n[0] * med), float(p[1] + inner * n[1] * med))
    off_b = inner * (med + max(half_w - LANE_W / 2.0, half_w / 2.0))    # (the partner's right-hand lane)
    pa = (float(p[0]), float(p[1]))
    if a is not None and b is not None and math.hypot(a[0] - b[0], a[1] - b[1]) <= SPAN_MAX_M:
        return [(a, pa, False), (b, cb, False)], [(0, 1, list(offs) + [off_b])]
    mx, my = float(p[0] + inner * n[0] * med / 2.0), float(p[1] + inner * n[1] * med / 2.0)
    if _clearance(mx, my, _near(segs, mx, my, med + 40.0)) < MEDIAN_POLE_CLEAR_M:
        return [], []           # (a long span and no room in the median: no pole pair here)
    poles, spans = [((mx, my), pa, True)], []
    if a is not None:
        poles.append((a, pa, False))
        spans.append((len(poles) - 1, 0, list(offs)))
    if b is not None:
        poles.append((b, cb, False))
        spans.append((0, len(poles) - 1, [off_b]))
    return poles, spans


def droppers(p, n, a, b, zc, lane_offs):
    """The bronze hangers from the span a -> b (3D, sagged SPAN_SAG_M) down to the contact wires at lane_offs."""
    out = []
    ta = (a[0] - float(p[0])) * float(n[0]) + (a[1] - float(p[1])) * float(n[1])
    tb = (b[0] - float(p[0])) * float(n[0]) + (b[1] - float(p[1])) * float(n[1])
    if abs(ta - tb) < 1e-6:
        return out
    for off in lane_offs:
        for dd in (-PAIR_M, PAIR_M):
            o = off + dd
            tt = (ta - o) / (ta - tb)
            if not 0.0 <= tt <= 1.0:
                continue
            cx, cy = float(p[0] + n[0] * o), float(p[1] + n[1] * o)
            zs = a[2] + (b[2] - a[2]) * tt - 4.0 * SPAN_SAG_M * tt * (1.0 - tt)
            zw = zc + CONTACT_Z
            if zs - zw > 0.05:
                out.append((np.array([[cx, cy, zs], [cx, cy, zw]], np.float64), _dropper_r()))
    return out


def _mergeable(group):
    g = str(group)
    return g in MERGE_GROUPS or g.startswith(MERGE_PREFIXES)


def _cull(props, wires, drop, ours):
    """Drop props rows where drop (bool per row) with their assemblies (arms, lenses) and the wires on them; the
    trolleybus wires (ours) are never culled."""
    import racedig
    mask = np.asarray(drop, bool)
    if not mask.any():
        return 0
    import furniture
    keep_ids = {id(w) for w in ours}
    for w in wires:             # (any span hung from a trolleybus pole, this tile's or an earlier call's)
        ends = furniture.wire_ends(w)
        if ends and any(e is not None and len(e) and e[0] in POLE_GROUPS for e in ends):
            keep_ids.add(id(w))
    mine = [w for w in wires if id(w) in keep_ids]
    other = [w for w in wires if id(w) not in keep_ids]
    # (racedig calls hits with the props' points, then with the wires' ends and their supports' points: judged by
    # position, a point at a dropped row's spot is hit; the first version returned the props' mask for every call and
    # broke on the wires: "operands could not be broadcast", 2026-12-11)
    spots = {(round(float(r[1]), 2), round(float(r[2]), 2)) for r, bad in zip(props, mask) if bad}

    def hits(xy):
        xy = np.asarray(xy, np.float64).reshape(-1, 2)
        return np.array([(round(float(x), 2), round(float(y), 2)) in spots for x, y in xy], bool)
    n = racedig.clear_assemblies(props, other, hits)
    wires[:] = other + mine
    return n


def merge_lamps(props, wires, anchors, ours=()):
    """Guessed street lights and utility poles within MERGE_M of a trolleybus pole go (its arm lights the street).
    anchors: every trolleybus pole near the tile, also the neighbours' (so both tiles agree)."""
    if not props or not anchors:
        return 0
    A = np.asarray(anchors, np.float64).reshape(-1, 2)
    drop = []
    for r in props:
        hit = False
        if r and isinstance(r[0], str) and _mergeable(r[0]):
            d2 = (A[:, 0] - float(r[1])) ** 2 + (A[:, 1] - float(r[2])) ** 2
            hit = bool(np.min(d2) < MERGE_M * MERGE_M)
        drop.append(hit)
    return _cull(props, wires, drop, ours)


def thin_poles(props, wires, ours=()):
    """At least THIN_M between the guessed lamp posts and utility poles of the tile: kept in order (lamp posts before
    utility poles, then west to east), each one nearer than THIN_M to one kept goes."""
    idx = [k for k, r in enumerate(props) if r and isinstance(r[0], str) and _mergeable(r[0])
           and r[0] != "polelamp"]          # (a pole's arm goes with its pole)
    if len(idx) < 2:
        return 0
    rank = {"pole": 1, "pole_concrete_recessed": 1, "eu_wood_pole": 1, "fr_wood_pole": 1}
    order = sorted(idx, key=lambda k: (rank.get(props[k][0], 2 if str(props[k][0]).startswith("eu_pole_") else 0),
                                       round(float(props[k][1]), 1), round(float(props[k][2]), 1)))
    kept, drop = [], np.zeros(len(props), bool)
    for k in order:
        x, y = float(props[k][1]), float(props[k][2])
        if any((x - a) ** 2 + (y - b) ** 2 < THIN_M * THIN_M for a, b in kept):
            drop[k] = True
        else:
            kept.append((x, y))
    return _cull(props, wires, drop, ours)


def _contact_span(box, prev, p, n, zc, offs, wires):
    """The contact wires from the previous station prev (point, normal, road z) to this one, drawn by prev's tile."""
    import furniture
    if prev is None or not furniture._owns(box, float(prev[0][0]), float(prev[0][1])):
        return
    pp, pn, pzc = prev
    cons = []
    for off in offs:
        for d in (-PAIR_M, PAIR_M):
            o = off + d
            a = (float(pp[0] + pn[0] * o), float(pp[1] + pn[1] * o), pzc + CONTACT_Z)
            b = (float(p[0] + n[0] * o), float(p[1] + n[1] * o), zc + CONTACT_Z)
            cons.append((_sagged(a, b, CONTACT_SAG_M), _contact_r()))
    wires.extend(furniture.with_ends(cons, None, None))


def _contact_r():
    import catenary
    return catenary.CONTACT_R           # (copper: catenary.wire_material)


def _dropper_r():
    import catenary
    return catenary.DROPPER_R           # (bronze)
