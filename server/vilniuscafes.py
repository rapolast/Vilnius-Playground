"""Vilnius outdoor cafe terraces (2026-12-17): bistro table sets, market umbrellas and planter dividers in front of the
mapped cafes, restaurants, pubs, bars, beer gardens and ice-cream shops, as Forest rows of the street furniture kit
(tools/build_lt_props.py: bne_ltp_cafe_*; trees.lua CATALOG ltp_cafe_*). Called from vilniusprops.tile after the
Mapillary street props; only in Lithuania inside the city box.

Venues come from data/lithuania/city/vilnius_cafes.json (tools_vilnius_cafes.py: the Geofabrik extract on disk, no
Overpass). VILNIUS_CAFES=off turns the terraces off (not a BNE_ build switch); the file's hash is folded into
vilniusprops.key(), so a new file makes road tiles cold.

Rules (all deterministic: blake2b of the venue's OSM id):
  which venues   outdoor_seating=yes|terrace|sidewalk|garden, or leisure=outdoor_seating: always; =no: never;
                 untagged ones only in the heritage / central districts (Senamiestis, Užupis, Naujamiestis, centre),
                 UNTAGGED_SHARE of them; venues on an upper floor (level >= 1) never; a venue within VENUE_DEDUP_M of
                 one already taken is the same place.
  where          the nearest street-facing building wall within WALL_REACH_M (for a point inside a building, that
                 building's own street-facing wall); a row parallel to it, ROW_OFF_M out (before a modelled front:
                 FRONT_GAP_M off that one, vilniuswalls), 2-4 sets (2-3 untagged)
                 SET_SPACING apart, kept CORNER_M from the wall's ends.
  clearance      a set's centre >= KERB_MIN_M + 0.65 m + its own radius from every carriageway (the umbrella's canopy
                 >= KERB_MIN_M); on an ordinary street the wall-to-carriageway width must leave >= OPEN_STRIP_M open
                 beyond the row (pedestrian / living streets and squares with no carriageway near: any width); not in
                 a building; >= OBST_M from the tile's other props (poles, bins, trees, hydrants, meters), an umbrella
                 >= UMB_OBST_M (else the set goes without one).
  looks          all umbrellas of one venue share a canvas colour (cream / green / burgundy / charcoal); planter
                 dividers at the row's ends only on wide frontages in the heritage / central districts, PLANTER_SHARE of them.
Rows sit on the ground height at their XY like the rest of the kit (vilniusprops.rows_of).
"""
import hashlib
import json
import logging
import math
import os
import threading

import numpy as np

log = logging.getLogger("earthd.vilniuscafes")

ENV = "VILNIUS_CAFES"
VERSION = "cafes-v2"
_REL = ("data", "lithuania", "city", "vilnius_cafes.json")

SEAT_YES = {"yes", "terrace", "sidewalk", "garden", "veranda", "pedestrian_zone"}
UNTAGGED_SHARE = 0.65
VENUE_DEDUP_M = 8.0
WALL_REACH_M = 6.0
INSIDE_REACH_M = 40.0
CORNER_M = 0.6
ROW_OFF_M, ROW_OFF_UMB_M = 1.1, 1.3       # set centre out from the wall (an umbrella's 1.1 m canopy keeps 0.2 m off it)
SET_SPACING = (2.3, 2.7)
SET_R, UMB_R = 0.85, 1.10                 # footprint radius of a set (chairs), of its canopy
KERB_MIN_M = 0.55                         # (vilniusmly / vilniussigns' kerb minimum)
KERB_CLEAR_M = KERB_MIN_M + 0.65
OPEN_STRIP_M = 2.2
OBST_M, UMB_OBST_M = 1.4, 2.0
FRONT_GAP_M = 0.10                        # a set's / a canopy's edge off a modelled front (vilniuswalls)
FRONT_SHIFT_M = 1.6                       # how far a row moves out at most to stand clear of one
PLANTER_WIDTH_M = 7.0                     # wall-to-carriageway width for a planter divider
PLANTER_SHARE = 0.5                       # of the venues with room for them
PED_CLASSES = {"pedestrian", "pedestrian_street", "living_street", "footway", "path", "service"}
CANVAS = ("cream", "green", "burgundy", "charcoal")

# model: (height m, culling distance m), as vilniusprops.MODELS (props_manifest.json heights)
MODELS = {"cafe_set_open": (0.88, 180), "cafe_set_open2": (0.88, 180), "cafe_planter": (0.92, 160)}
for _c in CANVAS:
    MODELS[f"cafe_set_umbrella_{_c}"] = (2.53, 260)


def _on():
    return os.environ.get(ENV, "").strip().lower() != "off"


def path():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))        # BeamNG.Earth/
    for base in (os.path.dirname(here), here):
        cand = os.path.join(base, *_REL)
        if os.path.isfile(cand):
            return cand
    return os.path.join(os.path.dirname(here), *_REL)


def key():
    """vilniusprops.key() part: the version and the venues file."""
    if not _on():
        return ""
    try:
        with open(path(), "rb") as fh:
            return VERSION + hashlib.sha1(fh.read()).hexdigest()[:16]
    except OSError:
        return VERSION + "-novenues"


_LOCK = threading.Lock()
_STATE = None


def load():
    """{'v': [dict], 'lat': array, 'lon': array}; empty without a file."""
    global _STATE
    with _LOCK:
        p = path() if _on() else ""
        try:
            stamp = os.path.getmtime(p) if p else None
        except OSError:
            stamp = None
        if _STATE is not None and _STATE[0] == (p, stamp):
            return _STATE[1]
        data = {"v": [], "lat": np.zeros(0), "lon": np.zeros(0)}
        if stamp is not None:
            try:
                with open(p, encoding="utf-8") as fh:
                    vs = [v for v in json.load(fh).get("venues") or () if "la" in v and "lo" in v]
                data = {"v": vs, "lat": np.array([v["la"] for v in vs], np.float64),
                        "lon": np.array([v["lo"] for v in vs], np.float64)}
                log.info("vilnius cafes: %d venues from %s", len(vs), p)
            except Exception as ex:
                log.warning("vilnius cafes: %s unreadable (%s: %s)", p, type(ex).__name__, ex)
        _STATE = ((p, stamp), data)
        return data


def near(frame, la_c, lo_c, pad=0.0004):
    """[{k, id, x, y, t}] of the venues in the lat/lon corners' box (+pad), frame metres."""
    data = load()
    if not len(data["v"]):
        return []
    m = ((data["lat"] >= np.min(la_c) - pad) & (data["lat"] <= np.max(la_c) + pad)
         & (data["lon"] >= np.min(lo_c) - pad * 1.7) & (data["lon"] <= np.max(lo_c) + pad * 1.7))
    idx = np.flatnonzero(m)
    if not len(idx):
        return []
    e, n, _ = frame.geodetic_to_enu(data["lat"][idx], data["lon"][idx], np.zeros(len(idx)))
    out = []
    for k, x, y in zip(idx.tolist(), np.atleast_1d(e).tolist(), np.atleast_1d(n).tolist()):
        v = data["v"][k]
        out.append({"k": v["k"], "id": v["id"], "x": float(x), "y": float(y), "t": v.get("t") or {}})
    return out


# ------------------------------------------------------------------ geometry
def _level(tags):
    try:
        return float(str(tags.get("level", "0")).split(";")[0])
    except ValueError:
        return 0.0


def _frontage(vp, rings, roads, x, y):
    """(a (2,), t (2,), n (2,), length, s of the venue on the edge, kerb width or None, road class) of the street-facing
    wall the venue's terrace lines: within WALL_REACH_M, or for a point inside a building that building's own walls;
    None when there is none."""
    own = [r for r in rings if len(r) >= 3 and vp._inside([r], x, y)]
    best = None
    for r in rings:
        if len(r) < 3:
            continue
        reach = INSIDE_REACH_M if any(r is o for o in own) else WALL_REACH_M
        a = np.asarray(r[:, :2], np.float64)
        mn, mx = a.min(axis=0), a.max(axis=0)
        if x < mn[0] - reach or x > mx[0] + reach or y < mn[1] - reach or y > mx[1] + reach:
            continue
        b = np.roll(a, -1, axis=0)
        ab = b - a
        l2 = (ab ** 2).sum(1)
        t = np.clip((((x, y) - a) * ab).sum(1) / np.maximum(l2, 1e-9), 0, 1)
        c = a + t[:, None] * ab
        d = np.hypot(c[:, 0] - x, c[:, 1] - y)
        for k in np.flatnonzero((d <= reach) & (l2 >= 9.0)).tolist():
            ln = math.sqrt(float(l2[k]))
            tx, ty = float(ab[k, 0]) / ln, float(ab[k, 1]) / ln
            nx, ny = -ty, tx
            cx, cy = float(c[k, 0]), float(c[k, 1])
            if vp._inside([r], cx + nx * 0.3, cy + ny * 0.3):
                nx, ny = -nx, -ny
            px, py = cx + nx * 0.3, cy + ny * 0.3
            if vp._inside(rings, px, py) or vp._inside(rings, cx + nx * 4.0, cy + ny * 4.0):
                continue                            # (a party wall / a narrow gap between buildings)
            road = roads.nearest(px, py, 30.0)
            width, cls, facing = None, "", False
            if road is not None:
                e, rcx, rcy = road[0], road[1], road[2]
                ux, uy = rcx - px, rcy - py
                lu = math.hypot(ux, uy) or 1.0
                facing = (nx * ux + ny * uy) / lu > 0.35
                width, cls = e + 0.3, road[6]
            score = float(d[k]) + (0.25 * (width if width is not None else 30.0)) - (6.0 if facing else 0.0)
            if road is not None and not facing:
                score += 8.0                        # (a back / courtyard wall)
            if best is None or score < best[0]:
                s = float(t[k]) * ln
                best = (score, (np.array([float(a[k, 0]), float(a[k, 1])]), np.array([tx, ty]), np.array([nx, ny]),
                                ln, s, width if facing else None, cls))
    return None if best is None else best[1]


def _obstacles(rows):
    """[(x, y, tree)] of the tile's other props rows (poles, bins, trees, signs: all of them)."""
    out = []
    for r in rows:
        try:
            g = str(r[0])
            out.append((float(r[1]), float(r[2]), "tree" in g or g.startswith("t_")))
        except (TypeError, ValueError, IndexError):
            continue
    return out


def _nearest_obst(obst, x, y):
    """(nearest distance to anything, nearest distance to a tree)."""
    if not obst:
        return 1e9, 1e9
    a = np.asarray(obst, np.float64)
    d = np.hypot(a[:, 0] - x, a[:, 1] - y)
    trees = d[a[:, 2] > 0]
    return float(d.min()), float(trees.min()) if len(trees) else 1e9


def _spot_ok(vp, rings, mask, x, y, radius):
    """Not in a building (centre and 8 points on its radius) and >= the kerb clearance from every carriageway."""
    if vp._inside(rings, x, y):
        return "building"
    for i in range(8):
        a = math.pi * i / 4
        if vp._inside(rings, x + radius * math.cos(a), y + radius * math.sin(a)):
            return "building"
    if mask is not None:
        if mask.contains(x, y, margin_m=KERB_CLEAR_M + SET_R):
            return "kerb"
    return None


def place(venues, roads, rings, out, rows, dist_of, mask=None, stats=None, walls=None):
    """Add the terraces of the tile's venues to out (vilniusprops.Out); rows: the tile's props rows (obstacles).
    Returns the stats dict: venues_matched, venues_placed, sets, umbrellas, planters and the reasons for skips."""
    import vilniusprops as vp
    st = stats if stats is not None else {}
    bump = lambda k, n=1: st.__setitem__(k, st.get(k, 0) + n)
    obst = _obstacles(rows)
    taken = []
    order = sorted(venues, key=lambda v: (v["k"] == "seating", v["id"]))     # (a venue before a bare seating area)
    for v in order:
        x0, y0, fid, tags = v["x"], v["y"], v["id"], v["t"]
        if not out.owns(x0, y0):
            continue
        seat = str(tags.get("outdoor_seating", "")).lower()
        if seat == "no" or _level(tags) >= 1:
            continue
        if any((tx - x0) ** 2 + (ty - y0) ** 2 < VENUE_DEDUP_M ** 2 for tx, ty in taken):
            bump("same_place")
            continue
        dist = dist_of(x0, y0)
        tagged = v["k"] == "seating" or seat in SEAT_YES
        if not tagged and (dist == "soviet" or vp.h01(fid, "cafe") >= UNTAGGED_SHARE):
            continue
        bump("venues_matched")
        f = _frontage(vp, rings, roads, x0, y0)
        if f is None:
            bump("no_wall")
            continue
        a, t, n, ln, s0, width, cls = f
        ped = cls in PED_CLASSES or width is None or width > 25.0
        p_umb = 0.25 + 0.6 * vp.h01(fid, "umb")
        canvas = CANVAS[int(vp.h01(fid, "canvas") * len(CANVAS)) % len(CANVAS)]
        off = ROW_OFF_UMB_M if p_umb >= 0.35 else ROW_OFF_M
        if not ped and width < off + SET_R + OPEN_STRIP_M:
            bump("narrow_sidewalk")
            continue
        want = (2 + int(vp.h01(fid, "n") * 3)) if tagged else (2 + int(vp.h01(fid, "n") * 2))
        sp = SET_SPACING[0] + (SET_SPACING[1] - SET_SPACING[0]) * vp.h01(fid, "sp")
        usable = ln - 2 * CORNER_M - 2 * SET_R
        if usable < 0:
            bump("short_wall")
            continue
        want = max(1, min(want, 1 + int(usable // sp)))
        span = (want - 1) * sp
        lo, hi = CORNER_M + SET_R, ln - CORNER_M - SET_R
        start = min(max(s0 - span / 2.0, lo), max(lo, hi - span))
        front = lambda c: None if walls is None else walls.front(float(c[0]), float(c[1]), float(n[0]), float(n[1]), ahead=True)
        got = [d for d in (front(a + t * (start + i * sp) + n * off) for i in range(want)) if d is not None]
        if got:                                      # (the modelled front stands elsewhere than the outline)
            need = (UMB_R if off == ROW_OFF_UMB_M else SET_R) + FRONT_GAP_M
            off += min(max(need - min(got), 0.0), FRONT_SHIFT_M)
            bump("rows_to_front")
            if not ped and width < off + SET_R + OPEN_STRIP_M:
                bump("narrow_sidewalk")
                continue
        face = vp.front_yaw(vp.heading(float(n[0]), float(n[1])))
        placed = []
        for i in range(want):
            s = start + i * sp
            c = a + t * s + n * off
            x, y = float(c[0]), float(c[1])
            fd = front(c)
            if fd is not None and fd < SET_R:
                bump("set_front")
                continue
            why = _spot_ok(vp, rings, mask, x, y, SET_R)
            if why:
                bump("set_" + why)
                continue
            d_any, d_tree = _nearest_obst(obst + _cafe_rows(out), x, y)
            if d_any < OBST_M:
                bump("set_obstacle")
                continue
            umb = vp.h01(fid, "u", i) < p_umb
            if umb and ((fd is not None and fd < UMB_R) or min(d_any, d_tree) < UMB_OBST_M or (mask is not None and mask.contains(
                    x, y, margin_m=KERB_MIN_M + UMB_R)) or any(vp._inside(rings, x + UMB_R * math.cos(k * math.pi / 4),
                                                                         y + UMB_R * math.sin(k * math.pi / 4))
                                                               for k in range(8))):
                umb = False
                bump("umbrella_dropped")
            if umb:
                model = f"cafe_set_umbrella_{canvas}"
            else:
                model = "cafe_set_open" if vp.h01(fid, "o", i) < 0.6 else "cafe_set_open2"
            yaw = face + (vp.h01(fid, "yj", i) - 0.5) * 12.0
            if out.add(model, x, y, yaw, own=(x0, y0), free=True):
                placed.append((x, y))
                bump("sets")
                if umb:
                    bump("umbrellas")
        if not placed:
            continue
        taken.append((x0, y0))
        bump("venues_placed")
        wide = ped or width >= PLANTER_WIDTH_M
        if wide and dist != "soviet" and len(placed) >= 2 and vp.h01(fid, "planter") < PLANTER_SHARE:
            for s in (start - sp * 0.5, start + (want - 1) * sp + sp * 0.5):
                if s < CORNER_M + 0.2 or s > ln - CORNER_M - 0.2:
                    continue
                c = a + t * s + n * off
                x, y = float(c[0]), float(c[1])
                if vp._inside(rings, x, y) or (mask is not None and mask.contains(x, y, margin_m=KERB_CLEAR_M + 0.6)):
                    continue
                if _nearest_obst(obst, x, y)[0] < 1.0:
                    continue
                if out.add("cafe_planter", x, y, vp.front_yaw(vp.heading(float(t[0]), float(t[1]))), own=(x0, y0),
                           free=True):
                    bump("planters")
    dump = os.environ.get("VILNIUS_CAFES_STATS", "").strip()      # (test runs: one JSON line per tile, any process)
    if dump:
        try:
            with open(dump, "a", encoding="utf-8") as fh:
                fh.write(json.dumps({"box": [round(float(b), 1) for b in out.box], "stats": st,
                                     "models": [i[0] for i in out.items]}) + "\n")
        except OSError:
            pass
    return st



def _cafe_rows(out):
    """(x, y, 0) of every cafe row already in out (this venue's and the others'), for the sets' spacing."""
    return [(i[1], i[2], 0) for i in out.items if str(i[0]).startswith("cafe_")]
