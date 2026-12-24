"""Vilnius street props from Mapillary's point layer (Rapolas, 2026-12-16: "expand the Vilnius street-prop set with 4 new
prop families using the already-cached mly_map_feature_point tiles").

Data: data/lithuania/city/vilnius_mapillary_streetprops.npz, written offline from the cached tiles by
    venv\\Scripts\\python.exe BeamNG.Earth\\scripts\\fetch_vilnius_mapillary.py --streetprops --out-dir data\\lithuania\\city
(lat, lon, cls 1-based into classes, last_seen). VILNIUS_MLY_PROPS=off turns all of it off (not a BNE_ build switch:
the file's hash is in vilniusprops.key(), so the road tiles are made again when the file changes).

Two consumers, both only inside the Vilnius box (vilniusprops.LT_BOX), both deterministic:

  props(...)   vilniusprops.tile(): Forest rows of the kit's models (tools/build_lt_props.py)
                 hydrant      object--fire-hydrant   at the kerb (>= KERB_MIN_M outside the carriageway), outlet to the
                                                      road, 22 m dedup; the guessed stock hydrants within 22 m give way
                 judu_meter   object--parking-meter  at the kerb, its screen toward the sidewalk, 22 m dedup
                 lamp_banner* object--banner         on the nearest lamp / trolley pole within 2.5 m (its XY), out
                                                      toward the sidewalk; no pole within 2.5 m: none (nothing floats)
                 shop_sign_*  object--sign--store    on the nearest facade (building rings) within 2.5 m, square to it
  spots(...)   roads.build_tile() -> roadwear.mapped_spots(): flat quads in the tile's road mesh ("spot" layer, the
               stock manhole atlas bne_spot_manhole: no object, no collision, nothing for a low car to catch)
                 manhole      object--manhole        where it is, inside a carriageway (>= 0.55 m from its edge)
                 catch_basin  object--catch-basin    a grate 0.35 m inside the kerb edge, along the road
"""
import hashlib
import logging
import math
import os
import threading

import numpy as np

log = logging.getLogger("earthd.vilniusmly")

ENV = "VILNIUS_MLY_PROPS"
VERSION = "vmly-v1"
_REL = ("data", "lithuania", "city", "vilnius_mapillary_streetprops.npz")
LT_BOX = (54.57, 25.02, 54.83, 25.48)
HYDRANT, METER, BANNER, STORE_SIGN, MANHOLE, CATCH_BASIN = range(1, 7)
GRID_DEG = 0.01

KERB_MIN_M = 0.55             # a ground prop stands at least this far outside the carriageway edge (vilniussigns')
KERB_PAD_M = 0.65             # where a snapped hydrant / pay station goes: this far outside the edge
SNAP_REACH_M = 8.0            # a point this near a carriageway edge (or on it) is snapped to its kerb
HYDRANT_DEDUP_M = 22.0
METER_DEDUP_M = 22.0
POLE_REACH_M = 2.5
WALL_REACH_M = 2.5
SIGN_DEDUP_M = 9.0
SIGN_SHARE = {"heritage": 0.60, "central": 0.35, "soviet": 0.18}     # of the detected shop signs, the projecting ones
IRON_SHARE = {"heritage": 0.70, "central": 0.25, "soviet": 0.10}     # of those, wrought iron (else a lit box)
SIGN_OUT_M = 0.95             # a projecting sign's reach from the wall (its plate must not hang over a carriageway)
POLE_MIN_H = 6.0              # banners only on posts this tall (the 3.8-5.4 m banner)
POLE_GROUPS = {"streetlight", "eu_lamp_steel", "eu_lamp_concrete", "streetlight_straight_mast",
               "streetlight_double_arm", "lt_trolley_pole", "lt_trolley_pole_lamp", "lt_trolley_pole_lamp2"}
BANNERS = (("lamp_banner", 0.45), ("lamp_banner_city", 0.35), ("lamp_banner_event", 0.20))
STOCK_HYDRANT = "hydrant"     # furniture.G_HYDRANT

MANHOLE_IN_M = 0.55           # a manhole's centre at least this far inside the carriageway edge
GRATE_IN_M = 0.35             # a storm grate's centre this far inside the kerb edge
GRATE_REACH_IN, GRATE_REACH_OUT = 2.0, 2.5     # a catch basin this near the edge (inside / outside) is the kerb's
SPOT_DEDUP_M = 2.5


# ------------------------------------------------------------------ data
def _on():
    return os.environ.get(ENV, "").strip().lower() not in ("off", "0", "no", "false")


def path():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))        # BeamNG.Earth/
    for base in (os.path.dirname(here), here):
        cand = os.path.join(base, *_REL)
        if os.path.isfile(cand):
            return cand
    return ""


def key():
    """Part of vilniusprops.key() (revisit.code_key): the module's version and the file's hash, '' when off."""
    if not _on():
        return ""
    p = path()
    if not p:
        return VERSION + "-nodata"
    try:
        with open(p, "rb") as fh:
            return VERSION + hashlib.sha1(fh.read()).hexdigest()[:16]
    except OSError:
        return VERSION + "-nodata"


_LOCK = threading.Lock()
_STATE = None


def load():
    """{'lat', 'lon', 'cls', 'last_seen', 'id', 'buckets': {(i, j): idx array}}; empty without the file."""
    global _STATE
    with _LOCK:
        p = path() if _on() else ""
        stamp = os.path.getmtime(p) if p else None
        if _STATE is not None and _STATE[0] == (p, stamp):
            return _STATE[1]
        d = {"lat": np.zeros(0), "lon": np.zeros(0), "cls": np.zeros(0, np.uint8), "last_seen": np.zeros(0, np.int64),
             "id": np.zeros(0, np.int64), "buckets": {}}
        if p:
            try:
                z = np.load(p)
                lat, lon = z["lat"].astype(np.float64), z["lon"].astype(np.float64)
                m = (lat >= LT_BOX[0]) & (lat <= LT_BOX[2]) & (lon >= LT_BOX[1]) & (lon <= LT_BOX[3])
                d.update(lat=lat[m], lon=lon[m], cls=z["cls"][m].astype(np.uint8), last_seen=z["last_seen"][m],
                         id=z["id"][m])
                bi = np.floor(d["lat"] / GRID_DEG).astype(np.int64)
                bj = np.floor(d["lon"] / GRID_DEG).astype(np.int64)
                order = np.lexsort((bj, bi))
                keys = np.stack([bi[order], bj[order]], 1)
                if len(order):
                    cut = np.flatnonzero(np.any(np.diff(keys, axis=0) != 0, axis=1)) + 1
                    for grp in np.split(order, cut):
                        d["buckets"][(int(bi[grp[0]]), int(bj[grp[0]]))] = grp
                log.info("vilnius mapillary street props: %d points in the city box from %s", len(d["lat"]), p)
            except Exception as ex:
                log.warning("vilnius mapillary street props: %s unreadable (%s: %s)", p, type(ex).__name__, ex)
        _STATE = ((p, stamp), d)
        return d


def near(frame, box, pad_m=30.0, classes=None):
    """{cls: [(x, y, id, last_seen)]} of the points within pad_m of the tile box (frame metres); {} outside Vilnius."""
    if not _on():
        return {}
    x0, y0, x1, y1 = box[0] - pad_m, box[1] - pad_m, box[2] + pad_m, box[3] + pad_m
    la, lo, _ = frame.enu_to_geodetic(np.array([x0, x1, x0, x1], np.float64), np.array([y0, y0, y1, y1], np.float64),
                                      np.zeros(4))
    la0, la1, lo0, lo1 = float(np.min(la)), float(np.max(la)), float(np.min(lo)), float(np.max(lo))
    if la1 < LT_BOX[0] or la0 > LT_BOX[2] or lo1 < LT_BOX[1] or lo0 > LT_BOX[3]:
        return {}
    d = load()
    if not len(d["lat"]):
        return {}
    idx = [d["buckets"][(i, j)]
           for i in range(int(math.floor(la0 / GRID_DEG)), int(math.floor(la1 / GRID_DEG)) + 1)
           for j in range(int(math.floor(lo0 / GRID_DEG)), int(math.floor(lo1 / GRID_DEG)) + 1)
           if (i, j) in d["buckets"]]
    if not idx:
        return {}
    idx = np.concatenate(idx)
    idx = idx[(d["lat"][idx] >= la0) & (d["lat"][idx] <= la1) & (d["lon"][idx] >= lo0) & (d["lon"][idx] <= lo1)]
    if classes is not None:
        idx = idx[np.isin(d["cls"][idx], list(classes))]
    if not len(idx):
        return {}
    e, n, _ = frame.geodetic_to_enu(d["lat"][idx], d["lon"][idx], np.zeros(len(idx)))
    out = {}
    for k, x, y in zip(idx.tolist(), np.asarray(e, np.float64).tolist(), np.asarray(n, np.float64).tolist()):
        out.setdefault(int(d["cls"][k]), []).append((x, y, int(d["id"][k]), int(d["last_seen"][k])))
    return out


def dedup(pts, radius):
    """The points with none kept within radius, the most recently seen first (Mapillary maps the same hydrant from
    several sequences); ties by id. Deterministic."""
    keep, grid = [], {}
    r2 = radius * radius
    for p in sorted(pts, key=lambda q: (-q[3], q[2])):
        gx, gy = int(math.floor(p[0] / radius)), int(math.floor(p[1] / radius))
        hit = False
        for i in (gx - 1, gx, gx + 1):
            for j in (gy - 1, gy, gy + 1):
                for q in grid.get((i, j), ()):
                    if (q[0] - p[0]) ** 2 + (q[1] - p[1]) ** 2 < r2:
                        hit = True
                        break
                if hit:
                    break
            if hit:
                break
        if not hit:
            keep.append(p)
            grid.setdefault((gx, gy), []).append(p)
    return keep


# ------------------------------------------------------------------ the Forest props (vilniusprops.tile)
def _kerb(vp, roads, x, y):
    """(x, y, ux, uy) of a ground prop: within SNAP_REACH_M of a carriageway edge (or on it) moved to KERB_PAD_M outside
    it, else where it is; (ux, uy) away from the nearest road (None, None without one in 60 m)."""
    n = roads.nearest(x, y, 60.0)
    if n is None:
        return x, y, None, None
    e, cx, cy, tx, ty, half, cls, side = n
    if e < SNAP_REACH_M:
        es = vp.edge_spot(roads, x, y, KERB_PAD_M, reach=60.0)
        if es is not None:
            return es[0], es[1], es[2][0], es[2][1]
    ux, uy = -ty * side, tx * side
    return x, y, ux, uy


def _facade(rings, x, y, reach):
    """(wall x, wall y, outward ux, uy) of the nearest building edge within reach, its normal (not the point's
    direction: a sign near a corner stands square to one wall), or None."""
    best = None
    for r in rings:
        if len(r) < 3:
            continue
        mn, mx = r.min(axis=0), r.max(axis=0)
        if x < mn[0] - reach or x > mx[0] + reach or y < mn[1] - reach or y > mx[1] + reach:
            continue
        a = np.asarray(r[:, :2], np.float64)
        b = np.roll(a, -1, axis=0)
        ab = b - a
        l2 = np.maximum((ab ** 2).sum(1), 1e-9)
        t = np.clip((((x, y) - a) * ab).sum(1) / l2, 0, 1)
        c = a + t[:, None] * ab
        d = np.hypot(c[:, 0] - x, c[:, 1] - y)
        d = np.where(l2 < 1.0, 1e9, d)              # (edges under 1 m: a ring's kinks, no facade to hang a sign on)
        k = int(np.argmin(d))
        if d[k] <= reach and (best is None or d[k] < best[0]):
            ln = math.sqrt(float(l2[k]))
            nx, ny = -float(ab[k, 1]) / ln, float(ab[k, 0]) / ln
            best = (float(d[k]), float(c[k, 0]), float(c[k, 1]), nx, ny, r)
    if best is None:
        return None
    import vilniusprops as vp
    _, wx, wy, nx, ny, r = best
    if vp._inside([r], wx + nx * 0.3, wy + ny * 0.3):
        nx, ny = -nx, -ny
    if vp._inside([r], wx + nx * 0.3, wy + ny * 0.3):        # (a sliver: inside both ways)
        return None
    return wx, wy, nx, ny


def _poles(rows):
    """[(x, y, yaw)] of the tall lamp / trolley posts in the tile's props rows (a utility pole only where a lamp arm
    hangs on it: furniture's "polelamp" row at its XY, the lit concrete posts of the microdistricts' streets)."""
    out = []
    lit = {(round(float(r[1]), 1), round(float(r[2]), 1)) for r in rows if str(r[0]) == "polelamp" and len(r) > 2}
    for r in rows:
        g = str(r[0])
        is_lit_pole = (g != "polelamp" and "wood" not in g and not g.startswith("lamp")
                       and (round(float(r[1]), 1), round(float(r[2]), 1)) in lit)
        if (g in POLE_GROUPS or g.startswith("lt_trolley_pole") or is_lit_pole) and len(r) > 6:
            try:
                if float(r[6]) * float(r[5] or 1.0) >= POLE_MIN_H:
                    out.append((float(r[1]), float(r[2]), float(r[4])))
            except (TypeError, ValueError):
                continue
    return out


def props(pts, roads, rings, out, rows, dist_of, mask=None, stats=None, walls=None):
    """Add the kit's placements for one tile's Mapillary points to out (vilniusprops.Out); pts: near()'s dict; rows:
    the tile's props rows (lamp posts for the banners; the stock hydrants that give way are taken out of it, in place).
    Returns {class: placed}."""
    import vilniusprops as vp
    st = stats if stats is not None else {}
    placed_h = []

    # ---- hydrants: kerb, outlet toward the road, 22 m apart
    for x0, y0, fid, _ in dedup(pts.get(HYDRANT, ()), HYDRANT_DEDUP_M):
        if not out.owns(x0, y0):
            continue
        x, y, ux, uy = _kerb(vp, roads, x0, y0)
        if vp._inside(rings, x, y):
            st["hydrant_in_building"] = st.get("hydrant_in_building", 0) + 1
            continue
        yaw = vp.front_yaw(vp.heading(-ux, -uy)) if ux is not None else vp.h01(fid, "hy") * 360.0
        if out.add("hydrant", x, y, yaw + (vp.h01(fid, "hj") - .5) * 16.0, own=(x0, y0)):
            placed_h.append(tuple(out.items[-1][1:3]))
            st["hydrant"] = st.get("hydrant", 0) + 1
    if placed_h:                                        # (the guessed stock hydrants near a real one give way)
        r2 = HYDRANT_DEDUP_M ** 2
        before = len(rows)
        rows[:] = [r for r in rows if str(r[0]) != STOCK_HYDRANT or not any(
            (float(r[1]) - hx) ** 2 + (float(r[2]) - hy) ** 2 < r2 for hx, hy in placed_h)]
        st["stock_hydrants_dropped"] = st.get("stock_hydrants_dropped", 0) + before - len(rows)

    # ---- JUDU pay stations: kerb, screen toward the sidewalk, 22 m apart
    for x0, y0, fid, _ in dedup(pts.get(METER, ()), METER_DEDUP_M):
        if not out.owns(x0, y0):
            continue
        x, y, ux, uy = _kerb(vp, roads, x0, y0)
        if vp._inside(rings, x, y):
            continue
        yaw = vp.front_yaw(vp.heading(ux, uy)) if ux is not None else vp.h01(fid, "my") * 360.0
        if out.add("judu_meter", x, y, yaw, own=(x0, y0)):
            st["judu_meter"] = st.get("judu_meter", 0) + 1

    # ---- banners: on a tall post within 2.5 m (its XY), out toward the sidewalk; one per post
    poles = _poles(rows)
    used = set()
    for x0, y0, fid, _ in dedup(pts.get(BANNER, ()), 1.0):
        if not out.owns(x0, y0) or not poles:
            continue
        d2 = [((px - x0) ** 2 + (py - y0) ** 2, k) for k, (px, py, _) in enumerate(poles)]
        dmin, k = min(d2)
        if dmin > POLE_REACH_M ** 2 or k in used:
            why = "banner_no_pole" if dmin > POLE_REACH_M ** 2 else "banner_pole_taken"
            st[why] = st.get(why, 0) + 1
            continue
        used.add(k)
        px, py, pyaw = poles[k]
        n = roads.nearest(px, py, 40.0)
        if n is not None:
            ux, uy = px - n[1], py - n[2]
            ln = math.hypot(ux, uy)
            yaw = vp.heading(ux / ln, uy / ln) if ln > 1e-6 else pyaw
        else:
            yaw = pyaw
        cell = (round(px / 150.0), round(py / 150.0))          # (a street's posts carry the same banner)
        u, acc, model = vp.h01("banner", cell), 0.0, BANNERS[-1][0]
        for m, share in BANNERS:
            acc += share
            if u < acc:
                model = m
                break
        if out.add(model, px, py, yaw, own=(px, py), free=True):
            st["lamp_banner"] = st.get("lamp_banner", 0) + 1

    # ---- projecting shop signs: on the facade within 2.5 m, square to it
    for x0, y0, fid, _ in dedup(pts.get(STORE_SIGN, ()), SIGN_DEDUP_M):
        if not out.owns(x0, y0):
            continue
        dist = dist_of(x0, y0)
        if vp.h01(fid, "sign") >= SIGN_SHARE.get(dist, 0.2):
            continue
        f = _facade(rings, x0, y0, WALL_REACH_M)
        if f is None:
            st["sign_no_wall"] = st.get("sign_no_wall", 0) + 1
            continue
        wx, wy, nx, ny = f
        d = None if walls is None else walls.front(wx, wy, nx, ny, reach=1.5)
        if d is not None:                               # (onto the face of the modelled front)
            wx, wy = wx - nx * d, wy - ny * d
            st["sign_to_front"] = st.get("sign_to_front", 0) + 1
        tip = (wx + nx * SIGN_OUT_M, wy + ny * SIGN_OUT_M)
        if mask is not None and (mask.contains(wx, wy, margin_m=0.45) or mask.contains(tip[0], tip[1], margin_m=0.1)):
            st["sign_over_road"] = st.get("sign_over_road", 0) + 1
            continue
        model = "shop_sign_iron" if vp.h01(fid, "iron") < IRON_SHARE.get(dist, 0.1) else "shop_sign_lit"
        if out.add(model, wx + nx * 0.02, wy + ny * 0.02, vp.heading(nx, ny), own=(x0, y0), free=True):
            st[model] = st.get(model, 0) + 1
    return st


# ------------------------------------------------------------------ the road-surface decals (roads.build_tile)
def spots(frame, box):
    """{'manhole': [(x, y, id)], 'catch_basin': [...]} near the tile box (frame metres), deduped; {} outside Vilnius."""
    got = near(frame, box, pad_m=5.0, classes=(MANHOLE, CATCH_BASIN))
    if not got:
        return {}
    return {"manhole": [(p[0], p[1], p[2]) for p in dedup(got.get(MANHOLE, ()), SPOT_DEDUP_M)],
            "catch_basin": [(p[0], p[1], p[2]) for p in dedup(got.get(CATCH_BASIN, ()), SPOT_DEDUP_M)]}
