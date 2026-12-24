"""Vilnius street furniture kit (Rapolas, 2026-12-11: "bins, bus shelters, salt boxes, utility cabinets, parcel lockers,
bollards, crossing furniture"): Forest rows of the mod's own models (tools/build_lt_props.py -> art/shapes/beamngEarth/
lt_props/bne_ltp_*.dae, trees.lua CATALOG ltp_*), one shared trim sheet, two materials.

Two jobs, both only in Lithuania (country LT) inside the city box, both deterministic (blake2b of OSM ids / positions):

    localize(rows, ...)   the stock bench / bin / recycling-bin / bus-shelter rows the tile already has become the
                          kit's models, picked by district; nothing is drawn twice;
    place(...)            what the stock rows do not give: recycling clusters, mapped parcel lockers (+ some outside
                          shops), cabinets at signals, bus-stop salt boxes / totems / e-scooters, bollards and puspusrutuliai
                          at crossings, bike-lane delineators, roadworks vignettes, bench + bin pairs.

Points come from data/lithuania/city/vilnius_street_points.json (tools_vilnius_street_points.py: the Geofabrik extract
parsed on the PC; BNE_VILNIUS_PROPS=<path> to use another, =off to turn the kit off). Without that file only localize()
runs. Lamps (Pass 1) and pedestrian guardrails / medians / signs (Pass 2) are NOT touched: the guardrail models exist
but nothing places them.

Models stand on z 0 with their bases / posts sunk into the ground inside the mesh (0.10-0.30 m), front local -Y: a
row's yaw for a front toward heading h is h + 90 (vilniusads uses the same rule). Rows: [group, x, y, z, yaw, scale,
height, rank] with scale 1 (height = the model's own).
"""
import hashlib
import json
import logging
import math
import os
import threading

import numpy as np

log = logging.getLogger("earthd.vilniusprops")

ENV = "BNE_VILNIUS_PROPS"
VERSION = "vprops-v3"          # v2 (2026-12-16): + the Mapillary street props (vilniusmly.py); v3 (2026-12-17): cafes
_REL = ("data", "lithuania", "city", "vilnius_street_points.json")
LT_BOX = (54.57, 25.02, 54.83, 25.48)
PREFIX = "ltp_"

# model: (height m, culling distance m); heights = bbox top of tools/build_lt_props.py's props_manifest.json
MODELS = {
    "eurobin_yellow": (1.26, 300), "eurobin_blue": (1.26, 300), "eurobin_green": (1.26, 300), "eurobin_grey": (1.26, 300),
    "eurobin_yellow_ajar": (1.55, 300), "eurobin_blue_ajar": (1.55, 300), "eurobin_green_ajar": (1.55, 300),
    "eurobin_grey_ajar": (1.55, 300),
    "semi_ug_yellow": (1.18, 300), "semi_ug_blue": (1.18, 300), "semi_ug_green": (1.18, 300),
    "litter_aggregate": (0.86, 200), "litter_black": (0.86, 200),
    "salt_yellow": (0.72, 160), "salt_green": (0.72, 160), "salt_grey": (0.72, 160),
    "shelter": (2.61, 350), "shelter_b": (2.61, 350), "shelter_c": (2.61, 350), "shelter_d": (2.61, 350),
    "totem": (2.72, 250),
    "cabinet": (1.43, 260), "cabinet_b": (1.43, 260), "cabinet_c": (1.43, 260),
    "locker_orange": (2.03, 300), "locker_yellow": (2.03, 300), "locker_red": (2.03, 300),
    "hemisphere": (0.25, 160), "bollard": (0.90, 180),
    "delineator_rw": (0.78, 140), "delineator_yb": (0.78, 140),
    "bench_soviet": (0.87, 220), "bench_modern": (0.88, 220),
    "scooter_lime": (1.05, 150), "scooter_green": (1.05, 150), "scooter_black": (1.05, 150),
    "scooter_lime_tipped": (0.41, 150), "scooter_green_tipped": (0.41, 150), "scooter_black_tipped": (0.41, 150),
    "cone": (0.70, 150), "cone_tipped": (0.37, 150), "barrier": (0.80, 220),
    "guardrail_galv": (1.00, 300), "guardrail_black": (1.00, 300),
    # the Mapillary street props (vilniusmly.py, 2026-12-16)
    "hydrant": (0.82, 160), "judu_meter": (1.55, 180),
    "lamp_banner": (5.45, 300), "lamp_banner_city": (5.45, 300), "lamp_banner_event": (5.45, 300),
    "shop_sign_iron": (3.56, 220), "shop_sign_lit": (3.40, 220),
    # the outdoor cafe terraces (vilniuscafes.py, 2026-12-17)
    "cafe_set_open": (0.88, 180), "cafe_set_open2": (0.88, 180), "cafe_planter": (0.92, 160),
    "cafe_set_umbrella_cream": (2.53, 260), "cafe_set_umbrella_green": (2.53, 260),
    "cafe_set_umbrella_burgundy": (2.53, 260), "cafe_set_umbrella_charcoal": (2.53, 260),
}
LIFT = {"bench_soviet": -0.05, "bench_modern": -0.05}      # legs end on z 0: a little into a slope
# nothing places these two yet (Pass 2 owns the median railings)
NOT_PLACED = {"guardrail_galv", "guardrail_black"}


def g(model):
    return PREFIX + model


STOCK_BENCH, STOCK_BIN, STOCK_RECYCLE = "bench", "bin", "recyclebin"

# --- districts (scripts/vilnius_classifier.py DISTRICT_POLYGONS, the same polygons): heritage / central / soviet
_POLY = {
    "senamiestis": [(54.6745, 25.2740), (54.6745, 25.2960), (54.6830, 25.2990), (54.6880, 25.2930), (54.6885, 25.2805),
                    (54.6845, 25.2745)],
    "uzupis": [(54.6760, 25.2950), (54.6760, 25.3080), (54.6855, 25.3080), (54.6855, 25.2950)],
    "business_core": [(54.6920, 25.2680), (54.6920, 25.2860), (54.7010, 25.2860), (54.7010, 25.2680)],
    "naujamiestis": [(54.6690, 25.2560), (54.6690, 25.2780), (54.6860, 25.2780), (54.6860, 25.2560)],
    "zverynas": [(54.6880, 25.2450), (54.6880, 25.2670), (54.6990, 25.2670), (54.6990, 25.2450)],
}
_KIND = {"senamiestis": "heritage", "uzupis": "heritage", "business_core": "central", "naujamiestis": "central",
         "zverynas": "central"}


def _in_poly(lat, lon, poly):
    inside = False
    n = len(poly)
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        if (a[1] > lon) != (b[1] > lon) and lat < (b[0] - a[0]) * (lon - a[1]) / (b[1] - a[1]) + a[0]:
            inside = not inside
    return inside


def district(lat, lon):
    """'heritage' (Old Town, Užupis), 'central' (the rebuilt centre) or 'soviet' (everything else: the microdistricts)."""
    for name, poly in _POLY.items():
        if _in_poly(lat, lon, poly):
            return _KIND[name]
    return "soviet"


def h01(*vals):
    h = hashlib.blake2b(repr(vals).encode(), digest_size=8).digest()
    return int.from_bytes(h, "little") / 2.0 ** 64


# ------------------------------------------------------------------ data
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
    """revisit.code_key part: the kit's version and its points file (road tiles are made again when either changes)."""
    if not _on():
        return ""
    try:
        import vilniusmly                           # (its Mapillary points file: road tiles' props and road spots)
        mly = vilniusmly.key()
    except Exception:
        mly = ""
    try:
        import vilniuscafes                         # (its venues file: the cafe terraces)
        mly += vilniuscafes.key()
    except Exception:
        pass
    try:
        import vilniuswalls                         # (the modelled house fronts the signs and terraces keep to)
        mly += vilniuswalls.key()
    except Exception:
        pass
    try:
        with open(path(), "rb") as fh:
            return VERSION + hashlib.sha1(fh.read()).hexdigest()[:16] + mly
    except OSError:
        return VERSION + "-nopoints" + mly


CAFE_STATS = {}                 # (vilniuscafes.place's counts, summed over this process's tiles: the test slice reads it)
_LOCK = threading.Lock()
_STATE = None


def load():
    """{'pts': [dict], 'lat': array, 'lon': array, 'cycle': [(id, tags, lat array, lon array)]}; empty without a file."""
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
        data = {"pts": [], "lat": np.zeros(0), "lon": np.zeros(0), "cycle": []}
        if stamp is not None:
            try:
                with open(p, encoding="utf-8") as fh:
                    doc = json.load(fh)
                pts = [q for q in doc.get("points") or () if q.get("k") and "la" in q and "lo" in q]
                data["pts"] = pts
                data["lat"] = np.array([q["la"] for q in pts], np.float64)
                data["lon"] = np.array([q["lo"] for q in pts], np.float64)
                for c in doc.get("cycleways") or ():
                    ll = np.asarray(c.get("ll") or [], np.float64)
                    if len(ll) >= 2:
                        data["cycle"].append((str(c.get("id")), c.get("t") or {}, ll[:, 0], ll[:, 1]))
                log.info("vilnius props: %d points, %d cycleways from %s", len(pts), len(data["cycle"]), p)
            except Exception as ex:
                log.warning("vilnius props: %s unreadable (%s: %s)", p, type(ex).__name__, ex)
        _STATE = ((p, stamp), data)
        return data


# ------------------------------------------------------------------ geometry helpers (frame metres)
def heading(dx, dy):
    return math.degrees(math.atan2(dy, dx)) % 360.0


def front_yaw(h):
    """Row yaw whose model front (local -Y) looks along heading h."""
    return (h + 90.0) % 360.0


class Roads:
    """The tile's carriageways for nearest-edge queries: (cls, half width, centre line (k, 2))."""

    def __init__(self, items):
        a, b, half, cls = [], [], [], []
        for it in items:
            spec, pts = it[1], np.asarray(it[2], np.float64)
            if len(pts) < 2:
                continue
            w = float(getattr(spec, "width", 0.0) or 0.0) * 0.5
            c = str(getattr(spec, "cls", "") or "")
            a.append(pts[:-1, :2])
            b.append(pts[1:, :2])
            half.append(np.full(len(pts) - 1, w))
            cls.extend([c] * (len(pts) - 1))
        if a:
            self.a, self.b = np.vstack(a), np.vstack(b)
            self.half = np.concatenate(half)
        else:
            self.a = self.b = np.zeros((0, 2))
            self.half = np.zeros(0)
        self.cls = np.array(cls)
        self.ab = self.b - self.a
        self.len2 = np.maximum((self.ab ** 2).sum(1), 1e-9)

    def nearest(self, x, y, reach=60.0):
        """(edge distance, cx, cy, tx, ty, half, cls, side) of the carriageway whose EDGE is nearest, or None.
        side = +1 when (x, y) is left of the segment's direction."""
        if not len(self.a):
            return None
        p = np.array([x, y])
        t = np.clip(((p - self.a) * self.ab).sum(1) / self.len2, 0.0, 1.0)
        c = self.a + t[:, None] * self.ab
        d = np.hypot(c[:, 0] - x, c[:, 1] - y)
        e = d - self.half
        k = int(np.argmin(e))
        if e[k] > reach:
            return None
        span = math.sqrt(float(self.len2[k]))
        tx, ty = float(self.ab[k, 0]) / span, float(self.ab[k, 1]) / span
        side = 1.0 if ((x - c[k, 0]) * -ty + (y - c[k, 1]) * tx) >= 0 else -1.0
        return float(e[k]), float(c[k, 0]), float(c[k, 1]), tx, ty, float(self.half[k]), str(self.cls[k]), side


def edge_spot(roads, x, y, pad, reach=40.0):
    """(x, y, away (ux, uy), tangent (tx, ty), cls) of the spot `pad` m outside the kerb of the carriageway nearest to
    (x, y), on (x, y)'s side; None when no road is in reach."""
    n = roads.nearest(x, y, reach)
    if n is None:
        return None
    e, cx, cy, tx, ty, half, cls, side = n
    ux, uy = -ty * side, tx * side
    return cx + ux * (half + pad), cy + uy * (half + pad), (ux, uy), (tx, ty), cls


def _inside(rings, x, y):
    for r in rings:
        if len(r) < 3:
            continue
        mn = r.min(axis=0)
        mx = r.max(axis=0)
        if x < mn[0] or x > mx[0] or y < mn[1] or y > mx[1]:
            continue
        xs, ys = r[:, 0], r[:, 1]
        x2, y2 = np.roll(xs, -1), np.roll(ys, -1)
        cond = (ys > y) != (y2 > y)
        with np.errstate(divide="ignore", invalid="ignore"):
            xi = (x2 - xs) * (y - ys) / (y2 - ys) + xs
        if int(np.count_nonzero(cond & (x < xi))) % 2 == 1:
            return True
    return False


def _wall(rings, x, y, reach=4.0):
    """(distance, outward unit (ux, uy)) of the nearest wall within reach, else None."""
    best = None
    for r in rings:
        if len(r) < 3:
            continue
        mn, mx = r.min(axis=0), r.max(axis=0)
        if x < mn[0] - reach or x > mx[0] + reach or y < mn[1] - reach or y > mx[1] + reach:
            continue
        a, b = r, np.roll(r, -1, axis=0)
        ab = b - a
        l2 = np.maximum((ab ** 2).sum(1), 1e-9)
        t = np.clip((((x, y) - a) * ab).sum(1) / l2, 0, 1)
        c = a + t[:, None] * ab
        d = np.hypot(c[:, 0] - x, c[:, 1] - y)
        k = int(np.argmin(d))
        if d[k] <= reach and (best is None or d[k] < best[0]):
            inside = _inside([r], x, y)
            ux, uy = (c[k, 0] - x, c[k, 1] - y) if inside else (x - c[k, 0], y - c[k, 1])
            n = math.hypot(ux, uy) or 1.0
            best = (float(d[k]), (ux / n, uy / n), inside, (float(c[k, 0]), float(c[k, 1])))
    return best


# ------------------------------------------------------------------ the models by district
def litter_model(dist):
    return "litter_aggregate" if dist == "soviet" else "litter_black"


def bench_model(dist):
    return "bench_soviet" if dist == "soviet" else "bench_modern"


BIN_COLOURS = ("yellow", "blue", "green", "grey")


def bin_model(colour, ajar):
    return f"eurobin_{colour}" + ("_ajar" if ajar else "")


def locker_model(tags, fid):
    op = (tags.get("operator") or tags.get("brand") or tags.get("parcel_locker:brand") or "").lower()
    if "omniva" in op:
        return "locker_orange"
    if "dpd" in op:
        return "locker_red"
    if "lp" in op.split() or "lp express" in op or "lietuvos" in op or "express" in op:
        return "locker_yellow"
    return ("locker_orange", "locker_yellow", "locker_red")[int(h01(fid, "brand") * 3) % 3]


class Out:
    """Collects placements; a placement is [model, x, y, yaw, lift]."""

    def __init__(self, box, mask=None):
        self.box = box
        self.mask = mask
        self.items = []

    def owns(self, x, y):
        b = self.box
        return b[0] <= x < b[2] and b[1] <= y < b[3]

    def add(self, model, x, y, yaw, own=None, free=False):
        """free: mounted on something already placed (a lamp post's banner, a wall's sign): not moved by the mask."""
        ox, oy = own if own is not None else (x, y)
        if model in NOT_PLACED or not self.owns(ox, oy):
            return False
        fx, fy = float(x), float(y)
        if self.mask is not None and not free:
            status, rx, ry = self.mask.relocate_to_curb(fx, fy, margin_m=0.40, target_offset_m=0.55, max_shift_m=3.5)
            if status == "dropped" or rx is None or ry is None:
                return False
            fx, fy = rx, ry
        self.items.append([model, fx, fy, float(yaw) % 360.0, LIFT.get(model, 0.0)])
        return True


def _near_any(pts, x, y, d):
    for px, py in pts:
        if (px - x) ** 2 + (py - y) ** 2 < d * d:
            return True
    return False


def place(pts, cycle, roads, rings, box, stock, dist_of, mask=None):
    """The kit's placements for one road tile.
    pts: dicts {k, id, x, y, la, lo, t} of the extract's points in (or near) the tile, frame metres;
    cycle: [(id, tags, xy (k, 2))]; roads: Roads; rings: building rings; box: the tile's (x0, y0, x1, y1);
    stock: {'bench': [(x, y)], 'bin': [(x, y)], 'recyclebin': [...]} of the tile's stock rows (they stay in localize()),
    dist_of(x, y) -> district. Returns [[model, x, y, yaw, lift]]."""
    out = Out(box, mask=mask)
    by = {}
    for p in pts:
        by.setdefault(p["k"], []).append(p)
    mapped_bins = [(p["x"], p["y"]) for p in by.get("waste_basket", ())] + list(stock.get("bin", ()))

    def toward_heading(x, y, reach=40.0):
        n = roads.nearest(x, y, reach)
        if n is None:
            return None
        e, cx, cy, tx, ty, half, cls, side = n
        return heading(cx - x, cy - y)

    def free(x, y):
        return not _inside(rings, x, y)

    # ---- recycling clusters (mapped amenity=recycling nodes merged within 8 m)
    rec = sorted(by.get("recycling", ()), key=lambda p: p["id"])
    used = set()
    for i, p in enumerate(rec):
        if p["id"] in used or p["t"].get("recycling_type") == "centre":
            continue
        members = [p]
        used.add(p["id"])
        for q in rec[i + 1:]:
            if q["id"] not in used and math.hypot(q["x"] - p["x"], q["y"] - p["y"]) < 8.0:
                members.append(q)
                used.add(q["id"])
        cx = sum(m["x"] for m in members) / len(members)
        cy = sum(m["y"] for m in members) / len(members)
        if not out.owns(cx, cy):
            continue
        fid = p["id"]
        dist = dist_of(cx, cy)
        under = any(m["t"].get("location") == "underground" or m["t"].get("container") == "underground"
                    for m in members)
        hw = toward_heading(cx, cy)
        near = roads.nearest(cx, cy, 40.0)
        if near is not None and near[0] < 0.4:             # on the carriageway: onto the sidewalk
            es = edge_spot(roads, cx, cy, 1.2)
            if es:
                cx, cy = es[0], es[1]
        if _inside(rings, cx, cy):
            continue
        base = hw if hw is not None else h01(fid, "dir") * 360.0
        tx_, ty_ = math.cos(math.radians(base + 90.0)), math.sin(math.radians(base + 90.0))     # along the road
        if under:                                       # semi-underground drums, 1-2 (sorting flaps by colour)
            n = 1 + int(h01(fid, "n") * 2)
            cols = ["yellow", "blue", "green"]
            cols.sort(key=lambda c: h01(fid, "c", c))
            for k in range(n):
                s = (k - (n - 1) / 2.0) * 1.6
                out.add(f"semi_ug_{cols[k % 3]}", cx + tx_ * s, cy + ty_ * s, front_yaw(base) + (h01(fid, "y", k) - .5) * 10,
                        own=(cx, cy))
            continue
        n = max(2 + int(h01(fid, "n") * 4), min(len(members), 5))                     # 2..5 bins
        cols = sorted(BIN_COLOURS, key=lambda c: h01(fid, "col", c))
        cols = (cols * 2)[:n]
        for k in range(n):
            s = (k - (n - 1) / 2.0) * 1.55 + (h01(fid, "s", k) - .5) * 0.12
            depth = (0.10 + 0.10 * h01(fid, "d", k)) * (1 if h01(fid, "ds", k) < .5 else -1)
            ox, oy = math.cos(math.radians(base)) * depth, math.sin(math.radians(base)) * depth
            jit = (5.0 + 7.0 * h01(fid, "j", k)) * (1 if h01(fid, "js", k) < .5 else -1)
            ajar = h01(fid, "ajar", k) < 0.20
            x, y = cx + tx_ * s + ox, cy + ty_ * s + oy
            if free(x, y):
                out.add(bin_model(cols[k], ajar), x, y, front_yaw(base) + jit, own=(cx, cy))

    # ---- benches and litter bins that the stock rows do not have (mapped amenity=bench / waste_basket)
    for p in by.get("bench", ()):
        x, y = p["x"], p["y"]
        if not out.owns(x, y) or _near_any(stock.get("bench", ()), x, y, 5.0) or not free(x, y):
            continue
        n = roads.nearest(x, y, 25.0)
        if n is not None and n[0] < 0.3:
            es = edge_spot(roads, x, y, 0.9)
            if es:
                x, y = es[0], es[1]
        hw = toward_heading(x, y, 25.0)
        yaw = front_yaw(hw if hw is not None else h01(p["id"], "y") * 360.0)
        d = dist_of(x, y)
        out.add(bench_model(d), x, y, yaw)
        _pair_bin(out, p["id"], x, y, yaw, d, mapped_bins, free)
    for p in by.get("waste_basket", ()):
        x, y = p["x"], p["y"]
        if not out.owns(x, y) or _near_any(stock.get("bin", ()), x, y, 4.0) or not free(x, y):
            continue
        n = roads.nearest(x, y, 25.0)
        if n is not None and n[0] < 0.3:
            es = edge_spot(roads, x, y, 0.8)
            if es:
                x, y = es[0], es[1]
        out.add(litter_model(dist_of(x, y)), x, y, h01(p["id"], "y") * 360.0)
    # ---- mapped benches the stock swap already handled still get their bin pair (70 %, either side)
    for (x, y, yaw) in stock.get("bench_yaw", ()):
        if out.owns(x, y):
            _pair_bin(out, f"s{x:.1f},{y:.1f}", x, y, yaw, dist_of(x, y), mapped_bins, free)

    # ---- parcel lockers: the mapped ones, then some outside supermarkets / convenience stores
    lockers = by.get("parcel_locker", ())
    lock_xy = [(p["x"], p["y"]) for p in lockers]
    for p in lockers:
        x, y = p["x"], p["y"]
        if not out.owns(x, y):
            continue
        yaw = _locker_pose(rings, roads, x, y, p["id"])
        if yaw is None:
            continue
        out.add(locker_model(p["t"], p["id"]), yaw[0], yaw[1], yaw[2], own=(x, y))
    for p in by.get("shop", ()):
        x, y = p["x"], p["y"]
        if not out.owns(x, y) or p["t"].get("shop") == "mall" and h01(p["id"], "lk") > 0.6 \
                or h01(p["id"], "lock") > 0.30 or _near_any(lock_xy, x, y, 80.0):
            continue
        w = _wall(rings, x, y, 1.0)
        if w is None or not w[2]:                       # the shop's centre is in a footprint: its wall nearest the road
            continue
        es = edge_spot(roads, x, y, 3.0, reach=60.0)
        target = (es[0], es[1]) if es else (x, y)
        pick = _wall_toward(rings, x, y, target)
        if pick is None:
            continue
        px, py, ux, uy = pick
        mx, my = px + ux * 0.45, py + uy * 0.45
        if free(mx, my):
            out.add(locker_model(p["t"], p["id"]), mx, my, front_yaw(heading(ux, uy)), own=(x, y))

    # ---- cabinets: one per signal cluster (50 %), on the sidewalk 4-9 m along the road, door toward the sidewalk
    sig = sorted(by.get("traffic_signals", ()), key=lambda p: p["id"])
    used = set()
    for i, p in enumerate(sig):
        if p["id"] in used:
            continue
        grp = [p]
        used.add(p["id"])
        for q in sig[i + 1:]:
            if q["id"] not in used and math.hypot(q["x"] - p["x"], q["y"] - p["y"]) < 25.0:
                grp.append(q)
                used.add(q["id"])
        cx = sum(m["x"] for m in grp) / len(grp)
        cy = sum(m["y"] for m in grp) / len(grp)
        if not out.owns(cx, cy) or h01(p["id"], "cab") > 0.5:
            continue
        es = edge_spot(roads, cx, cy, 1.5, reach=30.0)
        if es is None:
            continue
        s = (4.0 + 5.0 * h01(p["id"], "cs")) * (1 if h01(p["id"], "cside") < .5 else -1)
        x, y = es[0] + es[3][0] * s, es[1] + es[3][1] * s
        if not free(x, y):
            continue
        model = ("cabinet", "cabinet_b", "cabinet_c")[int(h01(p["id"], "cv") * 3) % 3]
        out.add(model, x, y, front_yaw(heading(es[2][0], es[2][1])) + (h01(p["id"], "cj") - .5) * 3.0, own=(cx, cy))

    # ---- bollards (mapped) and crossing furniture: puspusrutuliai in the microdistricts, slim bollards elsewhere
    for p in by.get("bollard", ()):
        nb = roads.nearest(p["x"], p["y"], 0.3)
        if out.owns(p["x"], p["y"]) and free(p["x"], p["y"]) and (nb is None or nb[0] > 0.0):     # (not in a carriageway)
            out.add("bollard", p["x"], p["y"], 0.0)
    for p in by.get("crossing", ()):
        x, y = p["x"], p["y"]
        if not out.owns(x, y) or h01(p["id"], "cr") > 0.18:
            continue
        n = roads.nearest(x, y, 6.0)
        if n is None or n[6] not in ("primary", "secondary", "tertiary", "trunk"):
            continue
        es = edge_spot(roads, x, y, 0.55, reach=8.0)
        if es is None:
            continue
        model = "hemisphere" if dist_of(x, y) == "soviet" else "bollard"
        cnt = 3 + int(h01(p["id"], "cn") * 3)
        sgn = 1 if h01(p["id"], "cd") < .5 else -1
        step = 1.1 + 0.3 * h01(p["id"], "st")
        for k in range(cnt):
            s = sgn * (2.4 + k * step)
            q = (es[0] + es[3][0] * s, es[1] + es[3][1] * s)
            if free(*q):
                out.add(model, q[0], q[1], (h01(p["id"], "r", k) - .5) * 3.0, own=(x, y))

    # ---- bus stops: salt box, stop totem where there is no shelter, e-scooters
    for p in by.get("bus_stop", ()):
        x, y = p["x"], p["y"]
        if not out.owns(x, y):
            continue
        es = edge_spot(roads, x, y, 1.6, reach=30.0)
        if es is None:
            continue
        ux, uy = es[2]
        tx, ty = es[3]
        toward = heading(-ux, -uy)
        fid = p["id"]
        if h01(fid, "salt") < 0.30:
            s = (3.2 + 0.8 * h01(fid, "ss")) * (1 if h01(fid, "ssd") < .5 else -1)
            q = (es[0] + tx * s, es[1] + ty * s)
            if free(*q):
                out.add(("salt_yellow", "salt_green", "salt_grey")[int(h01(fid, "sc") * 3) % 3], q[0], q[1],
                        front_yaw(toward) + (3.0 + 4.0 * h01(fid, "sy")) * (1 if h01(fid, "sys") < .5 else -1), own=(x, y))
        if p["t"].get("shelter") == "no" and h01(fid, "tot") < 0.6:
            q = (es[0] + tx * 1.4, es[1] + ty * 1.4)
            if free(*q):
                out.add("totem", q[0], q[1], front_yaw(toward) + (h01(fid, "ty") - .5) * 3.0, own=(x, y))
        if h01(fid, "scoot") < 0.22:
            _scooters(out, fid, es[0] + tx * (5.5 * (1 if h01(fid, "scd") < .5 else -1)),
                      es[1] + ty * (5.5 * (1 if h01(fid, "scd") < .5 else -1)), free)
    # e-scooters at malls, and the odd stray one at a crossing
    for p in by.get("shop", ()):
        if p["t"].get("shop") == "mall" and out.owns(p["x"], p["y"]) and h01(p["id"], "scm") < 0.6:
            es = edge_spot(roads, p["x"], p["y"], 2.5, reach=80.0)
            if es:
                _scooters(out, p["id"], es[0], es[1], free)
    for p in by.get("crossing", ()):
        if out.owns(p["x"], p["y"]) and h01(p["id"], "stray") < 0.012:
            es = edge_spot(roads, p["x"], p["y"], 1.8, reach=10.0)
            if es:
                _scooters(out, p["id"], es[0], es[1], free, lone=True)

    # ---- bike-lane delineators along cycleways that run beside a carriageway (no collision)
    cnt = 0
    for cid, tags, xy in cycle:
        if cnt > 160 or len(xy) < 2:
            continue
        seg = xy[1:] - xy[:-1]
        sl = np.hypot(seg[:, 0], seg[:, 1])
        total = float(sl.sum())
        if total < 15.0:
            continue
        mid = xy[len(xy) // 2]
        n = roads.nearest(float(mid[0]), float(mid[1]), 6.0)
        if n is None or h01(cid, "del") > 0.7:
            continue
        model = "delineator_rw" if h01(cid, "dc") < 0.6 else "delineator_yb"
        s = 2.0
        while s < total - 1.0:
            k = int(np.searchsorted(np.cumsum(sl), s))
            k = min(k, len(sl) - 1)
            f = (s - (np.cumsum(sl)[k] - sl[k])) / max(sl[k], 1e-6)
            px, py = xy[k] + seg[k] * f
            nn = roads.nearest(float(px), float(py), 6.0)
            if nn is not None and out.owns(px, py) and free(px, py):
                e, cx, cy, tx, ty, half, cls, side = nn
                d = math.hypot(cx - px, cy - py) or 1.0
                px += (cx - px) / d * 0.8
                py += (cy - py) / d * 0.8
                if out.add(model, px, py, h01(cid, "dy", int(s)) * 360.0):
                    cnt += 1
            s += 4.0

    # ---- roadworks vignettes on a small share of the tile's carriageway edges: 1-2 barriers, 2-4 staggered cones
    seen = set()
    for i in range(len(roads.a)):
        if roads.cls[i] not in ("primary", "secondary", "tertiary", "residential"):
            continue
        mx, my = (roads.a[i, 0] + roads.b[i, 0]) / 2, (roads.a[i, 1] + roads.b[i, 1]) / 2
        cell = (round(mx / 40.0), round(my / 40.0))
        if cell in seen or not out.owns(mx, my) or h01("rw", cell) > 0.025:
            continue
        seen.add(cell)
        span = math.sqrt(roads.len2[i])
        tx, ty = roads.ab[i, 0] / span, roads.ab[i, 1] / span
        sgn = 1 if h01("rw", cell, "s") < .5 else -1
        ux, uy = -ty * sgn, tx * sgn
        off = roads.half[i] + 0.55
        bx, by_ = mx + ux * off, my + uy * off
        if _inside(rings, bx, by_):
            continue
        nb = 1 + int(h01("rw", cell, "nb") * 2)
        for k in range(nb):
            out.add("barrier", bx + tx * k * 1.45, by_ + ty * k * 1.45, heading(tx, ty) + (h01("rw", cell, "by", k) - .5) * 6.0)
        nc = 2 + int(h01("rw", cell, "nc") * 3)
        for k in range(nc):
            s = nb * 1.45 + 1.0 + k * (1.8 + 0.8 * h01("rw", cell, "cs", k))
            lat = 0.2 + 0.7 * h01("rw", cell, "cl", k)
            cx_, cy_ = bx + tx * s + ux * lat, by_ + ty * s + uy * lat
            if _inside(rings, cx_, cy_):
                continue
            tipped = h01("rw", cell, "tip", k) < 0.15
            out.add("cone_tipped" if tipped else "cone", cx_, cy_,
                    (4.0 + 11.0 * h01("rw", cell, "cy", k)) * (1 if h01("rw", cell, "cys", k) < .5 else -1)
                    + (h01("rw", cell, "ty", k) * 360.0 if tipped else 0.0))
    return out.items


def _pair_bin(out, fid, x, y, yaw, dist, mapped_bins, free):
    """~70 % of benches get a litter bin at one end, left or right (not where a bin is mapped within 6 m)."""
    if h01(fid, "pair") > 0.70 or _near_any(mapped_bins, x, y, 6.0):
        return
    sgn = 1 if h01(fid, "pside") < 0.5 else -1
    a = math.radians(yaw)                                     # the bench's local +x along its length
    off = 1.3 + 0.15 * h01(fid, "poff")
    bx, by = x + math.cos(a) * off * sgn, y + math.sin(a) * off * sgn
    if free(bx, by):
        out.add(litter_model(dist), bx, by, h01(fid, "py") * 360.0, own=(x, y))


def _scooters(out, fid, cx, cy, free, lone=False):
    """A messy cluster of 1-4 e-scooters (a stray one: 1): scattered 0.4-1.4 m, any yaw, 12 % lying on their side."""
    n = 1 if lone else 1 + int(h01(fid, "sn") * 4)
    cols = ["lime", "green", "black"]
    for k in range(n):
        r = 0.4 + 1.0 * h01(fid, "sr", k)
        a = h01(fid, "sa", k) * 2 * math.pi
        x, y = cx + math.cos(a) * r * (0 if k == 0 else 1), cy + math.sin(a) * r * (0 if k == 0 else 1)
        if not free(x, y):
            continue
        col = cols[int(h01(fid, "scol", k) * 3) % 3]
        tipped = h01(fid, "stip", k) < 0.12
        out.add(f"scooter_{col}" + ("_tipped" if tipped else ""), x, y, h01(fid, "syaw", k) * 360.0, own=(cx, cy))


def _locker_pose(rings, roads, x, y, fid):
    """(x, y, yaw) of a mapped locker: kept at its point, its front away from the wall within 3 m (moved out of a
    footprint), else toward the nearest carriageway within 60 m, else hashed."""
    w = _wall(rings, x, y, 3.0)
    if w is not None:
        d, (ux, uy), inside, (wx, wy) = w
        if inside:
            x, y = wx + ux * 0.45, wy + uy * 0.45
        return x, y, front_yaw(heading(ux, uy))
    n = roads.nearest(x, y, 60.0)
    if n is not None:
        return x, y, front_yaw(heading(n[1] - x, n[2] - y))
    return x, y, front_yaw(h01(fid, "ly") * 360.0)


def _wall_toward(rings, x, y, target):
    """(x, y, outward ux, uy) of the middle of the wall of the footprint holding (x, y) that is nearest to target."""
    best = None
    for r in rings:
        if len(r) < 3 or not _inside([r], x, y):
            continue
        a, b = r, np.roll(r, -1, axis=0)
        mid = (a + b) / 2.0
        d = np.hypot(mid[:, 0] - target[0], mid[:, 1] - target[1])
        ln = np.hypot(*(b - a).T)
        d = np.where(ln < 4.0, 1e9, d)
        k = int(np.argmin(d))
        if d[k] > 1e8:
            continue
        t = (b[k] - a[k]) / max(ln[k], 1e-6)
        for ux, uy in ((t[1], -t[0]), (-t[1], t[0])):
            if not _inside([r], mid[k, 0] + ux * 0.5, mid[k, 1] + uy * 0.5):
                best = (float(mid[k, 0]), float(mid[k, 1]), float(ux), float(uy))
                break
        if best:
            break
    return best


# ------------------------------------------------------------------ the stock rows become the kit's
def localize(rows, dist_of, roads=None):
    """rows with the stock bench / litter bin / bus shelter rows turned into the kit's models by district, and the stock
    recycling bin rows dropped (the mapped recycling clusters of place() replace them). Returns (rows, stock) where
    stock = {'bench': [(x, y)], 'bin': [(x, y)], 'bench_yaw': [(x, y, yaw)]} lists the swapped ones for place()'s
    de-duplication. A row's yaw: bench / bin keep the stock one (sitters face the road: the stock bench's yaw is the road
    direction + 90, the same rule as front_yaw), a shelter's front (local -Y) is the stock yaw - 90 turned."""
    out, stock = [], {"bench": [], "bin": [], "recyclebin": [], "bench_yaw": []}
    for r in rows:
        grp = r[0]
        if grp == STOCK_BENCH:
            x, y = float(r[1]), float(r[2])
            d = dist_of(x, y)
            stock["bench"].append((x, y))
            stock["bench_yaw"].append((x, y, float(r[4])))
            m = bench_model(d)
            out.append([g(m), r[1], r[2], round(r[3] + LIFT.get(m, 0.0), 2), r[4], 1.0, MODELS[m][0], 0.0])
        elif grp == STOCK_BIN:
            x, y = float(r[1]), float(r[2])
            stock["bin"].append((x, y))
            m = litter_model(dist_of(x, y))
            out.append([g(m), r[1], r[2], r[3], r[4], 1.0, MODELS[m][0], 0.0])
        elif grp == STOCK_RECYCLE:
            stock["recyclebin"].append((float(r[1]), float(r[2])))
        elif isinstance(grp, str) and grp.startswith("busshelter"):
            m = ("shelter", "shelter_b", "shelter_c", "shelter_d")[int(h01(round(float(r[1]), 1), round(float(r[2]), 1),
                                                                            "shelter") * 4) % 4]
            out.append([g(m), r[1], r[2], r[3], round((float(r[4]) + 270.0) % 360.0, 1), 1.0, MODELS[m][0], 0.0])
        else:
            out.append(r)
    return out, stock


def rows_of(items, zs):
    """Forest rows [group, x, y, z, yaw, 1, height, 0] of place()'s placements with their ground heights zs."""
    out = []
    for (model, x, y, yaw, lift), z in zip(items, zs):
        out.append([g(model), round(x, 2), round(y, 2), round(float(z) + lift, 2), round(yaw, 1), 1.0, MODELS[model][0],
                    0.0])
    return out


# ------------------------------------------------------------------ the tile glue (blockworker)
def tile(frame, tx, ty, props, elev, near_roads, country, rings_fn=None):
    """Called by blockworker after the stock street furniture: swaps the stock rows in props (in place) and appends the
    kit's own. Only for country LT inside the city box; no-op otherwise."""
    if country != "LT" or not _on():
        return 0
    import roads as roadsmod
    box = roadsmod.tile_bbox(tx, ty)
    la_c, lo_c, _ = frame.enu_to_geodetic(np.array([box[0], box[2], box[0], box[2]], np.float64),
                                          np.array([box[1], box[1], box[3], box[3]], np.float64), np.zeros(4))
    if np.max(la_c) < LT_BOX[0] or np.min(la_c) > LT_BOX[2] or np.max(lo_c) < LT_BOX[1] or np.min(lo_c) > LT_BOX[3]:
        return 0
    data = load()
    # (the pedestrian streets drawn as roads are no kerb for the kit's own street props, as before they were drawn)
    car_roads = [r for r in near_roads or () if getattr(r[1], "cls", None) not in roadsmod.CAR_FREE]
    rd = Roads(car_roads)
    mx, my = (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0

    def dist_of(x, y):
        la, lo, _ = frame.enu_to_geodetic(np.array([x]), np.array([y]), np.zeros(1))
        return district(float(la[0]), float(lo[0]))
    props[:], stock = localize(props, dist_of, rd)
    mpts = {}
    try:                        # (the Mapillary street props: hydrants, pay stations, lamp banners, shop signs)
        import vilniusmly
        mpts = vilniusmly.near(frame, box, pad_m=5.0, classes=(vilniusmly.HYDRANT, vilniusmly.METER,
                                                                vilniusmly.BANNER, vilniusmly.STORE_SIGN))
    except Exception as ex:
        log.warning("vilnius mapillary props: %s: %s", type(ex).__name__, ex)
    cafes = []
    try:                        # (the outdoor cafe terraces)
        import vilniuscafes
        cafes = vilniuscafes.near(frame, la_c, lo_c)
    except Exception as ex:
        log.warning("vilnius cafes: %s: %s", type(ex).__name__, ex)
    if not len(data["pts"]) and not mpts and not cafes:
        return 0
    walls = None
    if mpts or cafes:
        try:                    # (the modelled house fronts)
            import vilniuswalls
            walls = vilniuswalls.near(frame, la_c, lo_c)
        except Exception as ex:
            log.warning("vilnius facade walls: %s: %s", type(ex).__name__, ex)
    pad = 0.0004
    m = ((data["lat"] >= np.min(la_c) - pad) & (data["lat"] <= np.max(la_c) + pad)
         & (data["lon"] >= np.min(lo_c) - pad * 1.7) & (data["lon"] <= np.max(lo_c) + pad * 1.7))
    idx = np.flatnonzero(m)
    pts = []
    if len(idx):
        e, n, _ = frame.geodetic_to_enu(data["lat"][idx], data["lon"][idx], np.zeros(len(idx)))
        for k, x, y in zip(idx.tolist(), np.asarray(e).tolist(), np.asarray(n).tolist()):
            q = data["pts"][k]
            pts.append({"k": q["k"], "id": q["id"], "x": x, "y": y, "la": q["la"], "lo": q["lo"], "t": q.get("t") or {}})
    cyc = []
    for cid, tags, la, lo in data["cycle"]:
        if la.max() < np.min(la_c) - pad or la.min() > np.max(la_c) + pad or lo.max() < np.min(lo_c) - pad * 1.7 \
                or lo.min() > np.max(lo_c) + pad * 1.7:
            continue
        e, n, _ = frame.geodetic_to_enu(la, lo, np.zeros(len(la)))
        cyc.append((cid, tags, np.column_stack((e, n))))
    rings = rings_fn() if rings_fn is not None else []
    import carriagewaymask
    mask = carriagewaymask.CarriagewayMask.from_roads(near_roads or (), margin_m=0.40)
    items = place(pts, cyc, rd, rings, box, stock, dist_of, mask=mask) if len(data["pts"]) else []
    if mpts:
        try:
            mout = Out(box, mask=mask)
            vilniusmly.props(mpts, rd, rings, mout, props, dist_of, mask=mask, walls=walls)
            items = list(items) + mout.items
        except Exception as ex:
            log.warning("vilnius mapillary props: %s: %s", type(ex).__name__, ex)
    if cafes:
        try:
            cout = Out(box, mask=carriagewaymask.CarriagewayMask.from_roads(car_roads, margin_m=0.40)
                       if len(car_roads) < len(near_roads or ()) else mask)     # (terraces stand on Pilies g.'s setts)
            others = list(props) + rows_of(items, np.zeros(len(items)))     # (obstacles: the kit's rows so far too)
            vilniuscafes.place(cafes, rd, rings, cout, others, dist_of, mask=mask, stats=CAFE_STATS, walls=walls)
            items = list(items) + cout.items
        except Exception as ex:
            log.warning("vilnius cafes: %s: %s", type(ex).__name__, ex)
    if not items:
        return 0
    xs = np.array([i[1] for i in items])
    ys = np.array([i[2] for i in items])
    la, lo, _ = frame.enu_to_geodetic(xs, ys, np.zeros(len(items)))
    _, _, z = frame.geodetic_to_enu(la, lo, np.asarray(elev(la, lo), np.float64))
    props.extend(rows_of(items, np.asarray(z, np.float64)))
    return len(items)
