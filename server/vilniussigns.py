"""Vilnius KET street signs (Pass 3, Rapolas 2026-12-11/12): Forest rows of the mod's sign models
(tools/build_lt_signs.py -> art/shapes/beamngEarth/lt_signs/bne_lts_*.dae, trees.lua CATALOG lts_*), one atlas, one
material (bne_lt_signs). Only in Lithuania (country LT) inside the city box.

Where the signs stand comes from Mapillary's detections (scripts/fetch_vilnius_mapillary.py ->
data/lithuania/city/vilnius_mapillary_signs.npz: 101k signs with their facing), turned into Lithuanian KET signs by
data/lithuania/city/ket_map.json (tools/lt_signs_catalog.py). Per tile (blockworker / earthd, AFTER vilniustrolley.tile
and thin_poles, so only surviving poles carry signs):

  1. the detections in and around the tile (grid buckets, O(1) per tile), already merged at load: the same sign
     within CLUSTER_M and FACING_DEG is one sign (mean position, circular-mean facing);
  2. kerb snap: a sign inside a carriageway or nearer than KERB_MIN_M to its edge moves out to KERB_MIN_M; a sign that
     would move further than SNAP_MAX_M is dropped (logged as unsnappable); signs further than OFF_ROAD_M from any
     carriageway keep their spot;
  3. facing: the road's tangent direction (either way) nearest Mapillary's facing; off by more than FACING_WARN_DEG
     counts as a heading warning (the road wins);
  3b. footprints: a sign inside a building (0.30 m wall buffer) goes back to the kerb when that is within 4 m, else is
     dropped; a sign more than 4.5 m from every carriageway is dropped (buildings.near_rings, same rings as the walls);
  4. mounts: a surviving trolley pole / street light / utility pole within STRAP_M -> plates strapped on it (clamp);
     otherwise a slim post, RAL 9004 black in the heritage / central districts, galvanised elsewhere (tall 4.4 m posts
     on primary / trunk / motorway); overhead lane arrows (507/508/511/512) and crossings (533a) over wide arterials
     hang from cantilever_heavy (motorways: gantry_portal);
  5. stacks: signs within STACK_M of each other share one mount, at most MAX_STACK plates, the top plate centred at
     TOP_Z (TOP_Z_TALL on arterials / tall posts), gaps GAP_M (GAP_SUB_M under the main plate a sub-plate belongs to),
     a JUDU paid-parking plate under P 528 in the heritage (red zone) and central (yellow zone) districts, 534a
     back-to-back with every 533a;
  6. standalone microdistrict posts get a +-1..3 deg blake2b yaw jitter (rigid elsewhere).

Stock signs: signstream skips roadsigns / speedsigns inside the box while this is on (replaces()); highwaysigns,
dirsigns and townsigns stay (Rapolas: keep the OSM destination boards).

BNE_VILNIUS_SIGNS=off turns the whole thing off (stock signs back); =<path> uses another npz.
"""
import hashlib
import json
import logging
import math
import os
import threading

import numpy as np

log = logging.getLogger("earthd.vilniussigns")

ENV = "BNE_VILNIUS_SIGNS"
VERSION = "vsigns-v1"
PREFIX = "lts_"
LT_BOX = (54.57, 25.02, 54.83, 25.48)
_NPZ = ("data", "lithuania", "city", "vilnius_mapillary_signs.npz")
_POINTS_NPZ = ("data", "lithuania", "city", "vilnius_mapillary_points.npz")
_MAP = ("data", "lithuania", "city", "ket_map.json")
_MANIFEST = ("mod", "beamng_earth", "levels", "beamng_earth", "art", "shapes", "beamngEarth", "lt_signs",
             "lt_signs_manifest.json")

CLUSTER_M, FACING_DEG = 3.5, 35.0      # same sign seen again within 3.5 m (per-class sign/pole dedup)
MARKING_DEDUP_M = 1.8                  # same-carriageway lane arrow / marking dedup (<= 1.8 m)
_POINTS_CLUTTER_EXACT = frozenset({
    "object--sign--advertisement", "object--street-light", "object--trash-can",
    "object--catch-basin", "object--fire-hydrant", "object--junction-box",
    "object--bench", "object--mailbox", "object--parking-meter",
    "construction--flat--driveway", "marking--discrete--other-marking",
})
KERB_MIN_M, SNAP_MAX_M, OFF_ROAD_M = 0.55, 3.5, 15.0
FACING_WARN_DEG = 25.0
GHOST_M = 30.0                # the neighbour tiles' signs this near the border are seen (not emitted) so no pair doubles
ALIGN_REACH_M = 10.0          # how far a corner sign may belong to the crossing street
STRAP_M, STACK_M, MAX_STACK = 4.5, 2.2, 3         # stack nearby sidewalk signs within 2.2 m on one post
POST_POLE_M = 3.05                 # no standalone post within this of a pole (3.0 m + the rows' 1 cm rounding)
SUB_REACH_M = 3.0                  # a lone sub-plate joins a main plate this near
BUILDING_BUF_M, SNAP_BACK_M, OFF_ROAD_MAX_M = 0.30, 4.0, 4.5
PAIR_M, PAIR_DEG = 2.0, 25.0       # opposite-facing stacks this near share one post, back to back
TOP_Z, TOP_Z_TALL = 2.35, 3.60
GAP_M, GAP_SUB_M = 0.06, 0.03
MIN_BOTTOM_M = 0.9
CLEAR_WARN_M = 0.35
ARTERIAL = {"primary", "trunk", "motorway", "primary_link", "trunk_link", "motorway_link"}
OVERHEAD_KEYS = {"k507", "k508", "k511", "k512"}
OVERHEAD_HALF_M = 5.0             # a carriageway at least this half-wide (>= 3 lanes) gets the overhead arm
STRAP_BIG = ("lt_trolley_pole",)  # (prefix) Pass 1 poles: r 0.17-0.19 -> clamp; others -> clamp_s
STRAP_GROUPS = {"lt_trolley_pole", "lt_trolley_pole_lamp", "lt_trolley_pole_lamp2", "lt_tl_pole_straight",
                "lt_tl_pole_cantilever", "lt_tl_pole_cantilever_r", "streetlight", "eu_lamp_steel",
                "eu_lamp_concrete", "pole", "pole_concrete_recessed", "eu_wood_pole", "fr_wood_pole", "polelamp", "fr_lantern",
                "trolley_pole"}
STRAP_PREFIXES = ("eu_pole_",)
CLAMP = {"clamp": 0.215, "clamp_s": 0.13}          # the pole axis behind the plate's back (m)
HEAVY_HANG = ((3.5, -0.08), (6.0, -0.08))          # cantilever_heavy: plate spots (local x, y), z HEAVY_Z
HEAVY_Z, GANTRY_Z, GANTRY_Y, GANTRY_SPAN = 6.0, 6.2, -0.36, 11.0
BACK_TO_BACK_Y = 0.06             # a back-to-back plate's origin behind the front one's (post diameter)
JUDU = {"heritage": "kjudu_raudona", "central": "kjudu_geltona"}


def _on():
    return os.environ.get(ENV, "").strip().lower() != "off"


def _repo():
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))         # BeamNG.Earth/


def _find(rel):
    here = _repo()
    for base in (os.path.dirname(here), here):
        cand = os.path.join(base, *rel)
        if os.path.isfile(cand):
            return cand
    return ""


def paths():
    env = os.environ.get(ENV, "").strip()
    npz = env if env and env.lower() != "off" else _find(_NPZ)
    return npz, _find(_MAP), _find(_MANIFEST)


def key():
    """revisit.code_key part: the version and the data files' hashes (road tiles are made again when any changes)."""
    if not _on():
        return ""
    h = hashlib.sha1(VERSION.encode())
    for p in paths():
        try:
            with open(p, "rb") as fh:
                h.update(fh.read())
        except OSError:
            h.update(b"-none")
    return VERSION + h.hexdigest()[:16]


# ---------------------------------------------------------------- data (loaded once, clustered, bucketed)
_LOCK = threading.Lock()
_STATE = None
_POINTS_STATE = None
GRID_DEG = 0.004                   # bucket size (~440 x 260 m)


def _sign_exclusive_family(key: str) -> str:
    """Return mutually-exclusive family ID for signs that cannot coexist on the same pole/facing
    (e.g., conflicting speed limits k329_*), or '' for stackable signs (pedestrians-crossing + no-entry)."""
    k = str(key or "").lower()
    if k.startswith("k329") or "speed" in k:
        return "speed_limit"
    return ""


def _resolve_exclusive_sign_conflicts(clusters: list) -> list:
    """Resolve ONLY mutually-exclusive sign families within CLUSTER_M & FACING_DEG using relative recency
    (highest last_seen_at), preserving all legitimately stackable / back-to-back signs."""
    if not clusters:
        return clusters
    lat0 = 54.69
    kx = 111320.0 * math.cos(math.radians(lat0))
    # clusters entries: (lat, lon, key, facing, n, last_seen)
    fam_cells: dict = {}
    for idx, c in enumerate(clusters):
        fam = _sign_exclusive_family(c[2])
        if not fam:
            continue
        x, y = (c[1] - 25.28) * kx, (c[0] - lat0) * 110574.0
        fam_cells.setdefault((fam, int(x // CLUSTER_M), int(y // CLUSTER_M)), []).append((idx, x, y))
    drop = set()
    for (fam, cx, cy), items in fam_cells.items():
        neigh = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                neigh.extend(fam_cells.get((fam, cx + dx, cy + dy), ()))
        for idx, x, y in items:
            if idx in drop:
                continue
            c_i = clusters[idx]
            for jdx, xj, yj in neigh:
                if jdx <= idx or jdx in drop:
                    continue
                c_j = clusters[jdx]
                if c_i[2] == c_j[2]:
                    continue
                if math.hypot(xj - x, yj - y) <= CLUSTER_M and _adiff(c_j[3], c_i[3]) <= FACING_DEG:
                    # Keep the more recently seen sign (relative recency, no hardcoded year cutoff)
                    if c_j[5] > c_i[5]:
                        drop.add(idx)
                        break
                    else:
                        drop.add(jdx)
    return [c for i, c in enumerate(clusters) if i not in drop]


def _classify_point_vocab(vals) -> np.ndarray:
    """Map Mapillary point vocab strings -> compact uint8 kind (0=clutter/drop, 1=tl, 2=xwalk/stop/yield, 3=arrow/bike)."""
    out = np.zeros(len(vals), dtype=np.uint8)
    for i, raw_v in enumerate(vals):
        v = str(raw_v)
        if v in _POINTS_CLUTTER_EXACT:
            continue
        if v.startswith("object--traffic-light--"):
            out[i] = 1
        elif (v == "construction--flat--crosswalk-plain"
              or v == "marking--discrete--crosswalk-zebra"
              or v == "marking--discrete--stop-line"
              or v.startswith("marking--discrete--give-way-")):
            out[i] = 2
        elif v.startswith("marking--discrete--arrow--") or v == "marking--discrete--symbol--bicycle":
            out[i] = 3
    return out


def _dedup_points_arrays(lat: np.ndarray, lon: np.ndarray, kind: np.ndarray, val_idx: np.ndarray,
                         last_seen: np.ndarray, lat0: float = 54.69) -> np.ndarray:
    """Fast grid-cell per-class spatial dedup returning boolean keep mask.
    3.5 m for traffic lights (kind=1), 1.8 m for lane markings/arrows (kind=2,3). Never drops by age."""
    n = len(lat)
    if n == 0:
        return np.zeros(0, dtype=bool)
    kx = 111320.0 * math.cos(math.radians(lat0))
    x = (lon - 25.28) * kx
    y = (lat - lat0) * 110574.0
    # Prefer most recently seen when two detections of the same class fall in the same cell
    order = np.argsort(-last_seen, kind="mergesort")
    keep = np.zeros(n, dtype=bool)
    seen: dict = {}
    for idx in order:
        k = int(kind[idx])
        rad = CLUSTER_M if k == 1 else MARKING_DEDUP_M
        cx, cy = int(x[idx] // rad), int(y[idx] // rad)
        key = (k, int(val_idx[idx]) if k == 3 else 0, cx, cy)
        if key not in seen:
            seen[key] = True
            keep[idx] = True
    return keep


def load_points():
    """Lazy, RAM-safe loader for vilnius_mapillary_points.npz (road-tile workers only).
    Filters 799k raw points via NumPy boolean mask before creating any Python objects."""
    global _POINTS_STATE
    with _LOCK:
        p = _find(_POINTS_NPZ)
        stamp = os.path.getmtime(p) if p and os.path.exists(p) else None
        if _POINTS_STATE is not None and _POINTS_STATE[0] == stamp:
            return _POINTS_STATE[1]
        data = {
            "lat": np.zeros(0, dtype=np.float64),
            "lon": np.zeros(0, dtype=np.float64),
            "kind": np.zeros(0, dtype=np.uint8),
            "val_idx": np.zeros(0, dtype=np.int16),
            "last_seen": np.zeros(0, dtype=np.int64),
            "values": [],
            "buckets": {},
        }
        if p and os.path.exists(p):
            z = np.load(p)
            vocab = [str(v) for v in z["values"]]
            vkind = _classify_point_vocab(vocab)
            pk = vkind[z["value"]]
            mask = pk > 0
            if np.any(mask):
                lat = z["lat"][mask].astype(np.float64, copy=False)
                lon = z["lon"][mask].astype(np.float64, copy=False)
                kind = pk[mask]
                val_idx = z["value"][mask].astype(np.int16, copy=False)
                lseen = z["last_seen"][mask].astype(np.int64, copy=False) if "last_seen" in z.files else np.zeros(len(lat), dtype=np.int64)
                keep = _dedup_points_arrays(lat, lon, kind, val_idx, lseen)
                lat, lon, kind, val_idx, lseen = lat[keep], lon[keep], kind[keep], val_idx[keep], lseen[keep]
                b: dict = {}
                bi = np.floor(lat / GRID_DEG).astype(np.int32)
                bj = np.floor(lon / GRID_DEG).astype(np.int32)
                for idx in range(len(lat)):
                    b.setdefault((int(bi[idx]), int(bj[idx])), []).append(idx)
                data["lat"] = lat
                data["lon"] = lon
                data["kind"] = kind
                data["val_idx"] = val_idx
                data["last_seen"] = lseen
                data["values"] = vocab
                data["buckets"] = {k: np.asarray(v, dtype=np.int32) for k, v in b.items()}
                log.info("vilnius mapillary points: %d raw -> %d whitelisted -> %d deduped",
                         len(pk), int(mask.sum()), len(lat))
        _POINTS_STATE = (stamp, data)
        return data


def near_points(data, la0: float, lo0: float, la1: float, lo1: float, kind: int | None = None):
    """Bucket lookup returning indices of whitelisted Mapillary points inside [la0..la1, lo0..lo1]."""
    out = []
    for i in range(int(la0 // GRID_DEG), int(la1 // GRID_DEG) + 1):
        for j in range(int(lo0 // GRID_DEG), int(lo1 // GRID_DEG) + 1):
            idx = data["buckets"].get((i, j))
            if idx is not None:
                out.append(idx)
    if not out:
        return np.zeros(0, dtype=np.int32)
    idx = np.concatenate(out)
    m = ((data["lat"][idx] >= la0) & (data["lat"][idx] <= la1) &
         (data["lon"][idx] >= lo0) & (data["lon"][idx] <= lo1))
    if kind is not None:
        m &= (data["kind"][idx] == int(kind))
    return idx[m]


def _circ_mean(deg):
    r = np.radians(deg)
    return math.degrees(math.atan2(float(np.sin(r).mean()), float(np.cos(r).mean()))) % 360.0


def _adiff(a, b):
    return abs((a - b + 180.0) % 360.0 - 180.0)


def cluster(lat, lon, keys, facing, last_seen=None, lat0=54.69):
    """Merge detections of the same key within CLUSTER_M and FACING_DEG (greedy, deterministic order).
    Returns (lat, lon, key, facing, members, max_last_seen)."""
    kx = 111320.0 * math.cos(math.radians(lat0))
    x, y = (lon - 25.28) * kx, (lat - lat0) * 110574.0
    lseen = np.asarray(last_seen, dtype=np.int64) if last_seen is not None else np.zeros(len(x), dtype=np.int64)
    cell = {}
    for i in range(len(x)):
        cell.setdefault((keys[i], int(x[i] // CLUSTER_M), int(y[i] // CLUSTER_M)), []).append(i)
    used = np.zeros(len(x), bool)
    out = []
    for i in np.lexsort((y, x)):
        if used[i]:
            continue
        k, cx, cy = keys[i], int(x[i] // CLUSTER_M), int(y[i] // CLUSTER_M)
        grp = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for j in cell.get((k, cx + dx, cy + dy), ()):
                    if not used[j] and math.hypot(x[j] - x[i], y[j] - y[i]) <= CLUSTER_M \
                            and _adiff(facing[j], facing[i]) <= FACING_DEG:
                        grp.append(j)
        used[grp] = True
        g = np.array(grp)
        out.append((float(lat[g].mean()), float(lon[g].mean()), k, _circ_mean(facing[g]), len(g), int(lseen[g].max())))
    return out


def load():
    """{'lat','lon','key' (str array),'facing' (math deg: the sign's front looks this way),'n','buckets','manifest',
    'signs' (ket_map signs), 'stats'}"""
    global _STATE
    with _LOCK:
        npz, kmap, man = paths()
        stamp = tuple(os.path.getmtime(p) if p and os.path.exists(p) else None for p in (npz, kmap, man))
        if _STATE is not None and _STATE[0] == stamp:
            return _STATE[1]
        data = {"lat": np.zeros(0), "lon": np.zeros(0), "key": np.zeros(0, dtype=object), "facing": np.zeros(0),
                "n": np.zeros(0, int), "buckets": {}, "manifest": {}, "signs": {}, "stats": {}}
        if npz and kmap:
            with open(kmap, encoding="utf-8") as fh:
                km = json.load(fh)
            data["signs"] = km["signs"]
            z = np.load(npz)
            vals = z["values"]
            mly = km["mly"]
            vkey = np.array([mly.get(str(v), "") for v in vals], dtype=object)
            keys = vkey[z["value"]]
            keep = keys != ""
            comp = z["aligned_direction"] if "aligned_direction" in z.files else np.full(len(keys), np.nan)
            facing = (90.0 - np.nan_to_num(comp.astype(np.float64), nan=0.0)) % 360.0     # compass -> math
            lseen = z["last_seen"][keep] if "last_seen" in z.files else None
            cl = cluster(z["lat"][keep], z["lon"][keep], keys[keep], facing[keep], last_seen=lseen)
            cl = _resolve_exclusive_sign_conflicts(cl)
            data["lat"] = np.array([c[0] for c in cl])
            data["lon"] = np.array([c[1] for c in cl])
            data["key"] = np.array([c[2] for c in cl], dtype=object)
            data["facing"] = np.array([c[3] for c in cl])
            data["n"] = np.array([c[4] for c in cl])
            b = {}
            for i, (la, lo) in enumerate(zip(data["lat"], data["lon"])):
                b.setdefault((int(la // GRID_DEG), int(lo // GRID_DEG)), []).append(i)
            data["buckets"] = {k: np.array(v) for k, v in b.items()}
            data["stats"] = dict(detections=int(len(keys)), mapped=int(keep.sum()), signs=len(cl))
            log.info("vilnius signs: %d detections, %d mapped to KET, %d signs after the %.1f m merge",
                     len(keys), int(keep.sum()), len(cl), CLUSTER_M)
        if man:
            with open(man, encoding="utf-8") as fh:
                data["manifest"] = json.load(fh)
        _STATE = (stamp, data)
        return data


def near(data, la0, lo0, la1, lo1):
    """Indices of the signs inside the lat/lon box (bucket lookup)."""
    out = []
    for i in range(int(la0 // GRID_DEG), int(la1 // GRID_DEG) + 1):
        for j in range(int(lo0 // GRID_DEG), int(lo1 // GRID_DEG) + 1):
            idx = data["buckets"].get((i, j))
            if idx is not None:
                out.append(idx)
    if not out:
        return np.zeros(0, int)
    idx = np.concatenate(out)
    m = ((data["lat"][idx] >= la0) & (data["lat"][idx] <= la1) & (data["lon"][idx] >= lo0)
         & (data["lon"][idx] <= lo1))
    return idx[m]


# ---------------------------------------------------------------- placement (pure: testable without a frame)
def _h01(*parts):
    return int.from_bytes(hashlib.blake2b("|".join(map(str, parts)).encode(), digest_size=4).digest(), "big") / 2 ** 32


def front_yaw(h):
    """Row yaw whose model front (local -Y) looks along heading h (vilniusprops / vilniusads' rule)."""
    return (h + 90.0) % 360.0


def _rot(yaw, lx, ly):
    t = math.radians(yaw)
    return lx * math.cos(t) - ly * math.sin(t), lx * math.sin(t) + ly * math.cos(t)


def _order(key, signs):
    code = str(signs.get(key, {}).get("code", "9"))
    role = signs.get(key, {}).get("role", "sign")
    if role in ("sub", "judu"):
        return 9
    return {"2": 0, "3": 1, "1": 2, "4": 3, "5": 4}.get(code[:1], 5)


MOUNT_PREFIXES = (PREFIX + "post_", PREFIX + "clamp", PREFIX + "frame_", PREFIX + "cantilever", PREFIX + "gantry")


def is_mount(group):
    return str(group).startswith(MOUNT_PREFIXES)


def is_strap_pole(group):
    g = str(group)
    return g in STRAP_GROUPS or g.startswith(STRAP_PREFIXES)


def _bump(st, own, k, n=1):
    if own:
        st.bump(k, n)


def _axis_dev(tx, ty, fac):
    h = math.degrees(math.atan2(ty, tx)) % 180.0
    f = fac % 180.0
    return min(abs(h - f), 180.0 - abs(h - f))


def _aligned(roads, x, y, fac, reach=ALIGN_REACH_M):
    """roads.nearest's answer for the nearest carriageway whose axis is within FACING_WARN_DEG of the facing."""
    a = getattr(roads, "a", None)
    if a is None or not len(a):
        return None
    p = np.array([x, y])
    t = np.clip(((p - a) * roads.ab).sum(1) / roads.len2, 0.0, 1.0)
    c = a + t[:, None] * roads.ab
    e = np.hypot(c[:, 0] - x, c[:, 1] - y) - roads.half
    span = np.sqrt(roads.len2)
    h = np.degrees(np.arctan2(roads.ab[:, 1], roads.ab[:, 0])) % 180.0
    f = fac % 180.0
    dev = np.minimum(np.abs(h - f), 180.0 - np.abs(h - f))
    e = np.where((dev <= FACING_WARN_DEG) & (e <= reach), e, np.inf)
    k = int(np.argmin(e))
    if not np.isfinite(e[k]):
        return None
    tx, ty = float(roads.ab[k, 0] / span[k]), float(roads.ab[k, 1] / span[k])
    side = 1.0 if ((x - c[k, 0]) * -ty + (y - c[k, 1]) * tx) >= 0 else -1.0
    return float(e[k]), float(c[k, 0]), float(c[k, 1]), tx, ty, float(roads.half[k]), str(roads.cls[k]), side


def _snap(roads, x, y, n):
    """(x, y, n, moved) with (x, y) at least KERB_MIN_M outside every carriageway (moved out from n's kerb when it was
    nearer), or None when that takes more than SNAP_MAX_M or lands in another carriageway."""
    if n is None:
        return x, y, None, False
    e, cx, cy, tx, ty, half, cls, side = n
    moved = False
    if e < KERB_MIN_M:
        if KERB_MIN_M - e > SNAP_MAX_M:
            return None
        nx, ny = -ty * side, tx * side
        x, y = cx + nx * (half + KERB_MIN_M), cy + ny * (half + KERB_MIN_M)
        moved = True
    near = roads.nearest(x, y, KERB_MIN_M)
    if near is not None and near[0] < KERB_MIN_M - 0.05:
        return None
    return x, y, n, moved


class Rings:
    """The buildings' outer rings (k, 2) with their boxes kept, so a point test touches only the rings near it."""

    def __init__(self, rings):
        self.rings = [np.asarray(r, np.float64) for r in rings if len(r) >= 3]
        if self.rings:
            self.mn = np.array([r.min(axis=0) for r in self.rings])
            self.mx = np.array([r.max(axis=0) for r in self.rings])
        else:
            self.mn = self.mx = np.zeros((0, 2))

    def __bool__(self):
        return bool(self.rings)

    def hit(self, x, y, buf=0.0):
        m = (self.mn[:, 0] - buf <= x) & (self.mx[:, 0] + buf >= x) & (self.mn[:, 1] - buf <= y) & (self.mx[:, 1] + buf >= y)
        for k in np.flatnonzero(m):
            r = self.rings[k]
            xs, ys = r[:, 0], r[:, 1]
            x2, y2 = np.roll(xs, -1), np.roll(ys, -1)
            cond = (ys > y) != (y2 > y)
            with np.errstate(divide="ignore", invalid="ignore"):
                xi = (x2 - xs) * (y - ys) / (y2 - ys) + xs
            if int(np.count_nonzero(cond & (x < xi))) % 2 == 1:
                return True
            if buf > 0.0:
                dx, dy = x2 - xs, y2 - ys
                t = np.clip(((x - xs) * dx + (y - ys) * dy) / np.maximum(dx * dx + dy * dy, 1e-9), 0.0, 1.0)
                if float(np.min(np.hypot(xs + t * dx - x, ys + t * dy - y))) < buf:
                    return True
        return False


def in_building(rings, x, y, buf=0.0):
    """(x, y) inside one of the rings (a Rings, or a list of (k, 2) arrays), or within buf m of its wall."""
    if not isinstance(rings, Rings):
        rings = Rings(rings)
    return rings.hit(x, y, buf)


def _edge_dist(roads, x, y):
    n = roads.nearest(x, y, OFF_ROAD_M) if roads is not None else None
    return 1e9 if n is None else n[0]


def _kerb_spot(roads, x, y, reach):
    """(x, y, n) at KERB_MIN_M outside the carriageway nearest to (x, y), when that is within reach m of it, else None."""
    n = roads.nearest(x, y, reach + 1.0) if roads is not None else None
    if n is None:
        return None
    e, cx, cy, tx, ty, half, cls, side = n
    nx, ny = -ty * side, tx * side
    nx2, ny2 = cx + nx * (half + KERB_MIN_M), cy + ny * (half + KERB_MIN_M)
    if math.hypot(nx2 - x, ny2 - y) > reach:
        return None
    near = roads.nearest(nx2, ny2, KERB_MIN_M)
    if near is not None and near[0] < KERB_MIN_M - 0.05:
        return None
    return nx2, ny2, n


class Stats(dict):
    def bump(self, k, n=1):
        self[k] = self.get(k, 0) + n


def place(cands, roads, poles, district_of, signs, heights, stats=None, rings=None, mask=None):
    """cands: [(x, y, key, facing deg, id)] in the tile frame; roads: vilniusprops.Roads; poles: [(x, y, group)];
    district_of(x, y); signs: ket_map signs; heights: model -> catalog height. Returns rows (no z yet: z holds the
    height above ground) [[group, x, y, dz, yaw, 1.0, height, 0.0]] and fills stats. rings: the buildings' outer rings
    (k, 2) near the tile: no sign inside one (BUILDING_BUF_M wall buffer) or further than OFF_ROAD_MAX_M from a road."""
    st = stats if stats is not None else Stats()
    if rings is not None and not isinstance(rings, Rings):
        rings = Rings(rings)
    pts = []
    for cand in cands:
        x0, y0, k, fac0, sid = cand[:5]
        own = cand[5] if len(cand) > 5 else True
        n0 = roads.nearest(x0, y0, OFF_ROAD_M) if roads is not None else None
        tries = [n0]
        if n0 is not None and _axis_dev(n0[3], n0[4], fac0) > FACING_WARN_DEG:
            al = _aligned(roads, x0, y0, fac0)           # a sign at a corner faces the crossing street's traffic
            if al is not None:
                tries.insert(0, al)
        got = None
        for n in tries:
            got = _snap(roads, x0, y0, n)
            if got is not None:
                break
        if got is None:
            _bump(st, own, "dropped_unsnappable")
            continue
        x, y, n, moved = got
        if mask is not None:
            status, mx, my = mask.relocate_to_curb(x, y, margin_m=0.40, target_offset_m=KERB_MIN_M, max_shift_m=SNAP_MAX_M)
            if status == "dropped" or mx is None or my is None:
                _bump(st, own, "dropped_unsnappable")
                continue
            if status == "relocated":
                x, y, moved = mx, my, True
        ed = _edge_dist(roads, x, y) if n is not None else 1e9
        if ed > OFF_ROAD_MAX_M:                                          # a sign far from every street: not ours
            _bump(st, own, "dropped_off_road")
            if ed <= 8.0:
                _bump(st, own, "  of which within 8 m of a road")
            continue
        if rings and in_building(rings, x, y, BUILDING_BUF_M):          # inside a house: back to the kerb, or gone
            back = _kerb_spot(roads, x, y, SNAP_BACK_M)
            if back is None or in_building(rings, back[0], back[1], BUILDING_BUF_M):
                _bump(st, own, "dropped_in_building")
                continue
            x, y, n = back
            moved = True
            _bump(st, own, "snapped_back_from_building")
        if moved:
            _bump(st, own, "snapped")
        cls, half, kerb, fac = "", 0.0, None, fac0
        if n is not None:
            e, cx, cy, tx, ty, half, cls, side = n
            if roads.nearest(x, y, 2.0) is not None and roads.nearest(x, y, 2.0)[0] < CLEAR_WARN_M:
                _bump(st, own, "clearance_warn")
            h1 = math.degrees(math.atan2(ty, tx)) % 360.0
            fac = min((h1, (h1 + 180.0) % 360.0), key=lambda a: _adiff(a, fac0))
            if _adiff(fac, fac0) > FACING_WARN_DEG:
                _bump(st, own, "heading_warn")
            kerb = (cx, cy, -ty * side, tx * side, half)
        pts.append(dict(x=x, y=y, k=k, f=fac, id=sid, cls=str(cls), half=float(half), kerb=kerb, own=own))
    # duplicates left after the kerb snap (two clusters now on one spot)
    keep = []
    for p in pts:
        if any(q["k"] == p["k"] and math.hypot(q["x"] - p["x"], q["y"] - p["y"]) < CLUSTER_M
               and _adiff(q["f"], p["f"]) <= FACING_DEG for q in keep):
            st.bump("dropped_duplicate")
            continue
        keep.append(p)
    # a 533a already detected facing the other way on the same spot: that is the back-to-back twin this module adds
    keep2 = []
    for p in keep:
        if p["k"] in ("k533a", "k534a") and any(q["k"] in ("k533a", "k534a") and _adiff(q["f"], p["f"]) > 180.0 - FACING_DEG
                                               and math.hypot(q["x"] - p["x"], q["y"] - p["y"]) <= STACK_M
                                               for q in keep2):
            st.bump("merged_back_to_back")
            continue
        keep2.append(p)
    keep = keep2
    # stacks: same facing within STACK_M share a mount
    stacks = []
    for p in sorted(keep, key=lambda q: (_order(q["k"], signs), q["id"])):
        for s in stacks:
            a = s[0]
            if math.hypot(a["x"] - p["x"], a["y"] - p["y"]) <= STACK_M and _adiff(a["f"], p["f"]) <= FACING_DEG:
                s.append(p)
                break
        else:
            stacks.append([p])
    # a lone sub-plate: under the nearest main within STRAP_M facing the same way, else dropped
    mains = [s for s in stacks if _order(s[0]["k"], signs) < 9]
    for s in [s for s in stacks if _order(s[0]["k"], signs) == 9]:
        best = min(mains, key=lambda m: math.hypot(m[0]["x"] - s[0]["x"], m[0]["y"] - s[0]["y"]), default=None)
        if best is not None and math.hypot(best[0]["x"] - s[0]["x"], best[0]["y"] - s[0]["y"]) <= SUB_REACH_M \
                and _adiff(best[0]["f"], s[0]["f"]) <= FACING_DEG:
            best.extend(s)
        else:
            st.bump("dropped_lone_subplate", len(s))
        stacks.remove(s)
    # two opposite-facing stacks within PAIR_M, no pole near: one post, the second stack's plates on its back side
    stacks.sort(key=lambda s: (s[0]["id"], s[0]["k"]))
    for a_ in list(stacks):
        if a_ not in stacks or a_[0].get("back") or a_[0]["kerb"] is None and False:
            continue
        pa = a_[0]
        if pa["cls"] in ARTERIAL and pa["half"] >= OVERHEAD_HALF_M and (pa["k"] in OVERHEAD_KEYS or pa["k"] == "k533a"):
            continue
        if any(math.hypot(px - pa["x"], py - pa["y"]) <= STRAP_M for px, py, _ in poles):
            continue
        for b_ in stacks:
            if b_ is a_ or b_[0].get("back"):
                continue
            pb = b_[0]
            if math.hypot(pa["x"] - pb["x"], pa["y"] - pb["y"]) <= PAIR_M and abs(_adiff(pa["f"], pb["f"]) - 180.0) <= PAIR_DEG:
                if pb["cls"] in ARTERIAL and pb["half"] >= OVERHEAD_HALF_M and (pb["k"] in OVERHEAD_KEYS or pb["k"] == "k533a"):
                    continue
                pa["back"] = b_
                stacks.remove(b_)
                _bump(st, pa["own"], "shared_back_to_back_post")
                break
    rows = []
    used_poles = {}
    seen = {}
    straps = set()
    for s in stacks:
        mst = st if s[0]["own"] else Stats()       # ghosts (the neighbour tile's signs near the border) shape the result only
        got = _accept(_mount(s, poles, used_poles, district_of, signs, heights, mst, roads), seen, mst, signs, heights)
        if got and rings and any(in_building(rings, r[1], r[2], BUILDING_BUF_M) for r in got):
            mst.bump("dropped_in_building", len([r for r in got if not is_mount(r[0])]))
            got = []
        if got and s[0]["own"]:
            for r in got:
                if r[0].startswith(PREFIX + "post_"):
                    st.bump("mount_post")
                elif r[0].startswith((PREFIX + "cantilever", PREFIX + "gantry")):
                    st.bump("mount_overhead")
            for sp in {(r[1], r[2]) for r in got if r[0].startswith(PREFIX + "clamp")}:
                if sp not in straps:                  # a pole carrying two stacks of one facing counts once
                    straps.add(sp)
                    st.bump("mount_pole")
            rows.extend(got)
    st.bump("signs_placed", sum(1 for r in rows if not is_mount(r[0])))
    return rows


def _row(model, x, y, dz, yaw, heights):
    return [PREFIX + model, round(x, 2), round(y, 2), round(dz, 3), round(yaw % 360.0, 1), 1.0,
            float(heights.get(model, 1.0)), 0.0]


def _mount(stack, poles, used_poles, district_of, signs, heights, st, roads=None):
    a = stack[0]
    x, y, fac = a["x"], a["y"], a["f"]
    yaw = front_yaw(fac)
    dist = district_of(x, y)
    arterial = a["cls"] in ARTERIAL
    # ---- overhead: lane arrows / crossings over a wide arterial
    if a["kerb"] is not None and arterial and a["half"] >= OVERHEAD_HALF_M \
            and (a["k"] in OVERHEAD_KEYS or a["k"] == "k533a"):
        return _overhead(stack, a, signs, heights, st)
    stack = sorted(stack, key=lambda p: _order(p["k"], signs))
    plates = [p["k"] for p in stack]
    if "k528" in plates and dist in JUDU and JUDU[dist] not in plates:
        plates.insert(plates.index("k528") + 1, JUDU[dist])
    if len(plates) > MAX_STACK:
        st.bump("dropped_stack_overflow", len(plates) - MAX_STACK)
        plates = plates[:MAX_STACK]
    # ---- pole strap
    # nearest surviving pole within STRAP_M whose strap spot stays off the carriageway; a pole already carrying a stack
    # facing the same way takes this one's plates under those (one stack per pole and facing)
    pole = None
    near_p = sorted((math.hypot(px - x, py - y), i, px, py, grp) for i, (px, py, grp) in enumerate(poles)
                    if math.hypot(px - x, py - y) <= STRAP_M)
    for d_, i, px, py, grp in near_p:
        clamp = "clamp" if str(grp).startswith(STRAP_BIG) else "clamp_s"
        bx, by = _rot(yaw, 0.0, CLAMP[clamp])
        if roads is not None:
            nn = roads.nearest(px - bx, py - by, KERB_MIN_M)
            if nn is not None and nn[0] < KERB_MIN_M - 0.05:
                continue
        pole = (d_, i, px, py, grp)
        break
    if pole is None and any(d_ <= POST_POLE_M for d_, _, _, _, _ in near_p):
        st.bump("dropped_pole_blocked", len(stack))      # a pole within 3 m whose strap spot is in the street: no post beside it
        return []
    rows = []
    top = TOP_Z_TALL if arterial else TOP_Z
    if pole is not None:
        _, i, px, py, grp = pole
        clamp = "clamp" if str(grp).startswith(STRAP_BIG) else "clamp_s"
        bx, by = _rot(yaw, 0.0, CLAMP[clamp])          # the pole axis is CLAMP m behind the plate (local +y)
        x, y = px - bx, py - by
    else:
        tall = arterial
        jit = 0.0
        if dist == "soviet":
            jit = (1.0 + 2.0 * _h01(a["id"], "jit")) * (1 if _h01(a["id"], "sgn") < 0.5 else -1)
        post = ("post_tall_" if tall else "post_") + ("black" if dist in ("heritage", "central") else "galv")
        yaw += jit
        rows.append(_row(post, x, y, 0.0, yaw, heights))
    z = top
    prev = None
    entry = None
    if pole is not None:                # a stack of this facing already on the pole: these plates go under it
        for ent in used_poles.setdefault(pole[1], []):
            if _adiff(ent[0], yaw) <= FACING_DEG:
                entry = ent
                break
        if entry is not None:
            prev, yaw = entry[1], entry[0]
            bx, by = _rot(yaw, 0.0, CLAMP[clamp])
            x, y = pole[2] - bx, pole[3] - by
    for k in plates:
        hm = _plate_h(k, signs, heights)
        if prev is not None:
            sub = signs.get(k, {}).get("role") in ("sub", "judu")
            z = prev - (GAP_SUB_M if sub else GAP_M) - hm / 2.0
        if z - hm / 2.0 < MIN_BOTTOM_M:
            st.bump("dropped_too_low")
            break
        if pole is not None:
            rows.append(_row(clamp, x, y, z, yaw, heights))
        rows.append(_row(k, x, y, z, yaw, heights))
        if k == "k533a":                               # its twin for the other direction, back to back
            bx, by = _rot(yaw, 0.0, BACK_TO_BACK_Y if pole is None else 2 * CLAMP[clamp])
            rows.append(_row("k534a", x + bx, y + by, z, yaw + 180.0, heights))
        prev = z - hm / 2.0
    if pole is not None:
        if entry is None:
            used_poles[pole[1]].append([yaw, prev])
        else:
            entry[1] = prev
    elif a.get("back"):                                  # the opposite-facing stack on the back of the same post
        bplates = [p["k"] for p in sorted(a["back"], key=lambda p: _order(p["k"], signs))]
        if "k528" in bplates and dist in JUDU and JUDU[dist] not in bplates:
            bplates.insert(bplates.index("k528") + 1, JUDU[dist])
        if len(bplates) > MAX_STACK:
            st.bump("dropped_stack_overflow", len(bplates) - MAX_STACK)
            bplates = bplates[:MAX_STACK]
        bx, by = _rot(yaw, 0.0, BACK_TO_BACK_Y)
        zb, pv = top, None
        for k in bplates:
            hm = _plate_h(k, signs, heights)
            if pv is not None:
                sub = signs.get(k, {}).get("role") in ("sub", "judu")
                zb = pv - (GAP_SUB_M if sub else GAP_M) - hm / 2.0
            if zb - hm / 2.0 < MIN_BOTTOM_M:
                st.bump("dropped_too_low")
                break
            rows.append(_row(k, x + bx, y + by, zb, yaw + 180.0, heights))
            pv = zb - hm / 2.0
    return rows


def _units(rows):
    """Split one mount's rows into (bases, [plate units]): a unit is [clamp?, plate, twin?]."""
    base, units = [], []
    pend = []
    for r in rows:
        g = r[0]
        if g in (PREFIX + "clamp", PREFIX + "clamp_s"):
            pend = [r]
        elif is_mount(g):
            base.append(r)
        elif g == PREFIX + "k534a" and units and units[-1][-1][0] == PREFIX + "k533a" \
                and abs(units[-1][-1][3] - r[3]) < 1e-6:
            units[-1].append(r)
        else:
            units.append(pend + [r])
            pend = []
    return base, units


def _accept(rows, seen, st, signs=None, heights=None):
    sid = seen.setdefault("n", [0])
    sid[0] += 1
    sid = sid[0]
    """Drop plates that repeat one already placed (same model within DEDUPE_M and FACING_DEG, or on top of another plate
    at one spot); a mount left without any plate goes too. seen: 3 m grid -> [(group, x, y, yaw, z, half h)]."""
    if not rows:
        return rows
    base, units = _units(rows)
    if not units:
        return rows
    keep = []
    for u in units:
        r = next(q for q in u if not is_mount(q[0]))
        dup = False
        for i in (-1, 0, 1):
            for j in (-1, 0, 1):
                for g, x, y, yaw, z, hh, own in seen.get((int(r[1] // 3) + i, int(r[2] // 3) + j), ()):
                    d = math.hypot(x - r[1], y - r[2])
                    if g == r[0] and d < CLUSTER_M and _adiff(yaw, r[4]) <= FACING_DEG and abs(z - r[3]) < 0.6:
                        dup = True
                    elif own != sid and d < 0.3 and abs(z - r[3]) < hh + 0.15 and _adiff(yaw, r[4]) < 5.0:
                        dup = True
        if dup:
            st.bump("dropped_duplicate_row")
        else:
            keep.append(u)
            seen.setdefault((int(r[1] // 3), int(r[2] // 3)), []).append((r[0], r[1], r[2], r[4], r[3], 0.35, sid))
    if not keep:
        return []
    if len(keep) < len(units) and signs is not None:       # a plate left the stack: close the gap (same mount only)
        ps = [next(q for q in u if not is_mount(q[0])) for u in keep]
        if all(abs(r[1] - ps[0][1]) < 0.3 and abs(r[2] - ps[0][2]) < 0.3 and abs(r[4] - ps[0][4]) < 1e-6 for r in ps):
            prev = None
            for u, r in zip(keep, ps):
                hm = _plate_h(r[0][len(PREFIX):], signs, heights)
                if prev is not None:
                    sub = signs.get(r[0][len(PREFIX):], {}).get("role") in ("sub", "judu")
                    z = prev - (GAP_SUB_M if sub else GAP_M) - hm / 2.0
                    for q in u:
                        q[3] = round(z, 3)
                prev = next(q for q in u if not is_mount(q[0]))[3] - hm / 2.0
    out = list(base)
    for u in keep:
        out.extend(u)
    return out


def _plate_h(k, signs, heights):
    s = signs.get(k, {})
    if "h_m" in s:
        return float(s["h_m"])
    return 2.0 * float(heights.get(k, 0.3))       # plates are centred: catalog height = half the plate


def _overhead(stack, a, signs, heights, st):
    cx, cy, nx, ny, half = a["kerb"]
    fac = a["f"]
    yaw = front_yaw(fac)
    ax, ay = _rot(yaw, 1.0, 0.0)                     # the arm's direction (local +X)
    # the mast on the kerb from which +X points across the carriageway
    sgn = 1.0 if (ax * -nx + ay * -ny) > 0 else -1.0
    mx, my = cx + sgn * nx * (half + 0.8), cy + sgn * ny * (half + 0.8)
    if sgn < 0:
        st.bump("overhead_other_kerb")
    gantry = a["cls"].startswith("motorway")
    rows = [_row("gantry_portal" if gantry else "cantilever_heavy", mx, my, 0.0, yaw, heights)]
    spots = [(2.6, GANTRY_Y, GANTRY_Z), (5.5, GANTRY_Y, GANTRY_Z), (8.4, GANTRY_Y, GANTRY_Z)] if gantry else \
        [(hx, hy, HEAVY_Z) for hx, hy in HEAVY_HANG]
    for (lx, ly, z), p in zip(spots, sorted(stack, key=lambda q: _order(q["k"], signs))):
        dx, dy = _rot(yaw, lx, ly)
        rows.append(_row(p["k"], mx + dx, my + dy, z, yaw, heights))
        if p["k"] == "k533a":
            bx, by = _rot(yaw, lx, ly + 0.10)
            rows.append(_row("k534a", mx + bx, my + by, z, yaw + 180.0, heights))
    return rows


# ---------------------------------------------------------------- the tile glue
_TOTALS = Stats()


def replaces(frame, tx, ty, country):
    """True where this module draws the KET signs instead of roadsigns / speedsigns (signstream)."""
    if (country or "").upper() != "LT" or not _on() or not paths()[0]:
        return False
    try:
        import roads as roadsmod
        b = roadsmod.tile_bbox(tx, ty)
        la, lo, _ = frame.enu_to_geodetic(np.array([b[0], b[2]], np.float64), np.array([b[1], b[3]], np.float64),
                                          np.zeros(2))
        return not (np.max(la) < LT_BOX[0] or np.min(la) > LT_BOX[2] or np.max(lo) < LT_BOX[1]
                    or np.min(lo) > LT_BOX[3])
    except Exception:
        return False


def tile(frame, tx, ty, props, elev, near_roads, country, rings_fn=None):
    """Append the tile's KET sign rows to props (after thin_poles). Returns how many rows."""
    if country != "LT" or not _on():
        return 0
    import roads as roadsmod
    import vilniusprops
    box = roadsmod.tile_bbox(tx, ty)
    la_c, lo_c, _ = frame.enu_to_geodetic(np.array([box[0], box[2], box[0], box[2]], np.float64),
                                          np.array([box[1], box[1], box[3], box[3]], np.float64), np.zeros(4))
    if np.max(la_c) < LT_BOX[0] or np.min(la_c) > LT_BOX[2] or np.max(lo_c) < LT_BOX[1] or np.min(lo_c) > LT_BOX[3]:
        return 0
    data = load()
    if not len(data["lat"]):
        return 0
    mla, mlo = GHOST_M / 110574.0, GHOST_M / (111320.0 * math.cos(math.radians(54.69)))
    idx = near(data, float(np.min(la_c)) - mla, float(np.min(lo_c)) - mlo, float(np.max(la_c)) + mla, float(np.max(lo_c)) + mlo)
    if not len(idx):
        return 0
    e, n, _ = frame.geodetic_to_enu(data["lat"][idx], data["lon"][idx], np.zeros(len(idx)))
    e, n = np.asarray(e, np.float64), np.asarray(n, np.float64)
    inside = (e >= box[0]) & (e < box[2]) & (n >= box[1]) & (n < box[3])      # each sign in exactly one tile
    cands = [(float(x), float(y), str(data["key"][i]), float(data["facing"][i]), int(i), bool(ok))
             for x, y, i, ok in zip(e, n, idx, inside)]
    if not cands:
        return 0
    poles = [(float(r[1]), float(r[2]), r[0]) for r in props if is_strap_pole(r[0])]

    def dist_of(x, y):
        la, lo, _ = frame.enu_to_geodetic(np.array([x]), np.array([y]), np.zeros(1))
        return vilniusprops.district(float(la[0]), float(lo[0]))
    heights = {k[len("bne_lts_"):]: float(v.get("height", 1.0)) for k, v in data["manifest"].items()}
    signs = data["signs"]
    for k, v in data["manifest"].items():
        kk = k[len("bne_lts_"):]
        s = signs.setdefault(kk, {})
        if v.get("h_m"):
            s.setdefault("h_m", v["h_m"])
        if v.get("role"):
            s.setdefault("role", v["role"])
        if v.get("code"):
            s.setdefault("code", str(v["code"]))
    st = Stats()
    try:
        rings = rings_fn() if rings_fn is not None else []
    except Exception as ex:
        log.warning("vilnius signs: tile %s_%s: no building footprints (%s: %s)", tx, ty, type(ex).__name__, ex)
        rings = []
    import carriagewaymask
    mask = carriagewaymask.CarriagewayMask.from_roads(near_roads or (), margin_m=0.40)
    rows = place(cands, vilniusprops.Roads(near_roads or ()), poles, dist_of, signs, heights, st, rings=rings, mask=mask)
    if not rows:
        return 0
    xs = np.array([r[1] for r in rows])
    ys = np.array([r[2] for r in rows])
    la, lo, _ = frame.enu_to_geodetic(xs, ys, np.zeros(len(rows)))
    _, _, z = frame.geodetic_to_enu(la, lo, np.asarray(elev(la, lo), np.float64))
    for r, zz in zip(rows, np.asarray(z, np.float64).ravel()):
        r[3] = round(float(zz) + r[3], 2)
    props.extend(rows)
    for k, v in st.items():
        _TOTALS.bump(k, v)
    log.info("vilnius signs: tile %s_%s: %d candidates -> %d rows %s", tx, ty, len(cands), len(rows),
             {k: v for k, v in sorted(st.items())})
    return len(rows)


def streetscape(frame, tx, ty, md, elev, props, wires, near_roads, country):
    """The shared Vilnius pole / sign pass of a road tile (blockworker and earthd's anchor tiles call this, so the
    two paths stay identical): trolleybus poles + wires, the 20 m pole thinning, then the KET signs."""
    try:
        import vilniustrolley
        vilniustrolley.tile(frame, tx, ty, md, elev, props, wires, near_roads=near_roads)
        if country == "LT" and props:   # (round 47: at least 20 m between guessed lamp posts / utility poles)
            vilniustrolley.thin_poles(props, wires)
    except Exception as ex:
        log.warning("vilnius trolley: tile %s_%s: %s: %s", tx, ty, type(ex).__name__, ex)
    try:                # (P1-B2: Vilnius modular traffic lights before KET signs so signs can strap onto them)
        import vilniustrafficlights
        vilniustrafficlights.tile(frame, tx, ty, props, elev, near_roads, country)
    except Exception as ex:
        log.warning("vilnius traffic lights: tile %s_%s: %s: %s", tx, ty, type(ex).__name__, ex)
    try:
        def rings_fn():             # the buildings' outer rings near the tile (and its ghost margin): no sign inside a house
            import buildings
            return buildings.near_rings(frame, tx, ty, md, margin=GHOST_M + 2.0)
        tile(frame, tx, ty, props, elev, near_roads, country, rings_fn=rings_fn)
    except Exception as ex:
        log.warning("vilnius signs: tile %s_%s: %s: %s", tx, ty, type(ex).__name__, ex)
    try:
        import vilniustrafficlights
        vilniustrafficlights.merge_sign_poles(props)
    except Exception as ex:
        log.warning("vilnius traffic light sign merge: tile %s_%s: %s: %s", tx, ty, type(ex).__name__, ex)
