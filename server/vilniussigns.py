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

v2 (Rapolas 2026-12-16, the all-KET round): ket_map.json carries ~320 keys on two atlas pages; the same code seen again
within ALONG_DEDUP_M along the same kerb is one sign; same-side, same-facing signs within CLUSTER_ALONG_M along the
kerb share one mount of up to MAX_STACK (4) plates, ranked 2xx/1xx > 3xx/4xx > 5xx/7xx with each 8xx plate directly
under its own sign; stacks whose nearest pole (STRAP_M) is the same go onto it together; the top plate rises so the
lowest plate's bottom stays >= MIN_CLEAR_M (tall post when the regular one is too short, a second post SPLIT_M along
when even the tall one is); KET 151 is added BUMP_AHEAD_M before each mapped bump / table (BNE_CALMING) that has no
151 within BUMP_NEAR_M.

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
VERSION = "vsigns-v2"        # (v2 2026-12-16: all-KET catalogue, 4-plate poles, along-road grouping, bump signs)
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
STRAP_M, STACK_M, MAX_STACK = 5.0, 2.2, 4         # (v2: 4 plates per face, poles within 5 m take the stack)
# v2 grouping (Rapolas 2026-12-16): realistic 2-4 plate Vilnius poles instead of lines of single posts along the kerb
ALONG_DEDUP_M, ALONG_LAT_M = 11.0, 2.5    # the same KET code again this far along the kerb (same side, +-35 deg): one sign
CLUSTER_ALONG_M, CLUSTER_LAT_M = 5.0, 2.0  # same side + facing within this along / across the kerb: one pole
MIN_CLEAR_M = 2.0                  # the lowest plate's bottom edge at least this high (the top plate goes up to make room)
SPLIT_M = 1.2                      # a stack too tall for the tallest post: the rest on a second post this far along
POST_CAP_M = 0.05                  # the top plate's top edge at least this far below the post's cap
# bump signs (v2): KET 151 ahead of each mapped bump / hump / table / cushion (BNE_CALMING) with no 151 seen within 20 m
BUMP_KEY, BUMP_NEAR_M, BUMP_AHEAD_M = "k151", 20.0, 12.0
BUMP_KINDS = ("bump", "hump", "table", "cushion", "yes")
POST_POLE_M = 3.05                 # no standalone post within this of a pole (3.0 m + the rows' 1 cm rounding)
SUB_REACH_M = 3.0                  # a lone sub-plate joins a main plate this near
BUILDING_BUF_M, SNAP_BACK_M, OFF_ROAD_MAX_M = 0.30, 4.0, 4.5
PAIR_M, PAIR_DEG = 2.0, 25.0       # opposite-facing stacks this near share one post, back to back
TOP_Z, TOP_Z_TALL = 2.35, 3.60
GAP_M, GAP_SUB_M = 0.06, 0.03
MIN_BOTTOM_M = 0.9
CLEAR_WARN_M = 0.35               # a post nearer than this to a carriageway's edge is dropped (dropped_clearance)
MASK_MARGIN_M = 0.45              # CarriagewayMask margin: relocate_to_curb's, and the final spot's re-check
ARTERIAL = {"primary", "trunk", "motorway", "primary_link", "trunk_link", "motorway_link"}
OVERHEAD_KEYS = {"k507", "k508", "k511", "k512"}
OVERHEAD_APART_M = 60.0           # no second overhead arm of one facing within this (an approach has one)
ISLAND_CLOSE_M = 4.0              # a gap between carriageways up to twice this wide is painted as road (2026-12-23,
OUTER_REACH_M = 25.0              # Naugarduko g.: 33 of 55 posts stood in it): its signs go to the traffic's right kerb,
                                  # at most this far, or nowhere
OVERHEAD_HALF_M = 5.0             # a carriageway at least this half-wide (>= 3 lanes) gets the overhead arm
STRAP_BIG = ("lt_trolley_pole",)  # (prefix) Pass 1 poles: r 0.17-0.19 -> clamp; others -> clamp_s
STRAP_GROUPS = {"lt_tl_live", "lt_trolley_pole", "lt_trolley_pole_lamp", "lt_trolley_pole_lamp2", "lt_tl_pole_straight",
                "lt_tl_pole_cantilever", "lt_tl_pole_cantilever_r", "streetlight", "eu_lamp_steel",
                "eu_lamp_concrete", "pole", "pole_concrete_recessed", "eu_wood_pole", "fr_wood_pole", "polelamp", "fr_lantern",
                "trolley_pole"}
STRAP_PREFIXES = ("eu_pole_",)
# the live traffic-light heads' masts (vilniustrafficlights.tile -> streetscape -> tile(extra_poles)): plates strapped
# there hang above the signal head (round_lt_traffic_lights): bottom >= TL_SIGN_FLOOR_Z, top <= TL_SIGN_CEIL_Z
TL_POLE = "lt_tl_live"
TL_SIGN_FLOOR_Z, TL_SIGN_CEIL_Z = 3.35, 5.15       # (vilniustrafficlights.SIGN_FLOOR_Z / SIGN_CEIL_Z)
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
    """Top-to-bottom rank on a pole (v2, KET hierarchy): 2xx / 1xx, then 3xx / 4xx, then 5xx / 7xx, then the rest;
    8xx plates (and JUDU) 9: they hang directly under the plate they belong to."""
    code = str(signs.get(key, {}).get("code", "9"))
    role = signs.get(key, {}).get("role", "sign")
    if role in ("sub", "judu"):
        return 9
    return {"2": 0, "1": 1, "3": 2, "4": 3, "5": 4, "7": 4}.get(code[:1], 5)


def _along_lat(p, q):
    """(|along|, |across|) of q from p along p's kerb (Euclid distance and 0 without a kerb)."""
    dx, dy = q["x"] - p["x"], q["y"] - p["y"]
    k = p.get("kerb")
    if k is None:
        return math.hypot(dx, dy), 0.0
    nx, ny = k[2], k[3]
    return abs(dx * ny - dy * nx), abs(dx * nx + dy * ny)


def _overhead_ok(p):
    """Lane and direction signs over a wide arterial hang on an arm. (Not the crossing sign: 373 of the city's 417 arms
    carried only one, 2026-12-23; it stands on a post at the kerb as in the street.)"""
    return p["kerb"] is not None and p["cls"] in ARTERIAL and p["half"] >= OVERHEAD_HALF_M and p["k"] in OVERHEAD_KEYS


def _outer_kerb(wide, x, y, fac):
    """(x, y) for a sign standing between carriageways (wide: the mask with those gaps closed): the first spot off the
    road towards the right-hand kerb of the traffic it faces, None when that is over OUTER_REACH_M away."""
    a = math.radians(fac + 180.0)                       # the way that traffic drives; its right is -90 deg
    rx, ry = math.sin(a), -math.cos(a)
    d = 0.5
    while d <= OUTER_REACH_M:
        if not wide.contains(x + rx * d, y + ry * d, margin_m=MASK_MARGIN_M):
            return x + rx * d, y + ry * d
        d += 0.25
    return None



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


def place(cands, roads, poles, district_of, signs, heights, stats=None, rings=None, mask=None, wide=None):
    """cands: [(x, y, key, facing deg, id)] in the tile frame; roads: vilniusprops.Roads; poles: [(x, y, group)];
    district_of(x, y); signs: ket_map signs; heights: model -> catalog height. Returns rows (no z yet: z holds the
    height above ground) [[group, x, y, dz, yaw, 1.0, height, 0.0]] and fills stats. rings: the buildings' outer rings
    (k, 2) near the tile: no sign inside one (BUILDING_BUF_M wall buffer) or further than OFF_ROAD_MAX_M from a road.
    wide: the mask with the gaps between carriageways closed (ISLAND_CLOSE_M): no post stands in one."""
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
            status, mx, my = mask.relocate_to_curb(x, y, margin_m=MASK_MARGIN_M, target_offset_m=KERB_MIN_M,
                                                   max_shift_m=SNAP_MAX_M)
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
        # the spot as it stands now (after the kerb snap, the mask's relocation and the snap back from a house): still in
        # a carriageway or a closed median gap, or nearer than CLEAR_WARN_M to an edge, is no place for a post
        if mask is not None and mask.contains(x, y, margin_m=MASK_MARGIN_M):
            _bump(st, own, "dropped_in_carriageway")
            continue
        if wide is not None and wide.contains(x, y, margin_m=0.0):       # between two carriageways: road, as painted
            out = _outer_kerb(wide, x, y, fac0)
            n = roads.nearest(out[0], out[1], OFF_ROAD_M) if out is not None and roads is not None else None
            if n is None or (rings and in_building(rings, out[0], out[1], BUILDING_BUF_M)) \
                    or (mask is not None and mask.contains(out[0], out[1], margin_m=MASK_MARGIN_M)):
                _bump(st, own, "dropped_between_carriageways")
                continue
            x, y = out
            moved = True
            _bump(st, own, "moved_to_outer_kerb")
        near = roads.nearest(x, y, 2.0) if roads is not None else None
        if near is not None and near[0] < CLEAR_WARN_M:
            _bump(st, own, "dropped_clearance")
            continue
        if moved:
            _bump(st, own, "snapped")
        cls, half, kerb, fac = "", 0.0, None, fac0
        if n is not None:
            e, cx, cy, tx, ty, half, cls, side = n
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
    # v2: the same code seen again further along the same kerb (Mapillary's repeated detections of one sign): one sign
    keep2 = []
    for p in sorted(keep, key=lambda q: q["id"]):
        if any(q["k"] == p["k"] and _adiff(q["f"], p["f"]) <= FACING_DEG
               and (lambda al: al[0] <= ALONG_DEDUP_M and al[1] <= ALONG_LAT_M)(_along_lat(q, p)) for q in keep2):
            st.bump("dropped_along_duplicate")
            continue
        keep2.append(p)
    keep = keep2
    # stacks (v2): same side and facing within CLUSTER_ALONG_M along / CLUSTER_LAT_M across the kerb share a mount, at
    # most MAX_STACK plates; the highest-ranked signs claim first, a full stack makes the next sign start its own
    stacks = []
    for p in sorted(keep, key=lambda q: (_order(q["k"], signs), q["id"])):
        ovh = _overhead_ok(p)
        for s in stacks:
            a = s[0]
            if _adiff(a["f"], p["f"]) > FACING_DEG or _overhead_ok(a) != ovh or len(s) >= MAX_STACK:
                continue
            al, la = _along_lat(a, p)
            near = (al <= CLUSTER_ALONG_M and la <= CLUSTER_LAT_M) if a.get("kerb") is not None \
                else math.hypot(a["x"] - p["x"], a["y"] - p["y"]) <= STACK_M
            if near:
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
        if _overhead_ok(pa):
            continue
        if any(math.hypot(px - pa["x"], py - pa["y"]) <= STRAP_M for px, py, _ in poles):
            continue
        for b_ in stacks:
            if b_ is a_ or b_[0].get("back"):
                continue
            pb = b_[0]
            if math.hypot(pa["x"] - pb["x"], pa["y"] - pb["y"]) <= PAIR_M and abs(_adiff(pa["f"], pb["f"]) - 180.0) <= PAIR_DEG:
                if _overhead_ok(pb):
                    continue
                pa["back"] = b_
                stacks.remove(b_)
                _bump(st, pa["own"], "shared_back_to_back_post")
                break
    # v2: stacks whose nearest usable pole is the same (and that face the same way) become one stack on it (<= MAX_STACK)
    by_pole = {}
    for s in stacks:
        if s[0].get("back") or _overhead_ok(s[0]):
            continue
        pi = _pick_pole(s[0], poles, roads)
        if pi is not None:
            by_pole.setdefault(pi[1], []).append(s)
    for group in by_pole.values():
        group.sort(key=lambda s: (min(_order(p["k"], signs) for p in s), s[0]["id"]))
        merged = []
        for s in group:
            for m in merged:
                if _adiff(m[0]["f"], s[0]["f"]) <= FACING_DEG and len(m) + len(s) <= MAX_STACK:
                    m.extend(s)
                    stacks.remove(s)
                    st.bump("merged_onto_pole") if s[0]["own"] else None
                    break
            else:
                merged.append(s)
    rows = []
    used_poles = {}
    seen = {}
    straps, arms = set(), []
    for s in stacks:
        mst = st if s[0]["own"] else Stats()       # ghosts (the neighbour tile's signs near the border) shape the result only
        got = _accept(_mount(s, poles, used_poles, district_of, signs, heights, mst, roads, wide, arms), seen, mst, signs, heights)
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


def _pick_pole(a, poles, roads, skip=()):
    """(distance, index, x, y, group) of the nearest pole within STRAP_M of sign a whose strap spot stays off the
    carriageway (None: none)."""
    x, y = a["x"], a["y"]
    yaw = front_yaw(a["f"])
    near_p = sorted((math.hypot(px - x, py - y), i, px, py, grp) for i, (px, py, grp) in enumerate(poles)
                    if math.hypot(px - x, py - y) <= STRAP_M and i not in skip)
    for d_, i, px, py, grp in near_p:
        clamp = "clamp" if str(grp).startswith(STRAP_BIG) else "clamp_s"
        bx, by = _rot(yaw, 0.0, CLAMP[clamp])
        if roads is not None:
            nn = roads.nearest(px - bx, py - by, KERB_MIN_M)
            if nn is not None and nn[0] < KERB_MIN_M - 0.05:
                continue
        return d_, i, px, py, grp
    return None


def _plan(stack, signs, dist):
    """The plate keys of a stack top to bottom (v2): the main plates by rank (then id), each followed directly by the
    8xx plates that belong to it (the nearest main of the stack), JUDU under P 528 in its zone. Returns units
    [[main, sub, ...]]."""
    mains = sorted([p for p in stack if _order(p["k"], signs) < 9], key=lambda p: (_order(p["k"], signs), p["id"]))
    subs = [p for p in stack if _order(p["k"], signs) >= 9]
    units = [[m["k"]] for m in mains]
    for sp in sorted(subs, key=lambda p: p["id"]):
        if not mains:
            break
        j = min(range(len(mains)), key=lambda i: math.hypot(mains[i]["x"] - sp["x"], mains[i]["y"] - sp["y"]))
        if sp["k"] not in units[j]:
            units[j].append(sp["k"])
    for u in units:
        if u[0] == "k528" and dist in JUDU and JUDU[dist] not in u:
            u.insert(1, JUDU[dist])
    return units


def _fit(units, limit, st=None):
    """The first units whose plates add up to at most limit (whole units only), and the rest."""
    out, n = [], 0
    for i, u in enumerate(units):
        if n + len(u) > limit:
            return out, units[i:]
        out.append(u)
        n += len(u)
    return out, []


def _floor(grp):
    """The lowest plate's bottom edge on a mount of group grp (a live signal mast: above its head)."""
    return TL_SIGN_FLOOR_Z if str(grp) == TL_POLE else MIN_CLEAR_M


def _stack_h(plates, signs, heights):
    """Plates' height top edge to bottom edge, gaps included."""
    hs = [_plate_h(k, signs, heights) for k in plates]
    return sum(hs) + sum((GAP_SUB_M if signs.get(k, {}).get("role") in ("sub", "judu") else GAP_M) for k in plates[1:])


def _layout(plates, signs, heights, top, floor=MIN_CLEAR_M):
    """Centre heights of plates hung top to bottom: the top plate at top, or higher so the lowest plate's bottom stays at
    floor (MIN_CLEAR_M; a signal mast's TL_SIGN_FLOOR_Z). Returns (zs, top edge, bottom edge)."""
    hs = [_plate_h(k, signs, heights) for k in plates]
    span = hs[0] / 2.0
    for k, h in zip(plates[1:], hs[1:]):
        span += (GAP_SUB_M if signs.get(k, {}).get("role") in ("sub", "judu") else GAP_M) + h
    z = max(top, floor + span)
    zs, prev = [], None
    for k, h in zip(plates, hs):
        if prev is not None:
            z = prev - (GAP_SUB_M if signs.get(k, {}).get("role") in ("sub", "judu") else GAP_M) - h / 2.0
        zs.append(z)
        prev = z - h / 2.0
    return zs, zs[0] + hs[0] / 2.0, prev


def _mount(stack, poles, used_poles, district_of, signs, heights, st, roads=None, wide=None, arms=None):
    a = stack[0]
    x, y, fac = a["x"], a["y"], a["f"]
    yaw = front_yaw(fac)
    dist = district_of(x, y)
    arterial = a["cls"] in ARTERIAL
    # ---- overhead: lane arrows / crossings over a wide arterial
    if _overhead_ok(a):
        got = _overhead(stack, a, signs, heights, st, wide, arms)
        if got:
            return got
    units = _plan(stack, signs, dist)
    units, rest = _fit(units, MAX_STACK)
    if rest:
        st.bump("dropped_stack_overflow", sum(len(u) for u in rest))
    if not units:
        return []
    plates = [k for u in units for k in u]
    # ---- pole strap: the nearest usable pole within STRAP_M; one that already carries a stack facing this way takes
    # these plates under it only while it stays within MAX_STACK and MIN_CLEAR_M (else the next pole)
    pole, entry, tried = None, None, set()
    while True:
        cand = _pick_pole(a, poles, roads, tried)
        if cand is None:
            break
        tried.add(cand[1])
        floor = _floor(cand[4])
        ent = next((e for e in used_poles.get(cand[1], ()) if _adiff(e[0], yaw) <= FACING_DEG), None)
        if ent is not None:
            prev = ent[1]
            for k in plates:
                prev -= (GAP_SUB_M if signs.get(k, {}).get("role") in ("sub", "judu") else GAP_M) + _plate_h(k, signs, heights)
            if ent[2] + len(plates) > MAX_STACK or prev < floor - 1e-6:
                continue
        elif str(cand[4]) == TL_POLE and floor + _stack_h(plates, signs, heights) > TL_SIGN_CEIL_Z + 1e-6:
            st.bump("tl_pole_too_tall", len(plates))       # (above the head the stack would overtop the 5.2 m mast)
            continue
        pole, entry = cand, ent
        break
    near_any = any(math.hypot(px - x, py - y) <= POST_POLE_M for px, py, _ in poles)
    if pole is None and near_any:
        st.bump("dropped_pole_blocked", len(plates))      # a pole within 3 m whose strap spot is in the street / full
        return []
    rows = []
    top = TOP_Z_TALL if arterial else TOP_Z
    if pole is not None:
        _, i, px, py, grp = pole
        clamp = "clamp" if str(grp).startswith(STRAP_BIG) else "clamp_s"
        if entry is not None:
            yaw = entry[0]
        bx, by = _rot(yaw, 0.0, CLAMP[clamp])          # the pole axis is CLAMP m behind the plate (local +y)
        x, y = px - bx, py - by
        if entry is None:
            zs, _, bottom = _layout(plates, signs, heights, top, _floor(grp))
        else:                                          # under the stack already there, the usual gaps
            zs, prev = [], entry[1]
            for k in plates:
                hm = _plate_h(k, signs, heights)
                zs.append(prev - (GAP_SUB_M if signs.get(k, {}).get("role") in ("sub", "judu") else GAP_M) - hm / 2.0)
                prev = zs[-1] - hm / 2.0
            bottom = prev
        for k, z in zip(plates, zs):
            rows.append(_row(clamp, x, y, z, yaw, heights))
            rows.append(_row(k, x, y, z, yaw, heights))
            if k == "k533a":                               # its twin for the other direction, back to back
                tx_, ty_ = _rot(yaw, 0.0, 2 * CLAMP[clamp])
                rows.append(_row("k534a", x + tx_, y + ty_, z, yaw + 180.0, heights))
        if entry is None:
            used_poles.setdefault(i, []).append([yaw, bottom, len(plates)])
        else:
            entry[1], entry[2] = bottom, entry[2] + len(plates)
        if str(grp) == TL_POLE:
            st.bump("tl_pole_plates", len(plates))
        return rows
    # ---- standalone post(s): black in the heritage / central districts, galvanised elsewhere; tall where needed
    jit = 0.0
    if dist == "soviet":
        jit = (1.0 + 2.0 * _h01(a["id"], "jit")) * (1 if _h01(a["id"], "sgn") < 0.5 else -1)
    finish = "black" if dist in ("heritage", "central") else "galv"
    yaw += jit
    sides = [(units, yaw, 0.0)]
    if a.get("back"):                                  # the opposite-facing stack on the back of the same post
        bunits, brest = _fit(_plan(a["back"], signs, dist), MAX_STACK)
        if brest:
            st.bump("dropped_stack_overflow", sum(len(u) for u in brest))
        front = {k for u in units for k in u}
        back = {k for u in bunits for k in u}
        if "k533a" in front and not back & {"k533a", "k534a"} and sum(len(u) for u in bunits) < MAX_STACK:
            bunits.append(["k534a"])                   # the crossing's twin joins the back face (one 534a, not two)
        if bunits:
            sides.append((bunits, yaw + 180.0, BACK_TO_BACK_Y))
    h_reg = float(heights.get("post_" + finish, 3.04))
    h_tall = float(heights.get("post_tall_" + finish, 4.445))
    h_max = float(heights.get("post_xtall_" + finish, h_tall))      # (5.2 m posts carry 4 plates above 2.0 m)
    posts = []                                         # [(x, y, [(plates, yaw, back offset)])]
    queue = [(x, y, sides)]
    n_split = 0
    while queue:
        px_, py_, sd = queue.pop(0)
        keep_sd, more = [], []
        for us, yw, off in sd:
            fit, over = list(us), []
            while fit:
                pl = [k for u in fit for k in u]
                _, top_edge, _ = _layout(pl, signs, heights, top)
                if top_edge <= h_max - POST_CAP_M:
                    break
                over.insert(0, fit.pop())              # the lowest-ranked unit goes to the next post
            if fit:
                keep_sd.append((fit, yw, off))
            if over and off == 0.0:
                more.extend(over)
            elif over:                                 # the back side's overflow: not worth a post of its own
                st.bump("dropped_stack_overflow", sum(len(u) for u in over))
        if keep_sd:
            posts.append((px_, py_, keep_sd))
        if more:
            if n_split >= 2:
                st.bump("dropped_stack_overflow", sum(len(u) for u in more))
            else:
                n_split += 1
                st.bump("split_second_post")
                sx, sy = math.cos(math.radians(fac)), math.sin(math.radians(fac))
                queue.append((px_ - sx * SPLIT_M, py_ - sy * SPLIT_M, [(more, yaw, 0.0)]))
    for px_, py_, sd in posts:
        top_edges, laid = [], []
        common = max(_layout([k for u in us for k in u], signs, heights, top)[0][0] for us, _, _ in sd)
        for us, yw, off in sd:                         # back-to-back faces start at one height
            pl = [k for u in us for k in u]
            zs, te, _ = _layout(pl, signs, heights, common)
            top_edges.append(te)
            laid.append((pl, zs, yw, off))
        need = max(top_edges)
        if need > h_tall - POST_CAP_M:
            post = "post_xtall_" + finish
        elif arterial or need > h_reg - POST_CAP_M:
            post = "post_tall_" + finish
        else:
            post = "post_" + finish
        rows.append(_row(post, px_, py_, 0.0, yaw, heights))
        for pl, zs, yw, off in laid:
            bx, by = _rot(yaw, 0.0, off)
            for k, z in zip(pl, zs):
                rows.append(_row(k, px_ + bx, py_ + by, z, yw, heights))
                if k == "k533a" and off == 0.0 and len(laid) == 1:     # a back face takes the twin itself (above)
                    tx_, ty_ = _rot(yaw, 0.0, BACK_TO_BACK_Y)
                    rows.append(_row("k534a", px_ + tx_, py_ + ty_, z, yw + 180.0, heights))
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


def _overhead(stack, a, signs, heights, st, wide=None, arms=None):
    """The rows of an arm over the road with the stack's plates, or None (its foot would stand in the road, or the
    approach has its arm already: a post at the kerb then)."""
    cx, cy, nx, ny, half = a["kerb"]
    fac = a["f"]
    yaw = front_yaw(fac)
    ax, ay = _rot(yaw, 1.0, 0.0)                     # the arm's direction (local +X)
    # the mast on the kerb from which +X points across the carriageway
    sgn = 1.0 if (ax * -nx + ay * -ny) > 0 else -1.0
    mx, my = cx + sgn * nx * (half + 0.8), cy + sgn * ny * (half + 0.8)
    if wide is not None and wide.contains(mx, my, margin_m=0.3):
        st.bump("overhead_foot_in_road")
        return None
    if arms is not None:
        if any(math.hypot(qx - mx, qy - my) < OVERHEAD_APART_M and _adiff(f, fac) <= FACING_DEG for qx, qy, f in arms):
            st.bump("overhead_second_arm")
            return None
        arms.append((mx, my, fac))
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


def bump_cands(bumps, cands, roads, box, sid0=2_000_000_000):
    """The v2 bump-sign fallback: KET 151 BUMP_AHEAD_M before each mapped bump / hump / table / cushion, on the right
    kerb of each direction (right-hand traffic), facing the traffic that meets it, where no 151 (Mapillary) stands within
    BUMP_NEAR_M of the bump. bumps: [(x, y, node id)] in the tile frame (and its ghost margin); cands: the tile's
    Mapillary candidates; box: the tile's (x0, y0, x1, y1). Returns more candidates (x, y, key, facing, id, own):
    own when the bump is inside the tile, so each sign is made by exactly one tile."""
    seen = [(c[0], c[1]) for c in cands if c[2] == BUMP_KEY]
    out = []
    for bx, by, nid in bumps:
        if any(math.hypot(sx - bx, sy - by) <= BUMP_NEAR_M for sx, sy in seen):
            continue
        n = roads.nearest(bx, by, 8.0) if roads is not None else None
        if n is None:
            continue
        e, cx, cy, tx, ty, half, cls, side = n
        own = box[0] <= bx < box[2] and box[1] <= by < box[3]
        for d in (1.0, -1.0):                      # traffic moving along +d * tangent meets the bump
            dx, dy = d * tx, d * ty
            rx, ry = dy, -dx                           # its right-hand kerb
            px = cx - dx * BUMP_AHEAD_M + rx * (half + KERB_MIN_M)
            py = cy - dy * BUMP_AHEAD_M + ry * (half + KERB_MIN_M)
            fac = math.degrees(math.atan2(-dy, -dx)) % 360.0
            sid = sid0 + int(_h01(nid, d) * 1e8)
            out.append((px, py, BUMP_KEY, fac, sid, own))
    return out


def bump_nodes(md, frame, box, margin=GHOST_M):
    """[(x, y, node id)] of the mapped traffic calming nodes with a height (BUMP_KINDS) round the tile box (frame
    metres), from the drive shards (BNE_CALMING); [] when calming is off or the shards are not there."""
    try:
        import drivefeat
        if not drivefeat.CALMING:
            return []
        import drivetags
        t = drivetags.of(md)
        if t is None:
            return []
        la, lo, _ = frame.enu_to_geodetic(np.array([box[0] - margin, box[2] + margin], np.float64),
                                          np.array([box[1] - margin, box[3] + margin], np.float64), np.zeros(2))
        got = t.nodes(float(np.min(la)), float(np.min(lo)), float(np.max(la)), float(np.max(lo))) or []
    except Exception as ex:
        log.warning("vilnius signs: no calming nodes (%s: %s)", type(ex).__name__, ex)
        return []
    pts = [(g[0], g[1], g[2]) for g in got
           if str((g[3] or {}).get("traffic_calming") or "").split(";")[0].strip().lower() in BUMP_KINDS]
    if not pts:
        return []
    e, n, _ = frame.geodetic_to_enu(np.array([p[2] for p in pts], np.float64), np.array([p[1] for p in pts], np.float64),
                                    np.zeros(len(pts)))
    return [(float(x), float(y), str(p[0])) for x, y, p in zip(np.atleast_1d(e), np.atleast_1d(n), pts)]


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


def sign_mask(near_roads, close_m=None):
    """The signs' CarriagewayMask of a tile's near_roads: MASK_MARGIN_M, the narrow dividers between carriageways closed
    (MEDIAN_CLOSE_M) and the arterials' half-widths floored (floored_half_width): no post on a median sliver or in an
    outer lane the road's width left out."""
    import carriagewaymask
    return carriagewaymask.CarriagewayMask.from_roads(near_roads or (), margin_m=MASK_MARGIN_M,
                                                      close_gaps_m=carriagewaymask.MEDIAN_CLOSE_M if close_m is None else close_m,
                                                      floor_halves=True)


def tile(frame, tx, ty, props, elev, near_roads, country, rings_fn=None, bumps=None, extra_poles=None):
    """Append the tile's KET sign rows to props (after thin_poles). extra_poles: [(x, y, group)] of masts without a row
    of their own (the live traffic-light heads': vilniustrafficlights.tile). Returns how many rows."""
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
    if not len(data["lat"]) and not bumps:
        return 0
    mla, mlo = GHOST_M / 110574.0, GHOST_M / (111320.0 * math.cos(math.radians(54.69)))
    idx = near(data, float(np.min(la_c)) - mla, float(np.min(lo_c)) - mlo, float(np.max(la_c)) + mla, float(np.max(lo_c)) + mlo) \
        if len(data["lat"]) else np.zeros(0, int)
    # (a sign belongs to a street with cars: the pedestrian streets only keep its post off their carriageway, sign_mask)
    car_roads = [r for r in near_roads or () if getattr(r[1], "cls", None) not in roadsmod.CAR_FREE]
    cands = []
    if len(idx):
        e, n, _ = frame.geodetic_to_enu(data["lat"][idx], data["lon"][idx], np.zeros(len(idx)))
        e, n = np.atleast_1d(np.asarray(e, np.float64)), np.atleast_1d(np.asarray(n, np.float64))
        inside = (e >= box[0]) & (e < box[2]) & (n >= box[1]) & (n < box[3])      # each sign in exactly one tile
        cands = [(float(x), float(y), str(data["key"][i]), float(data["facing"][i]), int(i), bool(ok))
                 for x, y, i, ok in zip(e, n, idx, inside)]
    if bumps and BUMP_KEY in data["signs"]:
        more = bump_cands(bumps, cands, vilniusprops.Roads(car_roads), box)
        cands += more
        if more:
            _TOTALS.bump("bump_sign_candidates", sum(1 for c in more if c[5]))
    if not cands:
        return 0
    poles = [(float(r[1]), float(r[2]), r[0]) for r in props if is_strap_pole(r[0])]
    poles += [(float(x), float(y), str(g)) for x, y, g in (extra_poles or ())]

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
    mask = sign_mask(near_roads)
    rows = place(cands, vilniusprops.Roads(car_roads), poles, dist_of, signs, heights, st, rings=rings, mask=mask,
                 wide=sign_mask(near_roads, ISLAND_CLOSE_M))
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


def streetscape(frame, tx, ty, md, elev, props, wires, near_roads, country, decks=()):
    """The shared Vilnius pole / sign pass of a road tile (blockworker and earthd's anchor tiles call this, so the
    two paths stay identical): trolleybus poles + wires, the 20 m pole thinning, then the KET signs. decks: the bridge
    parts near (roads.BridgeProfiles.parts), which the poles keep clear of."""
    try:
        import vilniustrolley
        vilniustrolley.tile(frame, tx, ty, md, elev, props, wires, near_roads=near_roads, decks=decks)
        if country == "LT" and props:   # (round 47: at least 20 m between guessed lamp posts / utility poles)
            vilniustrolley.thin_poles(props, wires)
    except Exception as ex:
        log.warning("vilnius trolley: tile %s_%s: %s: %s", tx, ty, type(ex).__name__, ex)
    tl_poles = []
    try:                # (the live signal heads' masts, before the KET signs so signs strap onto them above the head)
        import vilniustrafficlights
        tl_poles = vilniustrafficlights.tile(frame, tx, ty, props, elev, near_roads, country)
    except Exception as ex:
        log.warning("vilnius traffic lights: tile %s_%s: %s: %s", tx, ty, type(ex).__name__, ex)
    try:
        def rings_fn():             # the buildings' outer rings near the tile (and its ghost margin): no sign inside a house
            import buildings
            return buildings.near_rings(frame, tx, ty, md, margin=GHOST_M + 2.0)
        bumps = []
        if country == "LT" and _on():
            import roads as roadsmod
            bumps = bump_nodes(md, frame, roadsmod.tile_bbox(tx, ty))
        tile(frame, tx, ty, props, elev, near_roads, country, rings_fn=rings_fn, bumps=bumps, extra_poles=tl_poles)
    except Exception as ex:
        log.warning("vilnius signs: tile %s_%s: %s: %s", tx, ty, type(ex).__name__, ex)
