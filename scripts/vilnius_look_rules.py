"""Per-building look choice for Vilnius Pastatai_3D buildings: keep the 3d.vilnius photo bake, or let the generator
draw the walls (windows, doors) in the building's own colour sampled from the photo ("gen").

Rules (first match wins; see vilnius-fixes/r40_building_looks/building_looks_plan.md):
  Landmark protection gate (2026-12-11), before every rule below:
  0  look_overrides.json force_photo / force_gen (building ids)                  -> photo / gen
  11 OSM notability lock (tools_vilnius_osm_landmarks.py -> vilnius_osm_landmarks.json: building=church/palace/...,
     amenity / tourism / historic landmarks, wikidata / wikipedia, Lithuanian landmark names)       -> photo
  12 geometry lock: spire / tower above the main roof, low volume fill of a tall building, many triangles for its
     size, a curved footprint (apse, rotunda)                                                       -> photo
  1 (dropped 2026-12-10: Old Town buildings take the same rules; ~980 of its 2,656 are simple sheds, annexes, blocks)
  2 photo hit rate < min_hit(district) (0.55 historic centre, 0.60 elsewhere; only with bake stats) -> gen
  3 small simple house: A < 250 m2, H < 12 m, R >= 0.85, T <= 2, V <= 60 -> gen
  4 plain slab: 12 <= H < 30 m, flat roof, R >= 0.70, T <= 4, V <= 260 -> gen (a panel block's sections count as tiers)
  5 big / complex: A >= 1500 or H >= 30 or T >= 5 or V >= 260 or R < 0.70 -> photo
  6 the rest: photo quality score Q >= MIN_Q -> photo, else gen (no stats: "mid")
A footprint area (up-facing faces projected), H height, R = A / minimum-area bounding rectangle, T roof tiers
(distinct flat-roof levels, 1 m bins), V vertices after a 2 cm weld.

Stats only (no Blender):  python scripts/vilnius_look_rules.py [--bbox S W N E] [--name label] [--csv out.csv]
"""
import argparse
import collections
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vilnius_classifier as vc  # noqa: E402

SMALL_A, SMALL_H, SMALL_R, SMALL_V = 250.0, 12.0, 0.85, 60
SLAB_H, SLAB_H_MAX, SLAB_R, SLAB_T, SLAB_V = 12.0, 30.0, 0.70, 4, 260
BIG_A, BIG_H, BIG_T, BIG_V, BIG_R = 1500.0, 30.0, 5, 260, 0.70
MIN_HIT, MIN_Q = 0.80, 0.35      # (MIN_HIT: the old single limit; min_hit() below is what choose() uses)
# 2026-12-11 (Rapolas): photo hit limit per district. The bake misses 20-30 % of a normal wall, so 0.80 sent most of the
# Old Town to the generator; 0.55 in the historic centre keeps normal 0.65-0.75 walls and catches the broken bakes.
# Outer districts: provisional 0.60 until their calibrated hit histograms are seen. BNE_VILNIUS_MIN_HIT=x: one limit.
MIN_HIT_BY_DISTRICT = {"senamiestis": 0.55, "uzupis": 0.55, "naujamiestis": 0.55, "zverynas": 0.55,
                       "business_core": 0.60, "soviet_belt": 0.60}
MIN_HIT_DEFAULT = 0.60


def min_hit(district):
    env = os.environ.get("BNE_VILNIUS_MIN_HIT", "").strip()
    if env:
        return float(env)
    return MIN_HIT_BY_DISTRICT.get(district, MIN_HIT_DEFAULT)


def _cross2(u, w):
    return u[0] * w[1] - u[1] * w[0]


def _hull(pts):
    pts = np.unique(np.round(pts, 3), axis=0)
    if len(pts) < 3:
        return pts
    pts = pts[np.lexsort((pts[:, 1], pts[:, 0]))]

    def half(ps):
        h = []
        for p in ps:
            while len(h) >= 2 and _cross2(h[-1] - h[-2], p - h[-2]) <= 0:
                h.pop()
            h.append(p)
        return h
    lo, up = half(pts), half(pts[::-1])
    return np.array(lo[:-1] + up[:-1])


def min_rect_area(xy):
    h = _hull(xy)
    if len(h) < 3:
        return 0.0
    best = None
    e = np.roll(h, -1, axis=0) - h
    for dx, dy in e:
        n = np.hypot(dx, dy)
        if n < 1e-9:
            continue
        u = np.array([dx, dy]) / n
        v = np.array([-u[1], u[0]])
        a = np.ptp(h @ u) * np.ptp(h @ v)
        best = a if best is None or a < best else best
    return float(best or 0.0)


def metrics(verts, tris):
    """A, H, R, T, V of one building's mesh (verts (n,3) local metres, tris (m,3))."""
    v = np.asarray(verts, np.float64)
    t = np.asarray(tris, np.int64)
    a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    n = np.cross(b - a, c - a)
    ln = np.linalg.norm(n, axis=1)
    ok = ln > 1e-9
    nz = np.zeros(len(t))
    nz[ok] = n[ok, 2] / ln[ok]
    zlo = float(v[np.unique(t), 2].min())
    floor = np.maximum(np.maximum(a[:, 2], b[:, 2]), c[:, 2]) <= zlo + 0.35     # (a closed mesh's bottom)
    up = (np.abs(nz) > 0.3) & ~floor   # roofs (either winding)
    area = float(np.sum(np.abs(n[up, 2])) * 0.5)
    used = v[np.unique(t)]
    rect = min_rect_area(used[:, :2])
    flat = (np.abs(nz) > 0.95) & ~floor
    zf = ((a[flat, 2] + b[flat, 2] + c[flat, 2]) / 3.0)
    zmin = float(used[:, 2].min())
    tiers = len({int(round(z - zmin)) for z in zf if z - zmin > 1.5}) if len(zf) else 0
    nv = len(np.unique(np.round(used / 0.02).astype(np.int64), axis=0))
    # (landmark gate, layer 2) volume of the closed mesh, roof spike above the main roof, triangle count
    zmax = float(used[:, 2].max())
    vol = abs(float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum()) / 6.0)
    tmin = np.minimum(np.minimum(a[:, 2], b[:, 2]), c[:, 2])
    roof = up & (tmin > zmin + 1.5)
    if roof.any():
        zc = (a[roof, 2] + b[roof, 2] + c[roof, 2]) / 3.0
        w = np.abs(n[roof, 2])
        o = np.argsort(zc)
        cw = np.cumsum(w[o])
        main_roof = float(zc[o][min(len(o) - 1, int(np.searchsorted(cw, MAIN_ROOF_Q * cw[-1])))])
        eave = float(tmin[roof].min())
    else:
        main_roof = eave = zmax
    return {"A": area, "H": float(zmax - zmin), "R": (area / rect) if rect > 0 else 0.0,
            "T": tiers, "V": nv, "pitched": float(np.sum(np.abs(n[up & ~flat, 2])) * 0.5) > 0.3 * max(area, 1e-9),
            "vol": vol, "spike": zmax - main_roof, "eave_h": zmax - eave, "ntri": int(len(t))}


def choose(m, district, hit=None, q=None, gate=None):
    """(look, rule number) for one building's metrics (and its bake stats when known). gate: the landmark gate's
    (look, rule, why) for it (default m["gate"], set by the bake from gate()); it wins over every rule."""
    if gate is None:
        gate = m.get("gate")
    if gate:
        return gate[0], gate[1]
    A, H, R, T, V = m["A"], m["H"], m["R"], m["T"], m["V"]
    if hit is not None and hit < min_hit(district):
        return "gen", 2
    if A < SMALL_A and H < SMALL_H and R >= SMALL_R and T <= 2 and V <= SMALL_V:
        return "gen", 3
    if SLAB_H <= H < SLAB_H_MAX and not m["pitched"] and R >= SLAB_R and T <= SLAB_T and V <= SLAB_V:
        return "gen", 4
    if A >= BIG_A or H >= BIG_H or T >= BIG_T or V >= BIG_V or R < BIG_R:
        return "photo", 5
    if q is None:
        return "mid", 6         # (the bake keeps the photo for these until a sharpness score exists)
    return ("photo" if q >= MIN_Q else "gen"), 6


# ---------------------------------------------------------------------------------------------------------------
# Landmark protection gate (2026-12-11): cathedrals, churches, palaces, museums and other unique buildings never go
# to the generator, whatever the rules below say; plain Old Town apartment blocks still can.
MAIN_ROOF_Q = 0.85          # the main roof: the height under which 85 % of the roof area lies (area-weighted)
LM_SPIRE_M = 7.5            # a spire / tower / dome higher than this above the main roof -> photo
LM_FILL_MAX, LM_FILL_MIN_H = 0.55, 12.0     # volume / (A * H) below this for a building taller than 12 m -> photo
LM_TRI_PER_M2 = 1.0         # triangles per m2 of footprint above this (and at least LM_TRI_MIN triangles) -> photo
LM_TRI_MIN = 400
LM_CURVE_SEG_M, LM_CURVE_DEG, LM_CURVE_N = 3.0, 15.0, 12   # >= 12 short footprint edges turning off the right angle
LM_CURVE_MIN_H, LM_CURVE_MIN_A = 10.0, 150.0                # ... on a building at least 10 m tall and 150 m2
LM_TINY_A = 25.0            # a shed under 25 m2 is only locked by OSM when tagged as a tower / chapel / monument / gate
LM_TINY_KEEP = ("building=tower", "building=chapel", "historic=tower", "historic=monument", "historic=city_gate",
                "name~bokštas", "name~koplyčia", "name~vartai")
LM_AREA_MAX_M2 = 150000.0   # an OSM area (not a building) bigger than this locks nothing (a whole park / quarter)
_R_EARTH = 6378137.0


def _data_path(env, name):
    p = os.environ.get(env, "").strip()
    if p:
        return p
    try:
        import vilnius_paths
        return os.path.join(vilnius_paths.ROOT, "data", "lithuania", "city", name)
    except Exception:  # noqa: BLE001
        return os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "lithuania", "city", name)


def _local_xy(lat, lon):
    """vc.latlon_to_local_m on arrays."""
    lat = np.asarray(lat, np.float64)
    lon = np.asarray(lon, np.float64)
    return (np.radians(lon - vc.ORIGIN_LON) * _R_EARTH * np.cos(np.radians(vc.ORIGIN_LAT)),
            np.radians(lat - vc.ORIGIN_LAT) * _R_EARTH)


def _pip(px, py, ring):
    """Points (px, py arrays) inside polygon ring (k, 2) (even-odd)."""
    px = np.asarray(px, np.float64)
    py = np.asarray(py, np.float64)
    x0, y0 = ring[:, 0], ring[:, 1]
    x1, y1 = np.roll(x0, -1), np.roll(y0, -1)
    inside = np.zeros(px.shape, bool)
    for i in range(len(ring)):
        if y0[i] == y1[i]:
            continue
        c = ((y0[i] > py) != (y1[i] > py)) & (px < (x1[i] - x0[i]) * (py - y0[i]) / (y1[i] - y0[i]) + x0[i])
        inside ^= c
    return inside


class OsmLocks:
    """The layer-1 features (vilnius_osm_landmarks.json) in local metres with a 100 m grid index."""
    CELL = 100.0

    def __init__(self, path):
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        self.path, self.osm_base = path, d.get("osm_base")
        self.feats, self.grid = [], collections.defaultdict(list)
        for ft in d.get("features", []):
            rec = {"osm": ft["osm"], "why": ft["reasons"], "name": ft.get("name", ""), "building": ft["building"]}
            if "point" in ft:
                x, y = _local_xy(ft["point"][0], ft["point"][1])
                rec["pt"] = (float(x), float(y))
                bb = (rec["pt"][0], rec["pt"][1], rec["pt"][0], rec["pt"][1])
            else:
                rings = []
                for rg in ft.get("rings", []):
                    if len(rg) < 4:
                        continue
                    r = np.asarray(rg, np.float64)
                    x, y = _local_xy(r[:, 0], r[:, 1])
                    rings.append(np.column_stack((x, y)))
                if not rings:
                    continue
                area = sum(abs(0.5 * float(np.sum(r[:, 0] * np.roll(r[:, 1], -1) - np.roll(r[:, 0], -1) * r[:, 1])))
                           for r in rings)
                if not ft["building"] and area > LM_AREA_MAX_M2:
                    continue
                allp = np.concatenate(rings)
                rec["rings"], rec["area"] = rings, area
                rec["c"] = (float(allp[:, 0].mean()), float(allp[:, 1].mean()))
                bb = (allp[:, 0].min(), allp[:, 1].min(), allp[:, 0].max(), allp[:, 1].max())
            i = len(self.feats)
            self.feats.append(rec)
            for gx in range(int(bb[0] // self.CELL), int(bb[2] // self.CELL) + 1):
                for gy in range(int(bb[1] // self.CELL), int(bb[3] // self.CELL) + 1):
                    self.grid[(gx, gy)].append(i)

    def near(self, x0, y0, x1, y1):
        got = set()
        for gx in range(int(x0 // self.CELL), int(x1 // self.CELL) + 1):
            for gy in range(int(y0 // self.CELL), int(y1 // self.CELL) + 1):
                got.update(self.grid.get((gx, gy), ()))
        return [self.feats[i] for i in sorted(got)]

    def match(self, ring):
        """The features that lock a building with footprint ring (k, 2) local metres: a point inside it; an OSM
        polygon holding its centre or half of its footprint samples; an OSM building whose centre is inside it."""
        cx, cy = float(ring[:, 0].mean()), float(ring[:, 1].mean())
        sx = np.concatenate(([cx], cx + 0.75 * (ring[:, 0] - cx)))
        sy = np.concatenate(([cy], cy + 0.75 * (ring[:, 1] - cy)))
        out = []
        for ft in self.near(ring[:, 0].min() - 1, ring[:, 1].min() - 1, ring[:, 0].max() + 1, ring[:, 1].max() + 1):
            if "pt" in ft:
                if _pip([ft["pt"][0]], [ft["pt"][1]], ring)[0]:
                    out.append(ft)
                continue
            ins = np.zeros(sx.shape, bool)
            for r in ft["rings"]:
                ins |= _pip(sx, sy, r)
            if ins[0] or ins.mean() >= 0.5 or (ft["building"] and _pip([ft["c"][0]], [ft["c"][1]], ring)[0]):
                out.append(ft)
        return out


_OSM, _OVR = [], []


def osm_locks():
    """The loaded OsmLocks (None, with one warning, when the file is missing: layer 1 is then off)."""
    if not _OSM:
        p = _data_path("BNE_VILNIUS_OSM_LANDMARKS", "vilnius_osm_landmarks.json")
        if os.path.isfile(p):
            _OSM.append(OsmLocks(p))
        else:
            print(f"[look rules] WARNING: {p} missing: landmark gate layer 1 (OSM) is OFF. "
                  f"Run python tools_vilnius_osm_landmarks.py", flush=True)
            _OSM.append(None)
    return _OSM[0]


def overrides():
    """{building id: 'photo' | 'gen'} from look_overrides.json ({"force_photo": [...], "force_gen": [...]};
    ids with or without the bld_ prefix); {} without the file."""
    if not _OVR:
        p = _data_path("BNE_VILNIUS_LOOK_OVERRIDES", "look_overrides.json")
        o = {}
        if os.path.isfile(p):
            with open(p, encoding="utf-8") as f:
                d = json.load(f)
            for look, key in (("gen", "force_gen"), ("photo", "force_photo")):     # (photo wins a double entry)
                for b in d.get(key, []):
                    b = str(b).strip()
                    o[b if b.startswith("bld_") else f"bld_{b}"] = look
        _OVR.append(o)
    return _OVR[0]


def curve_edges(ring):
    """Short footprint edges that turn off the right angle (a curved apse / rotunda is many of them)."""
    if ring is None or len(ring) < 5:
        return 0
    d = np.roll(ring, -1, axis=0) - ring
    ln = np.hypot(d[:, 0], d[:, 1])
    ang = np.degrees(np.arctan2(d[:, 1], d[:, 0]))
    turn = np.abs((np.roll(ang, -1) - ang + 180.0) % 360.0 - 180.0)
    off = np.minimum(turn % 90.0, 90.0 - turn % 90.0) > LM_CURVE_DEG
    return int(np.sum((ln < LM_CURVE_SEG_M) & off & (turn > 2.0)))


def geometry_lock(m, ring=None):
    """Layer 2: the reason a building's shape marks it as monumental / complex, or None."""
    H, A = m["H"], max(m["A"], 1e-6)
    if m.get("spike", 0.0) > LM_SPIRE_M:
        return f"spire {m['spike']:.1f} m above main roof"
    if H > LM_FILL_MIN_H and m.get("vol") and m["vol"] / (A * H) < LM_FILL_MAX:
        return f"fill {m['vol'] / (A * H):.2f}"
    if m.get("ntri", 0) >= LM_TRI_MIN and m["ntri"] / A > LM_TRI_PER_M2:
        return f"{m['ntri']} tris / {A:.0f} m2"
    n = curve_edges(ring) if (H >= LM_CURVE_MIN_H and A >= LM_CURVE_MIN_A) else 0
    if n >= LM_CURVE_N:
        return f"curved footprint ({n} short angled edges)"
    return None


def gate(bid, verts, tris, m, ring=None):
    """(look, rule, why) when the landmark gate decides this building, else None. Layer 3 (overrides) first, then
    1 (OSM), then 2 (geometry). ring: its footprint (k, 2) local metres (base_ring / rect_ring when None)."""
    o = overrides().get(str(bid))
    if o:
        return (o, 0, "look_overrides.json")
    if ring is None or len(ring) < 3:
        ring = base_ring(verts, tris)
        if ring is None or len(ring) < 3:
            v = np.asarray(verts, np.float64)
            ring = rect_ring(v[np.unique(np.asarray(tris, np.int64)), :2])
    ring = np.asarray(ring, np.float64)
    osm = osm_locks()
    if osm is not None:
        hits = osm.match(ring)
        if hits and m.get("A", 1e9) < LM_TINY_A:      # (a courtyard shed inside a campus / ministry polygon)
            hits = [ft for ft in hits if any(w in LM_TINY_KEEP for w in ft["why"])]
        if hits:
            why = sorted({w for ft in hits for w in ft["why"]})
            names = sorted({ft["name"] for ft in hits if ft["name"]})
            return ("photo", 11, "OSM " + ",".join(why) + (f" ({'; '.join(names)[:80]})" if names else ""))
    g = geometry_lock(m, ring)
    if g:
        return ("photo", 12, g)
    return None


def base_ring(verts, tris, tol=0.35):
    """The footprint ring (k, 2) of one building mesh: the longest closed loop of its walls' bottom edges (2 cm
    weld), counter-clockwise; None if there is none (then the caller uses the bounding rectangle)."""
    v = np.asarray(verts, np.float64)
    t = np.asarray(tris, np.int64)
    zmin = float(v[:, 2].min())
    key = [tuple(k) for k in np.round(v[:, :2] / 0.02).astype(np.int64)]
    base = [bool(b) for b in (v[:, 2] <= zmin + tol)]
    cnt = collections.Counter()
    for a, b, c in t:
        if int(base[a]) + int(base[b]) + int(base[c]) != 2:        # (a wall triangle with one bottom edge)
            continue
        e = [(i, j) for i, j in ((a, b), (b, c), (c, a)) if base[i] and base[j]]
        if e:
            ka, kb = key[e[0][0]], key[e[0][1]]
            if ka != kb:
                cnt[(min(ka, kb), max(ka, kb))] += 1
    adj = collections.defaultdict(list)
    for (ka, kb), n in cnt.items():
        if n == 1:
            adj[ka].append(kb)
            adj[kb].append(ka)
    seen, best, best_a = set(), None, 0.0
    for start in list(adj):
        if start in seen or len(adj[start]) != 2:
            continue
        loop, prev, cur = [start], None, start
        seen.add(start)
        while True:
            nxt = [k for k in adj[cur] if k != prev]
            if not nxt or len(adj[cur]) != 2:
                loop = None
                break
            prev, cur = cur, nxt[0]
            if cur == start:
                break
            if cur in seen:
                loop = None
                break
            seen.add(cur)
            loop.append(cur)
        if loop and len(loop) >= 3:
            r = np.asarray(loop, np.float64) * 0.02
            ar = 0.5 * float(np.sum(r[:, 0] * np.roll(r[:, 1], -1) - np.roll(r[:, 0], -1) * r[:, 1]))
            if abs(ar) > best_a:
                best, best_a = (r if ar > 0 else r[::-1]), abs(ar)
    return best


def rect_ring(xy):
    """The minimum-area rectangle (4, 2) around points xy, counter-clockwise."""
    h = _hull(np.asarray(xy, np.float64)[:, :2])
    best = None
    for i in range(len(h)):
        d = h[(i + 1) % len(h)] - h[i]
        n = np.hypot(*d)
        if n < 1e-9:
            continue
        u = d / n
        w = np.array([-u[1], u[0]])
        pu, pw = h @ u, h @ w
        a = np.ptp(pu) * np.ptp(pw)
        if best is None or a < best[0]:
            best = (a, u, w, pu.min(), pu.max(), pw.min(), pw.max())
    _a, u, w, u0, u1, w0, w1 = best
    return np.array([u * u0 + w * w0, u * u1 + w * w0, u * u1 + w * w1, u * u0 + w * w1])


def median_colour(samples):
    """'#rrggbb' of sRGB samples (n, 3) in [0, 1]: the per-channel median of the middle of the brightness range
    (windows, shadows and glints left out), None for too few samples."""
    c = np.asarray(samples, np.float64)
    if len(c) < 12:
        return None
    lum = c @ np.array([0.2126, 0.7152, 0.0722])
    lo, hi = np.percentile(lum, 30), np.percentile(lum, 92)
    k = c[(lum >= lo) & (lum <= hi)]
    if len(k) < 6:
        k = c
    m = np.clip(np.median(k, axis=0), 0.0, 1.0)
    return "#%02x%02x%02x" % tuple(int(round(255 * x)) for x in m)


def iter_buildings(meshes_dir):
    for fn in sorted(os.listdir(meshes_dir)):
        if not fn.endswith(".obj"):
            continue
        fp = os.path.join(meshes_dir, fn)
        if os.path.isfile(fp + ".npz"):
            z = np.load(fp + ".npz", allow_pickle=False)
            verts, tris, bids, off = z["verts"], z["tris"], z["bids"], z["f_off"]
            for i, bid in enumerate(bids):
                yield str(bid), verts, tris[off[i]:off[i + 1]]
            continue
        verts, cur, faces = [], None, []
        with open(fp, encoding="utf-8") as f:
            for line in f:
                if line.startswith("v "):
                    s = line.split()
                    verts.append((float(s[1]), float(s[2]), float(s[3])))
                elif line.startswith("f "):
                    idx = [int(q.split("/")[0]) - 1 for q in line.split()[1:]]
                    faces.extend((idx[0], idx[k], idx[k + 1]) for k in range(1, len(idx) - 1))
                elif line.startswith("o "):
                    if cur is not None and faces:
                        yield cur, *_local(verts, faces)
                    cur, faces = line[2:].strip(), []
        if cur is not None and faces:
            yield cur, *_local(verts, faces)


def _local(verts, faces):
    t = np.asarray(faces, np.int64)
    used, inv = np.unique(t, return_inverse=True)
    return np.asarray([verts[i] for i in used], np.float64), inv.reshape(t.shape)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pastatai-dir", default=None)
    p.add_argument("--bbox", nargs=4, type=float, metavar=("S", "W", "N", "E"), action="append", default=[])
    p.add_argument("--name", action="append", default=[])
    p.add_argument("--district", action="append", default=[], help="a vilnius_classifier district name")
    p.add_argument("--csv", default=None)
    p.add_argument("--zone", action="append", default=[],
                   help="landmark gate report for these batch-pipeline chunk zones (old_town, uzupis_rasos, ...)")
    p.add_argument("--top", type=int, default=30, help="report: how many geometry-locked buildings to list")
    p.add_argument("--hits-dir", default=None, help="report: look_gen dir whose recorded photo hit rates to use")
    a = p.parse_args()
    root = a.pastatai_dir
    if root is None:
        import vilnius_paths
        root = os.path.join(vilnius_paths.data_dir(), "lithuania", "pastatai_3d") \
            if hasattr(vilnius_paths, "data_dir") else None
    with open(os.path.join(root, "metadata.json"), encoding="utf-8") as f:
        meta = json.load(f)
    if a.zone:
        return gate_report(root, meta, a)
    areas = [(nm, ("bbox", bb)) for nm, bb in zip(a.name, a.bbox)]
    areas += [(d, ("district", d)) for d in a.district]
    areas.append(("whole city", None))
    counts = {nm: collections.Counter() for nm, _ in areas}
    rows = []
    for bid, verts, tris in iter_buildings(os.path.join(root, "meshes")):
        info = meta.get(bid, {})
        lat, lon = float(info.get("lat", 0)), float(info.get("lon", 0))
        if len(tris) == 0:
            continue
        m = metrics(verts, tris)
        dist = vc.classify_district(lat, lon)
        look, rule = choose(m, dist)
        rows.append({"bid": bid, "lat": lat, "lon": lon, "district": dist, "look": look, "rule": rule,
                     **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in m.items()}})
        for nm, sel in areas:
            if sel is None or (sel[0] == "district" and dist == sel[1]) or \
                    (sel[0] == "bbox" and sel[1][0] <= lat <= sel[1][2] and sel[1][1] <= lon <= sel[1][3]):
                counts[nm][(look, rule)] += 1
    for nm, c in counts.items():
        tot = sum(c.values())
        print(f"\n== {nm}: {tot} buildings")
        for (look, rule), n in sorted(c.items(), key=lambda x: x[0][1]):
            print(f"  rule {rule} -> {look:5s} {n:6d}  ({100.0 * n / max(tot, 1):.1f} %)")
    if a.csv:
        with open(a.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)


def gate_report(root, meta, a):
    """Landmark gate breakdown for the chunk zones a.zone (no Blender, nothing written but the optional --csv)."""
    import math
    import vilnius_paths
    with open(os.path.join(vilnius_paths.ROOT, "data", "lithuania", "build_state.json"), encoding="utf-8") as f:
        zone_of = {k: v.get("zone") for k, v in json.load(f)["chunks"].items()}
    hits = {}
    hd = a.hits_dir or os.path.join(vilnius_paths.LOD2_OUT, "look_gen")
    if os.path.isdir(hd):
        for fn in os.listdir(hd):
            if fn.endswith(".json"):
                with open(os.path.join(hd, fn), encoding="utf-8") as f:
                    for b in json.load(f).get("buildings", []):
                        hits[b["bid"]] = b.get("hit")
    want = set(a.zone)
    osm = osm_locks()
    print(f"OSM locks: {'OFF' if osm is None else f'{len(osm.feats)} features, OSM data of {osm.osm_base}'}; "
          f"overrides: {len(overrides())}; recorded photo hit rates: {len(hits)}", flush=True)
    rows, cnt = [], {z: collections.Counter() for z in sorted(want) + ["total"]}
    for bid, verts, tris in iter_buildings(os.path.join(root, "meshes")):
        if len(tris) == 0:
            continue
        u, inv = np.unique(tris, return_inverse=True)     # (an .npz file's verts are the whole file's)
        verts, tris = verts[u], inv.reshape(tris.shape)
        used = verts
        cx, cy = float(np.mean(used[:, 0])), float(np.mean(used[:, 1]))
        z = zone_of.get(f"250_{math.floor(cx / 250.0)}_{math.floor(cy / 250.0)}") or \
            zone_of.get(f"500_{math.floor(cx / 500.0)}_{math.floor(cy / 500.0)}")
        if z not in want:
            continue
        info = meta.get(bid, {})
        lat, lon = float(info.get("lat", 0)), float(info.get("lon", 0))
        m = metrics(verts, tris)
        ring = base_ring(verts, tris)
        if ring is None or len(ring) < 3:
            ring = rect_ring(used[:, :2])
        g = gate(bid, verts, tris, m, ring)
        dist = vc.classify_district(lat, lon)
        look, rule = choose(m, dist, gate=g or False)
        hit = hits.get(bid)
        look0, rule0 = choose(m, dist, gate=False)        # (what the rules alone would say)
        if hit is not None and hit < min_hit(dist) and look0 != "gen":
            look0, rule0 = "gen", 2
        if g:
            cat = {0: "override_" + g[0], 11: "L1_osm", 12: "L2_geometry"}[g[1]]
        elif look == "gen":
            cat = "gen_plain"
        else:
            cat = "photo"
        r2_80 = (not g) and look != "gen" and hit is not None and hit < min_hit(dist)
        r2_50 = (not g) and look != "gen" and hit is not None and hit < 0.50
        for k in (z, "total"):
            c = cnt[k]
            c["buildings"] += 1
            c[cat] += 1
            c["rule2_at_limit"] += int(r2_80)
            c["rule2_at_0.50"] += int(r2_50)
            c["spec_eave_spike"] += int(m["eave_h"] > LM_SPIRE_M)
        rows.append({"bid": bid, "zone": z, "lat": round(lat, 6), "lon": round(lon, 6), "cat": cat, "rule": rule, "no_gate": f"{look0} {rule0}",
                     "why": g[2] if g else "", "hit": hit, "H": round(m["H"], 1), "A": round(m["A"], 0),
                     "spike": round(m["spike"], 1), "eave_h": round(m["eave_h"], 1),
                     "fill": round(m["vol"] / max(m["A"] * m["H"], 1e-6), 2), "ntri": m["ntri"],
                     "curve": curve_edges(ring)})
    for k, c in cnt.items():
        n = max(c["buildings"], 1)
        print(f"\n== {k}: {c['buildings']} buildings")
        for cat in ("override_photo", "override_gen", "L1_osm", "L2_geometry", "photo", "gen_plain"):
            print(f"  {cat:15s} {c[cat]:6d}  ({100.0 * c[cat] / n:.1f} %)")
        print(f"  (rule 2, recorded hits: +{c['rule2_at_limit']} more to gen at the district limits, "
              f"+{c['rule2_at_0.50']} at 0.50; spire test on the lowest eave instead would flag {c['spec_eave_spike']})")
    l2 = sorted((r for r in rows if r["cat"] == "L2_geometry" and r["zone"] == "old_town"),
                key=lambda r: (-r["H"]))
    print(f"\n== top {a.top} Old Town buildings locked by layer 2 (tallest first) of {len(l2)}")
    for r in l2[:a.top]:
        print(f"  {r['bid']:11s} {r['lat']:.6f},{r['lon']:.6f}  H {r['H']:5.1f} A {r['A']:6.0f}  {r['why']}")
    if a.csv:
        with open(a.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    return cnt


if __name__ == "__main__":
    main()
