"""Driveable passthroughs under Vilnius buildings: gate arches, courtyard arches, covered streets (Ausros Vartai...).

Why (2026-12-22): OpenStreetMap maps 672 car ways that run under a building (tunnel=building_passage) in Vilnius. The
game's building collision (the road tiles' "bldcol" meshes from the server) blocked 557 of them: the footprints
stand solid across the arch (Ausros Vartai: a 3.9 m wide box fills its arch; most courtyard arches: the whole block is
one solid footprint). The drawn buildings (Pastatai_3D static chunks) were solid there too, except the 90 corridors of
vilnius_passages.py (Overture tunnel / covered flags), which the chunk bake already cuts.

What, with no server change (no re-key of the cached tiles) and no Blender re-bake:
- corridors: the OSM passage ways (data/lithuania/passages/osm_building_passages.json) as boxes (half width and clear
  height per class, OSM maxheight where mapped), plus the existing vilnius_passages.json corridors (the arch the chunks
  already show: the collision gets the same box).
- drawn buildings: every static chunk (.cdae) a blocked corridor runs through is cut with vilnius_passages.cut (arch
  walls + ceiling lined), written back as .cdae.
- collision: every cached road tile's bldcol mesh a blocked corridor runs through is cut the same way and written as
  an override shape (vilnius_passthroughs/<tile>_<meshHash>.cdae) + passthroughs.json. The mod's
  vilniuspassthroughs.lua puts the override in place of the server's bldcol when the tile's meshHash matches (a tile
  the server builds differently later keeps its own collision: run this again then).

    python scripts\\vilnius_passthroughs.py --check     (report blocked passages, change nothing)
    python scripts\\vilnius_passthroughs.py             (cut + write; backups in _backup_before_claude_fixes)

Re-run after a chunk re-bake or once the server's tiles change (a server code change re-keys them all).
"""
import argparse
import glob
import json
import math
import os
import re
import shutil
import sys
import time

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(SCRIPT_DIR)
OUTER = os.path.dirname(REPO)
for _p in (SCRIPT_DIR, os.path.join(REPO, "server")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import vilnius_paths as vpaths          # noqa: E402
import vilnius_passages as vpass        # noqa: E402
import vilnius_classifier as vc         # noqa: E402

R_E = 6378137.0
SHAPES_VFS = "/levels/beamng_earth/art/shapes/vilnius_passthroughs"
CAR_WAYS = {"service", "residential", "living_street", "unclassified", "tertiary", "secondary", "primary"}
NARROW_SUB = {"driveway", "parking_aisle", "alley", "drive-through", "emergency_access"}
HALF_NARROW = 1.75      # m: a courtyard / driveway arch 3.5 m wide (car 1.9 m + mirrors)
HALF_STREET = 2.5       # m: a street's gate (5 m)
H_NARROW = 3.6          # m clear height over the ground without an OSM maxheight
H_STREET = 4.2
H_MIN, H_MAX = 2.6, 5.0
EXT_M = 2.0             # m the cut runs on past each end of the OSM way (the facade's thickness, the outline's slop)
# the test: a car's box along the way
CAR_HALF = 0.95
CAR_Z0, CAR_Z1 = 0.4, 1.9   # m over the ground
TEST_EXT_OSM = 1.0  # m the test runs on past an OSM way's ends (its facades: a closed shell is hollow inside, only
                    # the walls across the mouths stop a car; the cut runs EXT_M past them)
TEST_EXT_OLD = -0.3  # ... an existing corridor's (15 m out of the mouths already): stops short of its cut's end faces
NEAR_EXISTING_M = 3.0   # an OSM way whose middle lies this close inside an existing corridor is that corridor


# --- frames ----------------------------------------------------------------------------------------------------------
def to_local(lat, lon):
    lat = np.asarray(lat, np.float64)
    lon = np.asarray(lon, np.float64)
    return (np.radians(lon - vc.ORIGIN_LON) * R_E * math.cos(math.radians(vc.ORIGIN_LAT)),
            np.radians(lat - vc.ORIGIN_LAT) * R_E)


def from_local(x, y):
    return (vc.ORIGIN_LAT + np.degrees(np.asarray(y, np.float64) / R_E),
            vc.ORIGIN_LON + np.degrees(np.asarray(x, np.float64) / (R_E * math.cos(math.radians(vc.ORIGIN_LAT)))))


# --- paths -----------------------------------------------------------------------------------------------------------
def _first(*cands):
    for c in cands:
        if c and os.path.exists(c):
            return c
    return cands[0]


def data_dir():
    return _first(os.path.join(vpaths.ROOT, "data", "lithuania", "passages"),
                  os.path.join(OUTER, "data", "lithuania", "passages"))


def terrarium_dir():
    return _first(os.path.join(vpaths.ROOT, "data", "lithuania", "terrarium"),
                  os.path.join(OUTER, "data", "lithuania", "terrarium"))


def cache_dir():
    for c in (vpaths.CACHE, os.path.join(OUTER, "cache"), os.path.join(REPO, "cache")):
        if glob.glob(os.path.join(c, "revisit", "where", "*.tsv")):
            return c
    return vpaths.CACHE


def mod_shapes():
    return _first(os.path.join(REPO, "mod", "beamng_earth", "levels", "beamng_earth", "art", "shapes"),
                  os.path.dirname(vpaths.LOD2_OUT))


# --- ground (the terrarium DEM the chunks are seated on) -------------------------------------------------------------
_DEM = {}


def ground(lat, lon):
    from PIL import Image
    for z in (16, 15, 14):
        n = 1 << z
        xf = (lon + 180.0) / 360.0 * n
        yf = (1.0 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2.0 * n
        tx, ty = int(xf), int(yf)
        k = (z, tx, ty)
        if k not in _DEM:
            _DEM[k] = None
            for d, ext in ((terrarium_dir() + "_under_bridges", "webp"), (terrarium_dir(), "webp"), (terrarium_dir(), "png")):
                p = os.path.join(d, str(z), str(tx), f"{ty}.{ext}")            # (corrected copies first, as server/dem.py)
                if os.path.exists(p):
                    with Image.open(p) as im:
                        _DEM[k] = np.asarray(im.convert("RGB"), np.float64)
                    break
        a = _DEM[k]
        if a is None:
            continue
        h, w, _ = a.shape
        px = a[min(h - 1, int((yf - ty) * h)), min(w - 1, int((xf - tx) * w))]
        v = px[0] * 256.0 + px[1] + px[2] / 256.0 - 32768.0
        if v > -1000.0:
            return float(v)
    return None


# --- corridors -------------------------------------------------------------------------------------------------------
def _num(s):
    m = re.match(r"\s*([0-9]+(?:[.,][0-9]+)?)", str(s or ""))
    return float(m.group(1).replace(",", ".")) if m else None


def _extend(xy, ext):
    xy = np.asarray(xy, np.float64)
    d0 = xy[0] - xy[1]
    d1 = xy[-1] - xy[-2]
    xy = xy.copy()
    xy[0] = xy[0] + d0 / max(np.linalg.norm(d0), 1e-9) * ext
    xy[-1] = xy[-1] + d1 / max(np.linalg.norm(d1), 1e-9) * ext
    return xy


def _boxes(xy, half, h):
    """vilnius_passages box tuples (ax, ay, bx, by, half, h, ext0, ext1) along the polyline xy."""
    out = []
    n = len(xy) - 1
    for i in range(n):
        (ax, ay), (bx, by) = xy[i], xy[i + 1]
        if math.hypot(bx - ax, by - ay) < 0.05:
            continue
        out.append((float(ax), float(ay), float(bx), float(by), half, h, half if i > 0 else 0.0,
                    half if i < n - 1 else 0.0))
    return out


def overture_minor(cache, old, log=print):
    """[(id, name, cls, sub, pts lon/lat)]: the driveways and yard lanes Overture marks as running through or under a
    building (is_tunnel, is_covered) that neither list has: vilnius_passages.py skips those two classes, and the OSM
    list only has building_passage ways (2026-12-23: 165 of them, the gates of Rudninku and Visu Sventuju g.)."""
    s_, w_, n_, e_ = vpass.CITY_BBOX
    seen = {}
    for fp in glob.glob(os.path.join(cache, "mapdata", "v2", "overture*", "*", "roads*", "14", "*", "*.npz")):
        try:
            d = np.load(fp, allow_pickle=True)
            if "rule.flags.value" not in d.files or not len(d["ids"]):
                continue
            ll, ids = d["lonlat"], d["ids"]
            if ll[:, 0].max() < w_ or ll[:, 0].min() > e_ or ll[:, 1].max() < s_ or ll[:, 1].min() > n_:
                continue
            cls, sub = d["attr.class"], d["attr.subclass"]
            clipped = d["clipped"] if "clipped" in d.files else np.zeros(len(ids), bool)
            fl = np.isin(d["rule.flags.value"].astype(str), ("is_tunnel", "is_covered"))
            for i in np.unique(d["rule.flags.feature"][fl]):
                fid = str(ids[i])
                if str(cls[i]) != "service" or (fid in seen and not seen[fid][0]):
                    continue
                if vpass._ranges(_NoFlags(d), i, {"level"}):
                    continue                    # (down under the ground: the ground is in the way, not the building)
                a = d["coord_off"][d["ring_off"][d["part_off"][i]]]
                b = d["coord_off"][d["ring_off"][d["part_off"][i + 1]]]
                seen[fid] = (bool(clipped[i]), str(sub[i]), np.asarray(ll[a:b], np.float64),
                             vpass._merge(vpass._ranges(d, i, {"is_tunnel", "is_covered"})))
        except Exception as ex:                 # (a cell being written, an older format)
            log(f"[passthroughs]   skip {fp}: {type(ex).__name__}")
    out = []
    for fid, (_c, sub, pts, rs) in sorted(seen.items()):
        if len(pts) < 2:
            continue
        s = vpass._arc(pts)
        for a, b in rs:
            if (b - a) * s[-1] < 1.0:
                continue
            q = np.asarray(vpass._sub(pts, s, a * s[-1], b * s[-1]), np.float64)
            m = np.column_stack(to_local(q[:, 1], q[:, 0])).mean(0)
            if not any(_near_way(m, xy, half) for xy, half in old):
                out.append((f"{fid}@{a:.4f}-{b:.4f}", sub, q))
    return out


class _NoFlags:
    """An Overture road cell without its flags (vpass._ranges then tells only the levels under the ground)."""
    def __init__(self, d):
        self.d, self.files = d, d.files

    def __getitem__(self, k):
        return np.zeros(0, int) if k == "rule.flags.feature" else self.d[k]


def _near_way(mid, xy, half):
    """Is mid on the way xy (half wide), NEAR_EXISTING_M past its ends included?"""
    for i in range(len(xy) - 1):
        a, b = xy[i], xy[i + 1]
        L = np.linalg.norm(b - a)
        if L < 1e-6:
            continue
        u = (b - a) / L
        if -NEAR_EXISTING_M <= float((mid - a) @ u) <= L + NEAR_EXISTING_M \
                and abs(float((mid - a) @ np.array([-u[1], u[0]]))) <= half:
            return True
    return False


def corridors(log=print):
    """[{id, name, kind, xy (k, 2) the way, boxes (cut), g (ground)}]: the OSM car passages + the existing corridors."""
    dd = data_dir()
    out = []
    old = []
    for ps in vpass.load(os.path.join(dd, "vilnius_passages.json")):
        if ps.get("cls") in vpass.MAJOR or float(ps.get("h", 0)) < vpass.H_MINOR:
            continue            # (road tunnels' portals and bores: their own system, vilnius_tunnel_bore_clip.py)
        pts = np.asarray(ps["pts"], np.float64)
        xy = np.column_stack(to_local(pts[:, 1], pts[:, 0]))
        half, h = float(ps["half"]), float(ps["h"])
        old.append((xy, half))
        out.append({"id": "ov:" + ps["id"], "name": ps.get("name", ""), "kind": "overture", "xy": xy,
                    "ll": pts, "boxes": _boxes(xy, half, h), "half": half, "h": h})
    with open(os.path.join(dd, "osm_building_passages.json"), encoding="utf-8") as f:
        ways = json.load(f)["ways"]
    n_dup = n_under = 0
    for w in ways:
        t = w["tags"]
        if t.get("highway") not in CAR_WAYS:
            continue
        if str(t.get("layer", "")).strip().startswith("-") or str(t.get("level", "")).strip().startswith("-"):
            n_under += 1
            continue            # (a ramp down under the building: the ground is in the way, not the building)
        pts = np.asarray(w["pts"], np.float64)
        if len(pts) < 2:
            continue
        xy = np.column_stack(to_local(pts[:, 1], pts[:, 0]))
        mid = xy.mean(0)
        if any(_near_way(mid, oxy, ohalf) for oxy, ohalf in old):
            n_dup += 1
            continue
        narrow = t.get("highway") == "service" or t.get("service") in NARROW_SUB
        half = HALF_NARROW if narrow else HALF_STREET
        mh = _num(t.get("maxheight"))
        h = min(H_MAX, max(H_MIN, mh + 0.2)) if mh else (H_NARROW if narrow else H_STREET)
        out.append({"id": f"osm:{w['id']}", "name": t.get("name", ""), "kind": "osm", "xy": xy, "ll": pts,
                    "boxes": _boxes(_extend(xy, EXT_M), half, h), "half": half, "h": h})
    n0 = len(out)
    for fid, _sub_, pts in overture_minor(cache_dir(), old + [(c["xy"], c["half"] + 1.0) for c in out], log):
        xy = np.column_stack(to_local(pts[:, 1], pts[:, 0]))
        out.append({"id": "ovs:" + fid, "name": "", "kind": "osm", "xy": xy, "ll": pts, "half": HALF_NARROW,
                    "boxes": _boxes(_extend(xy, EXT_M), HALF_NARROW, H_NARROW), "h": H_NARROW})
    log(f"[passthroughs] {len(out) - n0} yard gates only the Overture roads know")
    for c in out:
        c["test_xy"] = _extend(c["xy"], TEST_EXT_OSM if c["kind"] == "osm" else TEST_EXT_OLD)
        gs = [ground(float(la), float(lo)) for lo, la in c["ll"]]
        gs = [g for g in gs if g is not None]
        c["g"] = min(gs) if gs else None
    log(f"[passthroughs] {len(out)} corridors ({sum(c['kind'] == 'osm' for c in out)} OSM, "
        f"{sum(c['kind'] == 'overture' for c in out)} existing; {n_dup} OSM ways already an existing corridor, "
        f"{n_under} going down under the ground left out; {sum(c['g'] is None for c in out)} without ground)")
    return [c for c in out if c["g"] is not None]


# --- the corridors for the server (server/vilniusgates.py) ----------------------------------------------------------
def tunnel_lifts():
    """The Gelezinio Vilko tunnel under its buildings: outlines (local metres) and the height nothing solid of a building
    may reach under (its ceiling and slab, scripts/build_gv_tunnel.py; the roof decks stand on the shell there)."""
    try:
        import build_gv_tunnel as gv
    except Exception as ex:
        print(f"[passthroughs] no tunnel outline ({type(ex).__name__}: {ex})")
        return []
    out = []
    t0, t1 = -3.0, float(gv.front_n(0.0)) + 4.0
    cut = [t0, 60.0, 120.0, 180.0, 240.0, t1]
    for a, b in zip(cut, cut[1:]):
        ts = np.linspace(a, b, 9)
        w = np.array([gv.walls(t) for t in ts])
        z = float(w[:, 4:6].max() + gv.CLEAR + gv.COVER)
        ring = np.vstack([gv.xy(w[:, 0] - .8, ts), gv.xy(w[::-1, 3] + .8, ts[::-1])])
        out.append({"id": f"gv_tunnel {a:.0f}-{b:.0f}", "z": round(z, 2), "poly": np.round(ring, 2).tolist()})
    return out


def write_gates(cs, path=None):
    """data/lithuania/passages/vilnius_gates.json: what the server cuts out of every road tile's building collision."""
    path = path or os.path.join(data_dir(), "vilnius_gates.json")
    d = {"version": 1, "lifts": tunnel_lifts(), "gates": [
        {"id": c["id"], "g": round(c["g"], 2), "half": c["half"], "h": c["h"], "xy": np.round(c["test_xy"], 2).tolist(),
         "boxes": [[round(float(v), 2) for v in b] for b in c["boxes"]]} for c in sorted(cs, key=lambda c: c["id"])]}
    for g in d["gates"]:
        g["test_xy"] = g.pop("xy")
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(d, f, separators=(",", ":"))
    os.replace(path + ".tmp", path)
    print(f"[passthroughs] {len(d['gates'])} gates and {len(d['lifts'])} tunnel outlines for the server: {path}")
    return d


# --- the geometry tests ----------------------------------------------------------------------------------------------
def _clip(poly, planes):
    for nrm, c in planes:
        poly, _o = vpass._split(poly, nrm, c)
        if poly is None:
            return None
    return poly


def _car_planes(a, b, z0, z1):
    L = np.linalg.norm(b - a)
    u = (b - a) / L
    n3 = np.array([-u[1], u[0], 0.0])
    u3 = np.array([u[0], u[1], 0.0])
    a3 = np.array([a[0], a[1], 0.0])
    return [(n3, CAR_HALF + n3 @ a3), (-n3, CAR_HALF - n3 @ a3), (-u3, -(u3 @ a3)), (u3, u3 @ a3 + L),
            (np.array([0.0, 0.0, 1.0]), z1), (np.array([0.0, 0.0, -1.0]), -z0)]


def blocking(P, T, c):
    """Indices of triangles (P (n, 3) local metres, T (m, 3)) in a car's box along corridor c's way."""
    if not len(T):
        return []
    tri = P[T]
    mn, mx = tri.min(1), tri.max(1)
    z0, z1 = c["g"] + CAR_Z0, c["g"] + CAR_Z1
    hit = set()
    xy = c["test_xy"]
    for i in range(len(xy) - 1):
        a, b = xy[i], xy[i + 1]
        if np.linalg.norm(b - a) < 0.2:
            continue
        lo, hi = np.minimum(a, b) - CAR_HALF, np.maximum(a, b) + CAR_HALF
        cand = np.where((mx[:, 0] >= lo[0]) & (mn[:, 0] <= hi[0]) & (mx[:, 1] >= lo[1]) & (mn[:, 1] <= hi[1])
                        & (mx[:, 2] >= z0) & (mn[:, 2] <= z1))[0]
        pl = _car_planes(a, b, z0, z1)
        for k in cand:
            if k not in hit and _clip(tri[k].copy(), pl) is not None:
                hit.add(int(k))
    return sorted(hit)


def bbox_of(c, pad=0.0):
    b = np.array([[x[0], x[1]] for x in c["boxes"]] + [[x[2], x[3]] for x in c["boxes"]])
    r = c["half"] * 2 + pad
    return b[:, 0].min() - r, b[:, 1].min() - r, b[:, 0].max() + r, b[:, 1].max() + r


TILE_PAD = (0.00055, 0.0009)   # deg lat / lon (~60 m): a tile's building can reach this far past its edge


def _near_tile(la, lo, s, w, n, e):
    return la.max() >= s - TILE_PAD[0] and la.min() <= n + TILE_PAD[0] and lo.max() >= w - TILE_PAD[1] \
        and lo.min() <= e + TILE_PAD[1]


def _touching(near, cut):
    """The corridors of near whose box meets one of cut's (a cut corridor's lining can only stand in those)."""
    out = []
    for c in near:
        x0, y0, x1, y1 = c["bb"]
        if any(x1 >= d["bb"][0] - 1 and x0 <= d["bb"][2] + 1 and y1 >= d["bb"][1] - 1 and y0 <= d["bb"][3] + 1
               for d in cut):
            out.append(c)
    return out


def _overlaps(bb, P, T):
    """Does a triangle's box meet bb (a long wall's corners can all lie far outside a short passage's box)?"""
    x0, y0, x1, y1 = bb
    tri = P[T]
    mn, mx = tri.min(1), tri.max(1)
    return bool(((mx[:, 0] >= x0) & (mn[:, 0] <= x1) & (mx[:, 1] >= y0) & (mn[:, 1] <= y1)).any())


def _face_normals(P, T):
    n = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    return n / np.maximum(ln, 1e-12)


SHRINK_M = 0.06     # m: the second pass's box inside the first's (its own lining stays, a bend's stray lining goes)


def cut_all(V, T, cs, near=()):
    """vilnius_passages.cut over each corridor of cs with its lining, then once more over them all without lining, each
    box SHRINK_M inside its first one: at a bend one stretch's side wall reached on into the next stretch's way, and
    where two passages meet one's wall stood in the other's (the car hit them). V's last column is set to 1 on the
    lining's vertices (the caller adds it); near: further corridors the second pass keeps clear (not cut, not
    lined: they were not blocked). Returns (V, T, n_cut)."""
    n_cut = 0
    for c in cs:
        V, T, k, lined = vpass.cut(V, T, c["boxes"], c["g"], lining=True, with_mask=True)
        n_cut += k
        if lined.any():
            V[np.unique(T[lined]), -1] = 1.0
    for c in list(cs) + [c for c in near if all(c is not x for x in cs)]:
        inner = [(ax, ay, bx, by, half - SHRINK_M, h - SHRINK_M, max(0.0, e0 - SHRINK_M), max(0.0, e1 - SHRINK_M))
                 for ax, ay, bx, by, half, h, e0, e1 in c["boxes"]]
        V, T, _n = vpass.cut(V, T, inner, c["g"], lining=False)
    return V, T, n_cut


# --- static chunks (drawn) -------------------------------------------------------------------------------------------
def chunk_read(path):
    """(P, N, UV, C, T (CCW), TM, material names) of a chunk: a .cdae (one mesh, or several parts past 16-bit
    indices) or a live .dae (compile_vilnius_lod2_cdae.parse_dae)."""
    if path.lower().endswith(".dae"):
        import compile_vilnius_lod2_cdae as C
        P, N, UV, Cc, T, TM, names = C.parse_dae(path)
        return (np.asarray(P, np.float64), np.asarray(N, np.float64), np.asarray(UV, np.float64),
                None if Cc is None else np.asarray(Cc, np.uint8), np.asarray(T, np.int64), np.asarray(TM, np.int32),
                list(names))
    import cdae
    d = cdae.read(path)
    Ps, Ns, UVs, Cs, Ts, TMs = [], [], [], [], [], []
    nv = 0
    for m in d["meshes"]:
        if m.get("type") != 0:
            continue
        a = cdae.mesh_arrays(m)
        P = np.asarray(a["verts"], np.float64)
        if not len(P):
            continue
        tv = np.asarray(a["tverts"], np.float64)
        n, _size, data = m["colors"]
        Ps.append(P)
        Ns.append(np.asarray(a["norms"], np.float64))
        UVs.append(np.column_stack((tv[:, 0], 1.0 - tv[:, 1])))
        Cs.append(np.frombuffer(data, np.uint8).reshape(n, 4).copy() if n else None)
        idx = np.asarray(a["indices"], np.int64)
        for start, count, flags in np.asarray(a["primitives"]).reshape(-1, 3):
            tri = idx[start:start + count].reshape(-1, 3)[:, ::-1]
            Ts.append(tri + nv)
            TMs.append(np.full(len(tri), int(flags) & cdae.PRIM_MATERIAL_MASK, np.int32))
        nv += len(P)
    if any(c is None for c in Cs):
        Cs = None
    names = [mt["name"] for mt in d["materials"]]
    return (np.vstack(Ps), np.vstack(Ns), np.vstack(UVs), None if Cs is None else np.vstack(Cs), np.vstack(Ts),
            np.concatenate(TMs), names)


def chunk_cut(P, N, UV, C, T, TM, cs, near=()):
    """The chunk with corridors cs cut through (lined): (P, N, UV, C, T, TM, n_cut)."""
    cols = [P, N, UV] + ([C.astype(np.float64)] if C is not None else [])
    V = np.hstack(cols)
    Vt = V[T].reshape(-1, V.shape[1])          # (per-triangle vertices: the material rides along as a column)
    Vt = np.hstack([Vt, np.repeat(TM, 3)[:, None].astype(np.float64)])
    Tt = np.arange(len(Vt)).reshape(-1, 3)
    Vt = np.hstack([Vt, np.zeros((len(Vt), 1))])       # (the lining flag, last)
    Vt, Tt, n_cut = cut_all(Vt, Tt, cs, near)
    lined = Vt[Tt[:, 0], -1] > 0.5
    if lined.any():                              # (the lining's normals: its own faces')
        fn = _face_normals(Vt[:, :3], Tt[lined])
        for j in range(3):
            Vt[Tt[lined][:, j], 3:6] = fn
    Vt = Vt[:, :-1]
    used = np.unique(Tt)
    remap = -np.ones(len(Vt), np.int64)
    remap[used] = np.arange(len(used))
    V2 = Vt[used]
    T2 = remap[Tt].astype(np.int32)
    TM2 = np.rint(Vt[Tt[:, 0], -1]).astype(np.int32)
    N2 = V2[:, 3:6]
    nl = np.linalg.norm(N2, axis=1, keepdims=True)
    N2 = np.where(nl > 1e-8, N2 / np.maximum(nl, 1e-8), N2)
    C2 = np.clip(np.rint(V2[:, 8:12]), 0, 255).astype(np.uint8) if C is not None else None
    return (V2[:, :3].astype(np.float32), N2.astype(np.float32), V2[:, 6:8].astype(np.float32), C2, T2, TM2,
            n_cut)


# --- road tiles' building collision ----------------------------------------------------------------------------------
def tile_index(cache):
    """{pack key: (code, s, w, n, e)} of the cached road geotiles."""
    out = {}
    for f in glob.glob(os.path.join(cache, "revisit", "where", "*.tsv")):
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                p = line.rstrip("\n").split("\t")
                if len(p) >= 10 and p[2] == "roadsg":
                    try:
                        out[p[3]] = (p[0], float(p[6]), float(p[7]), float(p[8]), float(p[9]))
                    except ValueError:
                        pass
    return out


class Tiles:
    def __init__(self, cache, local=None):
        self.cache = cache
        self._store = None
        self.local = local

    @property
    def store(self):
        """The road cache's pack store, opened at first use (it holds a handle on every pack: ~1000)."""
        if self._store is None:
            import revisitpack
            self._store = revisitpack.store_for(self.cache)
            # (read only: the store copies an old pack's entry it reads into this process's own pack, "promoted",
            # for the server's next prune; a reader here must not write to the cache)
            self._store._append = lambda *a, **k: None
        return self._store          # a folder keeping each tile's bldcol bytes (a slow cache disk: read once)

    def _entry(self, key):
        """(tile, meshHash, pos, raw) of a cached tile's bldcol, or None."""
        import pickle
        lp = os.path.join(self.local, key + ".pkl") if self.local else None
        if lp and os.path.exists(lp):
            with open(lp, "rb") as f:
                return pickle.load(f)
        import revisit
        out = None
        try:
            blobs, _m = revisit._decode(self.store.get("roadsg", key))
        except Exception:
            blobs = {}
        jn = [b for b in blobs if b.endswith(".json")]
        if jn:
            j = json.loads(blobs[jn[0]])
            e = j.get("bldcol")
            m = re.match(r"rg_(g\d+_\d+_\d+)\.json", jn[0])
            if isinstance(e, dict) and m:
                raw = blobs.get(os.path.basename(e["shape"].replace("@V@/", "")))
                if raw is not None:
                    out = (m.group(1), e.get("meshHash"), [float(v) for v in e.get("pos") or (0, 0, 0)], raw)
        if lp:
            os.makedirs(self.local, exist_ok=True)
            with open(lp + ".tmp", "wb") as f:
                pickle.dump(out, f)
            os.replace(lp + ".tmp", lp)
        return out

    def bldcol(self, key, skip=()):
        """{tile, hash, pos, frame, P local (n, 3), T (m, 3), raw} of a cached tile's bldcol, None without one; only
        {tile, hash} when (tile, hash) is in skip (a variant already read: the shape is the same)."""
        import cdae
        import geotiles
        ent = self._entry(key)
        if ent is None:
            return None
        tile, mh, pos, raw = ent
        if (tile, mh) in skip:
            return {"tile": tile, "hash": mh, "skip": True}
        gx, gy = (int(v) for v in tile.split("_")[1:])
        tf = geotiles.geobox(gx, gy).frame
        d = cdae.decode(raw)
        Ps, Ts, nv = [], [], 0
        for mm in d["meshes"]:
            if mm.get("type") != 0:
                continue
            a = cdae.mesh_arrays(mm)
            Pm = np.asarray(a["verts"], np.float64)
            idx = np.asarray(a["indices"], np.int64)
            for start, count, _fl in np.asarray(a["primitives"]).reshape(-1, 3):
                Ts.append(idx[start:start + count].reshape(-1, 3)[:, ::-1] + nv)
            Ps.append(Pm)
            nv += len(Pm)
        if not Ps:
            return None
        Pe = np.vstack(Ps)
        la, lo, h = tf.enu_to_geodetic(Pe[:, 0] + pos[0], Pe[:, 1] + pos[1], Pe[:, 2] + pos[2])
        x, y = to_local(la, lo)
        P = np.column_stack([x, y, np.asarray(h, np.float64)])
        return {"tile": tile, "hash": mh, "pos": pos, "frame": tf, "P": P,
                "T": np.vstack(Ts) if Ts else np.zeros((0, 3), np.int64), "raw": raw}

    @staticmethod
    def back(info, P):
        """Local metres -> the tile shape's own vertex frame."""
        la, lo = from_local(P[:, 0], P[:, 1])
        e, n, u = info["frame"].geodetic_to_enu(la, lo, P[:, 2])
        pos = info["pos"]
        return np.column_stack([np.asarray(e) - pos[0], np.asarray(n) - pos[1], np.asarray(u) - pos[2]])


def bldcol_cut(info, cs, near=()):
    import cdae
    P, T = np.hstack([info["P"], np.zeros((len(info["P"]), 1))]), info["T"]
    P, T, n_cut = cut_all(P, T, cs, near)
    P = P[:, :3]
    Pe = Tiles.back(info, P)
    raw = cdae.encode(Pe.astype(np.float32), np.asarray(T, np.int64), material="bne_bld_panel",
                      collision_only=True, close=False, unaligned=False)
    return P, T, raw, n_cut


# --- main ------------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="report only, change nothing")
    ap.add_argument("--shapes", default=None, help="the mod's art/shapes folder")
    ap.add_argument("--backup", default=os.path.join(OUTER, "_backup_before_claude_fixes", "round_passthroughs"))
    ap.add_argument("--report", default=None, help="write the per-passage report (json) here")
    ap.add_argument("--tile-cache", default=None, help="keep the tiles' bldcol bytes in this folder (a slow disk)")
    ap.add_argument("--codes", default="newest",
                    help="server code keys whose cached tiles to patch: newest (the last generation), all, or a list")
    ap.add_argument("--part", choices=("gates", "drawn", "all", "collision"), default="gates",
                    help="gates (default): the corridors for the server, which cuts every road tile's collision itself; "
                         "drawn: also the static chunks (uninstall the facades first); all, collision: the old way, "
                         "copies of the cached tiles")
    args = ap.parse_args()
    t0 = time.time()
    import cdae, geotiles, revisit, revisitpack  # noqa: F401,E401 (before the pack store's ~1000 open handles)
    shapes = args.shapes or mod_shapes()
    lod2 = os.path.join(shapes, "vilnius_lod2")
    outdir = os.path.join(shapes, "vilnius_passthroughs")
    cs = corridors()
    if not args.check:
        write_gates(cs)
    if args.part == "gates":
        return 0

    # 1) drawn: the static chunks
    man_p = os.path.join(lod2, "chunks_manifest.json")
    with open(man_p, encoding="utf-8") as f:
        man = json.load(f)
    chunk_todo = {}             # file -> [corridor]
    for e in man.get("chunks", []):
        ox, oy = e["origin_m"]
        sz = float(e["chunk_size_m"])
        for c in cs:
            x0, y0, x1, y1 = bbox_of(c, 0.0)
            if x1 >= ox - 150 and x0 <= ox + sz + 150 and y1 >= oy - 150 and y0 <= oy + sz + 150:
                chunk_todo.setdefault(e["file"], []).append(c)
    for c in cs:
        c["bb"] = bbox_of(c, 2.0)
        c["vis"] = 0
        c["vis_after"] = 0
        c["col"] = 0
        c["col_after"] = 0
        c["tiles"] = []
    chunk_cut_n = 0
    man_changed = False
    cut_files = []
    if args.part == "collision":
        chunk_todo = {}
    for k, (fn, lst) in enumerate(sorted(chunk_todo.items()), 1):
        p = os.path.join(lod2, fn)
        if not os.path.exists(p):
            continue
        Pc, Nc, UVc, Cc, Tc, TMc, names = chunk_read(p)
        hit, near = [], []
        for c in lst:
            bb = bbox_of(c, 2.0)
            if not _overlaps(bb, Pc, Tc):
                continue
            near.append(c)
            nb = len(blocking(Pc, Tc, c))
            if nb:
                c["vis"] += nb
                hit.append(c)
        if not hit:
            continue
        P2, N2, UV2, C2, T2, TM2, n_cut = chunk_cut(Pc, Nc, UVc, Cc, Tc, TMc, hit, _touching(near, hit))
        P2d = P2.astype(np.float64)
        for c in near:
            c["vis_after"] += len(blocking(P2d, T2, c))
        chunk_cut_n += 1
        cut_files.append(fn)
        print(f"[passthroughs] chunk {fn}: {len(hit)} passage(s) cut, {len(Tc)} -> {len(T2)} tris", flush=True)
        if args.check:
            continue
        import cdae
        raw = cdae.encode(P2, T2, normals=N2, uvs=UV2, material=names, tri_materials=TM2, colors=C2, close=False,
                          split_drawn=(len(P2) > cdae.VERTS_MAX))
        os.makedirs(os.path.join(args.backup, "vilnius_lod2"), exist_ok=True)
        bk = os.path.join(args.backup, "vilnius_lod2", fn)
        if not os.path.exists(bk):              # (the first run's original: a second run keeps it)
            shutil.copy2(p, bk)
        stem = os.path.splitext(fn)[0]
        out = os.path.join(lod2, stem + ".cdae")
        with open(out + ".tmp", "wb") as f:
            f.write(raw)
        os.replace(out + ".tmp", out)
        if fn.endswith(".dae"):                 # (a live .dae: now its .cdae, as compile_vilnius_lod2_cdae does)
            os.replace(p, p + ".pre_passthroughs")
            for e in man.get("chunks", []):
                if e.get("file") == fn:
                    e["file"] = stem + ".cdae"
            man_changed = True

    if man_changed and not args.check:
        bk = os.path.join(args.backup, "vilnius_lod2", "chunks_manifest.json")
        if not os.path.exists(bk):
            shutil.copy2(man_p, bk)
        with open(man_p + ".tmp", "w", encoding="utf-8") as f:
            json.dump(man, f, indent=2)
        os.replace(man_p + ".tmp", man_p)

    if args.part == "drawn":
        return 0
    # 2) collision: the cached road tiles' bldcol
    cache = cache_dir()
    idx = tile_index(cache) if args.part != "drawn" else {}
    codes = _codes(cache, args.codes)
    if codes is not None:
        idx = {k: v for k, v in idx.items() if v[0] in codes}
        print(f"[passthroughs] server code key(s) {', '.join(sorted(codes))}: {len(idx)} cached road tiles", flush=True)
    tiles = Tiles(cache, args.tile_cache)
    near_keys = []
    for key, (_code, s_, w_, n_, e_) in idx.items():
        for c in cs:
            la, lo = c["ll"][:, 1], c["ll"][:, 0]
            if _near_tile(la, lo, s_, w_, n_, e_):
                near_keys.append(key)
                break
    if args.tile_cache and near_keys:          # (a slow disk: the reads side by side first)
        from concurrent.futures import ThreadPoolExecutor
        todo = [k for k in near_keys if not os.path.exists(os.path.join(args.tile_cache, k + ".pkl"))]
        print(f"[passthroughs] {len(near_keys)} cached tiles near a passage, {len(todo)} to read", flush=True)
        with ThreadPoolExecutor(8) as ex:
            for i, _r in enumerate(ex.map(tiles._entry, todo), 1):
                if i % 100 == 0:
                    print(f"[passthroughs]   read {i}/{len(todo)}", flush=True)
    by_tile = {}                # (tile, meshHash) -> (info, [corridor], [corridor near])
    seen = set()
    seen_keys = 0
    for key, (_code, s, w, n, e) in idx.items():
        hits = []
        for c in cs:
            la, lo = c["ll"][:, 1], c["ll"][:, 0]
            if _near_tile(la, lo, s, w, n, e):
                hits.append(c)
        if not hits:
            continue
        seen_keys += 1
        info = tiles.bldcol(key, seen)
        if info is None or not info["hash"]:
            continue
        tk = (info["tile"], info["hash"])
        if tk in seen:
            continue
        seen.add(tk)
        lst, near = [], []
        x0, y0 = info["P"][:, :2].min(0)
        x1, y1 = info["P"][:, :2].max(0)
        for c in cs:             # (by the tile's own geometry: a big building reaches far past the tile's edge)
            bx0, by0, bx1, by1 = c["bb"]
            if bx1 < x0 or bx0 > x1 or by1 < y0 or by0 > y1 or not _overlaps(c["bb"], info["P"], info["T"]):
                continue
            near.append(c)
            nb = len(blocking(info["P"], info["T"], c))
            if nb:
                lst.append(c)
                c["col"] += nb
                c["tiles"].append(info["tile"])
        if lst:
            by_tile[tk] = (info, lst, near)
    print(f"[passthroughs] {seen_keys} cached tile variants near a passage, {len(by_tile)} building colliders to cut",
          flush=True)
    entries = {}
    for (tile, mh), (info, lst, near) in sorted(by_tile.items(), key=lambda kv: kv[0]):
        P2, T2, raw, n_cut = bldcol_cut(info, lst, _touching(near, lst))
        for c in near:
            c["col_after"] += len(blocking(P2, T2, c))
        name = f"{tile}_{mh}.cdae"
        entries.setdefault(tile, {})[mh] = name
        if not args.check:
            os.makedirs(outdir, exist_ok=True)
            with open(os.path.join(outdir, name + ".tmp"), "wb") as f:
                f.write(raw)
            os.replace(os.path.join(outdir, name + ".tmp"), os.path.join(outdir, name))
    if not args.check and args.part != "drawn":
        old = glob.glob(os.path.join(outdir, "*.cdae"))
        keep = {n for v in entries.values() for n in v.values()}
        for p in old:
            if os.path.basename(p) not in keep:
                os.replace(p, p + ".old")
        with open(os.path.join(outdir, "passthroughs.json.tmp"), "w", encoding="utf-8") as f:
            json.dump({"version": 1, "dir": SHAPES_VFS, "made": time.strftime("%Y-%m-%d %H:%M"),
                       "tiles": entries}, f, indent=1)
        os.replace(os.path.join(outdir, "passthroughs.json.tmp"), os.path.join(outdir, "passthroughs.json"))
    if not args.check:
        # (an engine temp copy of a chunk shadows the mod's file: moved aside, as after the bore clip)
        for tdir in _temp_dirs():
            for fn in cut_files:
                tp = os.path.join(tdir, os.path.splitext(fn)[0] + ".cdae")
                if os.path.exists(tp):
                    dst = os.path.join(args.backup, "stale_temp")
                    os.makedirs(dst, exist_ok=True)
                    os.replace(tp, os.path.join(dst, os.path.basename(tp)))
                    print(f"[passthroughs] moved the engine's stale temp copy {tp} aside")

    # report
    blocked = [c for c in cs if c["vis"] or c["col"]]
    left = [c for c in blocked if c["vis_after"] or c["col_after"]]
    print(f"[passthroughs] {len(cs)} passages checked: {len(blocked)} blocked "
          f"({sum(1 for c in cs if c['vis'])} drawn, {sum(1 for c in cs if c['col'])} collision); "
          f"after the cut {len(left)} still blocked; {chunk_cut_n} chunks, {len(by_tile)} colliders "
          f"({'check only' if args.check else 'written'}), {time.time() - t0:.0f} s")
    for c in left[:30]:
        print(f"[passthroughs]   still blocked: {c['id']} {c['name']} drawn {c['vis_after']} collision {c['col_after']}")
    named = [c for c in cs if c["name"]]
    for c in named:
        print(f"[passthroughs]   {c['name']:28s} {c['id'][:14]:14s} drawn {c['vis']}->{c['vis_after']}  "
              f"collision {c['col']}->{c['col_after']}")
    if args.report:
        with open(args.report, "w", encoding="utf-8") as f:
            json.dump([{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in c.items()
                        if k not in ("boxes", "test_xy", "bb")}
                       for c in cs], f)
    return 0


def _codes(cache, arg):
    """The code keys to patch: None for all."""
    if arg == "all":
        return None
    if arg != "newest":
        return set(a.strip() for a in arg.split(",") if a.strip())
    try:
        with open(os.path.join(cache, "revisit", "generations.json"), encoding="utf-8") as f:
            gens = json.load(f)
        return {max(gens, key=lambda g: float(g.get("t", 0)))["code"]}
    except (OSError, ValueError, KeyError):
        return None


def _temp_dirs():
    out = []
    user = os.environ.get("BNE_BEAMNG_USER_DIR") or getattr(vpaths, "BEAMNG_USER_DIR", None)
    cands = [user] if user else []
    cands.append(os.path.join(os.path.dirname(OUTER), "beamNG.drive.mods", "current"))
    for u in cands:
        if u:
            t = os.path.join(u, "temp", "levels", "beamng_earth", "art", "shapes", "vilnius_lod2")
            if os.path.isdir(t):
                out.append(t)
    return out


if __name__ == "__main__":
    sys.exit(main())
