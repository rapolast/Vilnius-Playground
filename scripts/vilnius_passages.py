"""Road passages through the Vilnius 3D buildings (Pastatai_3D): tunnel mouths and covered roads.

Why: Pastatai_3D models a building that stands over a road as a solid block from the ground up. Where a road tunnel's
portal sits under one (Gelezinio Vilko g. under the Seimas complex: both mouths under its buildings), the building's
walls and its 1.5 m basement skirt stood across the tube's mouth and the tunnel read as closed. OSM's own buildings
already get their passages (buildings.road_clearance); the Pastatai_3D meshes (live stream: server/pastataibld.py,
baked chunks: scripts/bake_vilnius_lod2_textures.py) did not.

What: a passages file (data/lithuania/passages/vilnius_passages.json) lists corridors, each a polyline in lon/lat with a
half width and a clear height: a road tunnel's portal stretch (PORTAL_OUT_M outside its mouth to PORTAL_IN_M inside,
the whole tunnel when it is short) and a covered road (Overture's is_covered). cut() takes a building's triangles and
removes what lies inside a corridor below the building's base + the clear height (the triangles split on the
corridor's faces: what is outside is kept exactly), then lines the opening (two side walls and a ceiling) so it reads as
an arch through the building rather than a hole into its hollow inside.

Build the file:  python scripts/vilnius_passages.py scan  (reads the cached Overture road cells; no network)
Rebake the static chunks it touches:  python scripts/vilnius_passages.py scan --rebake
"""
import argparse
import glob
import hashlib
import json
import math
import os
import sys

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import vilnius_paths as vp  # noqa: E402

ROOT_DIR = vp.ROOT
DEFAULT_PATH = os.path.join(ROOT_DIR, "data", "lithuania", "passages", "vilnius_passages.json")
DEFAULT_CACHE = vp.CACHE
ENV_PATH = "BNE_VILNIUS_PASSAGES"
CITY_BBOX = (54.572, 25.024, 54.835, 25.482)    # (s, w, n, e) as tools_vilnius_i3s.py

VERSION = 1
PORTAL_OUT_M = 15.0     # m of the road outside a tunnel's mouth in its portal corridor
PORTAL_IN_M = 45.0      # m inside the mouth (a tunnel this long or shorter twice over: all of it)
MOTOR_CLASSES = {"motorway", "trunk", "primary", "secondary", "tertiary", "residential", "living_street",
                 "unclassified", "service", "pedestrian"}
SKIP_SUBCLASSES = {"driveway", "parking_aisle", "sidewalk", "crosswalk"}
MAJOR = {"motorway", "trunk", "primary", "secondary"}
HALF_M = {"motorway": 8.5, "trunk": 8.5, "primary": 7.0, "secondary": 6.5, "tertiary": 5.5}   # (the tube's own
HALF_DEFAULT = 4.5      # half width and shoulder, roads.TunnelProfiles: 7.7 m on Gelezinio Vilko's two lanes)
H_MAJOR = 5.5           # m clear height cut over a major road's corridor (from the building's base)
H_MINOR = 4.5           # ... any other road's (a gate arch, a yard entrance)
H_INNER = 0.4           # m over a longer tunnel's inside, between its portal stretches: the walls' basement skirt (1.5 m
                        # into the ground) out of the tube's vault, which lies about at the ground under a shallow city
                        # tunnel (cut over the seating's skirt threshold, 0.35 m, so the cut edge is not skirted again)
M_PER_DEG_LAT = 111_320.0


# --- the file --------------------------------------------------------------------------------------------------------
_CACHE = {"path": None, "mtime": None, "data": None}


def path():
    return os.environ.get(ENV_PATH, "").strip() or DEFAULT_PATH


def load(p=None):
    """The passages [{"id", "name", "cls", "half", "h", "pts": [[lon, lat], ...]}], [] when there is no file. Cached
    by the file's mtime."""
    p = p or path()
    try:
        mt = os.path.getmtime(p)
    except OSError:
        return []
    if _CACHE["path"] == p and _CACHE["mtime"] == mt:
        return _CACHE["data"]
    try:
        with open(p, encoding="utf-8") as f:
            data = json.load(f).get("passages", [])
    except (OSError, ValueError):
        data = []
    _CACHE.update(path=p, mtime=mt, data=data)
    return data


def key(p=None):
    """A short tag of the passages file's content for cache keys ("" without one)."""
    pas = load(p)
    if not pas:
        return ""
    h = hashlib.sha1(json.dumps(pas, sort_keys=True).encode("utf-8")).hexdigest()[:8]
    return f"-ps{h}"


def boxes_local(to_local, bbox=None, passages=None, margin=30.0):
    """The passages' straight pieces as boxes in a local metre frame: [(ax, ay, bx, by, half, h, ext0, ext1)],
    to_local(lat, lon) -> (x, y). bbox (x0, y0, x1, y1) in that frame: only the pieces near it."""
    out = []
    for ps in (load() if passages is None else passages):
        pts = [to_local(float(la), float(lo)) for lo, la in ps.get("pts", [])]
        if len(pts) < 2:
            continue
        half, h = float(ps.get("half", HALF_DEFAULT)), float(ps.get("h", H_MINOR))
        n = len(pts) - 1
        for i in range(n):
            (ax, ay), (bx, by) = pts[i], pts[i + 1]
            if math.hypot(bx - ax, by - ay) < 0.05:
                continue
            if bbox is not None:
                x0, y0, x1, y1 = bbox
                if max(ax, bx) < x0 - margin - half or min(ax, bx) > x1 + margin + half or \
                        max(ay, by) < y0 - margin - half or min(ay, by) > y1 + margin + half:
                    continue
            # (inner joints overlap by the half width: no wedge left standing at a bend)
            out.append((ax, ay, bx, by, half, h, half if i > 0 else 0.0, half if i < n - 1 else 0.0))
    return out


# --- the cut ---------------------------------------------------------------------------------------------------------
def _split(poly, nrm, c):
    """poly (p, k) split by the plane nrm . xyz = c: (inside part (<= c), outside part), either None."""
    d = poly[:, :3] @ nrm - c
    if (d <= 1e-9).all():
        return poly, None
    if (d >= -1e-9).all():
        return None, poly
    ins, outs = [], []
    p = len(poly)
    for i in range(p):
        a, b = poly[i], poly[(i + 1) % p]
        da, db = d[i], d[(i + 1) % p]
        if da <= 0:
            ins.append(a)
        if da >= 0:
            outs.append(a)
        if (da < 0 < db) or (db < 0 < da):
            t = da / (da - db)
            q = a + (b - a) * t
            ins.append(q)
            outs.append(q)
    ins = np.asarray(ins) if len(ins) >= 3 else None
    outs = np.asarray(outs) if len(outs) >= 3 else None
    return ins, outs


def _fan(poly):
    return [(poly[0], poly[i], poly[i + 1]) for i in range(1, len(poly) - 1)]


def _area2(a, b, c):
    return float(np.linalg.norm(np.cross(b[:3] - a[:3], c[:3] - a[:3])))


def cut(V, T, boxes, z_base, lining=True, with_mask=False):
    """A building's mesh with the passages cut through it: (V2, T2, n_cut). V (n, k >= 3): positions (x, y, z) in the
    boxes' frame, then any per-vertex attributes (interpolated along a cut); T (m, 3) triangles; boxes: boxes_local's;
    z_base: the building's base (its lowest z): the passage is cut from below it to z_base + the box's h. A box that
    misses the building changes nothing (n_cut 0). lining: the opening's side walls and ceiling added (their extra
    attributes copied from the nearest removed vertex). with_mask: (V2, T2, n_cut, lined) with lined (m2,) bool the
    lining's triangles (a bake that drops downward faces keeps them)."""
    V = np.asarray(V, np.float64)
    T = np.asarray(T, np.int64).reshape(-1, 3)
    lined = np.zeros(len(T), bool)
    if not boxes or not len(T):
        return (V, T, 0, lined) if with_mask else (V, T, 0)
    k = V.shape[1]
    n_cut = 0
    for ax, ay, bx, by, half, h, ext0, ext1 in boxes:
        L = math.hypot(bx - ax, by - ay)
        ux, uy = (bx - ax) / L, (by - ay) / L
        nx, ny = -uy, ux
        zc = z_base + h
        a = np.array([ax, ay, 0.0])
        u3, n3 = np.array([ux, uy, 0.0]), np.array([nx, ny, 0.0])
        planes = [(n3, half + n3 @ a), (-n3, half - n3 @ a), (-u3, -(u3 @ a) + ext0),
                  (u3, u3 @ a + L + ext1), (np.array([0.0, 0.0, 1.0]), zc)]
        P = V[:, :3]
        # triangles wholly outside one face of the box are kept as they are
        out_any = np.zeros(len(T), bool)
        for nrm, c in planes:
            d = P @ nrm - c
            out_any |= (d[T] > 1e-9).all(axis=1)
        cand = np.where(~out_any)[0]
        if not len(cand):
            continue
        new_V, new_T = [], []
        removed = []
        base_n = len(V)
        for ti in cand:
            pieces_in = [V[T[ti]]]
            kept = []
            for nrm, c in planes:
                nxt = []
                for poly in pieces_in:
                    i_p, o_p = _split(poly, nrm, c)
                    if o_p is not None:
                        kept.append(o_p)
                    if i_p is not None:
                        nxt.append(i_p)
                pieces_in = nxt
                if not pieces_in:
                    break
            for poly in pieces_in:
                removed.append(poly)
            for poly in kept:
                for tri in _fan(poly):
                    if _area2(*tri) < 1e-6:
                        continue
                    i0 = base_n + len(new_V)
                    new_V.extend(tri)
                    new_T.append((i0, i0 + 1, i0 + 2))
        if not removed:
            continue
        n_cut += 1
        keep_mask = np.ones(len(T), bool)
        keep_mask[cand] = False
        T = T[keep_mask]
        lined = lined[keep_mask]
        if new_V:
            V = np.vstack([V, np.asarray(new_V)])
            T = np.vstack([T, np.asarray(new_T, np.int64)])
            lined = np.concatenate([lined, np.zeros(len(new_T), bool)])
        if lining:
            m0 = len(T)
            V, T = _line(V, T, np.vstack(removed), (ax, ay), (ux, uy), (nx, ny), half, L, ext0, ext1,
                         z_base, zc, k)
            lined = np.concatenate([lined, np.ones(len(T) - m0, bool)])
    return (V, T, n_cut, lined) if with_mask else (V, T, n_cut)


def _line(V, T, rem, a, u, nrm, half, L, ext0, ext1, z_base, zc, k):
    """The opening's lining: side walls (facing into the corridor) where the building reaches past the corridor's
    sides, and the ceiling at zc (facing down), over the stretch the removed pieces span."""
    ax, ay = a
    ux, uy = u
    nx, ny = nrm
    rx, ry = rem[:, 0] - ax, rem[:, 1] - ay
    t = rx * ux + ry * uy
    s = rx * nx + ry * ny
    t0, t1 = max(float(t.min()), -ext0), min(float(t.max()), L + ext1)
    s0, s1 = max(float(s.min()), -half), min(float(s.max()), half)
    if t1 - t0 < 0.5 or s1 - s0 < 0.5:
        return V, T
    attr = rem[np.argmin(rem[:, 2]), 3:] if k > 3 else np.zeros(0)
    zlo = z_base
    zhi = min(zc, float(rem[:, 2].max()))
    if zhi - zlo < 0.5:
        return V, T

    def P(tt, ss, z):
        return np.concatenate([[ax + ux * tt + nx * ss, ay + uy * tt + ny * ss, z], attr])

    quads = []      # (corners, the way it faces: into the corridor / down)
    if s1 >= half - 0.05:        # the building goes on past the left side: a wall there, facing -n
        quads.append(((P(t1, s1, zlo), P(t1, s1, zhi), P(t0, s1, zhi), P(t0, s1, zlo)), (-nx, -ny, 0.0)))
    if s0 <= -half + 0.05:       # ... the right side, facing +n
        quads.append(((P(t0, s0, zlo), P(t0, s0, zhi), P(t1, s0, zhi), P(t1, s0, zlo)), (nx, ny, 0.0)))
    if zhi >= zc - 0.05:         # the ceiling, facing down
        quads.append(((P(t0, s0, zhi), P(t0, s1, zhi), P(t1, s1, zhi), P(t1, s0, zhi)), (0.0, 0.0, -1.0)))
    if not quads:
        return V, T
    add_V, add_T = [], []
    i0 = len(V)
    for q, f in quads:
        # each face twice: the way it faces, and a back copy 3 cm behind it the other way (whatever a later normal
        # recalculation makes of it, one side shows into the passage and one into the building)
        back = np.zeros(len(q[0]))
        back[:3] = -0.03 * np.asarray(f)
        for corners in (q, tuple(c + back for c in reversed(q))):
            add_V.extend(corners)
            add_T.append((i0, i0 + 1, i0 + 2))
            add_T.append((i0, i0 + 2, i0 + 3))
            i0 += 4
    return np.vstack([V, np.asarray(add_V)]), np.vstack([T, np.asarray(add_T, np.int64)])


# --- the scan --------------------------------------------------------------------------------------------------------
def _m_per_deg_lon(lat):
    return M_PER_DEG_LAT * math.cos(math.radians(lat))


def _arc(pts):
    lat0 = float(np.mean(pts[:, 1]))
    kx = _m_per_deg_lon(lat0)
    d = np.hypot(np.diff(pts[:, 0]) * kx, np.diff(pts[:, 1]) * M_PER_DEG_LAT)
    return np.concatenate([[0.0], np.cumsum(d)])


def _sub(pts, s, a, b):
    """The polyline pts (arc s) from arc a to b (clamped; a straight run past the ends where a < 0 or b > the end)."""
    L = float(s[-1])
    out = []

    def at(x):
        if x <= 0:
            d = pts[1] - pts[0]
            n = math.hypot(d[0] * _m_per_deg_lon(pts[0][1]), d[1] * M_PER_DEG_LAT) or 1.0
            return pts[0] + d * (x / n)
        if x >= L:
            d = pts[-1] - pts[-2]
            n = math.hypot(d[0] * _m_per_deg_lon(pts[-1][1]), d[1] * M_PER_DEG_LAT) or 1.0
            return pts[-1] + d * ((x - L) / n)
        i = int(np.searchsorted(s, x, side="right") - 1)
        i = min(max(i, 0), len(s) - 2)
        f = (x - s[i]) / max(s[i + 1] - s[i], 1e-9)
        return pts[i] + (pts[i + 1] - pts[i]) * f

    out.append(at(a))
    for i in range(len(s)):
        if a < s[i] < b:
            out.append(pts[i])
    out.append(at(b))
    return np.asarray(out)


def _ranges(d, i, names):
    """[(start, end)] fractions of feature i where a flag in names (or a level < 0 for "level") holds."""
    out = []
    ff = d["rule.flags.feature"]
    sel = np.where(ff == i)[0]
    for j in sel:
        if str(d["rule.flags.value"][j]) in names:
            out.append((float(d["rule.flags.start"][j]), float(d["rule.flags.end"][j]), str(d["rule.flags.value"][j])))
    if "level" in names and "rule.level.feature" in d.files:
        for j in np.where(d["rule.level.feature"] == i)[0]:
            if float(d["rule.level.value"][j]) < 0:
                out.append((float(d["rule.level.start"][j]), float(d["rule.level.end"][j]), "is_tunnel"))
    return out


def _merge(rs):
    rs = sorted((a, b) for a, b, _ in rs)
    out = []
    for a, b in rs:
        if out and a <= out[-1][1] + 1e-4:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def scan(cache_dir, bbox=CITY_BBOX, log=print):
    """The passages from the cached Overture road cells in bbox (s, w, n, e)."""
    s_, w_, n_, e_ = bbox
    files = glob.glob(os.path.join(cache_dir, "mapdata", "v2", "overture*", "*", "roads*", "14", "*", "*.npz"))
    log(f"[passages] {len(files)} cached road cells")
    seen = {}
    for k, fp in enumerate(files, 1):
        try:
            zx = int(os.path.basename(os.path.dirname(fp)))
            zy = int(os.path.splitext(os.path.basename(fp))[0])
        except ValueError:
            continue
        n2 = 2 ** 14
        lon0, lon1 = zx / n2 * 360 - 180, (zx + 1) / n2 * 360 - 180
        lat1 = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * zy / n2))))
        lat0 = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * (zy + 1) / n2))))
        if lon1 < w_ or lon0 > e_ or lat1 < s_ or lat0 > n_:
            continue
        try:
            d = np.load(fp, allow_pickle=True)
            ids = d["ids"]
            po, ro, co, ll = d["part_off"], d["ring_off"], d["coord_off"], d["lonlat"]
            cls_a, sub_a = d["attr.class"], d["attr.subclass"]
            names = d["attr.name"] if "attr.name" in d.files else None
            clipped = d["clipped"] if "clipped" in d.files else np.zeros(len(ids), bool)
        except Exception as ex:      # (a cell being written, an older format)
            log(f"[passages]   skip {fp}: {type(ex).__name__}")
            continue
        for i in range(len(ids)):
            fid = str(ids[i])
            cls, sub = str(cls_a[i]), str(sub_a[i])
            if cls not in MOTOR_CLASSES or sub in SKIP_SUBCLASSES:
                continue
            rs = _ranges(d, i, {"is_tunnel", "is_covered", "level"})
            if not rs:
                continue
            if fid in seen and not seen[fid]["clipped"]:
                continue
            pts = np.asarray(ll[co[ro[po[i]]]:co[ro[po[i + 1]]]], np.float64)
            if len(pts) < 2:
                continue
            seen[fid] = {"clipped": bool(clipped[i]), "pts": pts, "cls": cls, "rs": rs,
                         "name": str(names[i]) if names is not None else ""}
    passages = []
    for fid, f in sorted(seen.items()):
        pts, cls = f["pts"], f["cls"]
        s = _arc(pts)
        L = float(s[-1])
        half = HALF_M.get(cls, HALF_DEFAULT)
        h = H_MAJOR if cls in MAJOR else H_MINOR
        covered = {(a, b) for a, b, nm in f["rs"] if nm == "is_covered"}
        for a, b in _merge(f["rs"]):
            sa, sb = a * L, b * L
            if sb - sa < 1.0:
                continue
            if (a, b) in covered or sb - sa <= 2 * PORTAL_IN_M:
                spans = [(sa - PORTAL_OUT_M, sb + PORTAL_OUT_M, h)]
            else:
                spans = [(sa - PORTAL_OUT_M, sa + PORTAL_IN_M, h), (sb - PORTAL_IN_M, sb + PORTAL_OUT_M, h),
                         (sa + PORTAL_IN_M - 1.0, sb - PORTAL_IN_M + 1.0, H_INNER)]
            for j, (x0, x1, hh) in enumerate(spans):
                sp = _sub(pts, s, x0, x1)
                passages.append({"id": f"{fid}@{a:.4f}-{b:.4f}#{j}", "name": f["name"], "cls": cls,
                                 "half": half, "h": hh, "pts": [[round(float(x), 7), round(float(y), 7)] for x, y in sp]})
    log(f"[passages] {len(passages)} corridors from {len(seen)} tunnel / covered roads")
    return passages


def write(passages, p=None):
    p = p or path()
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = p + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"version": VERSION, "passages": passages}, f, ensure_ascii=False, indent=1)
    os.replace(tmp, p)
    return p


def chunks_touched(passages, chunk_size=500.0):
    """The static chunks (cx, cy) a passage corridor runs through (vilnius_classifier local metres)."""
    import vilnius_classifier as vc
    out = set()
    for ps in passages:
        for lo, la in ps["pts"]:
            x, y = vc.latlon_to_local_m(la, lo)
            for dx in (-ps["half"], 0.0, ps["half"]):
                for dy in (-ps["half"], 0.0, ps["half"]):
                    out.add((int(math.floor((x + dx) / chunk_size)), int(math.floor((y + dy) / chunk_size))))
    return sorted(out)


def baked_chunks_touched(passages, out_dir):
    """[(cx, cy, size_m)]: the baked static chunks (500 m grid vilnius_chunk_<cx>_<cy>.dae, 250 m grid
    vilnius_chunk250_[_]<cx>_<cy>.dae) a passage corridor runs through. The two grids share ids, so the size
    goes with each one (the batch pipeline's --chunk-size)."""
    have = set()
    if out_dir and os.path.isdir(out_dir):
        for fn in os.listdir(out_dir):
            if not fn.endswith(".dae"):
                continue
            for pre, sz in (("vilnius_chunk250__", 250), ("vilnius_chunk250_", 250), ("vilnius_chunk_", 500)):
                if fn.startswith(pre):
                    try:
                        cx, cy = fn[len(pre):-4].split("_")
                        have.add((int(cx), int(cy), sz))
                    except ValueError:
                        pass
                    break
    out = []
    for sz in (500, 250):
        out += [(cx, cy, sz) for cx, cy in chunks_touched(passages, float(sz)) if (cx, cy, sz) in have]
    return out


def _run_to_end(cmd):
    """(exit code, Ctrl+C pressed): runs cmd. On Ctrl+C the batch pipeline finishes its chunk and stops by
    itself, so it is waited for here, not killed (a killed Blender export can leave a half-written chunk).
    A second Ctrl+C stops it at once."""
    import subprocess
    p = subprocess.Popen(cmd)
    try:
        return p.wait(), False
    except KeyboardInterrupt:
        print("[passages] Ctrl+C: letting the current chunk finish (Ctrl+C again to stop at once) ...", flush=True)
        try:
            return p.wait(), True
        except KeyboardInterrupt:
            p.kill()
            p.wait()
            return 130, True


def main():
    ap = argparse.ArgumentParser(description="Tunnel / covered-road passages through the Vilnius 3D buildings")
    sub = ap.add_subparsers(dest="cmd")
    sc = sub.add_parser("scan", help="build the passages file from the cached Overture road cells")
    sc.add_argument("--cache-dir", default=os.environ.get("BNGE_CACHE_DIR") or DEFAULT_CACHE)
    sc.add_argument("--out", default="")
    sc.add_argument("--rebake", action="store_true", help="re-bake the static chunks the passages run through")
    args = ap.parse_args()
    if args.cmd != "scan":
        ap.print_help()
        return 2
    passages = scan(args.cache_dir)
    p = write(passages, args.out or None)
    print(f"[passages] wrote {p}")
    for ps in passages:
        if ps["cls"] in MAJOR and ps["h"] > H_INNER:
            print(f"[passages]   {ps['cls']:9s} {ps['name'] or '(no name)'}  {len(ps['pts'])} pts")
    if args.rebake:
        import subprocess
        import vilnius_classifier as vc  # noqa: F401 (chunks_touched)
        out_dir = None
        try:
            import vilnius_batch_pipeline as vbp
            out_dir = vbp.DEFAULT_OUT
        except Exception:
            pass
        todo = baked_chunks_touched(passages, out_dir)
        print(f"[passages] {len(todo)} baked chunk(s) to re-bake: {[f'{cx}_{cy}@{sz}' for cx, cy, sz in todo]}")
        failed = []
        for i, (cx, cy, sz) in enumerate(todo, 1):
            print(f"[passages] [{i}/{len(todo)}] re-baking chunk {cx}_{cy} ({sz} m) ...", flush=True)
            # (--chunk=...: an id like -11_-3 after a plain --chunk reads as an option and argparse refuses it)
            cmd = [sys.executable, os.path.join(SCRIPT_DIR, "vilnius_batch_pipeline.py"),
                   f"--chunk={cx}_{cy}", f"--chunk-size={sz}", "--force"]
            rc, stopped = _run_to_end(cmd)
            if rc != 0:
                print(f"[passages]   chunk {cx}_{cy} failed (exit {rc})")
                failed.append(f"{cx}_{cy}")
            if stopped:
                print(f"[passages] Stopped after chunk {i} of {len(todo)} (Ctrl+C). Run [T] again to finish: "
                      "re-baking a chunk twice does no harm.")
                return 1
        if failed:
            print(f"[passages] {len(failed)} chunk(s) failed: {', '.join(failed)}  (logs\\vilnius_bake.log)")
    print("[passages] DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
