"""Night window maps for the city's installed Vilnius LoD2 chunks, read from their compiled shapes (no Blender).

Written 2026-12-16. bake_vilnius_lod2_textures.py makes <mat>_e.dds for chunks it bakes from now on. This makes the
same maps for the chunks already in the game, without a 12-15 h re-bake that would also drop the hand fixes made
after the bake (tunnel portal clips, embankment crops, landmark patches, the 1024 px atlases). Each chunk's .cdae (or
.dae) gives the baked material's wall triangles with their atlas UVs and positions; buildings are the shape's
connected pieces, matched to the nearest Pastatai_3D building for the classifier's archetype. vilnius_night_mask.py
paints the windows (the bake's own classes and hashes), texconv writes BC1 sRGB, and the chunk's material gets
emissiveMap + emissiveFactor [0, 0, 0] (vilniuslod2.lua ramps it at night).

    python vilnius_night_maps_live.py [--only SUBSTR] [--limit N] [--workers 6] [--dry-run] [--undo]

--undo takes emissiveMap / emissiveFactor out of every vilnius_baked material again (the .dds files stay).
main.materials.json is copied to <ROOT>\\_backup_before_claude_fixes\\night_lights\\ before it is written.
"""
import argparse
import concurrent.futures
import json
import math
import os
import shutil
import subprocess
import sys
import time

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)
sys.path.insert(0, os.path.join(REPO_DIR, "server"))

import cdae  # noqa: E402
import vilnius_classifier as vc  # noqa: E402
import vilnius_night_mask as vnm  # noqa: E402
import vilnius_paths as vp  # noqa: E402

LOD2 = vp.LOD2_OUT
TEX_DIR = os.path.join(LOD2, "textures", "baked")
VFS_TEX = "/levels/beamng_earth/art/shapes/vilnius_lod2/textures/baked"
META = os.path.join(vp.ROOT, "data", "lithuania", "pastatai_3d", "metadata.json")
TEXCONV = os.path.join(vp.ROOT, "tools", "texconv.exe")
SKIRT_M = 1.5           # (bake --skirt-m: the walls reach this far under the ground)
MATCH_M = 40.0          # a piece further than this from every Pastatai_3D centroid keeps its own height only
NIGHT_CLASS = {"business_curtain": 0}


def night_class(bid, lat, lon, height_m, year):
    """As bake_vilnius_lod2_textures.night_class (0 office, 1 panel, 2 low-rise / Old Town, 3 mixed)."""
    arch = vc.classify_building(bid, lat, lon, height_m, year=year, building_type="")["archetype"]
    if arch in NIGHT_CLASS:
        return NIGHT_CLASS[arch]
    if arch.startswith("soviet_panel"):
        return 1
    if arch != "oldtown_historic" and float(height_m or 0.0) >= 12.0:
        return 3
    return 2


def load_shape(path):
    """(P (n,3), UV (n,2) Blender-style v, T (k,3) CCW, M (k,), material names) of a .cdae or .dae."""
    if path.lower().endswith(".cdae"):
        sh = cdae.read(path)
        P, UV, T, M = cdae.drawn_triangles(sh["meshes"])
        return P, UV, T, M, [m["name"] for m in sh["materials"]]
    import compile_vilnius_lod2_cdae as cc
    P, N, UV, C, T, TM, names = cc.parse_dae(path)
    return (np.asarray(P, np.float64), np.asarray(UV, np.float64), np.asarray(T, np.int64),
            np.asarray(TM, np.int64), list(names))


def pieces(P, T):
    """Connected piece index per triangle (vertices joined where their positions meet, to 1 cm)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    key = np.round(P * 100.0).astype(np.int64)
    _, vid = np.unique(key, axis=0, return_inverse=True)
    vid = vid.reshape(-1)
    t = vid[T]
    n = int(vid.max()) + 1
    rows = np.concatenate([t[:, 0], t[:, 1]])
    cols = np.concatenate([t[:, 1], t[:, 2]])
    g = coo_matrix((np.ones(len(rows), np.int8), (rows, cols)), shape=(n, n))
    _, lab = connected_components(g, directed=False)
    return lab[t[:, 0]]


class Buildings:
    def __init__(self):
        with open(META, encoding="utf-8") as f:
            meta = json.load(f)
        self.ids = list(meta.keys())
        lat = np.array([float(meta[k].get("lat", vc.ORIGIN_LAT)) for k in self.ids])
        lon = np.array([float(meta[k].get("lon", vc.ORIGIN_LON)) for k in self.ids])
        r = 6378137.0
        self.x = np.radians(lon - vc.ORIGIN_LON) * r * math.cos(math.radians(vc.ORIGIN_LAT))
        self.y = np.radians(lat - vc.ORIGIN_LAT) * r
        self.lat, self.lon = lat, lon
        self.h = np.array([float(meta[k].get("height_m") or 0.0) for k in self.ids])
        self.year = [meta[k].get("statybos_metai") for k in self.ids]
        from scipy.spatial import cKDTree
        self.tree = cKDTree(np.column_stack([self.x, self.y]))

    def nearest(self, x, y):
        d, i = self.tree.query([x, y])
        return (int(i) if d <= MATCH_M else None)


def chunk_tris(path, blds):
    """(material name, tris, blds) in vilnius_night_mask's format, or None without a baked material."""
    P, UV, T, M, names = load_shape(path)
    baked = [k for k, n in enumerate(names) if n.startswith("vilnius_baked")]
    if not baked or len(T) == 0:
        return None
    mat_i = baked[0]
    lab = pieces(P, T)
    a, b, c = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
    nrm = np.cross(b - a, c - a)
    ln = np.linalg.norm(nrm, axis=1)
    ok = ln > 1e-9
    nrm[ok] /= ln[ok][:, None]
    wall = ok & (M == mat_i) & (np.abs(nrm[:, 2]) < 0.3)
    if not np.any(wall):
        return names[mat_i], [], {}
    # per piece: lowest and highest point, centroid
    zmin = np.full(lab.max() + 1, np.inf)
    zmax = np.full(lab.max() + 1, -np.inf)
    for k in range(3):
        z = P[T[:, k], 2]
        np.minimum.at(zmin, lab, z)
        np.maximum.at(zmax, lab, z)
    cnt = np.bincount(lab).astype(np.float64)
    cx = np.bincount(lab, weights=(a[:, 0] + b[:, 0] + c[:, 0]) / 3.0) / np.maximum(cnt, 1)
    cy = np.bincount(lab, weights=(a[:, 1] + b[:, 1] + c[:, 1]) / 3.0) / np.maximum(cnt, 1)
    info = {}
    tris = []
    for ti in np.nonzero(wall)[0]:
        pc = int(lab[ti])
        if pc not in info:
            gz = float(zmin[pc]) + SKIRT_M
            top = float(zmax[pc]) - gz
            j = blds.nearest(cx[pc], cy[pc])
            if j is not None:
                bid, lat, lon, h, yr = blds.ids[j], blds.lat[j], blds.lon[j], blds.h[j] or top, blds.year[j]
            else:
                lat, lon = vc.local_m_to_latlon(cx[pc], cy[pc])
                bid, lat, lon, h, yr = f"piece_{os.path.basename(path)}_{pc}", float(lat), float(lon), top, None
            # (a piece that joins several buildings: its own top decides the height class, the nearest one the rest)
            info[pc] = {"c": night_class(bid, float(lat), float(lon), max(float(h), top if j is None else float(h)), yr),
                        "seed": vc._hash_u32(bid, "night") & 0x7FFFFFFF, "top": round(top, 2), "gz": gz}
        n = nrm[ti]
        hl = math.hypot(n[0], n[1]) or 1.0
        nx, ny = n[0] / hl, n[1] / hl
        tx, ty = -ny, nx
        ang = int(round(math.degrees(math.atan2(ny, nx)) / 5.0)) % 72
        p0 = P[T[ti, 0]]
        off = int(round((p0[0] * nx + p0[1] * ny) / 0.5))
        fac = (ang * 100003 + off) & 0x7FFFFFFF
        gz = info[pc]["gz"]
        row = [pc]
        for k in range(3):
            u, v = UV[T[ti, k]]
            row += [round(float(u), 6), round(float(v), 6)]
        for k in range(3):
            p = P[T[ti, k]]
            row += [round(float(p[0] * tx + p[1] * ty), 3), round(float(p[2] - gz), 3)]
        row.append(fac)
        tris.append(row)
    return names[mat_i], tris, {str(k): {kk: vv for kk, vv in v.items() if kk != "gz"} for k, v in info.items()}


def dds_size(path):
    """Width of a .dds (its header), 0 if unreadable."""
    try:
        with open(path, "rb") as f:
            h = f.read(20)
        return int.from_bytes(h[16:20], "little") if h[:4] == b"DDS " else 0
    except OSError:
        return 0


_BLDS = None


def _work(path):
    global _BLDS
    if _BLDS is None:
        _BLDS = Buildings()
    t0 = time.time()
    try:
        r = chunk_tris(path, _BLDS)
        if r is None:
            return path, None, "no baked material"
        mat, tris, binfo = r
        if not tris:
            return path, None, "no baked walls"
        size = min(1024, dds_size(os.path.join(TEX_DIR, f"{mat}.color.dds")) or 1024)
        png = os.path.join(TEX_DIR, f"{mat}_e.png")
        tj = os.path.join(TEX_DIR, f"{mat}_e.tris.json")
        with open(tj, "w", encoding="utf-8") as f:
            json.dump({"tris": tris, "blds": binfo}, f)
        lit = vnm.make_mask(tj, png, size)
        subprocess.run([TEXCONV, "-f", "BC1_UNORM_SRGB", "-srgb", "-m", "0", "-y", "-o", TEX_DIR, png], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        os.remove(tj)
        os.remove(png)
        cls = [v["c"] for v in binfo.values()]
        return path, mat, f"{len(tris)} tris, {lit} lit texels, {size} px, classes o/p/m/l " \
                          f"{cls.count(0)}/{cls.count(1)}/{cls.count(3)}/{cls.count(2)}, {time.time() - t0:.1f}s"
    except Exception as ex:  # noqa: BLE001
        return path, None, f"FAILED {ex!r}"


def write_materials(done, undo=False):
    p = os.path.join(LOD2, "main.materials.json")
    bdir = os.path.join(vp.ROOT, "BeamNG.Earth", "_backup_before_claude_fixes", "night_lights")
    os.makedirs(bdir, exist_ok=True)
    shutil.copy2(p, os.path.join(bdir, time.strftime("main.materials.%Y%m%d_%H%M%S.json")))
    with open(p, encoding="utf-8") as f:
        mats = json.load(f)
    n = 0
    for name, m in mats.items():
        if not name.startswith("vilnius_baked") or not isinstance(m, dict):
            continue
        st = (m.get("Stages") or [{}])[0]
        if undo:
            if st.pop("emissiveMap", None) is not None:
                st.pop("emissiveFactor", None)
                n += 1
        elif name in done:
            st["emissiveMap"] = f"{VFS_TEX}/{name}_e.dds"
            st["emissiveFactor"] = [0, 0, 0]
            n += 1
    tmp = p + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(mats, f, indent=2)
    os.replace(tmp, p)
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--undo", action="store_true")
    args = ap.parse_args()
    if args.undo:
        print(f"[night] emissive taken out of {write_materials(set(), undo=True)} materials")
        return
    with open(os.path.join(LOD2, "chunks_manifest.json"), encoding="utf-8") as f:
        man = json.load(f)
    paths = []
    for ch in man["chunks"]:
        p = os.path.join(LOD2, ch["file"])
        if args.only and args.only not in ch["file"]:
            continue
        if os.path.isfile(p):
            paths.append(p)
    if args.limit:
        paths = paths[:args.limit]
    print(f"[night] {len(paths)} chunk shapes", flush=True)
    if args.dry_run:
        b = Buildings()
        for p in paths[:3]:
            r = chunk_tris(p, b)
            print(os.path.basename(p), None if r is None else (r[0], len(r[1]), len(r[2])))
        return
    done, failed = set(), []
    t0 = time.time()
    with concurrent.futures.ProcessPoolExecutor(max_workers=max(1, args.workers)) as ex:
        for k, (path, mat, msg) in enumerate(ex.map(_work, paths), 1):
            if mat:
                done.add(mat)
            elif msg.startswith("FAILED"):
                failed.append((path, msg))
            if k % 25 == 0 or msg.startswith("FAILED") or len(paths) <= 10:
                print(f"[night] {k}/{len(paths)} {os.path.basename(path)}: {msg} ({time.time() - t0:.0f}s)", flush=True)
    n = write_materials(done)
    print(f"[night] {len(done)} maps written, {n} materials wired, {len(failed)} failed, {time.time() - t0:.0f}s")
    for p, m in failed[:20]:
        print("  ", os.path.basename(p), m)


if __name__ == "__main__":
    main()
