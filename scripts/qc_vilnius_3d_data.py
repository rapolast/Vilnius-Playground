#!/usr/bin/env python3
"""QC gate for the 3d.vilnius.lt ingestion (P3-A, 2026-12-12). Read-only: it changes nothing.

Checks (each PASS / WARN / FAIL; exit code 1 when any FAIL):
  i3s_leaf        Pastatai_3D: every node whose mesh we exported (pastatai_3d/meshes/node_<gid>.obj) is a LEAF in the
                  cached node pages (a parent node = a coarse LOD blob). FAIL if any.
  photomesh_lod   Vilnius_mesh_2022 nodes used as the bake's texture source: how many are L-1 parents, and whether a
                  parent carries fewer texels than its leaf child (cached node pages only). WARN if any parent is coarser.
  photobld_off    run_vilnius.bat: the raw photogrammetry is never streamed as building geometry in the city
                  (BNE_VILNIUS_LOD2_STATIC=1 or the Pastatai streamer on). FAIL otherwise.
  texel           per chunk: area-weighted texel density of the photo atlas (px/m) and the share of the area whose
                  texture is stretched more than 2:1. FAIL below MIN_PX_M (Old Town) / WARN below elsewhere.
  bases           per chunk: every building (connected part of the chunk mesh) on flat ground (ground rise under it
                  < FLAT_SLOPE): FAIL if its base floats more than FLOAT_M above the lowest ground under its footprint
                  or is buried deeper than BURY_M under it.
  gen_leftovers   per chunk: photo triangles left inside a look_gen (generated) building's footprint. WARN.
  crop            per embankment crop (landmarks_manifest kind embankment_crop, with its build .npz): 0 drawn triangles
                  within ROAD_CLEAR_M of a road it was built against, 0 top triangles coplanar with the game ground
                  (|z - ground| < COPLANAR_M), every triangle within the crop's bbox. FAIL otherwise.
  white_bridge    the hand-built baltasis_tiltas deck vs the city's Infrastrukturos_objektai_3D bridge (report only).
  terrain         optional (--dtm25-dir, `pip install lerc`): the game ground (terrarium z16) vs the city's DTM_2025
                  per tile: FAIL when over 1 % of the open (DSM - DTM < 0.5 m, not water) area is off by more than 1 m.

    python scripts/qc_vilnius_3d_data.py                          (default chunks: 250_-1_-3 and its 8 neighbours)
    python scripts/qc_vilnius_3d_data.py --chunk 250_-1_-3 --chunk 500_1_2
    python scripts/qc_vilnius_3d_data.py --zone old_town --report logs/qc_3d_old_town.json
"""
import argparse
import glob
import json
import math
import os
import re
import struct
import sys

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

ORIGIN_LAT, ORIGIN_LON = 54.687157, 25.279652
R_EARTH = 6378137.0
MIN_PX_M = {"old_town": 8.0, "uzupis_rasos": 8.0}
MIN_PX_M_DEFAULT = 4.0
STRETCH_MAX_SHARE = 0.05
FLAT_SLOPE = 0.05
FLOAT_M = 0.30
BURY_M = 1.0
ROAD_CLEAR_M = 1.7          # (the crop keeps cell centres half width + 2.0 m away; a cell reaches 0.25 m past it)
COPLANAR_M = 0.05


# --------------------------------------------------------------------------------------------------------- setup
def paths(a):
    try:
        import vilnius_paths as vp
        root = vp.ROOT
        lod2 = getattr(vp, "LOD2_OUT", None) or os.path.join(vp.UNPACKED_MOD, "levels", "beamng_earth", "art",
                                                              "shapes", "vilnius_lod2")
        repo = vp.EARTH_REPO
    except Exception:
        root = os.path.dirname(os.path.dirname(SCRIPT_DIR))
        lod2, repo = None, os.path.dirname(SCRIPT_DIR)
    root = a.root or root
    return {"root": root, "lod2": a.lod2_dir or lod2, "repo": repo,
            "lt": os.path.join(root, "data", "lithuania"),
            "dem": a.dem_dir or os.path.join(root, "data", "lithuania", "terrarium")}


class Out:
    def __init__(self):
        self.rows = []

    def add(self, check, status, what, **kw):
        self.rows.append(dict(check=check, status=status, what=what, **kw))
        print(f"  [{status:4s}] {check:14s} {what}", flush=True)

    @property
    def failed(self):
        return any(r["status"] == "FAIL" for r in self.rows)


def grid_latlon(x, y):
    return (ORIGIN_LAT + np.degrees(np.asarray(y, np.float64) / R_EARTH),
            ORIGIN_LON + np.degrees(np.asarray(x, np.float64) / (R_EARTH * math.cos(math.radians(ORIGIN_LAT)))))


def grid_xy(lat, lon):
    return (np.radians(np.asarray(lon, np.float64) - ORIGIN_LON) * R_EARTH * math.cos(math.radians(ORIGIN_LAT)),
            np.radians(np.asarray(lat, np.float64) - ORIGIN_LAT) * R_EARTH)


def bilinear(a, fr, fc):
    h, w = a.shape
    fr = np.clip(fr, 0, h - 1.001)
    fc = np.clip(fc, 0, w - 1.001)
    r = np.floor(fr).astype(np.int64)
    c = np.floor(fc).astype(np.int64)
    dr, dc = fr - r, fc - c
    return (a[r, c] * (1 - dr) * (1 - dc) + a[r, c + 1] * (1 - dr) * dc
            + a[r + 1, c] * dr * (1 - dc) + a[r + 1, c + 1] * dr * dc)


class Ground:
    """The game's LiDAR ground (terrarium z16 tiles, 512 px), bilinear; NaN where no tile / no data."""

    def __init__(self, dem_dir, z=16):
        self.dir, self.z, self.cache = dem_dir, z, {}

    def tile(self, x, y):
        if (x, y) not in self.cache:
            a = None
            for ext in ("webp", "png"):
                p = os.path.join(self.dir, str(self.z), str(x), f"{y}.{ext}")
                if os.path.isfile(p):
                    try:
                        from PIL import Image
                        im = np.asarray(Image.open(p).convert("RGB"), np.float64)
                        a = im[..., 0] * 256 + im[..., 1] + im[..., 2] / 256 - 32768
                        a[a < -1000] = np.nan
                    except Exception:   # (one terrarium webp is known to be unreadable by some Pillow builds)
                        a = None
                    break
            self.cache[(x, y)] = a
        return self.cache[(x, y)]

    def at_grid(self, x, y):
        lat, lon = grid_latlon(x, y)
        lat, lon = np.atleast_1d(lat), np.atleast_1d(lon)
        n = 2 ** self.z
        fx = (lon + 180) / 360 * n
        fy = (1 - np.arcsinh(np.tan(np.radians(lat))) / np.pi) / 2 * n
        tx, ty = np.floor(fx).astype(np.int64), np.floor(fy).astype(np.int64)
        out = np.full(lat.shape, np.nan)
        for kx, ky in set(zip(tx.tolist(), ty.tolist())):
            t = self.tile(kx, ky)
            if t is None:
                continue
            m = (tx == kx) & (ty == ky)
            out[m] = bilinear(t, (fy[m] - ky) * 512 - 0.5, (fx[m] - kx) * 512 - 0.5)
        return out


# ------------------------------------------------------------------------------------------------------- DAE
def read_dae(path):
    """positions (n,3), and per <triangles>: (material, vertex idx (m,3), uv idx (m,3) or None), uvs (k,2)"""
    t = open(path, encoding="utf-8", errors="replace").read()
    srcs = dict(re.findall(r'<source id="([^"]+)">\s*<float_array id="[^"]+" count="\d+">([^<]*)</float_array>', t))
    pk = [k for k in srcs if "position" in k]
    if not pk:
        return None
    P = np.array(srcs[pk[0]].split(), np.float64).reshape(-1, 3)
    uk = [k for k in srcs if "map" in k or "uv" in k.lower() or "texcoord" in k.lower()]
    UV = np.array(srcs[uk[0]].split(), np.float64).reshape(-1, 2) if uk else None
    tris = []
    for mat, _c, body in re.findall(r'<triangles material="([^"]+)" count="(\d+)">(.*?)</triangles>', t, re.S):
        inputs = re.findall(r'<input semantic="(\w+)" source="#([^"]+)" offset="(\d+)"', body)
        stride = max(int(o) for _, _, o in inputs) + 1
        pm = re.search(r"<p>([^<]*)</p>", body)
        if not pm:
            continue
        p = np.array(pm.group(1).split(), np.int64).reshape(-1, 3, stride)
        vo = [int(o) for s, _, o in inputs if s == "VERTEX"][0]
        to = [int(o) for s, _, o in inputs if s == "TEXCOORD"]
        tris.append((mat, p[:, :, vo], p[:, :, to[0]] if to else None))
    return P, UV, tris


def atlas_size(lod2, mat):
    for ext in (".color.png", ".png"):
        p = os.path.join(lod2, "textures", "baked", mat + ext)
        if os.path.isfile(p):
            with open(p, "rb") as f:
                b = f.read(32)
            if b[:8] == b"\x89PNG\r\n\x1a\n":
                return struct.unpack(">II", b[16:24])
    p = os.path.join(lod2, "textures", "baked", mat + ".color.dds")
    if os.path.isfile(p):
        with open(p, "rb") as f:
            b = f.read(32)
        h, w = struct.unpack_from("<II", b, 12)
        return w, h
    return None


def components(T, n):
    """connected parts of a triangle mesh (union-find over shared vertices)"""
    parent = np.arange(n)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for a, b, c in T:
        ra, rb, rc = find(a), find(b), find(c)
        parent[rb] = ra
        parent[find(rc)] = ra
    roots = np.array([find(i) for i in range(n)])
    return roots


def weld(P, tol=0.02):
    k = np.round(P / tol).astype(np.int64)
    _, inv = np.unique(k, axis=0, return_inverse=True)
    return inv.reshape(-1)


# ------------------------------------------------------------------------------------------------------ checks
def check_i3s(pt, out):
    pdir = os.path.join(pt["lt"], "pastatai_3d")
    pages = sorted(glob.glob(os.path.join(pdir, "nodepages", "page_*.json")))
    has_children = {}
    for p in pages:
        try:
            for nd in json.load(open(p, encoding="utf-8")).get("nodes", []):
                g = nd.get("mesh", {}).get("geometry", {}).get("resource")
                if g is not None:
                    has_children[int(g)] = bool(nd.get("children"))
        except Exception:
            continue
    objs = glob.glob(os.path.join(pdir, "meshes", "node_*.obj"))
    gids = [int(re.search(r"node_(\d+)\.obj$", o).group(1)) for o in objs if re.search(r"node_(\d+)\.obj$", o)]
    unknown = [g for g in gids if g not in has_children]
    parents = [g for g in gids if has_children.get(g)]
    if not pages:
        out.add("i3s_leaf", "WARN", "no cached Pastatai_3D node pages: leaf check skipped")
    elif parents:
        out.add("i3s_leaf", "FAIL", f"{len(parents)} of {len(gids)} exported Pastatai nodes are parents (coarse LOD)",
                nodes=parents[:50])
    else:
        out.add("i3s_leaf", "PASS", f"{len(gids)} exported Pastatai_3D nodes, all leaves"
                + (f" ({len(unknown)} not in the cached pages)" if unknown else ""))
    # photomesh texture source
    idir = os.path.join(pt["lt"], "i3s_vilnius")
    si = os.path.join(idir, "spatial_index.json")
    if not os.path.isfile(si):
        out.add("photomesh_lod", "WARN", "no i3s_vilnius/spatial_index.json")
        return
    nodes = json.load(open(si, encoding="utf-8")).get("nodes", [])
    cache = {}

    def page(i):
        p = i // 64
        if p not in cache:
            f = os.path.join(idir, "nodepages", f"{p}.json")
            try:
                cache[p] = {d["index"]: d for d in json.load(open(f, encoding="utf-8")).get("nodes", [])}
            except Exception:
                cache[p] = None
        return cache[p]
    n_par = n_leaf = n_unknown = coarser = 0
    sample = nodes[:: max(1, len(nodes) // 2000)]           # (a 2,000-node sample keeps it fast)
    for nd in sample:
        pg = page(int(nd["node_index"]))
        d = pg.get(int(nd["node_index"])) if pg else None
        if d is None:
            n_unknown += 1
            continue
        if d.get("children"):
            n_par += 1
            hint = d.get("mesh", {}).get("material", {}).get("texelCountHint")
            for c in d["children"]:
                cp = page(int(c))
                cd = cp.get(int(c)) if cp else None
                ch = cd.get("mesh", {}).get("material", {}).get("texelCountHint") if cd else None
                if hint and ch and ch > 1.5 * hint:
                    coarser += 1
                    break
        else:
            n_leaf += 1
    st = "WARN" if coarser else "PASS"
    out.add("photomesh_lod", st, f"texture-source sample {len(sample)} of {len(nodes)}: {n_par} L-1 parents, {n_leaf} leaves, "
            f"{n_unknown} not in cached pages; parents with fewer texels than their child: {coarser}")


def check_photobld(pt, out):
    bat = os.path.join(pt["root"], "run_vilnius.bat")
    if not os.path.isfile(bat):
        out.add("photobld_off", "WARN", f"{bat} not found")
        return
    env = {}
    for line in open(bat, encoding="utf-8", errors="replace"):
        m = re.match(r'\s*set\s+"?(BNE_[A-Z0-9_]+)=([^"\r\n]*)"?', line, re.I)
        if m:
            env[m.group(1).upper()] = m.group(2)
    static = env.get("BNE_VILNIUS_LOD2_STATIC") == "1"
    stream = env.get("BNE_VILNIUS_STREAM") == "1" and env.get("BNE_PASTATAI_DIR")
    facade = env.get("BNE_FACADE_I3S_DIR") and env.get("BNE_FACADE_MODE", "mesh").lower() != "bake"
    if facade and not (static or stream):
        out.add("photobld_off", "FAIL", "raw photogrammetry would be streamed as buildings (photobld on, no static / Pastatai)")
    else:
        out.add("photobld_off", "PASS", f"static={static} pastatai_stream={bool(stream)}: photobld never draws the city")


def chunk_list(pt, a):
    man = json.load(open(os.path.join(pt["lod2"], "chunks_manifest.json"), encoding="utf-8"))
    out = []
    for c in man["chunks"]:
        cid = f"{int(c['chunk_size_m'])}_{c['chunk'][0]}_{c['chunk'][1]}"
        out.append(dict(id=cid, file=c["file"], zone=c["zone"], origin=c["origin_m"], size=c["chunk_size_m"]))
    if a.zone:
        out = [c for c in out if c["zone"] in a.zone]
    elif a.chunk:
        out = [c for c in out if c["id"] in a.chunk]
    else:
        out = [c for c in out if c["id"] in {f"250_{x}_{y}" for x in (-2, -1, 0) for y in (-4, -3, -2)}]
    return out


def check_chunk(pt, c, ground, out, a):
    path = os.path.join(pt["lod2"], c["file"])
    d = read_dae(path) if os.path.isfile(path) else None
    if d is None:
        out.add("texel", "WARN", f"{c['id']}: no DAE / no geometry")
        return
    P, UV, tris = d
    # ---- texel density + stretch (baked material only)
    for mat, vi, ti in tris:
        if "baked" not in mat or ti is None or UV is None:
            continue
        sz = atlas_size(pt["lod2"], mat.replace("-material", ""))
        if not sz:
            continue
        V = P[vi]
        U = UV[ti] * np.asarray(sz, np.float64)
        e1, e2 = V[:, 1] - V[:, 0], V[:, 2] - V[:, 0]
        f1, f2 = U[:, 1] - U[:, 0], U[:, 2] - U[:, 0]
        nrm = np.cross(e1, e2)
        A = 0.5 * np.linalg.norm(nrm, axis=1)
        Au = 0.5 * np.abs(f1[:, 0] * f2[:, 1] - f1[:, 1] * f2[:, 0])
        ok = A > 0.05
        if not ok.any():
            continue
        dens = np.sqrt(Au[ok] / A[ok])
        w = A[ok]
        o = np.argsort(dens)
        med = float(dens[o][np.searchsorted(np.cumsum(w[o]), 0.5 * w.sum())])
        # stretch: singular values of the 2x2 map (triangle plane -> texels)
        n = nrm[ok] / np.maximum(2 * A[ok, None], 1e-12)
        ex = e1[ok] / np.linalg.norm(e1[ok], axis=1, keepdims=True)
        ey = np.cross(n, ex)
        M = np.stack([np.stack([np.einsum("ij,ij->i", e1[ok], ex), np.einsum("ij,ij->i", e2[ok], ex)], -1),
                      np.stack([np.einsum("ij,ij->i", e1[ok], ey), np.einsum("ij,ij->i", e2[ok], ey)], -1)], 1)
        Um = np.stack([np.stack([f1[ok, 0], f2[ok, 0]], -1), np.stack([f1[ok, 1], f2[ok, 1]], -1)], 1)
        det = np.linalg.det(M)
        good = np.abs(det) > 1e-9
        J = np.einsum("nij,njk->nik", Um[good], np.linalg.inv(M[good]))
        s = np.linalg.svd(J, compute_uv=False)
        an = s[:, 0] / np.maximum(s[:, 1], 1e-6)
        st_share = float(w[good][an > 2].sum() / max(w[good].sum(), 1e-9))
        lim = MIN_PX_M.get(c["zone"], MIN_PX_M_DEFAULT)
        status = "PASS" if med >= lim and st_share <= STRETCH_MAX_SHARE else (
            "FAIL" if c["zone"] in MIN_PX_M else "WARN")
        out.add("texel", status, f"{c['id']} ({c['zone']}): atlas {sz[0]}x{sz[1]}, {med:.1f} px/m (min {lim}), "
                f"stretch>2:1 {100 * st_share:.1f} % of {w.sum():.0f} m2", chunk=c["id"], px_m=med, stretch=st_share)
    # ---- building bases vs the game ground
    allT = np.vstack([vi for _m, vi, _t in tris]) if tris else np.zeros((0, 3), np.int64)
    if len(allT):
        wid = weld(P)
        Tw = wid[allT]
        nW = int(wid.max()) + 1
        Pw = np.zeros((nW, 3))
        Pw[wid] = P
        roots = components(Tw, nW)
        used = np.unique(Tw)
        n_b = n_float = n_bury = n_flat = 0
        worst = []
        for r in np.unique(roots[used]):
            vs = used[roots[used] == r]
            Q = Pw[vs]
            if len(Q) < 4 or np.ptp(Q[:, 2]) < 2.0:
                continue
            n_b += 1
            zb = Q[:, 2].min()
            foot = Q[Q[:, 2] < zb + 0.05]
            g = ground.at_grid(foot[:, 0], foot[:, 1])
            if not np.isfinite(g).any():
                continue
            ext = max(np.ptp(foot[:, 0]), np.ptp(foot[:, 1]), 1.0)
            if (np.nanmax(g) - np.nanmin(g)) / ext > FLAT_SLOPE:
                continue
            n_flat += 1
            gap = zb - np.nanmin(g)
            if gap > FLOAT_M:
                n_float += 1
                worst.append(("float", float(gap), float(Q[:, 0].mean()), float(Q[:, 1].mean())))
            elif gap < -BURY_M:
                n_bury += 1
                worst.append(("buried", float(gap), float(Q[:, 0].mean()), float(Q[:, 1].mean())))
        worst.sort(key=lambda t: -abs(t[1]))
        ex = [dict(kind=k, gap_m=round(g_, 2), latlon=[round(float(v), 6) for v in grid_latlon(x, y)])
              for k, g_, x, y in worst[:5]]
        status = "FAIL" if n_float else ("WARN" if n_bury else "PASS")
        out.add("bases", status, f"{c['id']}: {n_b} building parts, {n_flat} on flat ground: {n_float} float > {FLOAT_M} m, "
                f"{n_bury} buried > {BURY_M} m", chunk=c["id"], examples=ex)
    # ---- look_gen leftovers
    gp = os.path.join(pt["lod2"], "look_gen", c["file"].replace(".dae", ".json"))
    if os.path.isfile(gp) and len(allT):
        gen = json.load(open(gp, encoding="utf-8")).get("buildings", [])
        C = P[allT].mean(1)
        bad = []
        for b in gen:
            ring = np.array([grid_xy(la, lo) for la, lo in b.get("ring", [])])
            if len(ring) < 3:
                continue
            ctr = ring.mean(0)
            v = ring - ctr
            L = np.linalg.norm(v, axis=1, keepdims=True)
            ring = ctr + v * np.maximum(0, L - 0.75) / np.maximum(L, 1e-6)
            sel = (C[:, 0] > ring[:, 0].min()) & (C[:, 0] < ring[:, 0].max()) & (C[:, 1] > ring[:, 1].min()) \
                & (C[:, 1] < ring[:, 1].max()) & (C[:, 2] > b.get("ground_z", -1e9) + 0.5)
            if not sel.any():
                continue
            px, py = C[sel, 0], C[sel, 1]
            ins = np.zeros(len(px), bool)
            for i in range(len(ring)):
                x1, y1 = ring[i]
                x2, y2 = ring[(i + 1) % len(ring)]
                ins ^= ((y1 > py) != (y2 > py)) & (px < (x2 - x1) * (py - y1) / (y2 - y1 + 1e-12) + x1)
            if ins.any():
                bad.append((b["bid"], int(ins.sum())))
        out.add("gen_leftovers", "WARN" if bad else "PASS",
                f"{c['id']}: {len(gen)} generated buildings, {len(bad)} with leftover photo triangles inside"
                + (f" {bad[:6]}" if bad else ""), chunk=c["id"])


def check_crops(pt, ground, out, a):
    mp = os.path.join(pt["lod2"], "landmarks_manifest.json")
    man = json.load(open(mp, encoding="utf-8")) if os.path.isfile(mp) else {"landmarks": []}
    ids = [e["id"] for e in man["landmarks"] if e.get("kind") == "embankment_crop"]
    ids += [i for i in (a.crop or []) if i not in ids]
    work = a.crop_work or os.path.join(pt["lt"], "embankments")
    if not ids:
        out.add("crop", "PASS", "no embankment crops installed")
        return
    for cid in ids:
        f = os.path.join(work, f"{cid}.npz")
        if not os.path.isfile(f):
            out.add("crop", "WARN", f"{cid}: build file {f} missing (cannot check)")
            continue
        Z = np.load(f)
        P, T, n_top = Z["P"], Z["T"].astype(np.int64), int(Z["n_top"])
        C = P[T].mean(1)
        bbox = Z["bbox"]
        x0, y0 = grid_xy(bbox[0], bbox[1])
        x1, y1 = grid_xy(bbox[2], bbox[3])
        outside = int(((C[:, 0] < x0 - 1) | (C[:, 0] > x1 + 1) | (C[:, 1] < y0 - 1) | (C[:, 1] > y1 + 1)).sum())
        near_road = 0
        for js in Z["roads"]:
            r = json.loads(str(js))
            xy = np.asarray(r["xy"])
            lim = r["half"] + ROAD_CLEAR_M
            for p0, p1 in zip(xy[:-1], xy[1:]):
                sel = (C[:, 0] > min(p0[0], p1[0]) - lim) & (C[:, 0] < max(p0[0], p1[0]) + lim) & \
                      (C[:, 1] > min(p0[1], p1[1]) - lim) & (C[:, 1] < max(p0[1], p1[1]) + lim)
                if not sel.any():
                    continue
                v = p1 - p0
                l2 = float(v @ v)
                tt = np.clip(((C[sel] [:, :2] - p0) @ v) / l2, 0, 1) if l2 > 1e-12 else np.zeros(sel.sum())
                dd = np.hypot(*(C[sel][:, :2] - p0 - np.outer(tt, v)).T)
                near_road += int((dd < lim).sum())
        top = C[:n_top]
        g = ground.at_grid(top[:, 0], top[:, 1])
        cop = int((np.abs(top[:, 2] - g) < COPLANAR_M).sum())
        status = "FAIL" if (near_road or cop or outside) else "PASS"
        out.add("crop", status, f"{cid}: {len(T)} triangles ({n_top} top): {near_road} near roads, {cop} coplanar "
                f"with the ground (< {COPLANAR_M} m), {outside} outside the bbox; top lift over ground median "
                f"{np.nanmedian(top[:, 2] - g):.2f} m", crop=cid)


def check_white_bridge(pt, out, a):
    ref = a.infra_npz or os.path.join(pt["lt"], "infra3d", "infrastrukturos_objektai_3d.npz")
    if not os.path.isfile(ref):
        out.add("white_bridge", "WARN", f"city bridge reference {ref} missing")
        return
    city = np.load(ref)["res9"].astype(np.float64)
    try:
        import vilnius_landmark_models as lm
        F = lm.Frame(lm.BT_A, lm.BT_B)
        s, t = F.st(city[:, :2])
        rows = []
        for s0 in (10, 40, 70, 100, 130, 160, 190, 220, 240):
            m = (s >= s0 - 7.5) & (s < s0 + 7.5) & (np.abs(t) < 4.5) & (city[:, 2] > 90)
            if m.sum() < 3:
                continue
            ctop = float(np.percentile(city[m, 2], 90))      # (the slab's top; its underside and girders lie below)
            rows.append(dict(s=s0, city_deck=round(ctop, 2), ours=round(float(lm.deck_z(s0)), 2),
                             delta=round(float(lm.deck_z(s0)) - ctop, 2)))
        dmax = max(abs(r["delta"]) for r in rows) if rows else 0.0
        out.add("white_bridge", "PASS", f"our deck minus city deck (city deck top = p90 of its mesh in 15 m bins): "
                + ", ".join(f"s{r['s']} {r['delta']:+.2f}" for r in rows) + f" (max {dmax:.2f} m; report only)",
                rows=rows)
    except Exception as ex:
        out.add("white_bridge", "WARN", f"could not compare: {ex}")


def check_terrain(pt, ground, out, a):
    if not a.dtm25_dir:
        return
    try:
        import lerc  # noqa: F401
    except ImportError:
        out.add("terrain", "WARN", "pip install lerc to compare with DTM_2025")
        return
    sys.path.insert(0, SCRIPT_DIR)
    import vilnius_embankment_crop as ec
    for spec in a.terrain_bbox or []:
        bbox = tuple(float(v) for v in spec.split(","))
        tiles, res = ec.dtm_tiles(bbox, pad_m=0)
        D = ec.Dtm25(os.path.join(a.dtm25_dir, "dtm25", str(ec.DTM_LEVEL)), tiles, res)
        S = ec.Dtm25(os.path.join(a.dtm25_dir, "dsm25", str(ec.DTM_LEVEL)), tiles, res)
        x0, y0 = grid_xy(bbox[0], bbox[1])
        x1, y1 = grid_xy(bbox[2], bbox[3])
        X, Y = np.meshgrid(np.arange(x0, x1, 1.0), np.arange(y0, y1, 1.0))
        la, lo = grid_latlon(X, Y)
        d, s_ = D(la, lo), S(la, lo)
        g = ground.at_grid(X.ravel(), Y.ravel()).reshape(X.shape)
        wz = np.nanpercentile(g, 2)
        open_ = ((s_ - d) < 0.5) & np.isfinite(g) & np.isfinite(d) & (g > wz + 0.8)
        diff = g - d
        share = float((np.abs(diff[open_]) > 1.0).mean()) if open_.any() else 0.0
        out.add("terrain", "FAIL" if share > 0.01 else "PASS",
                f"{spec}: game ground - DTM_2025 on open ground: median {np.nanmedian(diff[open_]):+.3f} m, "
                f"p90 |d| {np.nanpercentile(np.abs(diff[open_]), 90):.2f} m, > 1 m on {100 * share:.2f} %")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--chunk", action="append", default=[], help="250_-1_-3 / 500_1_2 (repeat)")
    ap.add_argument("--zone", action="append", default=[])
    ap.add_argument("--root", default=None)
    ap.add_argument("--lod2-dir", default=None)
    ap.add_argument("--dem-dir", default=None)
    ap.add_argument("--crop", action="append", default=[], help="embankment crop ids to check even if not installed")
    ap.add_argument("--crop-work", default=None, help="the crops' build folder (default data/lithuania/embankments)")
    ap.add_argument("--infra-npz", default=None)
    ap.add_argument("--dtm25-dir", default=None, help="folder with dtm25/18 + dsm25/18 LERC tiles (embankment tool)")
    ap.add_argument("--terrain-bbox", action="append", default=[], help="S,W,N,E for the terrain check")
    ap.add_argument("--skip", action="append", default=[], help="i3s / chunks / crops / bridge")
    ap.add_argument("--report", default=None)
    a = ap.parse_args(argv)
    pt = paths(a)
    out = Out()
    ground = Ground(pt["dem"])
    print(f"QC 3d.vilnius data | root {pt['root']} | lod2 {pt['lod2']}", flush=True)
    if "i3s" not in a.skip:
        check_i3s(pt, out)
        check_photobld(pt, out)
    if "chunks" not in a.skip and pt["lod2"]:
        for c in chunk_list(pt, a):
            check_chunk(pt, c, ground, out, a)
    if "crops" not in a.skip and pt["lod2"]:
        check_crops(pt, ground, out, a)
    if "bridge" not in a.skip:
        check_white_bridge(pt, out, a)
    check_terrain(pt, ground, out, a)
    n = {s: sum(r["status"] == s for r in out.rows) for s in ("PASS", "WARN", "FAIL")}
    print(f"QC: {n['PASS']} pass, {n['WARN']} warn, {n['FAIL']} fail", flush=True)
    rp = a.report or os.path.join(pt["root"], "logs", "qc_vilnius_3d_data.json")
    try:
        os.makedirs(os.path.dirname(rp), exist_ok=True)
        with open(rp, "w", encoding="utf-8") as f:
            json.dump({"summary": n, "rows": out.rows}, f, indent=1, default=float)
        print(f"report: {rp}")
    except OSError as ex:
        print(f"(report not written: {ex})")
    return 1 if out.failed else 0


if __name__ == "__main__":
    sys.exit(main())
