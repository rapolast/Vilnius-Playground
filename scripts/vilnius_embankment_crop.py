#!/usr/bin/env python3
"""Riverbank / embankment / retaining-wall crops from the city's bare-earth DTM_2025 (P3-A, 2026-12-12).

The game ground is the 1 m class-2 LiDAR DTM (data\\lithuania\\terrarium). It rounds off what is smaller than a metre or
two: embankment steps, kerb-high terraces, low retaining walls. The city's DTM_2025_WGS (opencity.idvilnius.lt, LERC,
level 18 = 0.35 m on the ground at Vilnius) keeps them. This tool builds a visual-only landmark shape from it:

  * only where the 0.35 m DTM stands more than LIFT_MIN_M above the game ground (the parts the game ground rounds off),
    so no triangle lies on (or a hair above) the terrain: no coplanar z-fighting;
  * never on roads / footways / steps (Overture lines + half width + ROAD_BUFFER_M), never on a bridge (DTM_2025 keeps
    bridge decks as ground: anything over DECK_JUMP_M above the game ground is left out), never inside a Pastatai_3D
    building box or under another landmark (the White Bridge, its park);
  * coloured from the 3d.vilnius photogrammetry (Vilnius_mesh_2022 leaf nodes): each texel takes the photomesh point
    nearest to (x, y, DTM height), so a tree or parked car above the ground is never picked for it; the photogrammetry
    is never used as a height (it melts cars, trees and bushes into the ground).

Frames: grid metres (vilnius_classifier.latlon_to_local_m), absolute heights, as the chunks and landmarks.

    python scripts/vilnius_embankment_crop.py fetch   --id neris_south_bt --bbox 54.6920,25.2720,54.6930,25.2800
    python scripts/vilnius_embankment_crop.py build   --id neris_south_bt --bbox ...      (-> <work>/<id>.npz + .png)
    python scripts/vilnius_embankment_crop.py install --id neris_south_bt                 (-> mod landmarks/, manifest)
    python scripts/vilnius_embankment_crop.py uninstall --id neris_south_bt

fetch needs the internet and `pip install lerc`; build needs numpy, Pillow, scipy; install needs the server's cdae
module (BeamNG.Earth/server). Re-running scripts/vilnius_landmark_models.py rewrites landmarks_manifest.json: run
install again after it (Step 3 wires this into that script).
"""
import argparse
import glob
import json
import math
import os
import struct
import sys
import time
import urllib.request

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)

ORIGIN_LAT, ORIGIN_LON = 54.687157, 25.279652       # vilnius_classifier's grid origin
R_EARTH = 6378137.0
HALF_MERC = 20037508.342787

DTM_URL = "https://opencity.idvilnius.lt/server/rest/services/Hosted/DTM_2025_WGS/ImageServer/tile/{l}/{r}/{c}"
DSM_URL = "https://opencity.idvilnius.lt/server/rest/services/Hosted/DSM_2025_WGS/ImageServer/tile/{l}/{r}/{c}"
MESH_URL = "https://opencity.idvilnius.lt/server/rest/services/3D/Vilnius_mesh_2022/SceneServer/layers/0"
DTM_LEVEL = 18          # 0.597 m in Web Mercator = 0.345 m on the ground at 54.7 N
CELL_M = 0.35           # crop grid step (grid metres)
TEX_M = 0.10            # texture: metres per texel
LIFT_MIN_M = 0.15       # keep cells whose DTM_2025 height is at least this far above the game ground
DECK_JUMP_M = 2.5       # ... but not this far (bridge decks the city DTM keeps as ground; buildings' hole fill)
SKIRT_M = 0.30          # skirts go this far below the game ground (the shape seals into the terrain)
ROAD_BUFFER_M = 2.0     # clear distance past a road's half width
LANDMARK_BUFFER_M = 1.0
BUILDING_BUFFER_M = 1.0
WATER_CLEAR_M = 0.8     # cells whose game ground is within this of the water level (the bbox's 2nd percentile when
                        # the river is in it) are water / waterline: left out (both DTMs only interpolate over water)
COVER_M, COVER_SHARE = 0.5, 0.5   # a patch with over half its cells under something (DSM - DTM > 0.5 m: bushes,
                        # trees, parked cars) is left out: the DTM there can hold melted low growth
MIN_PATCH_CELLS = 10    # drop specks smaller than this (noise of the 0.1 m LERC quantisation)
NEAR_Z_SCALE = 3.0      # colour lookup: 1 m up/down counts as 3 m sideways (pick the ground, not a canopy over it)
MAX_COLOUR_DIST_M = 0.6
ATLAS_W = 2048          # texture atlas width (px); each patch gets its own box in it (shelf packing)
ATLAS_PAD_PX = 4

ROAD_HALF_W = {"motorway": 9.0, "trunk": 8.0, "primary": 7.0, "secondary": 6.0, "tertiary": 5.0,
               "residential": 4.0, "unclassified": 4.0, "living_street": 3.0, "service": 2.5, "pedestrian": 3.0,
               "footway": 1.25, "path": 1.0, "cycleway": 1.25, "steps": 1.5, "track": 1.5, "bridleway": 1.0,
               "unknown": 2.0}
MAT_NAME = "vilnius_embankment_{id}"
UA = {"User-Agent": "BeamNG.Earth-Vilnius/1.0"}


# ------------------------------------------------------------------------------------------------------- frames
def grid_xy(lat, lon):
    lat = np.asarray(lat, np.float64)
    lon = np.asarray(lon, np.float64)
    return (np.radians(lon - ORIGIN_LON) * R_EARTH * math.cos(math.radians(ORIGIN_LAT)),
            np.radians(lat - ORIGIN_LAT) * R_EARTH)


def grid_latlon(x, y):
    return (ORIGIN_LAT + np.degrees(np.asarray(y, np.float64) / R_EARTH),
            ORIGIN_LON + np.degrees(np.asarray(x, np.float64) / (R_EARTH * math.cos(math.radians(ORIGIN_LAT)))))


def merc(lat, lon):
    lat = np.asarray(lat, np.float64)
    return (np.radians(np.asarray(lon, np.float64)) * R_EARTH,
            np.log(np.tan(np.pi / 4 + np.radians(lat) / 2)) * R_EARTH)


def merc_latlon(mx, my):
    return (np.degrees(2 * np.arctan(np.exp(np.asarray(my) / R_EARTH)) - np.pi / 2),
            np.degrees(np.asarray(mx) / R_EARTH))


def paths(work, cid):
    return {"dtm": os.path.join(work, "dtm25", str(DTM_LEVEL)), "mesh": os.path.join(work, "mesh2022"),
            "dsm": os.path.join(work, "dsm25", str(DTM_LEVEL)), "npz": os.path.join(work, f"{cid}.npz"), "png": os.path.join(work, f"{cid}_albedo.png"),
            "report": os.path.join(work, f"{cid}_report.json")}


def default_work():
    try:
        import vilnius_paths as vp
        return os.path.join(vp.ROOT, "data", "lithuania", "embankments")
    except Exception:
        return os.path.join(os.path.dirname(REPO), "data", "lithuania", "embankments")


def http(url, retries=4):
    last = None
    for k in range(retries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                return r.read()
        except Exception as e:      # (network: retry with back-off)
            last = e
            time.sleep(1.5 * (k + 1))
    raise RuntimeError(f"{url}: {last}")


def cached(url, path):
    if os.path.isfile(path) and os.path.getsize(path) > 0:
        with open(path, "rb") as f:
            return f.read()
    b = http(url)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "wb") as f:
        f.write(b)
    os.replace(path + ".tmp", path)
    return b


# ------------------------------------------------------------------------------------------------------ DTM_2025
def dtm_tiles(bbox, pad_m=10.0):
    s, w, n, e = bbox
    x0, y0 = merc(s, w)
    x1, y1 = merc(n, e)
    pad = pad_m / math.cos(math.radians(s))
    res = 2 * HALF_MERC / 256 / 2 ** DTM_LEVEL
    c0, c1 = int((x0 - pad + HALF_MERC) / (256 * res)), int((x1 + pad + HALF_MERC) / (256 * res))
    r0, r1 = int((HALF_MERC - (y1 + pad)) / (256 * res)), int((HALF_MERC - (y0 - pad)) / (256 * res))
    return [(r, c) for r in range(r0, r1 + 1) for c in range(c0, c1 + 1)], res


def decode_lerc(b):
    import lerc
    res = lerc.decode(b)
    a = np.array(res[1], np.float64)[:256, :256]
    mask = res[2] if len(res) > 2 else None
    if mask is not None and np.ndim(mask) == 2:
        a[~np.asarray(mask, bool)[:256, :256]] = np.nan
    return a


class Dtm25:
    """Bilinear heights from the cached LERC tiles (r, c) -> 256 x 256 (Esri tiles are 257 px with a shared edge)."""

    def __init__(self, tile_dir, tiles, res):
        self.res = res
        rs = sorted({r for r, _ in tiles})
        cs = sorted({c for _, c in tiles})
        self.r0, self.c0 = rs[0], cs[0]
        self.a = np.full((256 * len(rs), 256 * len(cs)), np.nan)
        for r, c in tiles:
            p = os.path.join(tile_dir, str(r), f"{c}.lerc")
            if os.path.isfile(p) and os.path.getsize(p) > 0:
                with open(p, "rb") as f:
                    self.a[(r - self.r0) * 256:(r - self.r0 + 1) * 256,
                           (c - self.c0) * 256:(c - self.c0 + 1) * 256] = decode_lerc(f.read())

    def __call__(self, lat, lon):
        mx, my = merc(lat, lon)
        fc = (mx + HALF_MERC) / self.res - self.c0 * 256 - 0.5
        fr = (HALF_MERC - my) / self.res - self.r0 * 256 - 0.5
        return bilinear(self.a, fr, fc)


def bilinear(a, fr, fc):
    h, w = a.shape
    fr = np.clip(fr, 0, h - 1.001)
    fc = np.clip(fc, 0, w - 1.001)
    r = np.floor(fr).astype(np.int64)
    c = np.floor(fc).astype(np.int64)
    dr, dc = fr - r, fc - c
    return (a[r, c] * (1 - dr) * (1 - dc) + a[r, c + 1] * (1 - dr) * dc
            + a[r + 1, c] * dr * (1 - dc) + a[r + 1, c + 1] * dr * dc)


# ---------------------------------------------------------------------------------------------- the game ground
class Terrarium:
    """The game's local LiDAR ground (BNE_LOCAL_DEM_DIR tiles, z16, 512 px), bilinear."""

    def __init__(self, dem_dir, z=16):
        self.dir, self.z, self.cache = dem_dir, z, {}

    def tile(self, x, y):
        k = (x, y)
        if k not in self.cache:
            from PIL import Image
            a = None
            for ext in ("webp", "png"):
                p = os.path.join(self.dir, str(self.z), str(x), f"{y}.{ext}")
                if os.path.isfile(p):
                    im = np.asarray(Image.open(p).convert("RGB"), np.float64)
                    a = im[..., 0] * 256 + im[..., 1] + im[..., 2] / 256 - 32768
                    a[a < -1000] = np.nan
                    break
            self.cache[k] = a
        return self.cache[k]

    def __call__(self, lat, lon):
        lat = np.atleast_1d(np.asarray(lat, np.float64))
        lon = np.atleast_1d(np.asarray(lon, np.float64))
        n = 2 ** self.z
        fx = (lon + 180) / 360 * n
        fy = (1 - np.arcsinh(np.tan(np.radians(lat))) / np.pi) / 2 * n
        out = np.full(lat.shape, np.nan)
        tx, ty = np.floor(fx).astype(np.int64), np.floor(fy).astype(np.int64)
        for x, y in set(zip(tx.tolist(), ty.tolist())):
            a = self.tile(x, y)
            if a is None:
                continue
            m = (tx == x) & (ty == y)
            out[m] = bilinear(a, (fy[m] - y) * 512 - 0.5, (fx[m] - x) * 512 - 0.5)
        return out


# ----------------------------------------------------------------------------------------- photogrammetry colour
def mesh_leaves(bbox, page_dir, log=print):
    """Leaf nodes of Vilnius_mesh_2022 whose OBB sphere reaches the bbox (Web Mercator)."""
    s, w, n, e = bbox
    x0, y0 = merc(s, w)
    x1, y1 = merc(n, e)
    pages = {}

    def node(i):
        p = i // 64
        if p not in pages:
            pages[p] = {d["index"]: d for d in json.loads(cached(f"{MESH_URL}/nodepages/{p}?f=json",
                                                                 os.path.join(page_dir, f"page_{p}.json")))["nodes"]}
        return pages[p][i]

    leaves, queue = [], [0]
    while queue:
        nd = node(queue.pop())
        cx, cy, _ = nd["obb"]["center"]
        r = float(np.linalg.norm(nd["obb"]["halfSize"]))
        if cx + r < x0 or cx - r > x1 or cy + r < y0 or cy - r > y1:
            continue
        if nd.get("children"):
            queue.extend(nd["children"])
        elif nd.get("mesh"):
            leaves.append(nd)
    log(f"[embankment] {len(leaves)} photomesh leaf nodes ({len(pages)} node pages)")
    return leaves


def mesh_points(leaves, cache_dir, bbox, log=print):
    """Photomesh points (mercator x, y, z) with their texture colour, inside bbox (+20 m)."""
    from PIL import Image
    s, w, n, e = bbox
    x0, y0 = merc(s, w)
    x1, y1 = merc(n, e)
    pad = 20.0 / math.cos(math.radians(s))
    out_p, out_c = [], []
    for k, nd in enumerate(leaves):
        g = nd["mesh"]["geometry"]["resource"]
        t = nd["mesh"]["material"]["resource"]
        b = cached(f"{MESH_URL}/nodes/{g}/geometries/0", os.path.join(cache_dir, "geom", f"{g}.bin"))
        v = struct.unpack_from("<I", b, 0)[0]
        P = np.frombuffer(b, "<f4", v * 3, 8).reshape(-1, 3).astype(np.float64)
        UV = np.frombuffer(b, "<f4", v * 2, 8 + v * 24).reshape(-1, 2).astype(np.float64)
        P += np.asarray(nd["obb"]["center"], np.float64)
        keep = (P[:, 0] > x0 - pad) & (P[:, 0] < x1 + pad) & (P[:, 1] > y0 - pad) & (P[:, 1] < y1 + pad)
        if not keep.any():
            continue
        jp = os.path.join(cache_dir, "tex", f"{t}.jpg")
        cached(f"{MESH_URL}/nodes/{t}/textures/0", jp)
        im = np.asarray(Image.open(jp).convert("RGB"))
        h, wpx = im.shape[:2]
        # the triangles' centroids and 3 points between centroid and corners: ~4 colour points per triangle
        T = np.arange(v).reshape(-1, 3)
        T = T[keep[T].any(1)]
        pts, uvs = [], []
        for wts in ((1 / 3, 1 / 3, 1 / 3), (2 / 3, 1 / 6, 1 / 6), (1 / 6, 2 / 3, 1 / 6), (1 / 6, 1 / 6, 2 / 3)):
            wv = np.asarray(wts)
            pts.append(np.einsum("k,nkd->nd", wv, P[T]))
            uvs.append(np.einsum("k,nkd->nd", wv, UV[T]))
        pts, uvs = np.vstack(pts), np.vstack(uvs)
        uu = np.mod(uvs[:, 0], 1.0) * (wpx - 1)
        vv = np.mod(uvs[:, 1], 1.0) * (h - 1)
        out_p.append(pts)
        out_c.append(im[vv.round().astype(int), uu.round().astype(int)])
        if (k + 1) % 20 == 0:
            log(f"[embankment]   {k + 1}/{len(leaves)} nodes")
    return np.vstack(out_p), np.vstack(out_c)


# ------------------------------------------------------------------------------------------------------ masks
def load_roads(npz_paths, bbox):
    s, w, n, e = bbox
    out, seen = [], set()
    for p in npz_paths:
        Z = np.load(p, allow_pickle=True)
        co = Z["coord_off"]
        cls = Z["attr.class"]
        for i, fid in enumerate(Z["ids"]):
            if fid in seen:
                continue
            ll = Z["lonlat"][co[i]:co[i + 1]]
            if len(ll) < 2:
                continue
            if ll[:, 1].max() < s - 0.001 or ll[:, 1].min() > n + 0.001 or ll[:, 0].max() < w - 0.002 \
                    or ll[:, 0].min() > e + 0.002:
                continue
            seen.add(fid)
            x, y = grid_xy(ll[:, 1], ll[:, 0])
            out.append({"id": str(fid), "cls": str(cls[i]), "name": str(Z["attr.name"][i]),
                        "xy": np.column_stack((x, y)), "half": ROAD_HALF_W.get(str(cls[i]), 2.0)})
    return out


def seg_dist(px, py, a, b):
    """distance from points (px, py) to segment a-b"""
    vx, vy = b[0] - a[0], b[1] - a[1]
    l2 = vx * vx + vy * vy
    t = np.clip(((px - a[0]) * vx + (py - a[1]) * vy) / l2, 0, 1) if l2 > 1e-12 else np.zeros_like(px)
    return np.hypot(px - a[0] - t * vx, py - a[1] - t * vy)


def road_mask(X, Y, roads):
    m = np.zeros(X.shape, bool)
    for r in roads:
        lim = r["half"] + ROAD_BUFFER_M
        for a, b in zip(r["xy"][:-1], r["xy"][1:]):
            x0, x1 = min(a[0], b[0]) - lim, max(a[0], b[0]) + lim
            y0, y1 = min(a[1], b[1]) - lim, max(a[1], b[1]) + lim
            sel = (X >= x0) & (X <= x1) & (Y >= y0) & (Y <= y1)
            if sel.any():
                m[sel] |= seg_dist(X[sel], Y[sel], a, b) <= lim
    return m


def tri_footprint_mask(X, Y, P, T, buf):
    """cells under (or within buf of) any triangle's xy box, refined by the triangle itself"""
    from PIL import Image, ImageDraw
    x0, y0 = X.min(), Y.min()
    h, w = X.shape
    img = Image.new("L", (w, h), 0)
    dr = ImageDraw.Draw(img)
    for t in T:
        q = P[t, :2]
        pts = [((qx - x0) / CELL_M, (qy - y0) / CELL_M) for qx, qy in q]
        if max(p[0] for p in pts) < -5 or min(p[0] for p in pts) > w + 5 or max(p[1] for p in pts) < -5 \
                or min(p[1] for p in pts) > h + 5:
            continue
        dr.polygon(pts, fill=1)
    m = np.asarray(img, bool)
    if buf > 0:
        from scipy import ndimage
        m = ndimage.binary_dilation(m, iterations=max(1, int(round(buf / CELL_M))))
    return m


def box_mask(X, Y, boxes, buf):
    m = np.zeros(X.shape, bool)
    for x0, y0, x1, y1 in boxes:
        if x1 < X.min() - buf or x0 > X.max() + buf or y1 < Y.min() - buf or y0 > Y.max() + buf:
            continue
        m |= (X >= x0 - buf) & (X <= x1 + buf) & (Y >= y0 - buf) & (Y <= y1 + buf)
    return m


# ------------------------------------------------------------------------------------------------------- build
def build(a, log=print):
    from scipy import ndimage
    from scipy.spatial import cKDTree
    from PIL import Image
    bbox = tuple(float(v) for v in a.bbox.split(","))
    P_ = paths(a.work, a.id)
    s, w, n, e = bbox
    gx0, gy0 = [float(v) for v in grid_xy(s, w)]
    gx1, gy1 = [float(v) for v in grid_xy(n, e)]
    xs = np.arange(gx0, gx1 + CELL_M, CELL_M)
    ys = np.arange(gy0, gy1 + CELL_M, CELL_M)
    X, Y = np.meshgrid(xs, ys)          # cell CORNERS (vertices); a cell = 4 corners
    la, lo = grid_latlon(X, Y)
    tiles, res = dtm_tiles(bbox)
    D = Dtm25(P_["dtm"], tiles, res)(la, lo)
    G = Terrarium(a.dem_dir)(la.ravel(), lo.ravel()).reshape(X.shape)
    lift = D - G
    log(f"[embankment] grid {X.shape[1]} x {X.shape[0]} corners, DTM25 vs game ground: median {np.nanmedian(lift):+.3f} m, "
        f"p90 |d| {np.nanpercentile(np.abs(lift), 90):.2f} m")
    corner_ok = np.isfinite(lift) & (lift >= LIFT_MIN_M) & (lift <= DECK_JUMP_M)
    # cells: all 4 corners lifted
    cell = corner_ok[:-1, :-1] & corner_ok[1:, :-1] & corner_ok[:-1, 1:] & corner_ok[1:, 1:]
    CX, CY = X[:-1, :-1] + CELL_M / 2, Y[:-1, :-1] + CELL_M / 2
    why = {"lifted": int(cell.sum())}
    roads = load_roads(a.roads, bbox) if a.roads else []
    rm = road_mask(CX, CY, roads)
    why["roads"] = int((cell & rm).sum())
    cell &= ~rm
    deck = ndimage.binary_dilation(np.isfinite(lift[:-1, :-1]) & (lift[:-1, :-1] > DECK_JUMP_M), iterations=6)
    why["bridge_or_deck"] = int((cell & deck).sum())
    cell &= ~deck
    Gc = G[:-1, :-1]
    water_z = float(np.nanpercentile(G, 2))
    flat_low = np.isfinite(Gc) & (Gc < water_z + 0.3)
    if flat_low.mean() > 0.03:          # (a river / lake in the bbox: a big flat low area)
        wm = ndimage.binary_dilation(np.isfinite(Gc) & (Gc < water_z + WATER_CLEAR_M), iterations=4)
        why["water"] = int((cell & wm).sum())
        cell &= ~wm
    else:
        water_z = None
    S = Dtm25(P_["dsm"], tiles, res)(la, lo)
    cover = (S - D)[:-1, :-1] > COVER_M
    lm_P, lm_T = [], []
    if a.exclude_npz and os.path.isfile(a.exclude_npz):
        Z = np.load(a.exclude_npz)
        for k in Z.files:
            if k.endswith("_P"):
                nm = k[:-2]
                lm_P.append(Z[k])
                lm_T.append(Z[nm + "_T"])
                lmm = tri_footprint_mask(CX, CY, Z[k], Z[nm + "_T"], LANDMARK_BUFFER_M)
                why["landmark_" + nm] = int((cell & lmm).sum())
                cell &= ~lmm
    if a.bld_bbox and os.path.isfile(a.bld_bbox):
        bm = box_mask(CX, CY, np.load(a.bld_bbox)["bbox"], BUILDING_BUFFER_M)
        why["buildings"] = int((cell & bm).sum())
        cell &= ~bm
    lab, nl = ndimage.label(cell, structure=np.ones((3, 3), int))
    if nl:
        sizes = ndimage.sum(np.ones_like(lab), lab, range(1, nl + 1))
        small = np.isin(lab, np.where(sizes < MIN_PATCH_CELLS)[0] + 1)
        why["specks"] = int(small.sum())
        cell &= ~small
        csh = ndimage.mean(cover.astype(float), lab, range(1, nl + 1))
        cov = np.isin(lab, np.where(csh > COVER_SHARE)[0] + 1) & cell
        why["under_cover"] = int(cov.sum())
        cell &= ~cov
    why["kept"] = int(cell.sum())
    log(f"[embankment] cells: {why}")

    # ---- mesh: tops on the shared corner grid + skirts on the patch edges down to the ground - SKIRT_M
    h, wd = X.shape
    vid = -np.ones(X.shape, np.int64)
    used = np.zeros(X.shape, bool)
    r_, c_ = np.where(cell)
    for dr_, dc_ in ((0, 0), (1, 0), (0, 1), (1, 1)):
        used[r_ + dr_, c_ + dc_] = True
    vid[used] = np.arange(used.sum())
    V = [np.column_stack((X[used], Y[used], D[used]))]
    T = [np.column_stack((vid[r_, c_], vid[r_, c_ + 1], vid[r_ + 1, c_ + 1])),
         np.column_stack((vid[r_, c_], vid[r_ + 1, c_ + 1], vid[r_ + 1, c_]))]
    nv = int(used.sum())
    pad = np.pad(cell, 1)
    sk = []
    skirt_cells = []
    # each cell side without a kept neighbour gets a skirt quad (top edge -> ground - SKIRT_M), facing outwards
    for (dr_, dc_), (p0, p1) in (((-1, 0), ((0, 1), (0, 0))), ((1, 0), ((1, 0), (1, 1))),
                                 ((0, -1), ((0, 0), (1, 0))), ((0, 1), ((1, 1), (0, 1)))):
        edge = cell & ~pad[1 + dr_:1 + dr_ + cell.shape[0], 1 + dc_:1 + dc_ + cell.shape[1]]
        er, ec = np.where(edge)
        if not len(er):
            continue
        a0r, a0c = er + p0[0], ec + p0[1]
        a1r, a1c = er + p1[0], ec + p1[1]
        top0, top1 = vid[a0r, a0c], vid[a1r, a1c]
        b0 = np.column_stack((X[a0r, a0c], Y[a0r, a0c], G[a0r, a0c] - SKIRT_M))
        b1 = np.column_stack((X[a1r, a1c], Y[a1r, a1c], G[a1r, a1c] - SKIRT_M))
        skirt_cells.append((er, ec))
        k = len(er)
        ib0 = nv + np.arange(k)
        ib1 = nv + k + np.arange(k)
        V += [b0, b1]
        nv += 2 * k
        sk += [np.column_stack((top0, ib0, ib1)), np.column_stack((top0, ib1, top1))]
    Vt = np.vstack(V)
    Tt = np.vstack(T + sk) if (T or sk) else np.zeros((0, 3), np.int64)
    n_top = sum(len(t) for t in T)
    log(f"[embankment] mesh: {len(Vt)} vertices, {len(Tt)} triangles ({n_top} top, {len(Tt) - n_top} skirt)")

    # ---- texture atlas: each patch (8-connected kept cells) gets a box at TEX_M per texel, shelf-packed; the texel
    # colour is that of the photomesh point nearest (x, y, DTM height)
    plab, npatch = ndimage.label(cell, structure=np.ones((3, 3), int))
    vpatch = np.zeros(len(Vt), np.int64)
    for dr_, dc_ in ((0, 0), (1, 0), (0, 1), (1, 1)):
        vpatch[vid[r_ + dr_, c_ + dc_]] = plab[r_, c_]
    k0 = int(used.sum())
    for q, (er, ec) in enumerate(skirt_cells):     # (skirt bottoms: the patch of their cell)
        vpatch[k0:k0 + len(er)] = plab[er, ec]
        vpatch[k0 + len(er):k0 + 2 * len(er)] = plab[er, ec]
        k0 += 2 * len(er)
    boxes = ndimage.find_objects(plab)
    place, shelf_x, shelf_y, shelf_h = {}, 0, 0, 0
    for p, sl in enumerate(boxes, start=1):
        if sl is None:
            continue
        r0, r1 = sl[0].start, sl[0].stop + 1          # corner rows/cols spanned
        c0, c1 = sl[1].start, sl[1].stop + 1
        bx0, by0 = xs[c0], ys[r0]
        bx1, by1 = xs[min(c1, len(xs) - 1)], ys[min(r1, len(ys) - 1)]
        pw = int(math.ceil((bx1 - bx0) / TEX_M)) + 2 * ATLAS_PAD_PX
        ph = int(math.ceil((by1 - by0) / TEX_M)) + 2 * ATLAS_PAD_PX
        if pw > ATLAS_W:
            raise ValueError(f"patch {p} wider than the atlas ({pw} px)")
        if shelf_x + pw > ATLAS_W:
            shelf_x, shelf_y, shelf_h = 0, shelf_y + shelf_h, 0
        place[p] = (shelf_x, shelf_y, pw, ph, bx0 - ATLAS_PAD_PX * TEX_M, by1 + ATLAS_PAD_PX * TEX_M)
        shelf_x += pw
        shelf_h = max(shelf_h, ph)
    AH = 1 << max(6, int(math.ceil(math.log2(max(1, shelf_y + shelf_h)))))
    AW = ATLAS_W
    lv = mesh_leaves(bbox, os.path.join(P_["mesh"], "nodepages"), log)
    MP, MC = mesh_points(lv, P_["mesh"], bbox, log)
    mla, mlo = merc_latlon(MP[:, 0], MP[:, 1])
    mx, my = grid_xy(mla, mlo)
    mz = MP[:, 2]
    dtm = Dtm25(P_["dtm"], tiles, res)
    dz_s = mz - dtm(mla, mlo)
    near = np.abs(dz_s) < 1.0
    dz = float(np.median(dz_s[near])) if near.any() else 0.0
    log(f"[embankment] {len(MP)} photomesh colour points, mesh - DTM25 dz {dz:+.3f} m; atlas {AW} x {AH} for {npatch} patches")
    tree = cKDTree(np.column_stack((mx, my, (mz - dz) * NEAR_Z_SCALE)))
    img = np.zeros((AH, AW, 3), np.float64)
    ok = np.zeros((AH, AW), bool)
    used_px = np.zeros((AH, AW), bool)
    n_need = n_good = 0
    for p, (ox, oy, pw, ph, wx0, wy1) in place.items():
        cols = np.arange(pw)
        rows = np.arange(ph)
        TX, TY = np.meshgrid(wx0 + (cols + 0.5) * TEX_M, wy1 - (rows + 0.5) * TEX_M)
        tla, tlo = grid_latlon(TX, TY)
        tz = dtm(tla.ravel(), tlo.ravel())
        dist, idx = tree.query(np.column_stack((TX.ravel(), TY.ravel(), tz * NEAR_Z_SCALE)), k=4)
        good = dist[:, 0] <= MAX_COLOUR_DIST_M * NEAR_Z_SCALE
        wts = 1.0 / np.maximum(dist, 1e-3)
        col = (MC[idx].astype(np.float64) * wts[..., None]).sum(1) / wts.sum(1)[:, None]
        img[oy:oy + ph, ox:ox + pw] = col.reshape(ph, pw, 3)
        ok[oy:oy + ph, ox:ox + pw] = good.reshape(ph, pw)
        used_px[oy:oy + ph, ox:ox + pw] = True
        n_need += good.size
        n_good += int(good.sum())
    fill = ~ok & used_px
    if fill.any() and ok.any():
        _, (ir, ic) = ndimage.distance_transform_edt(~ok, return_indices=True)
        img[fill] = img[ir[fill], ic[fill]]
    fill_share = 1.0 - n_good / max(1, n_need)
    log(f"[embankment] atlas texels {n_need}, {100 * fill_share:.1f} % filled from neighbours "
        f"(no photomesh ground within {MAX_COLOUR_DIST_M} m: canopy / car / shadowed)")
    os.makedirs(a.work, exist_ok=True)
    Image.fromarray(img.clip(0, 255).astype(np.uint8)).save(P_["png"])
    UV = np.zeros((len(Vt), 2))
    for p, (ox, oy, pw, ph, wx0, wy1) in place.items():
        m = vpatch == p
        col_px = ox + (Vt[m, 0] - wx0) / TEX_M
        row_px = oy + (wy1 - Vt[m, 1]) / TEX_M
        UV[m, 0] = col_px / AW
        UV[m, 1] = 1.0 - row_px / AH          # (Collada convention: v up)
    tw, th = AW, AH
    np.savez_compressed(P_["npz"], P=Vt, T=Tt, UV=UV, n_top=n_top, bbox=np.asarray(bbox), cell=cell,
                        X0=gx0, Y0=gy0, lift=lift, G=G, D=D, S=S, vpatch=vpatch,
                        roads=np.asarray([json.dumps({"cls": r["cls"], "half": r["half"], "xy": r["xy"].tolist()})
                                          for r in roads]))
    rep = {"id": a.id, "bbox": bbox, "cells": why, "water_z": water_z, "triangles": int(len(Tt)), "top_triangles": int(n_top),
           "vertices": int(len(Vt)), "texture_px": [tw, th], "patches": int(npatch), "photomesh_points": int(len(MP)),
           "photomesh_dz_m": dz, "colour_fill_share": fill_share, "dtm_tiles": len(tiles),
           "lift_median_m": float(np.nanmedian(lift)), "kept_area_m2": float(cell.sum() * CELL_M ** 2),
           "z_range": [float(Vt[:, 2].min()), float(Vt[:, 2].max())] if len(Vt) else None}
    with open(P_["report"], "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=1)
    log(f"[embankment] wrote {P_['npz']}, {P_['png']}, {P_['report']}")
    return rep


def fetch(a, log=print):
    bbox = tuple(float(v) for v in a.bbox.split(","))
    P_ = paths(a.work, a.id)
    tiles, _ = dtm_tiles(bbox)
    for k, (r, c) in enumerate(tiles):
        cached(DTM_URL.format(l=DTM_LEVEL, r=r, c=c), os.path.join(P_["dtm"], str(r), f"{c}.lerc"))
        cached(DSM_URL.format(l=DTM_LEVEL, r=r, c=c), os.path.join(P_["dsm"], str(r), f"{c}.lerc"))
    log(f"[embankment] {len(tiles)} DTM_2025 + DSM_2025 tiles (level {DTM_LEVEL}) in {P_['dtm']}, {P_['dsm']}")
    lv = mesh_leaves(bbox, os.path.join(P_["mesh"], "nodepages"), log)
    mesh_points(lv, P_["mesh"], bbox, log)       # (downloads the leaf geometry + textures)


# ----------------------------------------------------------------------------------------------------- install
def install(a, log=print):
    sys.path.insert(0, os.path.join(REPO, "server"))
    import shutil
    import cdae
    P_ = paths(a.work, a.id)
    Z = np.load(P_["npz"])
    P, T, UV = Z["P"], Z["T"].astype(np.int64), Z["UV"]
    lod2 = a.lod2_dir
    if not lod2:
        import vilnius_paths as vp
        lod2 = vp.LOD2_OUT
    ldir = os.path.join(lod2, "landmarks")
    mat = MAT_NAME.format(id=a.id)
    data = cdae.encode(P, T, uvs=UV, material=[mat], tri_materials=np.zeros(len(T), np.int64),
                       object_name="landmark", packed=False)
    with open(os.path.join(ldir, f"{a.id}.cdae"), "wb") as f:
        f.write(data)
    shutil.copy2(P_["png"], os.path.join(ldir, f"{a.id}_albedo.png"))
    base_vfs = "/levels/beamng_earth/art/shapes/vilnius_lod2"
    mp = os.path.join(ldir, "vilnius_landmark_models.materials.json")
    with open(mp, encoding="utf-8") as f:
        mats = json.load(f)
    mats[mat] = {"name": mat, "mapTo": mat, "class": "Material", "persistentId": "vilnius-lm-" + mat, "version": 1.5,
                 "Stages": [{"baseColorMap": f"{base_vfs}/landmarks/{a.id}_albedo.png", "roughnessFactor": 0.9,
                             "metallicFactor": 0.0, "useAnisotropic": True}, {}, {}, {}],
                 "translucentBlendOp": "None"}
    with open(mp + ".tmp", "w", encoding="utf-8") as f:
        json.dump(mats, f, indent=1)
    os.replace(mp + ".tmp", mp)
    man_p = os.path.join(lod2, "landmarks_manifest.json")
    with open(man_p, encoding="utf-8") as f:
        man = json.load(f)
    x0, y0 = float(P[:, 0].min()), float(P[:, 1].min())
    size = float(max(P[:, 0].max() - x0, P[:, 1].max() - y0))
    man["landmarks"] = [e for e in man["landmarks"] if e.get("id") != a.id] + [
        {"id": a.id, "file": f"landmarks/{a.id}.cdae", "origin_m": [round(x0, 2), round(y0, 2)],
         "size_m": round(size, 2), "collide": False, "version": 1, "kind": "embankment_crop"}]
    with open(man_p + ".tmp", "w", encoding="utf-8") as f:
        json.dump(man, f, indent=2)
    os.replace(man_p + ".tmp", man_p)
    log(f"[embankment] installed {a.id}: {len(T)} triangles, {len(data) // 1024} KB, visual only (no collision)")


def uninstall(a, log=print):
    lod2 = a.lod2_dir
    if not lod2:
        import vilnius_paths as vp
        lod2 = vp.LOD2_OUT
    man_p = os.path.join(lod2, "landmarks_manifest.json")
    with open(man_p, encoding="utf-8") as f:
        man = json.load(f)
    man["landmarks"] = [e for e in man["landmarks"] if e.get("id") != a.id]
    with open(man_p, "w", encoding="utf-8") as f:
        json.dump(man, f, indent=2)
    log(f"[embankment] {a.id} taken out of the manifest (files left in landmarks/)")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=("fetch", "build", "install", "uninstall"))
    ap.add_argument("--id", default="neris_south_bt")
    ap.add_argument("--bbox", default="54.6920,25.2720,54.6930,25.2800", help="south,west,north,east")
    ap.add_argument("--work", default=None, help="cache + outputs (default <install>/data/lithuania/embankments)")
    ap.add_argument("--dem-dir", default=None, help="the game ground tiles (default BNE_LOCAL_DEM_DIR / terrarium)")
    ap.add_argument("--roads", action="append", default=[], help="Overture roads.10/14 .npz tiles (default: cache)")
    ap.add_argument("--exclude-npz", default=None, help="landmark triangles to keep clear of (<name>_P/_T arrays)")
    ap.add_argument("--bld-bbox", default=None, help="pastatai_3d/bld_bbox.npz")
    ap.add_argument("--lod2-dir", default=None)
    a = ap.parse_args(argv)
    a.work = a.work or default_work()
    if a.cmd == "build":
        try:
            import vilnius_paths as vp
            root = vp.ROOT
        except Exception:
            root = os.path.dirname(REPO)
        a.dem_dir = a.dem_dir or os.environ.get("BNE_LOCAL_DEM_DIR") or os.path.join(root, "data", "lithuania", "terrarium")
        if not a.roads:
            base = sorted(glob.glob(os.path.join(root, "cache", "mapdata", "v2", "overture-pmt2", "*", "roads.10", "14")))
            if base:
                s, w, n, e = (float(v) for v in a.bbox.split(","))
                z = 14
                for lat, lon in ((s, w), (n, e), (s, e), (n, w)):
                    tx = int((lon + 180) / 360 * 2 ** z)
                    ty = int((1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * 2 ** z)
                    p = os.path.join(base[-1], str(tx), f"{ty}.npz")
                    if os.path.isfile(p) and p not in a.roads:
                        a.roads.append(p)
        a.bld_bbox = a.bld_bbox or os.path.join(root, "data", "lithuania", "pastatai_3d", "bld_bbox.npz")
    {"fetch": fetch, "build": build, "install": install, "uninstall": uninstall}[a.cmd](a)


if __name__ == "__main__":
    main()
