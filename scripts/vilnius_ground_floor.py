"""The ground-floor part of the modelled facades, and what both parts share (reading the chunks, measuring, meshes).

A stone plinth, tinted plaster, a string course, and windows / doors / shop windows from one shared sheet
(vilnius_ground_floor_sheet.py) set back in it. Used by vilnius_facades.py, which adds the floors above and the roofs,
and which is the script to run.
"""
import io
import json
import math
import os
import shutil
import struct
import sys

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(SCRIPT_DIR)
for _p in (SCRIPT_DIR, os.path.join(REPO, "server")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import vilnius_facade_textures as tex  # noqa: E402
import vilnius_ground_floor_sheet as sheet  # noqa: E402
import vilnius_shop_rooms as shop_rooms
import vilnius_passthroughs as vpt  # noqa: E402

TEST_CHUNKS = ["1_-4", "2_-4", "2_-3", "2_-2"]      # Rotuses a. - Didzioji g. - Pilies g.
SUBDIR = "ground_floor"
ID_PREFIX = "gf_"
VFS = "/levels/beamng_earth/art/shapes/vilnius_lod2"
SHOW_M = 450.0                 # shown within this (vilniuslod2.lua reads radius_m)

STEP = 0.2                     # m: the walls' sampling
MIN_RUN = 1.6                  # m: a shorter piece of wall is left as it is
STREET_M = 30.0                # m: a street line this near in front, nothing between = a street wall
STREET_CLS = {"living_street", "unclassified", "residential", "tertiary", "secondary", "primary"}
D_OPEN, D_WALL, D_PLINTH, D_COURSE, D_FRAME = 0.03, 0.24, 0.29, 0.33, 0.27     # m proud of the photo wall
D_PORTAL = 0.39               # the stone surround of a gate: its leaves lie this deep
FACE = 0.15                   # m proud: the line the server's cafes and shop signs keep to (another one rebuilds every road tile)
STAIR = 0.15, 0.30            # m a step of an entrance stair rises and goes
PLINTH_H = 0.55
COURSE_H = 0.17
SINK = 0.7                     # m the plinth goes on under the ground
TOP_RANGE = (3.45, 4.25)       # m over the ground: where the string course may lie
MIN_TOP = 3.6                  # a wall lower than this over the ground gets nothing
STEP_DROP = 1.1                # m of fall along a wall before the strip steps down with it
SKIP_REASONS = ("building=church", "amenity=place_of_worship", "amenity=townhall", "amenity=theatre",
                "tourism=museum", "building=university", "historic=monastery", "historic=church", "building=cathedral",
                "building=chapel")
SKIP_NAMES = ("rūmai", "bažnyčia", "cerkvė", "vienuolynas", "prezident", "rotušė", "vartai")

M_PLASTER, M_STONE, M_OPEN = "vilnius_gf_plaster", "vilnius_gf_stone", "vilnius_gf_openings"
M_CLAY, M_METAL, M_FLAT, M_BRICK = "vilnius_gf_clay", "vilnius_gf_metal", "vilnius_gf_flat", "vilnius_gf_brick"
M_ROOM, M_GLASS = "vilnius_gf_rooms", "vilnius_gf_glass"             # the modelled shop rooms (vilnius_shop_rooms.py)
MATS = [M_PLASTER, M_STONE, M_OPEN, M_CLAY, M_METAL, M_FLAT, M_BRICK, M_ROOM, M_GLASS]
SLOT = {M_BRICK: "brick", M_PLASTER: "plaster", M_STONE: "stone", M_CLAY: "clay", M_METAL: "metal", M_FLAT: "flat"}
SCALE = {m: tex.SLOTS[k][:2] for m, k in SLOT.items()}             # metres a repeat, across and up
REF = {m: tex.SLOTS[k][3] for m, k in SLOT.items()}                # a map's mean lightness: colour / REF = vertex tint
GRIME = np.array((0.74, 0.725, 0.69))                                # the dirt's tint at its darkest
GRIME_M = 0.20                                                       # m it climbs up the plinth from the sidewalk
KERB = 0.15                                                          # m the sidewalk lies over the ground (roads' CURB_H)
CAP_M = 0.04                                                         # m the plinth's sloped top falls from the plaster to its edge


# --- reading ---------------------------------------------------------------------------------------------------------
def lod2_dir():
    return os.path.join(vpt.mod_shapes(), "vilnius_lod2")


def read_dds(path):
    from PIL import Image
    with open(path, "rb") as f:
        b = bytearray(f.read())
    if b[84:88] == b"DX10":                  # (Pillow knows the formats, not their sRGB names)
        fmt = struct.unpack_from("<I", b, 128)[0]
        struct.pack_into("<I", b, 128, {72: 71, 78: 77, 99: 98}.get(fmt, fmt))
    return np.asarray(Image.open(io.BytesIO(bytes(b))).convert("RGB"))


def chunk_box(c):
    """(x0, y0, size) in grid metres: "X_Y" is a 250 m chunk, "LX_Y" a 500 m one."""
    size = 500 if c[0] == "L" else 250
    i, j = (int(v) for v in c.lstrip("L").split("_"))
    return i * size, j * size, size


def chunk_stem(c, kind="chunk"):
    return f"vilnius_{kind}_{c[1:]}" if c[0] == "L" else f"vilnius_{kind}250__{c}"


def chunk_list(lod2):
    """{chunk: its zone} of every chunk of the city."""
    return {("L" if e["chunk_size_m"] == 500 else "") + "{}_{}".format(*e["chunk"]): e.get("zone")
            for e in _json(os.path.join(lod2, "chunks_manifest.json"))["chunks"]}


def uncut_dir():
    return os.path.join(os.path.dirname(vpt.data_dir()), "lod2_uncut")


def chunk_path(lod2, c, whole=True):
    """The chunk's file; whole: as it was before its walls were opened for shop rooms."""
    for ext in (".cdae", ".dae"):
        p = os.path.join(lod2, chunk_stem(c) + ext)
        if os.path.isfile(p):
            return shop_rooms.whole_chunk(p, uncut_dir()) if whole else p
    return None


class Ground:
    """The terrain height at grid metres, bilinear over a 1 m lattice read once."""

    def __init__(self, x0, y0, x1, y1):
        self.x0, self.y0 = x0, y0
        xs, ys = np.arange(x0, x1 + 2, 2.0), np.arange(y0, y1 + 2, 2.0)
        self.Z = np.array([[vpt.ground(*vpt.from_local(x, y)) or np.nan for x in xs] for y in ys], np.float64)
        if np.isnan(self.Z).all():
            raise ValueError("no terrain height under the area")
        if np.isnan(self.Z).any():                 # (the terrain data ends here: the last height goes on)
            for Z in (self.Z, self.Z[:, ::-1], self.Z.T, self.Z.T[:, ::-1]):
                for i in range(1, Z.shape[1]):
                    Z[:, i] = np.where(np.isnan(Z[:, i]), Z[:, i - 1], Z[:, i])

    def __call__(self, x, y):
        fx, fy = (np.asarray(x) - self.x0) / 2.0, (np.asarray(y) - self.y0) / 2.0
        i = np.clip(fx.astype(int), 0, self.Z.shape[1] - 2)
        j = np.clip(fy.astype(int), 0, self.Z.shape[0] - 2)
        u, v = fx - i, fy - j
        Z = self.Z
        return ((Z[j, i] * (1 - u) + Z[j, i + 1] * u) * (1 - v) + (Z[j + 1, i] * (1 - u) + Z[j + 1, i + 1] * u) * v)


def fill_tri(shape, a, b, c):
    """(rows, cols, w0, w1, w2) of the lattice points inside a triangle given in lattice units (x, y)."""
    x0, x1 = max(0, math.ceil(min(a[0], b[0], c[0]))), min(shape[1] - 1, math.floor(max(a[0], b[0], c[0])))
    y0, y1 = max(0, math.ceil(min(a[1], b[1], c[1]))), min(shape[0] - 1, math.floor(max(a[1], b[1], c[1])))
    det = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
    if x1 < x0 or y1 < y0 or abs(det) < 1e-9:
        return None
    X, Y = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1))
    w0 = ((b[1] - c[1]) * (X - c[0]) + (c[0] - b[0]) * (Y - c[1])) / det
    w1 = ((c[1] - a[1]) * (X - c[0]) + (a[0] - c[0]) * (Y - c[1])) / det
    w2 = 1 - w0 - w1
    m = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
    return Y[m], X[m], w0[m], w1[m], w2[m]


class Solid:
    """Where buildings stand: the top of every chunk's roofs on a 0.25 m lattice."""
    RES = 0.25

    def __init__(self, x0, y0, x1, y1):
        self.x0, self.y0 = x0, y0
        self.top = np.full((int((y1 - y0) / self.RES) + 1, int((x1 - x0) / self.RES) + 1), -1e9, np.float32)

    def add(self, P, T):
        t = P[T]
        n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        for tri in t[n[:, 2] > 0.1]:
            q = (tri[:, :2] - (self.x0, self.y0)) / self.RES
            got = fill_tri(self.top.shape, *q)
            if got is not None:
                r, c, *w = got
                np.maximum.at(self.top, (r, c), (w[0] * tri[0, 2] + w[1] * tri[1, 2] + w[2] * tri[2, 2]))

    def __call__(self, x, y):
        c = np.clip(np.rint((np.asarray(x) - self.x0) / self.RES).astype(int), 0, self.top.shape[1] - 1)
        r = np.clip(np.rint((np.asarray(y) - self.y0) / self.RES).astype(int), 0, self.top.shape[0] - 1)
        return self.top[r, c]


def streets(box):
    """Street centre lines near the box as (n, 2) points 1 m apart."""
    city = os.path.join(os.path.dirname(vpt.data_dir()), "city")
    with open(os.path.join(city, "vilnius_qc_roads.json"), encoding="utf-8") as f:
        ways = [w for w in json.load(f)["ways"] if w["cls"] in STREET_CLS]
    p = os.path.join(city, "vilnius_qc_walks.json")
    if os.path.isfile(p):
        with open(p, encoding="utf-8") as f:
            ways += [w for w in json.load(f)["ways"] if w["cls"] == "pedestrian"]
    out = []
    for w in ways:
        q = np.array([vpt.to_local(*ll) for ll in w["pts"]])
        if (q.max(0) < box[:2]).any() or (q.min(0) > box[2:]).any():
            continue
        for a, b in zip(q[:-1], q[1:]):
            n = max(1, int(np.hypot(*(b - a))))
            out.append(a + (b - a) * (np.arange(n) / n)[:, None])
    q = np.vstack(out) if out else np.zeros((0, 2))
    return q[((q > box[:2]) & (q < box[2:])).all(1)]


def kept_rings(box):
    """Outlines (grid metres) of the buildings whose photo ground floor stays."""
    p = os.path.join(os.path.dirname(vpt.data_dir()), "city", "vilnius_osm_landmarks.json")
    with open(p, encoding="utf-8") as f:
        feats = json.load(f)["features"]
    out = []
    for f in feats:
        nm = (f.get("name") or "").lower()
        if not f.get("rings") or not (any(r in SKIP_REASONS for r in f["reasons"]) or any(s in nm for s in SKIP_NAMES)):
            continue
        for ring in f["rings"]:
            r = np.array([vpt.to_local(*ll) for ll in ring])
            if (r.max(0) > box[:2]).all() and (r.min(0) < box[2:]).all():
                out.append((f.get("name") or f["reasons"][0], r))
    return out


def inside(p, r):
    x, y = r[:, 0], r[:, 1]
    x2, y2 = np.roll(x, -1), np.roll(y, -1)
    m = (y > p[1]) != (y2 > p[1])
    with np.errstate(divide="ignore", invalid="ignore"):
        return bool(np.count_nonzero(m & (p[0] < (x2 - x) * (p[1] - y) / (y2 - y) + x)) % 2)


def venues():
    p = os.path.join(os.path.dirname(vpt.data_dir()), "city", "vilnius_cafes.json")
    if not os.path.isfile(p):
        return np.zeros((0, 2))
    with open(p, encoding="utf-8") as f:
        v = json.load(f)["venues"]
    return np.array([vpt.to_local(x["la"], x["lo"]) for x in v if x["k"] != "seating"]).reshape(-1, 2)


# --- walls -----------------------------------------------------------------------------------------------------------
def walls(P, T):
    """Flat upright walls: lists of triangle numbers joined over shared edges with one direction."""
    t = P[T]
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    A = np.linalg.norm(n, axis=1)
    ok = (A > 1e-4) & (np.abs(n[:, 2]) < 0.05 * np.maximum(A, 1e-12))
    ids = np.flatnonzero(ok)
    nn = n[ids, :2] / np.linalg.norm(n[ids, :2], axis=1, keepdims=True)
    _, vid = np.unique(np.rint(P * 100).astype(np.int64), axis=0, return_inverse=True)
    vid = vid.reshape(-1)
    par = np.arange(len(ids))

    def find(i):
        while par[i] != i:
            par[i] = par[par[i]]
            i = par[i]
        return i
    edges = {}
    for k, ti in enumerate(ids):
        v = vid[T[ti]]
        for a, b in ((0, 1), (1, 2), (2, 0)):
            key = (min(v[a], v[b]), max(v[a], v[b]))
            for o in edges.setdefault(key, []):
                if nn[o] @ nn[k] > 0.9994:
                    par[find(k)] = find(o)
            edges[key].append(k)
    groups = {}
    for k in range(len(ids)):
        groups.setdefault(find(k), []).append(k)
    return [(ids[g], nn[g[0]]) for g in groups.values()]


def _spans(ok):
    d = np.diff(np.r_[0, ok.astype(int), 0])
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def _smooth(a, n):
    k = np.ones(n) / n
    return np.convolve(np.pad(a, n, mode="edge"), k, "same")[n:-n]


def _nanmean(a, axis):
    ok = ~np.isnan(a)
    n = ok.sum(axis)
    return np.where(n > 0, np.where(ok, a, 0).sum(axis) / np.maximum(n, 1), np.nan)


def runs_of(P, T, UV, TM, atlas, tris, nrm, ground, solid, street, kept):
    """The street stretches of one wall, measured."""
    t = P[T[tris]]
    tan = np.array([-nrm[1], nrm[0]])             # left to right seen from outside
    org = t.reshape(-1, 3)[0, :2]
    s = (t[:, :, :2] - org) @ tan
    s0, s1 = s.min(), s.max()
    z0, z1 = t[:, :, 2].min(), t[:, :, 2].max()
    if s1 - s0 < MIN_RUN or z1 - z0 < MIN_TOP:
        return []
    ns, nz = int((s1 - s0) / STEP), int((z1 - z0) / STEP) + 1
    sc = s0 + (np.arange(ns) + .5) * STEP
    cov = np.zeros((nz, ns), bool)
    rgb = np.full((nz, ns, 3), np.nan)
    ah, aw = atlas.shape[:2]
    for k, ti in enumerate(tris):
        q = np.c_[(s[k] - sc[0]) / STEP, (t[k, :, 2] - z0) / STEP]
        got = fill_tri(cov.shape, *q)
        if got is None:
            continue
        r, c, *w = got
        cov[r, c] = True
        if TM[ti] == 0:
            uv = sum(w[j][:, None] * UV[T[ti, j]] for j in range(3))
            rgb[r, c] = atlas[np.clip(((1 - uv[:, 1]) * ah).astype(int), 0, ah - 1),
                              np.clip((uv[:, 0] * aw).astype(int), 0, aw - 1)] / 255.0
    pts = org + sc[:, None] * tan
    zg = ground(*(pts + nrm * 0.6).T)
    front = pts + nrm * 0.9
    free = solid(*front.T) < zg + 1.0
    zz = z0 + np.arange(nz) * STEP
    top = np.array([zz[cov[:, i]].max() if cov[:, i].any() else -1e9 for i in range(ns)])
    band = (zz[:, None] > zg + 0.3) & (zz[:, None] < np.minimum(zg + TOP_RANGE[0], top - 0.2))
    whole = ~(band & ~cov).any(0) & (top - zg >= MIN_TOP)
    out = []
    for a, b in _spans(free & whole):
        if (b - a) * STEP < MIN_RUN:
            continue
        mid = org + sc[(a + b) // 2] * tan
        name = next((n for n, r in kept if inside(mid - nrm * 0.8, r) or inside(mid - nrm * 2.5, r)), None)
        if name:
            out.append({"kept": name})
            continue
        # a street in front, nothing standing between
        seen = False
        for i in {a, (a + b) // 2, b - 1}:
            p = org + sc[i] * tan
            d = street - p
            L = np.hypot(*d.T)
            for j in np.flatnonzero((L < STREET_M) & (d @ nrm > 0.35 * L)):
                m = np.arange(1.0, L[j], 0.5)
                q = p + (d[j] / max(L[j], 1e-6)) * m[:, None]
                if (solid(*q.T) < zg[i] + 1.0).all():
                    seen = True
                    break
            if seen:
                break
        if not seen:
            continue
        # the wall's true ends where the stretch reaches them
        e0 = s0 if a == 0 else sc[a] - STEP / 2
        e1 = s1 if b == ns else sc[b - 1] + STEP / 2
        out.append({"org": org, "tan": tan, "n": nrm, "s0": e0, "s1": e1, "end0": a == 0, "end1": b == ns,
                    "sc": sc[a:b], "zg": zg[a:b], "top": top[a:b], "z0": z0, "rgb": rgb[:, a:b]})
    return out


def measure(r):
    """Colour, course height and window axes of a stretch, from its own photo."""
    zz = r["z0"] + np.arange(r["rgb"].shape[0]) * STEP
    lum = r["rgb"] @ (0.299, 0.587, 0.114)
    zh = np.percentile(r["zg"], 85)
    up = (zz > zh + 4.4) & (zz < zh + 8.0) & (zz < np.median(r["top"]) - 0.3)
    if up.sum() < 5:
        up = (zz > zh + 2.2) & (zz < np.median(r["top"]) - 0.2)
    px = r["rgb"][up].reshape(-1, 3)
    px = px[~np.isnan(px[:, 0])]
    r["photo"] = None
    if len(px) >= 10:                             # the plaster: without the windows and the glints
        l = px @ (0.299, 0.587, 0.114)
        lo, hi = np.percentile(l, (45, 88))
        r["photo"] = np.median(px[(l >= lo) & (l <= hi)], 0)
    # window axes: the period and phase whose dark columns fit the first floor best
    L = r["s1"] - r["s0"]
    n = max(1, int(round(L / 2.9)))
    best = None
    if up.sum() >= 5 and L > 5.5:
        prof = _nanmean(lum[up], 0)
        if not np.isnan(prof).any():
            prof = _smooth(prof, 3) - _smooth(prof, 21)
            sd = prof.std() + 1e-6
            for p in np.arange(2.3, 3.61, 0.1):
                for ph in np.arange(0, p, 0.2):
                    ax = np.arange(r["s0"] + ph, r["s1"], p)
                    ax = ax[(ax > r["s0"] + 0.9) & (ax < r["s1"] - 0.9)]
                    if len(ax) < 2:
                        continue
                    dark = -np.interp(ax, r["sc"], prof).mean() + np.interp(ax[:-1] + p / 2, r["sc"], prof).mean()
                    sc_ = dark / sd * math.sqrt(len(ax))
                    if best is None or sc_ > best[0]:
                        best = (sc_, p, ax)
    if best and best[0] > 2.2:
        ax, p = list(best[2]), best[1]
        for k, edge, sg in ((0, r["s0"], -1), (-1, r["s1"], 1)):     # (a wide blank end gets one more)
            free = abs(ax[k] - edge)
            if free > 2.6:
                x = ax[k] + sg * min(p, max(free - 1.0, 1.7))
                ax.insert(0 if k == 0 else len(ax), x)
        r["ax"], r["p"], r["fit"] = np.array(ax), p, True
    else:
        r["p"] = L / n
        r["ax"], r["fit"] = r["s0"] + (np.arange(n) + .5) * r["p"], False
    # the string course: the lightest row (between ground-floor and first-floor windows)
    rows = np.flatnonzero((zz > zh + TOP_RANGE[0]) & (zz < zh + TOP_RANGE[1]))
    h = 3.7
    if len(rows) and np.median(r["top"]) > zh + TOP_RANGE[1] + 0.8:
        v = _nanmean(lum[rows], 1)
        if not np.isnan(v).any():
            h = float(zz[rows[int(np.argmax(v))]] - zh)
    r["h"] = h


# --- building --------------------------------------------------------------------------------------------------------
FAR = 2


class Mesh:
    """Flat convex pieces, each its own corners. far: True also in the distant detail, FAR only there, False only near."""

    def __init__(self):
        self.P, self.UV, self.C, self.M, self.F = [], [], [], [], []

    def quad(self, p4, uv4, col, mat, far=False):
        """Corners counter-clockwise seen from outside (three or more); col one colour or one a corner."""
        p = np.asarray(p4, np.float64)
        self.P.append(p)
        self.UV.append(np.asarray(uv4, np.float64))
        c = np.asarray(col, np.float64)
        self.C.append(np.repeat(c[None], len(p), 0) if c.ndim == 1 else c)
        self.M.append(MATS.index(mat))
        self.F.append(int(far))

    def ntris(self, far=False):
        return sum(len(p) - 2 for p, f in zip(self.P, self.F) if (f if far else f != FAR))

    def arrays(self, far=False):
        k = [i for i in range(len(self.P)) if (self.F[i] if far else self.F[i] != FAR)]
        P = np.vstack([self.P[i] for i in k])
        C = np.clip(np.vstack([self.C[i] for i in k]) * 255 + .5, 0, 255).astype(np.uint8)
        T, M, at = [], [], 0
        for i in k:
            n = len(self.P[i])
            for j in range(1, n - 1):
                T.append((at, at + j, at + j + 1))
                M.append(self.M[i])
            at += n
        return {"positions": P, "tris": np.array(T, np.int64), "uvs": np.vstack([self.UV[i] for i in k]),
                "colors": np.c_[C, np.full(len(C), 255, np.uint8)], "tri_materials": np.array(M, np.int64)}


class Wall:
    """Quads on one stretch, in (s along, z up, d out) of its wall."""

    def __init__(self, m, r):
        self.m, self.r = m, r

    def p(self, s, z, d):
        q = self.r["org"] + self.r["tan"] * s + self.r["n"] * d
        return (q[0], q[1], z)

    def face(self, s0, s1, zb0, zb1, z1, d, col, mat, uv=None, zt1=None, far=True):
        """Front face; its foot may slope (zb0 -> zb1), its head too (z1 -> zt1)."""
        zt1 = z1 if zt1 is None else zt1
        if s1 - s0 < 1e-3 or min(z1 - zb0, zt1 - zb1) < 1e-3:
            return
        if uv is None:
            ku, kv = SCALE[mat]
            uv = [(s0 / ku, zb0 / kv), (s1 / ku, zb1 / kv), (s1 / ku, zt1 / kv), (s0 / ku, z1 / kv)]
        else:
            u0, v0, u1, v1 = uv
            uv = [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
        self.m.quad([self.p(s0, zb0, d), self.p(s1, zb1, d), self.p(s1, zt1, d), self.p(s0, z1, d)], uv, col, mat, far)

    def side(self, s, z0, z1, d0, d1, col, mat, right):
        """An upright face across the wall at s, from d0 (inner) to d1 (outer); right: it looks along +s."""
        if z1 - z0 < 1e-3:
            return
        ku, kv = SCALE[mat]
        a, b = (d1, d0) if right else (d0, d1)
        self.m.quad([self.p(s, z0, a), self.p(s, z0, b), self.p(s, z1, b), self.p(s, z1, a)],
                    [(a / ku, z0 / kv), (b / ku, z0 / kv), (b / ku, z1 / kv), (a / ku, z1 / kv)], col, mat)

    def flat(self, s0, s1, z0, z1, d0, d1, col, mat, up):
        """A level (or sloping z0 -> z1) face from d0 (inner) to d1 (outer), looking up or down."""
        ku, kv = SCALE[mat]
        q = [self.p(s0, z0, d1), self.p(s1, z1, d1), self.p(s1, z1, d0), self.p(s0, z0, d0)]
        uv = [(s0 / ku, d1 / kv), (s1 / ku, d1 / kv), (s1 / ku, d0 / kv), (s0 / ku, d0 / kv)]
        if not up:
            q, uv = q[::-1], uv[::-1]
        self.m.quad(q, uv, col, mat)

    def box(self, s0, s1, z0, z1, d0, d1, col, mat, top=True, bottom=True, far=False):
        """A block on the wall, from d0 out to d1."""
        self.face(s0, s1, z0, z0, z1, d1, col, mat, far=far)
        self.side(s0, z0, z1, d0, d1, col * .85, mat, False)
        self.side(s1, z0, z1, d0, d1, col * .85, mat, True)
        if top:
            self.flat(s0, s1, z1, z1, d0, d1, col, mat, True)
        if bottom:
            self.flat(s0, s1, z0, z0, d0, d1, col * .5, mat, False)

    def column(self, x, z0, z1, rad, d, col, mat):
        """A half-round column on the wall, a little thinner at its head."""
        ku, kv = SCALE[mat]
        t = np.linspace(0, math.pi, 8)
        for a, b in zip(t[:-1], t[1:]):
            q = [(x - math.cos(v) * f * rad, z, d + math.sin(v) * f * rad) for v, z, f in ((a, z0, 1), (b, z0, 1), (b, z1, .86), (a, z1, .86))]
            c = col * (.80 + .20 * math.sin((a + b) / 2))
            self.m.quad([self.p(*v) for v in q], [(a * rad / ku, z0 / kv), (b * rad / ku, z0 / kv), (b * rad / ku, z1 / kv), (a * rad / ku, z1 / kv)], c, mat)

    def shaded(self, s0, s1, z0, z1, d, col, zh=None):
        """Plaster from z0 to z1, clean down to the stone, a little darker right under zh (a ledge)."""
        if self.r.get("court"):
            self.face(s0, s1, z0, z0, z1, d, col * .97, M_PLASTER)
            return
        zs = [z0, z1] + ([zh - .55] if zh is not None else [])
        zs = [z for z in sorted(zs) if z0 <= z <= z1]
        hi = (1 - GRIME) / 2

        def tint(z):
            h = 0 if zh is None else max(0, 1 - (zh - z) / .55)
            return col * (1 - h * hi)
        for a, b in zip(zs[:-1], zs[1:]):
            if b - a > 1e-3:
                self.face(s0, s1, a, a, b, d, [tint(a), tint(a), tint(b), tint(b)], M_PLASTER, far=len(zs) == 2)
        if len(zs) > 2:
            self.face(s0, s1, z0, z0, z1, d, [tint(z0), tint(z0), tint(z1), tint(z1)], M_PLASTER, far=FAR)

    def plinth(self, s0, s1, zat, z1, col, c0, c1):
        """Stone from under the ground up to z1, dirty on the lowest GRIME_M over the sidewalk, with a sloped top back to the plaster.
        c0, c1: where the plaster line ends under the top (the corners of a house are mitred)."""
        lift = 0 if self.r.get("court") else KERB
        cuts, ze, dirt = np.linspace(s0, s1, max(1, int((s1 - s0) / 3.0)) + 1), z1 - CAP_M, col * GRIME
        for u, v in zip(cuts[:-1], cuts[1:]):
            a, b = zat(u) + lift, zat(v) + lift
            self.face(u, v, a - SINK, b - SINK, a, D_PLINTH, dirt, M_STONE, zt1=b, far=False)
            self.face(u, v, a, b, a + GRIME_M, D_PLINTH, [dirt, dirt, col, col], M_STONE, zt1=b + GRIME_M, far=False)
            self.face(u, v, a + GRIME_M, b + GRIME_M, ze, D_PLINTH, col, M_STONE, far=False)
            self.face(u, v, a - SINK, b - SINK, z1, D_PLINTH, [dirt, dirt, col, col], M_STONE, far=FAR)
        ku, kv = SCALE[M_STONE]
        self.m.quad([self.p(s0, ze, D_PLINTH), self.p(s1, ze, D_PLINTH), self.p(c1, z1, D_WALL), self.p(c0, z1, D_WALL)],
                    [(s0 / ku, D_PLINTH / kv), (s1 / ku, D_PLINTH / kv), (c1 / ku, D_WALL / kv), (c0 / ku, D_WALL / kv)], col, M_STONE)

    def plinth_end(self, s, z0, z1, col, right):
        """The upright end of a plinth beside a door or at a wall's end, cut to the slope of its top."""
        ku, kv = SCALE[M_STONE]
        q = [(D_PLINTH, z0), (D_PLINTH, z1 - CAP_M), (D_WALL, z1), (0.0, z1), (0.0, z0)]
        q = q[::-1] if right else q
        self.m.quad([self.p(s, z, d) for d, z in q], [(d / ku, z / kv) for d, z in q], col, M_STONE)


def _rng(r):
    c = r["org"] + r["tan"] * (r["s0"] + r["s1"]) / 2
    return np.random.default_rng([int(round(c[0] * 10)) & 0xFFFFFFFF, int(round(c[1] * 10)) & 0xFFFFFFFF, 7])


def in_front(r, groups):
    """How far (m) other walls stand in front of this one (two outlines overlapping), 0 when none does."""
    far, zg = 0.0, float(np.median(r["zg"]))
    for n, o, s0, s1, z0, z1 in groups:
        if n @ r["n"] < 0.95 or z0 > zg + 3.5 or z1 < zg + 1.0:
            continue
        t = np.array([-n[1], n[0]])
        a, b = sorted(((o + t * v - r["org"]) @ r["tan"] for v in (s0, s1)))
        lo, hi = max(a, r["s0"]), min(b, r["s1"])
        if hi - lo < 0.3:
            continue
        d = max((o - (r["org"] + r["tan"] * v)) @ n for v in (lo, hi))
        if d < 0.8:
            far = max(far, d)
    return far


def corners(runs):
    """Outer corners: how far each layer runs on past a stretch's end so that two streets' strips meet."""
    ends = []
    for i, r in enumerate(runs):
        for k in (0, 1):
            r[f"turn{k}"] = None
            if r[f"end{k}"]:
                ends.append((i, k, r["org"] + r["tan"] * r[f"s{k}"]))
    for i, k, p in ends:
        for j, q, p2 in ends:
            if j != i and q != k and np.hypot(*(p - p2)) < 0.12:
                a, b = runs[i], runs[j]
                left, right = (b, a) if k == 0 else (a, b)       # walked left to right, seen from outside
                cr = left["tan"][0] * right["tan"][1] - left["tan"][1] * right["tan"][0]
                dt = float(left["tan"] @ right["tan"])
                ang = math.atan2(cr, dt)
                if 0.02 < ang < 2.4:
                    a[f"turn{k}"] = math.tan(ang / 2)
                    a[f"mate{k}"] = j
                elif abs(ang) <= 0.02:
                    a[f"turn{k}"] = 0.0
                    a[f"mate{k}"] = j


def segments(r):
    """The stretch cut where the ground falls more than STEP_DROP, between openings."""
    cuts, zs = [r["s0"]], []
    i0 = 0
    for i in range(1, len(r["sc"])):
        if i <= i0:
            continue
        z = r["zg"][i0:i + 1]
        if z.max() - z.min() > STEP_DROP and r["s1"] - r["sc"][i] > 2.5 and r["sc"][i] - cuts[-1] > 2.5:
            ax = r["ax"]
            mids = (ax[:-1] + ax[1:]) / 2 if len(ax) > 1 else np.zeros(0)
            mids = mids[(mids > cuts[-1] + 2) & (mids < r["s1"] - 2)]
            if not len(mids):
                continue
            c = float(mids[np.argmin(np.abs(mids - r["sc"][i]))])
            if c - cuts[-1] < 2:
                continue
            cuts.append(c)
            i0 = int(np.searchsorted(r["sc"], c))
    cuts.append(r["s1"])
    for a, b in zip(cuts[:-1], cuts[1:]):
        m = (r["sc"] >= a - STEP) & (r["sc"] <= b + STEP)
        zs.append((a, b, float(np.percentile(r["zg"][m], 85))))
    return zs


def room(r, rng):
    """Which room is behind the next window of this front: every one once before any comes back."""
    if not r.get("rooms"):
        r.setdefault("rooms", []).extend(int(v) for v in rng.permutation(sheet.ROOMS))
    return r["rooms"].pop()


def door_foot(g, z1, want, least):
    """(foot of a door over the sidewalk, its steps): fewer steps where the door would get too low."""
    for n in range(want, -1, -1):
        z0 = float(g.max()) + KERB + .02 + n * STAIR[0]
        if z1 - z0 >= least:
            return z0, n
    return float(g.max()) + .04, 0


def openings(r, a, b, zh, ztop, rng, shop, used, style):
    """[(cell, s0, s1, z0, z1, rise of its arch)] of one segment."""
    out = []
    zgs = lambda s0, s1: r["zg"][(r["sc"] > s0 - .2) & (r["sc"] < s1 + .2)]          # noqa: E731
    ax = [x for x in r["ax"] if a + 0.7 < x < b - 0.7]
    head = ztop - COURSE_H - 0.12
    shopv, court = int(rng.integers(0, 4)), r.get("court")
    win, arch = style["win0"], style.get("arch0") or 0
    steps, low, style = style.get("steps", 0), .38 if style.get("portal") else 0, style["k"]        # (low: a portal's beam goes over the door)
    doors = 0
    if r.get("given") is not None:
        return given(r, a, b, zh, head, shopv, win, style, rng, zgs, arch, steps, low)
    n = len(ax)
    door_at = int(rng.integers(0, n)) if n and rng.random() < (0.35, 0.6, 1.0)[min(n, 3) - 1] * (.5 if court else 1) else -1
    gate_at = (door_at + n // 2) % n if n >= 6 and door_at >= 0 and not used["gate"] and rng.random() < 0.55 else -1
    for i, x in enumerate(ax):
        gap = min([r["p"]] + [abs(x - y) for y in ax if y != x] + [2 * (x - a), 2 * (b - x)]) - 0.55
        kinds = []
        if i == gate_at:
            kinds.append("gate_" + "abo"[int(rng.integers(0, 3))])
        if i == door_at and (doors == 0 and (n > 2 or not used["door"])):
            kinds.append(("sdoor_" + "ab"[shopv % 2]) if shop else "door_" + "abcd"[style % 4])
        if shop:
            kinds.append("shop_" + "abcd"[shopv])
        kinds.append(win)
        for cell in kinds:
            if sheet.KIND.get(cell + "_0"):
                cell += "_%d" % room(r, rng)
            w, h = sheet.SIZE[cell]
            kind = sheet.KIND[cell]
            if kind == "shop":
                w = min(w * 1.15, max(gap, 0))
                if w < 1.35:
                    continue
            if w > gap + 0.05:
                continue
            s0, s1 = x - w / 2, x + w / 2
            g = zgs(s0, s1)
            if not len(g):
                continue
            if kind in ("door", "sdoor", "gate"):
                z1 = min(zh + h, head - (.12 if kind == "gate" else 0))
                if kind == "door" and not court and z1 - float(g.max()) > 2.35:
                    z1 = min(z1 + steps * STAIR[0], head)
                    z1 = max(min(z1, head - low), min(z1, float(g.max()) + 2.45))
                z0 = float(g.max()) + 0.04
                if kind != "gate" and not court:
                    z0, _n = door_foot(g, z1, min(steps, 1) if kind == "sdoor" else steps, .82 * h)
                if not 0.80 * h < z1 - z0 < 1.28 * h:             # (the foot is on the ground, the head level)
                    continue
                doors += 1
                used["door"] = True
                used["gate"] |= kind == "gate"
            else:
                sill = 0.42 if kind == "shop" else 0.98
                z0 = max(zh + sill, float(g.max()) + 0.30)
                z1 = min(z0 + h, head)
                if z1 - z0 < 0.75 * h:
                    continue
            rise = w * arch if kind == "window" else w * (.22, .32, .5)[int(rng.integers(0, 3))] if kind == "gate" else 0
            out.append((cell, s0, s1, z0, z1, rise))
            break
    return out


def given(r, a, b, zh, head, shopv, win, style, rng, zgs, arch=0, steps=0, low=0):
    """The openings a street photo shows: r["given"] = [(kind, s, width or None, rise of the arch as a share of it)].
    A gate's kind: gate (a leaf), gate_a / gate_b (brown / red boards), gate_o (open passage), gate_g (iron grille)."""
    out, cur = [], a + .25
    for kind, x, wide, bow in sorted(r["given"], key=lambda g: g[1]):
        if not a < x < b:
            continue
        cell = {"shop": "shop_" + "abcd"[shopv], "door": "door_" + "abcd"[style % 4], "sdoor": "sdoor_" + "ab"[shopv % 2],
                "gate": "gate_" + "ab"[style % 2]}.get(kind, kind if kind.startswith("gate_") else win)
        kind = "gate" if kind.startswith("gate") else kind
        if sheet.KIND.get(cell + "_0"):
            cell += "_%d" % room(r, rng)
        w, h = sheet.SIZE[cell]
        w = wide or w
        s0, s1 = max(x - w / 2, cur), min(x + w / 2, b - .25)
        if s1 - s0 < .7 * w:
            continue
        g = zgs(s0, s1)
        if not len(g):
            continue
        if kind in ("door", "sdoor", "gate"):
            z0 = float(g.max()) + .04
            z1 = min(max(zh, z0 - .5) + h, head - (.12 if kind == "gate" else 0))
            if kind != "gate":
                n = next((n for at, n in r.get("stairs", ()) if abs(at - x) < .3), steps)
                n = min(n, 1) if kind == "sdoor" else n
                z1 = min(z1 + n * STAIR[0], head)
                if kind == "door":
                    z1 = max(min(z1, head - low), min(z1, float(g.max()) + 2.45))
                z0, _n = door_foot(g, z1, n, 2.1)
            if z1 - z0 < 1.9:
                continue
        else:
            z0 = max(zh + (.42 if kind == "shop" else .98), float(g.max()) + .30)
            z1 = min(z0 + h, head)
            if z1 - z0 < .95:
                continue
        bow = (arch if kind == "window" else 0) if bow is None else bow
        out.append((cell, s0, s1, z0, z1, min(bow * (s1 - s0), z1 - z0 - 1.2)))
        cur = s1 + (.40 if kind == "gate" else .22)
    return out


def strip(m, r, rng, shop, style):
    """One stretch's ground floor: ({kind: openings}, [(from, to, its top)])."""
    w = Wall(m, r)
    court = bool(r.get("court"))
    pl, light, st = style.get("ground", style["wall"]), style["trim"], style["stone"]
    used = {"door": False, "gate": court}
    segs = segments(r)
    zat = lambda s: float(np.interp(s, r["sc"], r["zg"]))                            # noqa: E731
    n_open, tops = {}, []
    doorlike = ("door", "sdoor", "gate")
    for si, (a, b, zh) in enumerate(segs):
        eave = float(r["top"][(r["sc"] >= a) & (r["sc"] <= b)].min())
        ztop = min(zh + r["h"], eave - 0.12)
        zpl = zh + PLINTH_H * (.7 if court else 1)
        ops = openings(r, a, b, zh, ztop, rng, shop, used, style)
        ops.sort(key=lambda o: o[1])
        rooms = set()
        if r.get("inside") is not None and not court:
            rooms = r["inside"].furnish(w, ops, [sheet.KIND[o[0]] for o in ops], zat, r.get("food", False), (a, b))
        ext = {0: r["turn0"] if si == 0 else None, 1: r["turn1"] if si == len(segs) - 1 else None}
        end = lambda k, d: (a - (ext[0] or 0) * d) if k == 0 else (b + (ext[1] or 0) * d)      # noqa: E731
        zc = ztop if court else ztop - COURSE_H
        zhd = None if court else zc
        # plinth: between the doors, following the ground down
        parts, cur = [], end(0, D_PLINTH)
        for c, s0, s1, *_ in ops:
            if sheet.KIND[c] in doorlike:
                parts.append((cur, s0, not parts, False))
                cur = s1
        parts.append((cur, end(1, D_PLINTH), not parts, True))
        for s0, s1, lo, hi in parts:
            w.plinth(s0, s1, zat, zpl, st, end(0, D_WALL) if lo else s0, end(1, D_WALL) if hi else s1)
            if not (lo and ext[0] is not None):
                w.plinth_end(s0, zat(s0) - SINK, zpl, st * .8, False)
            if not (hi and ext[1] is not None):
                w.plinth_end(s1, zat(s1) - SINK, zpl, st * .8, True)
        # plaster round the openings
        cur = end(0, D_WALL)
        for k, (cell, s0, s1, z0, z1, rise) in enumerate(ops):
            door = sheet.KIND[cell] in doorlike
            w.shaded(cur, s0, zpl, zc, D_WALL, pl, zhd)
            if z0 > zpl:
                w.shaded(s0, s1, zpl, z0, D_WALL, pl, zhd)
            w.shaded(s0, s1, z1, zc, D_WALL, pl, zhd)
            low = z0 if door else max(z0, zh)
            gate = sheet.KIND[cell] == "gate"
            hole(w, s0, s1, low, z1, rise, cell, pl, .62 if gate else 1, k in rooms)
            if k in rooms:                                                     # (a room to look into, instead of the picture)
                shop_rooms.front(w, s0, s1, low, z1, rise, r["inside"].frame(r, k), door, M_PLASTER, M_GLASS, arc(s0, s1, z1, rise))
            if door:                                                           # a threshold down into the ground
                w.face(s0, s1, zat(s0) - SINK, zat(s1) - SINK, z0, D_WALL, st * .85, M_STONE)
                w.flat(s0, s1, z0, z0, D_OPEN, D_WALL, st, M_STONE, True)
                if not gate and not court:
                    n_open["step"] = n_open.get("step", 0) + stairs(w, s0, s1, z0, zat, st)
            else:
                if z0 < zpl:                                                   # (a shop window down into the plinth)
                    w.flat(s0, s1, zpl, zpl, D_OPEN, D_WALL, st, M_STONE, True)
                _sill(w, s0, s1, max(z0, zpl), light, court)
            if gate and not court:
                surround(w, s0, s1, zat((s0 + s1) / 2) - .5, z1, rise, st if style.get("mat") != M_BRICK else light, .17, D_PORTAL,
                         M_STONE if style.get("mat") != M_BRICK else M_PLASTER)
            elif sheet.KIND[cell] == "door" and not court and style.get("portal") and portal(w, s0, s1, z0, z1, zc, light, ops, a, b):
                n_open["portal"] = n_open.get("portal", 0) + 1
            elif not court and (style["framed"] or shop):
                surround(w, s0, s1, max(z0, zpl), z1, rise, light)
            n_open[sheet.KIND[cell]] = n_open.get(sheet.KIND[cell], 0) + 1
            r.setdefault("opens", []).append((s0, s1))
            cur = s1
        w.shaded(cur, end(1, D_WALL), zpl, zc, D_WALL, pl, zhd)
        for k, s, right in ((0, a, False), (1, b, True)):
            if ext[k] is None:
                w.side(s, zpl, ztop, 0.0, D_WALL, pl * .9, M_PLASTER, right)
                if not court:
                    w.side(s, zc, ztop, D_WALL, D_COURSE, light * .9, M_PLASTER, right)
        if not court:                                                          # the string course
            s0, s1 = end(0, D_COURSE), end(1, D_COURSE)
            w.face(s0, s1, zc, zc, ztop, D_COURSE, light, M_PLASTER)
            w.flat(s0, s1, ztop, ztop, 0.0, D_COURSE, light * .9, M_PLASTER, True)
            w.flat(s0, s1, zc, zc, D_WALL, D_COURSE, light * .55, M_PLASTER, False)
        tops.append((a, b, ztop))
    return n_open, tops


def stairs(w, s0, s1, z0, zat, col):
    """The stone steps up to a door whose foot lies over the sidewalk; returns how many."""
    zs = min(zat(s0), zat(s1)) + KERB
    n = int(math.ceil((z0 - zs - .08) / STAIR[0] - .2))
    a, b = s0 - .16, s1 + .16
    for i in range(n):                                                         # from the lowest up
        z, d = z0 - (n - 1 - i) * STAIR[0], D_WALL + (n - i) * STAIR[1] + .06
        inner = d - STAIR[1] if i < n - 1 else D_WALL
        w.face(a, b, min(zat(a), zat(b)) - .3 if i == 0 else z - STAIR[0], min(zat(a), zat(b)) - .3 if i == 0 else z - STAIR[0],
               z, d, col * .92, M_STONE, far=False)
        w.flat(a, b, z, z, inner, d, col * 1.06, M_STONE, True)
        for s, right in ((a, False), (b, True)):
            w.side(s, min(zat(a), zat(b)) - .3, z, inner, d, col * .85, M_STONE, right)
    return n


def portal(w, s0, s1, z0, z1, zc, col, ops, a, b):
    """Two half-round columns and a beam round a door; False where there is no room for them."""
    x0, x1, rad = s0 - .24, s1 + .24, .13
    top = min(z1 + .46, zc - .02)
    if top - z1 < .24 or x0 - .22 < a + .1 or x1 + .22 > b - .1:
        return False
    if any(o[1] < x1 + .3 and o[2] > x0 - .3 and not (o[1] == s0 and o[2] == s1) for o in ops):
        return False
    foot = z0 - STAIR[0]
    for x in (x0, x1):
        w.box(x - .18, x + .18, foot - .6, foot + .32, D_WALL, D_WALL + .20, col * .9, M_STONE, bottom=False)      # (over the plinth)
        w.column(x, foot + .32, z1 - .06, rad, D_WALL, col, M_PLASTER)
        w.box(x - .17, x + .17, z1 - .06, z1 + .06, D_WALL, D_WALL + .18, col, M_PLASTER)
    w.box(x0 - .20, x1 + .20, z1 + .06, top - .08, D_WALL, D_WALL + .17, col, M_PLASTER)
    w.box(x0 - .27, x1 + .27, top - .08, top, D_WALL, D_WALL + .26, col, M_PLASTER)
    return True


def arc(s0, s1, z1, rise):
    """The head of an opening from left to right: [(s, z)], level or an arch of this rise."""
    if rise < .03:
        return [(s0, z1), (s1, z1)]
    h = (s1 - s0) / 2
    R = (h * h + rise * rise) / (2 * rise)
    a = math.atan2(h, R - rise)
    n = 10 if s1 - s0 > 1.6 else 6
    return [((s0 + s1) / 2 + R * math.sin(t), z1 - R + R * math.cos(t)) for t in np.linspace(-a, a, n + 1)]


def poly(w, pts, d, col, mat, uv=None, far=True):
    """A flat convex piece facing out; pts [(s, z)] counter-clockwise seen from outside."""
    ku, kv = SCALE[mat] if uv is None else (1, 1)
    w.m.quad([w.p(s, z, d) for s, z in pts], uv if uv is not None else [(s / ku, z / kv) for s, z in pts], col, mat, far)


def hole(w, s0, s1, z0, z1, rise, cell, col, dark=1.0, see=False):
    """An opening set back in the wall: its picture (see: only from afar), the wall's corners over its arch, its reveals."""
    u0, v0, u1, v1 = sheet.uv(cell)
    if w.r.get("court"):                              # (courtyards: only the picture, a finger's breadth deep)
        w.face(s0, s1, z0, z0, z1, D_WALL - .02, (1, 1, 1), M_OPEN, (u0, v0, u1, v1))
        return
    top = arc(s0, s1, z1, rise)
    if rise < .03:
        w.face(s0, s1, z0, z0, z1, D_OPEN, (1, 1, 1), M_OPEN, (u0, v0, u1, v1), far=FAR if see else True)
    else:
        simple = FAR if s1 - s0 < 1.6 or see else 0           # (a window's arch is not seen from afar)
        if simple:
            w.face(s0, s1, z0, z0, z1, D_OPEN, (1, 1, 1), M_OPEN, (u0, v0, u1, v1), far=FAR)
        pts = [(s0, z0), (s1, z0)] + top[::-1]
        if not see:
            poly(w, pts, D_OPEN, (1, 1, 1), M_OPEN,
                 [(u0 + (u1 - u0) * (s - s0) / (s1 - s0), v0 + (v1 - v0) * (z - z0) / (z1 - z0)) for s, z in pts], not simple)
        for (a, b) in zip(top[:-1], top[1:]):
            c = (s0, z1) if a[0] + b[0] < s0 + s1 - 1e-6 else (s1, z1)
            if max(abs(a[1] - z1), abs(b[1] - z1)) > 1e-4:
                poly(w, [c, a, b], D_WALL, col, M_PLASTER, far=not simple)
    zs = top[0][1]
    w.side(s0, z0, zs, D_OPEN, D_WALL, col * .78 * dark, M_PLASTER, True)
    w.side(s1, z0, zs, D_OPEN, D_WALL, col * .78 * dark, M_PLASTER, False)
    for a, b in zip(top[:-1], top[1:]):
        w.flat(a[0], b[0], a[1], b[1], D_OPEN, D_WALL, col * .6 * dark, M_PLASTER, False)


def surround(w, s0, s1, z0, z1, rise, col, f=.11, d=D_FRAME, mat=M_PLASTER, sides=True):
    """The raised band round an opening, following its arch; a deep one (a portal) has a key stone."""
    top = arc(s0, s1, z1, rise)
    if rise < .03:
        out = [(s0 - f, z1 + f), (s1 + f, z1 + f)]
    else:
        h = (s1 - s0) / 2
        R = (h * h + rise * rise) / (2 * rise)
        c, zc = (s0 + s1) / 2, z1 - R
        out = [(c + (s - c) * (1 + f / R), zc + (z - zc) * (1 + f / R)) for s, z in top]
        out[0], out[-1] = (s0 - f, out[0][1]), (s1 + f, out[-1][1])
    deep = d > D_FRAME + .01
    poly(w, [(s0 - f, z0), (s0, z0), top[0], out[0]], d, col, mat, far=deep)
    poly(w, [(s1, z0), (s1 + f, z0), out[-1], top[-1]], d, col, mat, far=deep)
    for a, b, p, q in zip(top[:-1], top[1:], out[:-1], out[1:]):
        poly(w, [a, b, q, p], d, col, mat, far=deep)
        w.flat(p[0], q[0], p[1], q[1], D_WALL, d, col, mat, True)
        if sides:
            w.flat(a[0], b[0], a[1], b[1], D_WALL, d, col * (.42 if deep else .55), mat, False)
    if sides:
        w.side(s0 - f, z0, out[0][1], D_WALL, d, col * .85, mat, False)
        w.side(s1 + f, z0, out[-1][1], D_WALL, d, col * .85, mat, True)
        if deep:
            w.side(s0, z0, top[0][1], D_WALL, d, col * .55, mat, True)
            w.side(s1, z0, top[-1][1], D_WALL, d, col * .55, mat, False)
    if deep and rise >= .03:
        c, k = (s0 + s1) / 2, d + .04
        poly(w, [(c - .10, z1 - .03), (c + .10, z1 - .03), (c + .15, z1 + f + .05), (c - .15, z1 + f + .05)], k, col, mat)
        w.side(c - .13, z1 - .03, z1 + f + .05, D_WALL, k, col * .8, mat, False)
        w.side(c + .13, z1 - .03, z1 + f + .05, D_WALL, k, col * .8, mat, True)
        w.flat(c - .10, c + .10, z1 - .03, z1 - .03, D_WALL, k, col * .45, mat, False)
        w.flat(c - .15, c + .15, z1 + f + .05, z1 + f + .05, D_WALL, k, col, mat, True)


def _sill(w, s0, s1, z, col, plain=False):
    if plain:
        return
    a, b, h = s0 - .06, s1 + .06, .07
    w.face(a, b, z - h, z - h, z, D_COURSE, col, M_PLASTER, far=False)
    w.flat(a, b, z, z, D_OPEN, D_COURSE, col, M_PLASTER, True)
    w.flat(a, b, z - h, z - h, D_WALL, D_COURSE, col * .55, M_PLASTER, False)
    w.side(a, z - h, z, D_WALL, D_COURSE, col * .85, M_PLASTER, False)
    w.side(b, z - h, z, D_WALL, D_COURSE, col * .85, M_PLASTER, True)


# --- installing ------------------------------------------------------------------------------------------------------
def _write(path, data):
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)


def _json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _dump(path, d):
    _write(path, json.dumps(d, indent=2, ensure_ascii=False).encode("utf-8"))


def backup_dir():
    return os.path.join(REPO, "_backup_before_claude_fixes", "round_facades")


def set_installed(entries, mats):
    lod2 = lod2_dir()
    man_p, mat_p = os.path.join(lod2, "landmarks_manifest.json"), os.path.join(lod2, "main.materials.json")
    bk = backup_dir()
    os.makedirs(bk, exist_ok=True)
    for p in (man_p, mat_p):
        if not os.path.exists(os.path.join(bk, os.path.basename(p))):
            shutil.copy2(p, bk)
    man, mt = _json(man_p), _json(mat_p)
    man["landmarks"] = [e for e in man["landmarks"] if not str(e.get("id", "")).startswith(ID_PREFIX)] + entries
    for n in MATS:
        mt.pop(n, None)
    mt.update(mats)
    _dump(mat_p, mt)
    _dump(man_p, man)


def check(log=print):
    """Every listed shape decodes with its materials, and every map of ours is there."""
    import cdae
    lod2 = lod2_dir()
    man, mt = _json(os.path.join(lod2, "landmarks_manifest.json")), _json(os.path.join(lod2, "main.materials.json"))
    es = [e for e in man["landmarks"] if str(e.get("id", "")).startswith(ID_PREFIX)]
    bad = [] if es else ["no ground-floor shape is listed"]
    for e in es:
        try:
            names = [m["name"] for m in cdae.read(os.path.join(lod2, e["file"]))["materials"]]
            bad += [f"{e['id']}: no material {n}" for n in names if n not in mt]
        except (OSError, ValueError) as x:
            bad.append(f"{e['id']}: {x}")
    for n in MATS:
        for v in (mt.get(n) or {"Stages": [{}]})["Stages"][0].values():
            if isinstance(v, str) and v.startswith(VFS) and not os.path.isfile(lod2 + v[len(VFS):]):
                bad.append(f"{n}: missing {v}")
    log(f"[ground floor] {len(es)} shapes listed; " + ("all fine" if not bad else "; ".join(bad)))
    return not bad


def main():
    import vilnius_facades
    vilnius_facades.main()


if __name__ == "__main__":
    main()
