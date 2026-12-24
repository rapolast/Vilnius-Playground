"""Hand-built Vilnius landmark models placed beside the baked city (Rapolas, 2026-12-10: Baltasis tiltas).

vilnius_landmarks.py re-textures buildings that are already in the baked chunks. A bridge is not in them (Pastatai_3D
has buildings only) and the map's own footbridge deck is a plain road strip, so this script builds new, clean low-poly
geometry from measured facts (map line, Lithuanian DTM heights, reference photos; no photomesh triangles):

  baltasis_tiltas  white steel box girders, asphalt deck with bike-lane lines, kerbs, white railings, tapered concrete
                   piers, south abutment, north ramp on its embankment, park stairs, lamp posts, the two round
                   pavilions (cafe / food hall) with glass floors, flared white roofs, masts and stay cables,
                   and the stainless "Spindulys-Ietis" needle.

Output (in the game's unpacked mod, LOD2_OUT = ...\\art\\shapes\\vilnius_lod2):
  landmarks\\<id>.cdae                  binary shape (server/cdae.py: drawn mesh + "Colmesh" collision meshes)
  landmarks\\vilnius_landmark_models.materials.json
  landmarks\\white.png                  1x1 base map (the colours are the materials' baseColorFactor)
  landmarks_manifest.json              what vilniuslod2.lua places: file, box (grid m), collide
The shapes use the chunks' frame: grid metres from vilnius_classifier's origin, absolute heights (as the baked chunks),
so vilniuslod2.lua places them exactly like a chunk.

Why .cdae and not the .glb the landmark template names: the game loads glTF only with the -assimp launch flag
(docs/ARCHITECTURE.md), and a TSStatic only collides with "Col*" objects of a collision detail, which cdae.encode writes.

    python scripts\\vilnius_landmark_models.py                 build + install all
    python scripts\\vilnius_landmark_models.py --check         build in memory, run the checks, write nothing
    python scripts\\vilnius_landmark_models.py --out <dir> --obj   also write <id>.obj (QA renders)
"""
import argparse
import json
import math
import os
import struct
import sys
import zlib

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(SCRIPT_DIR)
for p in (SCRIPT_DIR, os.path.join(REPO, "server")):
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    import vilnius_classifier as vc  # noqa: E402
    ORIGIN_LAT, ORIGIN_LON = vc.ORIGIN_LAT, vc.ORIGIN_LON
except Exception:  # pragma: no cover
    ORIGIN_LAT, ORIGIN_LON = 54.687157, 25.279652

R_EARTH = 6378137.0
VERSION = 1
TRI_BUDGET = 8192           # drawn triangles per shape (the template's ProceduralMesh chunk budget)


def grid_xy(lat, lon):
    """Grid metres of (lat, lon): the inverse of vilniuslod2.lua localToLatLon."""
    x = math.radians(lon - ORIGIN_LON) * R_EARTH * math.cos(math.radians(ORIGIN_LAT))
    y = math.radians(lat - ORIGIN_LAT) * R_EARTH
    return x, y


# ---------------------------------------------------------------- materials (sRGB colours, PBR factors)
MATERIALS = {
    #  name                 sRGB              rough  metal
    "bt_white_steel":     ((0.92, 0.92, 0.89), 0.42, 0.10),   # girders, fascia, masts (albedo ~0.82)
    "bt_white_rail":      ((0.94, 0.94, 0.92), 0.38, 0.25),
    "bt_deck":            ((0.47, 0.47, 0.48), 0.88, 0.0),    # weathered asphalt (lin. lum ~0.19)
    "bt_line":            ((0.93, 0.93, 0.90), 0.65, 0.0),
    "bt_concrete":        ((0.70, 0.69, 0.66), 0.82, 0.0),    # piers, abutments, stairs
    "bt_paving":          ((0.66, 0.65, 0.62), 0.80, 0.0),
    "bt_glass":           ((0.30, 0.38, 0.42), 0.07, 0.20),
    "bt_frame":           ((0.85, 0.86, 0.86), 0.40, 0.75),   # mullions, aluminium
    "bt_roof":            ((0.95, 0.95, 0.93), 0.45, 0.05),
    "bt_awning":          ((0.97, 0.97, 0.95), 0.70, 0.0),
    "bt_cable":           ((0.62, 0.64, 0.66), 0.35, 0.80),
    "bt_stainless":       ((0.80, 0.82, 0.84), 0.20, 0.93),   # Spindulys-Ietis
    "bt_lamp":            ((0.55, 0.56, 0.58), 0.40, 0.60),
}
MAT_NAMES = list(MATERIALS)


def lin(c):
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


MATERIAL_EXTRA = {}          # name -> {"root": {...}, "stage": {...}, "map": file}  (cup: alpha-tested mesh, translucent vault, emissive)
TEXTURES = {}                # file name -> writer(path) for textures beside white.png


def material_json(base_vfs):
    out = {}
    for name, (rgb, rough, metal) in MATERIALS.items():
        out[name] = {
            "name": name, "mapTo": name, "class": "Material", "persistentId": "vilnius-lm-" + name, "version": 1.5,
            "Stages": [{"baseColorMap": base_vfs + "/landmarks/white.dds", "baseColorFactor": [*rgb, 1.0],
                        "roughnessFactor": rough, "metallicFactor": metal, "useAnisotropic": True}, {}, {}, {}],
            "translucentBlendOp": "None",
        }
        ex = MATERIAL_EXTRA.get(name)
        if ex:
            out[name].update(ex.get("root", {}))
            st = out[name]["Stages"][0]
            st.update(ex.get("stage", {}))
            if ex.get("map"):
                st["baseColorMap"] = base_vfs + "/landmarks/" + ex["map"]
    if "cup_cream" in out:                                 # the CUP shapes wear the game's own textures
        import vilnius_cup_textures as cuptex
        out.update(cuptex.materials([n for n in out if n.startswith("cup_")], out))
    return out


# ---------------------------------------------------------------- mesh builder
class Mesh:
    def __init__(self):
        self.P, self.T, self.M, self.UV = [], [], [], []

    def ntris(self):
        return sum(len(t) for t in self.T)

    def _add(self, pts, tris, mat, uv=None):
        P = np.asarray(pts, np.float64).reshape(-1, 3)
        base = sum(len(p) for p in self.P)
        self.P.append(P)
        self.T.append(np.asarray(tris, np.int64).reshape(-1, 3) + base)
        self.M.append(np.full(len(tris), MAT_NAMES.index(mat) if mat in MAT_NAMES else 0, np.int64))
        self.UV.append(_planar_uv(P) if uv is None else np.asarray(uv, np.float64))

    def poly(self, pts, mat, out=None):
        """A planar convex polygon (fan), turned so its normal points along out (a vector) when given."""
        pts = np.asarray(pts, np.float64)
        if out is not None:
            n = np.cross(pts[1] - pts[0], pts[2] - pts[0])
            if np.dot(n, out) < 0:
                pts = pts[::-1]
        k = len(pts)
        self._add(pts, [(0, i, i + 1) for i in range(1, k - 1)], mat)

    def quad(self, a, b, c, d, mat, out=None):
        self.poly([a, b, c, d], mat, out)

    def box(self, corners_bottom, z0, z1, mat, top=True, bottom=False):
        """A prism over a convex polygon (k,2) from z0 to z1 (scalars or per-corner arrays)."""
        c = np.asarray(corners_bottom, np.float64)
        k = len(c)
        z0 = np.broadcast_to(np.asarray(z0, np.float64), (k,))
        z1 = np.broadcast_to(np.asarray(z1, np.float64), (k,))
        cen = c.mean(0)
        for i in range(k):
            j = (i + 1) % k
            mid = 0.5 * (c[i] + c[j]) - cen
            self.quad([*c[i], z0[i]], [*c[j], z0[j]], [*c[j], z1[j]], [*c[i], z1[i]], mat, out=[mid[0], mid[1], 0])
        if top:
            self.poly([[*c[i], z1[i]] for i in range(k)], mat, out=[0, 0, 1])
        if bottom:
            self.poly([[*c[i], z0[i]] for i in range(k)], mat, out=[0, 0, -1])

    def tube(self, a, b, r0, r1, mat, n=6, caps=False):
        """A tapered n-sided tube from point a to point b, shared vertices round it (smooth shading)."""
        a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
        ax = b - a
        L = np.linalg.norm(ax)
        ax = ax / L
        h = np.array([0, 0, 1.0]) if abs(ax[2]) < 0.9 else np.array([1.0, 0, 0])
        e1 = np.cross(ax, h)
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(ax, e1)
        ang = np.arange(n) * 2 * math.pi / n
        ring = np.cos(ang)[:, None] * e1 + np.sin(ang)[:, None] * e2
        P = np.vstack([a + r0 * ring, b + max(r1, 1e-4) * ring])
        T = []
        for i in range(n):
            j = (i + 1) % n
            T += [(i, j, n + j), (i, n + j, n + i)]
        uv = np.c_[np.r_[ang, ang] * max(r0, r1), np.r_[np.zeros(n), np.full(n, L)]]
        self._add(P, T, mat, uv)
        if caps:
            self.poly(a + r0 * ring, mat, out=-ax)
            if r1 > 1e-3:
                self.poly(b + r1 * ring, mat, out=ax)

    def wall_arc(self, cx, cy, r, a0, a1, z0, z1, mat, n, inward=False):
        """A curved wall (part of a cylinder) from angle a0 to a1 (rad), shared vertices (smooth)."""
        ang = np.linspace(a0, a1, n + 1)
        z0 = np.broadcast_to(np.asarray(z0, np.float64), (n + 1,))
        z1 = np.broadcast_to(np.asarray(z1, np.float64), (n + 1,))
        x, y = cx + r * np.cos(ang), cy + r * np.sin(ang)
        P = np.vstack([np.c_[x, y, z0], np.c_[x, y, z1]])
        m = n + 1
        T = []
        for i in range(n):
            t1, t2 = (i, i + 1, m + i + 1), (i, m + i + 1, m + i)
            if a1 < a0:
                t1, t2 = t1[::-1], t2[::-1]
            if inward:
                t1, t2 = t1[::-1], t2[::-1]
            T += [t1, t2]
        uv = np.c_[np.r_[ang, ang] * r, np.r_[z0, z1]]
        self._add(P, T, mat, uv)

    def ring_arc(self, cx, cy, r0, z0, r1, z1, a0, a1, mat, n, up=True):
        """A conical / flat ring strip between radius r0 at z0 and r1 at z1 (roof rims, awnings, slabs)."""
        ang = np.linspace(a0, a1, n + 1)
        P = np.vstack([np.c_[cx + r0 * np.cos(ang), cy + r0 * np.sin(ang), np.full(n + 1, z0)],
                       np.c_[cx + r1 * np.cos(ang), cy + r1 * np.sin(ang), np.full(n + 1, z1)]])
        m = n + 1
        T = []
        for i in range(n):
            T += [(i, i + 1, m + i + 1), (i, m + i + 1, m + i)]
        T = np.asarray(T)
        # orient: normal z sign as wanted
        p = P[T[0]]
        nz = np.cross(p[1] - p[0], p[2] - p[0])[2]
        if (nz > 0) != up:
            T = T[:, ::-1]
        self._add(P, T, mat)

    def sector(self, cx, cy, r, z, a0, a1, mat, n, up=True):
        """A flat disc sector at height z (fan from the centre)."""
        ang = np.linspace(a0, a1, n + 1)
        P = np.vstack([[cx, cy, z], np.c_[cx + r * np.cos(ang), cy + r * np.sin(ang), np.full(n + 1, z)]])
        T = np.asarray([(0, i + 1, i + 2) for i in range(n)])
        nz = np.cross(P[T[0][1]] - P[0], P[T[0][2]] - P[0])[2]
        if (nz > 0) != up:
            T = T[:, ::-1]
        self._add(P, T, mat)

    def arrays(self):
        if not self.P:
            return np.zeros((0, 3)), np.zeros((0, 3), np.int64), np.zeros(0, np.int64), np.zeros((0, 2))
        return np.vstack(self.P), np.vstack(self.T), np.concatenate(self.M), np.vstack(self.UV)


def _planar_uv(P):
    """Metre UVs by the polygon's dominant axis (walls: along + height, floors: x / y)."""
    if len(P) < 3:
        return np.zeros((len(P), 2))
    n = np.cross(P[1] - P[0], P[2] - P[0])
    a = np.argmax(np.abs(n))
    if a == 2:
        return P[:, :2].copy()
    h = np.array([-n[1], n[0], 0.0])
    h /= (np.linalg.norm(h) or 1.0)
    return np.c_[P @ h, P[:, 2]]


# ---------------------------------------------------------------- Baltasis tiltas
# Map line (Overture path "Baltasis tiltas", from OpenStreetMap): south end by A. Gostauto g., north end on the Upes g.
# kerb; is_bridge over 0 .. 95 % of it.
BT_A = (54.6924070, 25.2719720)     # south end (ENU -70.0, -72.2 from 54.69306, 25.27306)
BT_B = (54.6940286, 25.2746267)     # the map line's north end: the MIDDLE of Upes g. (the deck stops at end_s)
BT = dict(
    deck_half=2.88,                 # walking surface half width (6.1 m over the fascia; railings on the edges)
    fascia_half=3.05,
    rail_t=2.98,                    # railing line: on the deck's very edge (Rapolas, 2026-12-10, photo)
    girder_depth=1.6,              # deck top to girder bottom
    # deck top height (m, the chunks' / DTM heights) along the line: at grade at Gostauto (DTM 95.4), level over the
    # river (water 86.4: 11.0 m to the deck top) and the park (DTM ~93.1: the pavilions' ground floor under it),
    # down the north ramp's embankment (DTM 97.3 at 200 m) to the edge of Upes g. (its asphalt starts at 243.3 to 243.7 m,
    # 96.4; the deck used to run on to its centre line, 2026-12-23)
    profile=[(0.0, 95.40), (6.0, 95.55), (48.0, 97.80), (200.0, 97.80), (214.0, 97.70), (243.2, 96.46)],
    end_s=243.2,
    piers=[97.0, 160.0, 180.0],     # no pier in the river (one ~90 m span, Rapolas's photo): north bank, park
    abut_s=(0.0, 6.0),
    ramp_from=188.0,                # solid embankment ramp (white side walls) from here to the end
    water_z=86.4,
    # pavilions (Pastatai_3D's own blocks of them, hidden by hide_in_chunks: centre s 136, flat side on the girder,
    # terrace slab out to ~18.7 m at 97.8, roof 101-102.7, masts at t +-9.3 to 110.4)
    pav_s=136.0, pav_r_ground=15.0, pav_r_slab=18.2, pav_r_upper=11.8, pav_r_roof=13.8,
    pav_ground_z=92.95, pav_mast_t=9.3, pav_mast_top=110.4,
    spear_s=72.0, spear_t=-0.9, spear_h=20.0, spear_lean_deg=17.0,
    lamps_every=24.0,
    stairs_s=(102.0, 121.0),        # park stairs both sides, from the deck down towards the river
)


class Frame:
    """(s along the line from the south end, t to its left, z) -> grid metres."""

    def __init__(self, a, b):
        ax, ay = grid_xy(*a)
        bx, by = grid_xy(*b)
        self.o = np.array([ax, ay])
        d = np.array([bx - ax, by - ay])
        self.length = float(np.linalg.norm(d))
        self.u = d / self.length
        self.n = np.array([-self.u[1], self.u[0]])

    def xy(self, s, t):
        return self.o + np.multiply.outer(np.asarray(s, np.float64), self.u) \
            + np.multiply.outer(np.asarray(t, np.float64), self.n)

    def p(self, s, t, z):
        x, y = self.xy(s, t)
        return [float(x), float(y), float(z)]

    def st(self, xy):
        d = np.asarray(xy, np.float64) - self.o
        return d @ self.u, d @ self.n


def deck_z(s):
    pr = np.asarray(BT["profile"])
    return np.interp(s, pr[:, 0], pr[:, 1])


def ground_fn():
    """DTM height at grid (x, y): data/lithuania/terrarium z16 tiles (the PC's local DTM), None without them."""
    try:
        import vilnius_paths as vp
        d = os.path.join(vp.DATA_LT, "terrarium")
    except Exception:
        d = os.path.join(os.path.dirname(REPO), "data", "lithuania", "terrarium")
    if not os.path.isdir(d):
        return None
    from PIL import Image
    cache = {}

    def g(x, y):
        lat = ORIGIN_LAT + math.degrees(y / R_EARTH)
        lon = ORIGIN_LON + math.degrees(x / (R_EARTH * math.cos(math.radians(ORIGIN_LAT))))
        n = 2 ** 16
        xt = (lon + 180) / 360 * n
        yt = (1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n
        ix, iy = int(xt), int(yt)
        if (ix, iy) not in cache:
            p = os.path.join(d, "16", str(ix), f"{iy}.webp")
            cache[(ix, iy)] = np.asarray(Image.open(p).convert("RGB"), np.float64) if os.path.isfile(p) else None
        a = cache[(ix, iy)]
        if a is None:
            return float("nan")
        h, w = a.shape[:2]
        r, gg, b = a[min(h - 1, int((yt - iy) * h)), min(w - 1, int((xt - ix) * w))]
        return r * 256 + gg + b / 256 - 32768
    return g


def build_baltasis(ground=None):
    F = Frame(BT_A, BT_B)
    L = min(F.length, BT["end_s"])
    vis, col = Mesh(), Mesh()
    dh, fh, gd = BT["deck_half"], BT["fascia_half"], BT["girder_depth"]
    step = 4.0
    S = np.unique(np.r_[np.arange(0.0, L, step), L, [p[0] for p in BT["profile"] if p[0] < L]])
    Z = deck_z(S)

    def gz(s, t=0.0):
        if ground is None:
            return np.nan
        x, y = F.xy(s, t)
        return ground(float(x), float(y))

    # deck surface, kerbs, fascia, girders, soffit (per s segment: straight quads, smooth as the profile is)
    for i in range(len(S) - 1):
        s0, s1, z0, z1 = S[i], S[i + 1], Z[i], Z[i + 1]
        vis.quad(F.p(s0, -dh, z0), F.p(s1, -dh, z1), F.p(s1, dh, z1), F.p(s0, dh, z0), "bt_deck", out=[0, 0, 1])
        col.quad(F.p(s0, -dh, z0), F.p(s1, -dh, z1), F.p(s1, dh, z1), F.p(s0, dh, z0), "bt_deck", out=[0, 0, 1])
        for sg in (-1, 1):
            o = [*(sg * F.n), 0]
            # kerb 0.15 high, 0.30 wide (white steel edge beam top)
            a0, a1 = sg * dh, sg * fh
            vis.quad(F.p(s0, a0, z0), F.p(s1, a0, z1), F.p(s1, a0, z1 + 0.15), F.p(s0, a0, z0 + 0.15), "bt_white_steel",
                     out=[*(-sg * F.n), 0])
            vis.quad(F.p(s0, a0, z0 + 0.15), F.p(s1, a0, z1 + 0.15), F.p(s1, a1, z1 + 0.15), F.p(s0, a1, z0 + 0.15),
                     "bt_white_steel", out=[0, 0, 1])
            # fascia / box girder outer face down to the girder bottom (the ramp: down into the embankment)
            if s0 >= BT["ramp_from"]:
                gb0 = min(gz(s0, sg * fh), z0 - 0.3) - 0.5
                gb1 = min(gz(s1, sg * fh), z1 - 0.3) - 0.5
                gb0 = z0 - 3.0 if not np.isfinite(gb0) else gb0
                gb1 = z1 - 3.0 if not np.isfinite(gb1) else gb1
                mat = "bt_white_steel"
            else:
                gb0, gb1, mat = z0 - gd, z1 - gd, "bt_white_steel"
            vis.quad(F.p(s0, a1, gb0), F.p(s1, a1, gb1), F.p(s1, a1, z1 + 0.15), F.p(s0, a1, z0 + 0.15), mat, out=o)
            col.quad(F.p(s0, a1, gb0), F.p(s1, a1, gb1), F.p(s1, a1, z1 + 1.25), F.p(s0, a1, z0 + 1.25), mat, out=o)
            # railing barrier plane (collision only, inner face of the railing)
            tb = sg * (BT["rail_t"] - 0.06)
            col.quad(F.p(s0, tb, z0), F.p(s1, tb, z1), F.p(s1, tb, z1 + 1.2),
                     F.p(s0, tb, z0 + 1.2), "bt_white_rail", out=[*(-sg * F.n), 0])
        if s0 < BT["ramp_from"]:
            # soffit (underside) and the girders' inner chamfer: a closed white box seen from below
            vis.quad(F.p(s0, -fh + 0.4, z0 - gd), F.p(s1, -fh + 0.4, z1 - gd), F.p(s1, fh - 0.4, z1 - gd),
                     F.p(s0, fh - 0.4, z0 - gd), "bt_white_steel", out=[0, 0, -1])
            for sg in (-1, 1):
                vis.quad(F.p(s0, sg * fh, z0 - gd), F.p(s1, sg * fh, z1 - gd), F.p(s1, sg * (fh - 0.4), z1 - gd),
                         F.p(s0, sg * (fh - 0.4), z0 - gd), "bt_white_steel", out=[0, 0, -1])
    # bike-lane lines: solid centre line, dashed edge-of-lane lines 0.5 m in from the kerbs
    for i in range(len(S) - 1):
        s0, s1 = S[i], S[i + 1]
        for t, dash in ((0.0, False),):
            a, b = s0, s1
            z0, z1 = deck_z(a) + 0.012, deck_z(b) + 0.012
            vis.quad(F.p(a, t - 0.06, z0), F.p(b, t - 0.06, z1), F.p(b, t + 0.06, z1), F.p(a, t + 0.06, z0), "bt_line",
                     out=[0, 0, 1])
    # the apron: the deck's end dips under the street's asphalt, so no gap and no step is left between the two
    ze = deck_z(L)
    for m in (vis, col):
        m.quad(F.p(L, -dh, ze), F.p(L + 1.6, -dh, ze - 0.16), F.p(L + 1.6, dh, ze - 0.16), F.p(L, dh, ze), "bt_deck",
               out=[0, 0, 1])
    # end caps of the deck box (south abutment face, north end)
    s0 = 0.0
    z0 = deck_z(s0)
    vis.quad(F.p(s0, -fh, z0 - 1.0), F.p(s0, fh, z0 - 1.0), F.p(s0, fh, z0 + 0.15), F.p(s0, -fh, z0 + 0.15),
             "bt_concrete", out=[*(-F.u), 0])
    # south abutment: concrete block under the first 6 m down into the bank
    a0, a1 = BT["abut_s"]
    base = np.nanmin([gz(a0), gz(a1), deck_z(a0) - 1.0]) - 1.0
    poly = F.xy([a0, a1, a1, a0], [-fh - 0.3, -fh - 0.3, fh + 0.3, fh + 0.3])
    vis.box(poly, base, [deck_z(a0) - 0.02, deck_z(a1) - gd, deck_z(a1) - gd, deck_z(a0) - 0.02], "bt_concrete",
            top=False)
    col.box(poly, base, [deck_z(a0) - 0.02, deck_z(a1) - gd, deck_z(a1) - gd, deck_z(a0) - 0.02], "bt_concrete",
            top=False)

    # piers: tapered concrete walls (narrow along the line), base in the river bed / park ground
    for sp in BT["piers"]:
        zt = deck_z(sp) - gd
        g = gz(sp)
        zb = (BT["water_z"] - 1.5) if (not np.isfinite(g) or g < BT["water_z"] + 0.5) else g - 0.6
        bot = F.xy([sp - 0.8, sp + 0.8, sp + 0.8, sp - 0.8], [-1.4, -1.4, 1.4, 1.4])
        top = F.xy([sp - 0.55, sp + 0.55, sp + 0.55, sp - 0.55], [-2.4, -2.4, 2.4, 2.4])
        for i in range(4):
            j = (i + 1) % 4
            c = 0.5 * (bot[i] + bot[j]) - F.xy(sp, 0.0)
            vis.quad([*bot[i], zb], [*bot[j], zb], [*top[j], zt], [*top[i], zt], "bt_concrete", out=[*c, 0])
        col.box(F.xy([sp - 0.7, sp + 0.7, sp + 0.7, sp - 0.7], [-2.0, -2.0, 2.0, 2.0]), zb, zt, "bt_concrete")
        # pier cap (white bearing plinth)
        vis.box(F.xy([sp - 0.6, sp + 0.6, sp + 0.6, sp - 0.6], [-2.6, -2.6, 2.6, 2.6]), zt - 0.35, zt, "bt_white_steel")

    # railings: posts every 2 m, top rail, mid rails (white), along both sides
    rail_h = 1.15
    for sg in (-1, 1):
        t = sg * BT["rail_t"]
        for s in np.arange(1.0, L - 0.5, 3.0):
            z = deck_z(s) + 0.15
            vis.tube([*F.xy(s, t), z], [*F.xy(s, t), z + rail_h], 0.04, 0.04, "bt_white_rail", n=3)
        for s in np.arange(3.0, L - 1.0, 8.0):
            z = deck_z(s) + 0.15
            vis.box(F.xy([s - 0.14, s + 0.14, s + 0.14, s - 0.14], [t - 0.14, t - 0.14, t + 0.14, t + 0.14]), z,
                    z + rail_h + 0.12, "bt_white_rail")
        S8 = np.unique(np.r_[np.arange(0.0, L, 8.0), L, [p[0] for p in BT["profile"] if p[0] < L]])
        for h, r, nn in ((rail_h, 0.05, 4), (0.62, 0.025, 3)):
            for i in range(len(S8) - 1):
                s0, s1 = S8[i], S8[i + 1]
                vis.tube([*F.xy(s0, t), deck_z(s0) + 0.15 + h], [*F.xy(s1, t), deck_z(s1) + 0.15 + h], r, r,
                         "bt_white_rail", n=nn)
        # solid white lower parapet, flared outward (the photos' curved white side panels)
        for i in range(len(S8) - 1):
            s0, s1 = S8[i], S8[i + 1]
            z0, z1 = deck_z(s0) + 0.15, deck_z(s1) + 0.15
            vis.quad(F.p(s0, t, z0), F.p(s1, t, z1), F.p(s1, t + sg * 0.10, z1 + 0.55), F.p(s0, t + sg * 0.10, z0 + 0.55),
                     "bt_white_rail", out=[*(-sg * F.n), 0])
            vis.quad(F.p(s0, t + 0.02 * sg, z0), F.p(s1, t + 0.02 * sg, z1), F.p(s1, t + sg * 0.12, z1 + 0.55),
                     F.p(s0, t + sg * 0.12, z0 + 0.55), "bt_white_rail", out=[*(sg * F.n), 0])
        # the rounded white handrail cap leaning out (the "concave" railing: a slanted plate on top)
        for i in range(len(S) - 1):
            s0, s1 = S[i], S[i + 1]
            z0, z1 = deck_z(s0) + 0.15 + rail_h, deck_z(s1) + 0.15 + rail_h
            vis.quad(F.p(s0, t - sg * 0.04, z0), F.p(s1, t - sg * 0.04, z1), F.p(s1, t + sg * 0.22, z1 + 0.05),
                     F.p(s0, t + sg * 0.22, z0 + 0.05), "bt_white_rail", out=[0, 0, 1])

    # lamp posts (alternating sides), slim white poles with a lantern head; no collision
    for k, s in enumerate(np.arange(12.0, L - 6.0, BT["lamps_every"])):
        sg = 1 if k % 2 == 0 else -1
        t = sg * (fh + 0.15)
        z = deck_z(s) + 0.15
        vis.tube([*F.xy(s, t), z], [*F.xy(s, t), z + 5.2], 0.08, 0.05, "bt_white_steel", n=6)
        hx = F.xy(s, t - sg * 0.6)
        vis.tube([*F.xy(s, t), z + 5.15], [*hx, z + 5.25], 0.04, 0.04, "bt_white_steel", n=4)
        vis.box(F.xy([s - 0.25, s + 0.25, s + 0.25, s - 0.25],
                     [t - sg * 0.35, t - sg * 0.35, t - sg * 0.85, t - sg * 0.85]), z + 5.1, z + 5.3, "bt_lamp",
                bottom=True)

    # park stairs: both sides, along the deck, from the deck edge down towards the river
    st0, st1 = BT["stairs_s"]
    for sg in (-1, 1):
        t0, t1 = sg * (fh + 0.1), sg * (fh + 2.9)
        ztop = deck_z(st1)
        zbot = gz(st0, sg * (fh + 1.5))
        zbot = 93.1 if not np.isfinite(zbot) else zbot
        n = int(round((ztop - zbot) / 0.165))
        run = (st1 - st0 - 1.6) / n
        for k in range(n):
            sa = st1 - 1.6 - (k + 1) * run      # (a 1.6 m landing at the top)
            zs = ztop - (k + 1) * (ztop - zbot) / n
            vis.box(F.xy([sa, sa + run, sa + run, sa], [t0, t0, t1, t1]), zs - 0.35, zs, "bt_concrete")
        vis.box(F.xy([st1 - 1.6, st1, st1, st1 - 1.6], [t0, t0, t1, t1]), ztop - 0.5, ztop, "bt_concrete")
        # side wall (white) + collision: one smooth slope, side planes
        tw = sg * (fh + 3.0)
        vis.quad(F.p(st0, tw, zbot - 0.2), F.p(st1, tw, ztop - 0.6), F.p(st1, tw, ztop + 1.0), F.p(st0, tw, zbot + 1.0),
                 "bt_white_steel", out=[*(sg * F.n), 0])
        col.quad(F.p(st0, t0, zbot), F.p(st1 - 1.6, t0, ztop), F.p(st1 - 1.6, t1, ztop), F.p(st0, t1, zbot),
                 "bt_concrete", out=[0, 0, 1])
        col.quad(F.p(st1 - 1.6, t0, ztop), F.p(st1, t0, ztop), F.p(st1, t1, ztop), F.p(st1 - 1.6, t1, ztop),
                 "bt_concrete", out=[0, 0, 1])
        col.quad(F.p(st0, tw, zbot - 0.2), F.p(st1, tw, ztop - 0.6), F.p(st1, tw, ztop + 1.0), F.p(st0, tw, zbot + 1.0),
                 "bt_concrete", out=[*(sg * F.n), 0])

    # pavilions: two half-round two-storey pavilions, flat side on the girder
    ps = BT["pav_s"]
    zd = deck_z(ps)
    zg = BT["pav_ground_z"]
    pav_info = []
    heading = math.atan2(F.u[1], F.u[0])
    for sg in (-1, 1):
        cx, cy = F.xy(ps, sg * (fh + 0.05))
        # half disc opening away from the deck: angles centred on the outward normal
        mid = heading + sg * math.pi / 2
        a0, a1 = mid - math.pi / 2, mid + math.pi / 2
        n = 18
        rg, rs, ru, rr = BT["pav_r_ground"], BT["pav_r_slab"], BT["pav_r_upper"], BT["pav_r_roof"]
        # ground floor: glass wall, white columns, base slab, white awnings
        vis.wall_arc(cx, cy, rg, a0, a1, zg, zd - 0.45, "bt_glass", n)
        for k in range(n + 1):
            a = a0 + (a1 - a0) * k / n
            px, py = cx + (rg + 0.05) * math.cos(a), cy + (rg + 0.05) * math.sin(a)
            vis.tube([px, py, zg], [px, py, zd - 0.45], 0.09, 0.09, "bt_frame", n=4)
        vis.ring_arc(cx, cy, 0.0, zg + 0.02, rs + 1.5, zg + 0.02, a0, a1, "bt_paving", n)
        vis.ring_arc(cx, cy, rg + 0.1, zg + 3.05, rg + 2.6, zg + 2.55, a0, a1, "bt_awning", n, up=True)
        vis.ring_arc(cx, cy, rg + 0.1, zg + 3.04, rg + 2.6, zg + 2.54, a0, a1, "bt_awning", n, up=False)
        # terrace slab at deck level with white fascia band and railing
        vis.sector(cx, cy, rs, zd + 0.02, a0, a1, "bt_paving", n, up=True)
        vis.sector(cx, cy, rs, zd - 0.45, a0, a1, "bt_white_steel", n, up=False)
        vis.wall_arc(cx, cy, rs, a0, a1, zd - 0.45, zd + 0.02, "bt_white_steel", n)
        for k in range(0, 2 * n + 1):
            a = a0 + (a1 - a0) * k / (2 * n)
            px, py = cx + (rs - 0.15) * math.cos(a), cy + (rs - 0.15) * math.sin(a)
            vis.tube([px, py, zd], [px, py, zd + 1.1], 0.03, 0.03, "bt_white_rail", n=4)
        for h in (1.1, 0.55):
            vis.wall_arc(cx, cy, rs - 0.15, a0, a1, zd + h - 0.03, zd + h + 0.03, "bt_white_rail", n)
        # upper floor: glass with mullions, flat side glass facing the deck
        zr = zd + 3.4
        vis.wall_arc(cx, cy, ru, a0, a1, zd, zr, "bt_glass", n)
        for k in range(n + 1):
            a = a0 + (a1 - a0) * k / n
            px, py = cx + (ru + 0.04) * math.cos(a), cy + (ru + 0.04) * math.sin(a)
            vis.tube([px, py, zd], [px, py, zr], 0.05, 0.05, "bt_frame", n=4)
        e0 = [cx + ru * math.cos(a0), cy + ru * math.sin(a0)]
        e1 = [cx + ru * math.cos(a1), cy + ru * math.sin(a1)]
        vis.quad([*e0, zd], [*e1, zd], [*e1, zr], [*e0, zr], "bt_glass", out=[*(-sg * F.n), 0])
        # roof: soffit cone out to the rim, an outward-flared white fascia, a shallow cone up to the mast
        vis.ring_arc(cx, cy, ru, zr, rr, zr + 0.35, a0, a1, "bt_roof", n, up=False)
        vis.wall_arc(cx, cy, rr, a0, a1, zr + 0.35, zr + 1.05, "bt_roof", n)
        mx, my = F.xy(ps, sg * BT["pav_mast_t"])
        apex = zr + 2.2
        ang = np.linspace(a0, a1, n + 1)
        rim = np.c_[cx + rr * np.cos(ang), cy + rr * np.sin(ang), np.full(n + 1, zr + 1.05)]
        for k in range(n):
            vis.poly([[mx, my, apex], rim[k], rim[k + 1]], "bt_roof", out=[0, 0, 1])
        vis.poly([[mx, my, apex], rim[-1], rim[0]], "bt_roof", out=[0, 0, 1])
        vis.quad([*rim[0][:2], zr], [*rim[-1][:2], zr], [*rim[-1][:2], zr + 1.05], [*rim[0][:2], zr + 1.05], "bt_roof",
                 out=[*(-sg * F.n), 0])
        # mast through the roof, stays to the rim
        mtop = BT["pav_mast_top"]
        vis.tube([mx, my, apex - 0.5], [mx, my, mtop], 0.32, 0.26, "bt_white_steel", n=8, caps=True)
        vis.tube([mx, my, mtop - 1.6], [mx, my, mtop - 0.6], 0.40, 0.40, "bt_white_steel", n=8, caps=True)
        for a in np.linspace(a0 + 0.3, a1 - 0.3, 6):
            rx, ry = cx + (rr - 0.3) * math.cos(a), cy + (rr - 0.3) * math.sin(a)
            vis.tube([mx, my, mtop - 1.2], [rx, ry, zr + 1.15], 0.035, 0.035, "bt_cable", n=3)
        # collision: the pavilion as a 10-sided prism (ground floor to roof), the terrace as its floor
        ang = np.linspace(a0, a1, 10)
        ring = np.c_[cx + rg * np.cos(ang), cy + rg * np.sin(ang)]
        col.box(ring, zg, zd - 0.45, "bt_glass", top=False)
        ring_s = np.c_[cx + rs * np.cos(ang), cy + rs * np.sin(ang)]
        col.box(ring_s, zd - 0.45, zd + 0.02, "bt_paving")
        ring_u = np.c_[cx + ru * np.cos(ang), cy + ru * np.sin(ang)]
        col.box(ring_u, zd, zr + 1.2, "bt_glass")
        pav_info.append(dict(side=sg, centre=[float(cx), float(cy)], r_ground=rg, r_slab=rs, ground_z=zg, deck_z=float(zd)))

    # Spindulys-Ietis: the stainless needle pierces the bridge: from under the east girder, slanting up through the
    # deck near its east kerb (a stainless collar where it passes the deck), ~20 m above the deck
    sp = BT["spear_s"]
    lean = math.radians(BT["spear_lean_deg"])
    d = np.r_[(-0.92 * F.u + 0.39 * F.n) * math.sin(lean), math.cos(lean)]     # leans south, a little west
    d = d / np.linalg.norm(d)
    zdeck = deck_z(sp)
    hit = np.array([*F.xy(sp, BT["spear_t"]), zdeck])         # where it passes the walking surface
    # under the deck it ends in a free hanging point over the river, near the south bank (Rapolas's photos)
    below = 7.5
    base = hit - below * d
    tip = hit + BT["spear_h"] * d
    vis.tube(base, hit, 0.0, 0.42, "bt_stainless", n=8)                       # lower point, under the girder
    vis.tube(hit, tip, 0.42, 0.0, "bt_stainless", n=8)
    for zc in (zdeck + 0.02, zdeck - gd):                                       # collars at deck and soffit
        c0 = hit + (zc - zdeck) / d[2] * d
        vis.tube(c0 - 0.12 * d, c0 + 0.12 * d, 0.48, 0.48, "bt_stainless", n=8, caps=True)
    bx, by, bz = base
    # its foot on the deck collides (a box round it up to 3 m); the upper needle does not (the spec)
    col.box(np.array([[hit[0] - 0.45, hit[1] - 0.45], [hit[0] + 0.45, hit[1] - 0.45], [hit[0] + 0.45, hit[1] + 0.45],
                      [hit[0] - 0.45, hit[1] + 0.45]]), zdeck - 0.1, zdeck + 3.0, "bt_stainless")
    info = dict(frame=F, length=L, pavilions=pav_info, spear_base=[float(bx), float(by), float(bz)],
                spear_tip=tip.tolist())
    return vis, col, info


# ---------------------------------------------------------------- checks
def check_baltasis(vis, col, info, ground=None, roads=None):
    """Facts the build must meet: triangle budgets, white girders, every collider under the deck top, clearances.
    Returns (ok, lines)."""
    F = info["frame"]
    P, T, M, _uv = vis.arrays()
    Pc, Tc, _Mc, _ = col.arrays()
    lines, ok = [], True

    def need(c, msg):
        nonlocal ok
        ok = ok and bool(c)
        lines.append(("PASS " if c else "FAIL ") + msg)
    need(len(T) <= TRI_BUDGET, f"drawn triangles {len(T)} <= {TRI_BUDGET}")
    need(len(Tc) <= 2000, f"collision triangles {len(Tc)} <= 2000")
    for name, (rgb, _r, _m) in MATERIALS.items():
        lum = 0.2126 * lin(rgb[0]) + 0.7152 * lin(rgb[1]) + 0.0722 * lin(rgb[2])
        if name.startswith("bt_") and name not in ("bt_glass", "bt_net"):
            need(lum >= 0.18, f"{name} albedo luminance {lum:.2f} >= 0.18")
    w = MATERIALS["bt_white_steel"][0]
    wl = 0.2126 * lin(w[0]) + 0.7152 * lin(w[1]) + 0.0722 * lin(w[2])
    need(0.78 <= wl <= 0.86, f"white girder albedo {wl:.2f} in 0.78-0.86")
    # deck smoothness: grade change between 4 m samples
    s = np.arange(0, info["length"], 1.0)
    z = deck_z(s)
    g = np.diff(z)
    need(np.abs(np.diff(g)).max() < 0.06, f"deck grade break per m {np.abs(np.diff(g)).max():.3f} < 0.06 (no kinks)")
    need(np.abs(g).max() < 0.06, f"deck max grade {100 * np.abs(g).max():.1f} % < 6 %")
    # deck over the ground everywhere it is a bridge
    if ground is not None:
        clear = []
        for si in np.arange(8.0, BT["ramp_from"], 2.0):
            gg = ground(*F.xy(si, 0.0))
            if np.isfinite(gg):
                clear.append((si, deck_z(si) - BT["girder_depth"] - max(gg, BT["water_z"])))
        cmin = min(clear, key=lambda c: c[1])
        need(cmin[1] > 0.3, f"girder bottom clear of the ground/water (no girder in the bank), min {cmin[1]:.2f} m"
             f" at s={cmin[0]:.0f} m")
        river = [c for c in clear if ground(*F.xy(c[0], 0.0)) < BT["water_z"] + 0.3]
        if river:
            rz = min(deck_z(c[0]) - BT["girder_depth"] - BT["water_z"] for c in river)
            need(rz > 8.0, f"river clearance (water {BT['water_z']} m to girder bottom) {rz:.2f} m")
        for end in (0.0, info["length"]):
            gg = ground(*F.xy(end, 0.0))
            need(abs(deck_z(end) - gg) < 0.35, f"deck at grade at s={end:.0f} m: deck {deck_z(end):.2f} ground {gg:.2f}")
    # paths and roads under the deck: clearance at each crossing
    if roads is not None:
        for r in roads:
            xy = np.asarray(r["xy"])
            for i in range(len(xy) - 1):
                hit = _seg_cross(F, xy[i], xy[i + 1])
                if hit is None:
                    continue
                sh, pt = hit
                if sh < 2 or sh > info["length"] - 2:
                    lines.append(f"INFO {r['cls']} '{r['name']}' meets the bridge at its end (s={sh:.1f} m): at grade")
                    continue
                gg = ground(*pt) if ground is not None else float("nan")
                c = deck_z(sh) - BT["girder_depth"] - gg
                if sh >= BT["ramp_from"]:
                    up = deck_z(sh) - gg
                    need(up < 0.6, f"{r['cls']} '{r['name']}' meets the north ramp at s={sh:.1f} m at grade"
                         f" (deck {up:+.2f} m over the ground there)")
                else:
                    lim = 2.5 if r["cls"] in ("footway", "path", "cycleway", "steps", "pedestrian") else 4.2
                    need(c >= lim, f"{r['cls']} '{r['name']}' under the bridge at s={sh:.1f} m: clearance {c:.2f} m"
                         f" >= {lim}")
    # pavilions stand clear of the deck (no overlap with the walking surface)
    for pv in info["pavilions"]:
        sv, tv = F.st(pv["centre"])
        need(abs(tv) >= BT["deck_half"], f"pavilion side {pv['side']:+d} centre {abs(tv):.2f} m off the axis,"
             f" clear of the {BT['deck_half']:.2f} m half deck")
    return ok, lines


def _seg_cross(F, p, q):
    """(s, point) where segment p-q crosses the bridge axis between its ends, or None."""
    s0, t0 = F.st(p)
    s1, t1 = F.st(q)
    if (t0 > 0) == (t1 > 0) or t0 == t1:
        return None
    k = t0 / (t0 - t1)
    s = s0 + k * (s1 - s0)
    if s < -1 or s > F.length + 1:
        return None
    return float(s), (np.asarray(p) + k * (np.asarray(q) - np.asarray(p))).tolist()


# ---------------------------------------------------------------- output
def write_png1(path, rgb=(255, 255, 255)):
    raw = b"\x00" + bytes(rgb) * 4
    raw = raw * 4
    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    data = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 4, 4, 8, 2, 0, 0, 0)) \
        + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")
    with open(path, "wb") as f:
        f.write(data)


def write_obj(path, vis):
    P, T, M, _ = vis.arrays()
    with open(path, "w") as f:
        f.write("# vilnius landmark model (grid m, z up)\n")
        for p in P:
            f.write(f"v {p[0]:.4f} {p[1]:.4f} {p[2]:.4f}\n")
        cur = None
        for t, m in zip(T, M):
            if m != cur:
                f.write(f"usemtl {MAT_NAMES[m]}\n")
                cur = m
            f.write(f"f {t[0] + 1} {t[1] + 1} {t[2] + 1}\n")
    with open(os.path.splitext(path)[0] + ".mtl", "w") as f:
        for n, (rgb, r, m) in MATERIALS.items():
            f.write(f"newmtl {n}\nKd {rgb[0]} {rgb[1]} {rgb[2]}\nPr {r}\nPm {m}\n")


def encode_shape(vis, col):
    import cdae
    P, T, M, UV = vis.arrays()
    Pc, Tc, Mc, _ = col.arrays()
    # collision in pieces of <= 400 triangles (cdae.encode: Windows builds each in ~quadratic time)
    cols = []
    for k in range(0, len(Tc), 400):
        tt = Tc[k:k + 400]
        used = np.unique(tt)
        remap = np.full(len(Pc), -1, np.int64)
        remap[used] = np.arange(len(used))
        cols.append((Pc[used], remap[tt], np.zeros(len(tt), np.int64)))
    return cdae.encode(P, T, uvs=UV, material=MAT_NAMES, tri_materials=M, object_name="landmark", collisions=cols,
                       packed=False)


def load_roads_near(F, radius=320.0):
    """Overture road / path lines near the bridge from the cached map tiles (as vilnius_road_check.py reads them)."""
    import glob
    try:
        import vilnius_paths as vp
        cache = vp.CACHE
    except Exception:
        cache = os.path.join(os.path.dirname(REPO), "cache")
    base = sorted(glob.glob(os.path.join(cache, "mapdata", "v2", "overture-pmt2", "*", "roads.10", "14")))
    if not base:
        return None
    base = base[-1]
    mid = F.xy(F.length / 2, 0.0)
    lat = ORIGIN_LAT + math.degrees(mid[1] / R_EARTH)
    lon = ORIGIN_LON + math.degrees(mid[0] / (R_EARTH * math.cos(math.radians(ORIGIN_LAT))))
    n = 2 ** 14
    tx = int((lon + 180) / 360 * n)
    ty = int((1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n)
    out, seen = [], set()
    for x in (tx - 1, tx, tx + 1):
        for y in (ty - 1, ty, ty + 1):
            p = os.path.join(base, str(x), f"{y}.npz")
            if not os.path.exists(p):
                continue
            Z = np.load(p, allow_pickle=True)
            co = Z["coord_off"]
            for i, fid in enumerate(Z["ids"]):
                if fid in seen:
                    continue
                ll = Z["lonlat"][co[i]:co[i + 1]]
                xy = np.array([grid_xy(la, lo) for lo, la in ll])
                if len(xy) < 2 or np.hypot(*(xy - mid).T).min() > radius:
                    continue
                seen.add(fid)
                nm = str(Z["attr.name"][i])
                if nm == "Baltasis tiltas":
                    continue        # (the bridge's own way: left to the model, vilniuslandmarks.py)
                out.append(dict(id=str(fid), cls=str(Z["attr.class"][i]), name=nm, xy=xy))
    return out


# ---------------------------------------------------------------- the baked chunks' own copies
# Pastatai_3D holds the pavilions (and the deck piece between them) as LoD2 blocks: the baked chunk and skyline shapes
# draw them where the model now stands. hide_in_chunks takes those triangles out (every corner inside the box, in the
# bridge frame). vilnius_landmarks.apply_all calls it, so the batch pipeline does it again after a re-bake.
HIDE = {"baltasis_tiltas": dict(shapes=("vilnius_chunk_-1_1.dae", os.path.join("skyline", "vilnius_skyline_-1_1.dae")),
                                s=(100.0, 170.0), t=23.5, z=(88.0, 112.0))}


def hide_in_chunks(lod2_dir, backup_dir=None, check=False, log=print):
    import shutil
    import xml.etree.ElementTree as ET
    ns = "http://www.collada.org/2005/11/COLLADASchema"
    ET.register_namespace("", ns)
    Q = "{%s}" % ns
    F = Frame(BT_A, BT_B)
    total = 0
    import vilnius_landmark_cup as cup
    hides = dict(HIDE)
    hides["cup"] = cup.HIDE_CUP
    for mid, h in hides.items():
        if h.get("frame") == "cup":
            F = cup.CFrame()
        else:
            F = Frame(BT_A, BT_B)
        for rel in h["shapes"]:
            path = os.path.join(lod2_dir, rel)
            if not os.path.isfile(path):
                continue
            tree = ET.parse(path)
            n_cut = 0
            for mesh in tree.getroot().iter(Q + "mesh"):
                vid = mesh.find(Q + "vertices").find(Q + "input").get("source")[1:]
                P = None
                for src in mesh.findall(Q + "source"):
                    if src.get("id") == vid:
                        P = np.array(src.find(Q + "float_array").text.split(), np.float64).reshape(-1, 3)
                if P is None:
                    continue
                ps, pt = F.st(P[:, :2])
                tin = (pt >= h["tr"][0]) & (pt <= h["tr"][1]) if "tr" in h else (np.abs(pt) <= h["t"])
                inside = (ps >= h["s"][0]) & (ps <= h["s"][1]) & tin & (P[:, 2] >= h["z"][0]) \
                    & (P[:, 2] <= h["z"][1])
                if not inside.any():
                    continue
                for tri in mesh.findall(Q + "triangles"):
                    ins = tri.findall(Q + "input")
                    st = max(int(i.get("offset")) for i in ins) + 1
                    vo = [int(i.get("offset")) for i in ins if i.get("semantic") == "VERTEX"][0]
                    pe = tri.find(Q + "p")
                    if pe is None or not pe.text:
                        continue
                    idx = np.array(pe.text.split(), np.int64).reshape(-1, 3, st)
                    cut = inside[idx[:, :, vo]].all(1)
                    if not cut.any():
                        continue
                    n_cut += int(cut.sum())
                    keep = idx[~cut]
                    pe.text = " ".join(map(str, keep.reshape(-1).tolist()))
                    tri.set("count", str(len(keep)))
            total += n_cut
            log(f"[landmark models] {mid}: {rel}: {n_cut} baked triangles under the model"
                + (" (check only)" if check else " hidden" if n_cut else ""))
            if n_cut and not check:
                if backup_dir:
                    os.makedirs(backup_dir, exist_ok=True)
                    b = os.path.join(backup_dir, os.path.basename(rel))
                    if not os.path.exists(b):
                        shutil.copy2(path, b)
                tree.write(path + ".tmp", xml_declaration=True, encoding="utf-8")
                os.replace(path + ".tmp", path)
    return total


def _models():
    """id -> (build(ground), check(vis, col, info, ground, roads))."""
    import vilnius_landmark_park as park
    import vilnius_landmark_cup as cup
    return {"cup_building": (cup.build_cup_building, cup.check_cup), "cup_garage": (cup.build_cup_garage, cup.check_cup),
            "cup_site": (cup.build_cup_site, cup.check_cup),
            "baltasis_tiltas": (build_baltasis, check_baltasis),
            "baltasis_park_skate": (park.build_park_skate, park.check_park),
            "baltasis_park_courts": (park.build_park_courts, park.check_park)}


def main(argv=None):
    sys.modules.setdefault("vilnius_landmark_models", sys.modules[__name__])   # (one MATERIALS list for the park)
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="build and check only, write nothing")
    ap.add_argument("--lod2-dir", default=None)
    ap.add_argument("--out", default=None, help="write the shapes here instead of the mod (tests, renders)")
    ap.add_argument("--obj", action="store_true", help="also write <id>.obj / .mtl")
    ap.add_argument("--id", default=None)
    ap.add_argument("--backup-dir", default=None, help="copies of the chunk shapes changed by the hiding")
    a = ap.parse_args(argv)
    ground = ground_fn()
    if ground is None:
        print("[landmark models] no DTM tiles: heights from the profile only, clearance checks skipped")
    lod2 = a.lod2_dir
    if lod2 is None and not a.out:
        import vilnius_paths as vp
        lod2 = vp.LOD2_OUT
    outdir = a.out or os.path.join(lod2, "landmarks")
    all_ok = True
    entries = []
    models = _models()
    built = {mid: fn(ground) for mid, (fn, _c) in models.items()}      # (every model: materials registered first)
    for mid, (fn, check) in models.items():
        if a.id and a.id != mid:
            continue
        vis, col, info = built[mid]
        roads = load_roads_near(info["frame"]) if mid == "baltasis_tiltas" else None
        ok, lines = check(vis, col, info, ground, roads)
        print(f"[landmark models] {mid}: {vis.ntris()} drawn tris, {col.ntris()} collision tris")
        for ln in lines:
            print("   ", ln)
        all_ok = all_ok and ok
        if a.check:
            continue
        os.makedirs(outdir, exist_ok=True)
        if mid.startswith("cup_"):
            import vilnius_landmark_cup as cup
            cup.finish_textures(mid, vis)
        data = encode_shape(vis, col)
        path = os.path.join(outdir, mid + ".cdae")
        with open(path + ".tmp", "wb") as f:
            f.write(data)
        os.replace(path + ".tmp", path)
        if a.obj:
            write_obj(os.path.join(outdir, mid + ".obj"), vis)
        P, _T, _M, _ = vis.arrays()
        lo, hi = P[:, :2].min(0) - 5, P[:, :2].max(0) + 5
        size = float(max(hi - lo))
        entries.append({"id": mid, "file": "landmarks/" + mid + ".cdae", "origin_m": [round(float(lo[0]), 2),
                        round(float(lo[1]), 2)], "size_m": round(size, 2), "collide": True, "version": VERSION})
        print(f"[landmark models] wrote {path} ({len(data)} bytes)")
    if not a.out:
        import vilnius_landmark_cup as cup
        try:
            import vilnius_paths as vp
            rp = os.path.join(vp.DATA_LT, "landmarks", "vilnius_landmark_roads.json")
        except Exception:
            rp = os.path.join(os.path.dirname(REPO), "data", "lithuania", "landmarks", "vilnius_landmark_roads.json")
        cup.write_road_rules(rp, check=a.check)
    if lod2 and not a.out:
        bk = a.backup_dir or os.path.join(os.path.dirname(REPO), "_backup_before_claude_fixes", "round44_baltasis")
        hide_in_chunks(lod2, bk, check=a.check)
    if not a.check and entries:
        base_vfs = "/levels/beamng_earth/art/shapes/vilnius_lod2"
        mat_path = os.path.join(outdir, "vilnius_landmark_models.materials.json")
        mats = {}
        if os.path.isfile(mat_path):                            # (other scripts' surfaces stay: churches, Rotuse, tunnel)
            with open(mat_path, encoding="utf-8") as f:
                mats = json.load(f)
        mats.update(material_json(base_vfs))
        with open(mat_path, "w", encoding="utf-8") as f:
            json.dump(mats, f, indent=2)
        write_png1(os.path.join(outdir, "white.png"))
        for fn, writer in TEXTURES.items():
            writer(os.path.join(outdir, fn))
        # P1-A DDS discipline: convert all landmark PNGs to mipmapped DDS via texconv and delete PNGs (0 PNGs in mod)
        import subprocess
        texconv = os.path.join(os.path.dirname(REPO), "tools", "texconv.exe")
        if os.path.isfile(texconv):
            for fn in sorted(os.listdir(outdir)):
                if fn.lower().endswith(".png"):
                    src_png = os.path.join(outdir, fn)
                    fmt = "BC7_UNORM" if "perf" in fn.lower() else "BC1_UNORM"
                    subprocess.run([texconv, "-f", fmt, "-m", "0", "-y", "-o", outdir, src_png],
                                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    os.remove(src_png)
        man_dir = os.path.dirname(outdir) if not a.out else outdir
        man_path = os.path.join(man_dir, "landmarks_manifest.json")
        merged = []
        if os.path.isfile(man_path):
            try:
                old_man = json.load(open(man_path, encoding="utf-8"))
                merged = list(old_man.get("landmarks", []))
            except Exception:
                merged = []
        by_id = {e["id"]: i for i, e in enumerate(merged) if isinstance(e, dict) and "id" in e}
        for e in entries:
            if e["id"] in by_id:
                merged[by_id[e["id"]]] = e
            else:
                by_id[e["id"]] = len(merged)
                merged.append(e)
        with open(man_path, "w", encoding="utf-8") as f:
            json.dump({"version": VERSION, "materials": "landmarks/vilnius_landmark_models.materials.json",
                       "load_radius_m": 1500, "landmarks": merged}, f, indent=2)
        if "cup_garage" in {e["id"] for e in entries}:          # (the hill cut out of the garage: lua vilniusholes.lua)
            import vilnius_cup_garage
            import vilnius_landmark_cup as cup
            F = cup.CFrame()
            vilnius_cup_garage.write_holes(os.path.join(man_dir, "terrain_holes.json"), lambda x, y: cup._ab_to_lonlat(F, x, y))
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
