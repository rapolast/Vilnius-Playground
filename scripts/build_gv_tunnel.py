#!/usr/bin/env python3
"""The Gelezinio Vilko tunnel (A1, 54.690 N 25.263 E) as one model of our own.

The map draws each carriageway's tunnel by itself: portals 28 m apart at the north end, lumps of earth in the mouths, ground
cut away over half the roof, and the buildings above cut open 5.5 m up from their own ground floor. Rapolas, 2026-12-23: the
entrances clear, the buildings above with whole walls and nothing of them in the tunnel, no gaps in the ground.

    python scripts/build_gv_tunnel.py [--check]          safe to repeat; run again if chunk -3_0 or -3_1 is ever baked anew

  1  landmarks/gv_tunnel_v2.cdae   both bores (walls, middle wall, ceiling, lights), one flat portal per end as on the street
                                 photos, retaining walls and stairs beside them, the ground over the mouths
  2  terrain_holes.json          the engine's ground: put back over the roof ("fill"), cut only in the two mouths ("holes");
                                 the map's own tunnel parts of four road tiles left out ("tiles", vilniusholes.lua)
  3  vilnius_chunk_-3_0 / -3_1   the walls the bake cut open above the tunnel taken down to the ground again
The road itself (decks, markings) stays the map's. --check also runs the three tests on the result: a box over both
carriageways, holes in the ground, walls that stop short of it.
Undo: _backup_before_claude_fixes/round_gv_tunnel_model/README.txt
"""
import argparse
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(ROOT, "server")]
LOD2 = os.path.join(ROOT, "mod", "beamng_earth", "levels", "beamng_earth", "art", "shapes", "vilnius_lod2")
GROUND = os.path.join(os.path.dirname(ROOT), "data", "lithuania", "city", "gv_tunnel_ground.npz")
CHUNKS = ("vilnius_chunk_-3_0", "vilnius_chunk_-3_1")
ID = "gv_tunnel"
FILE = "landmarks/gv_tunnel_v2.cdae"             # (a new name with a new shape: the engine may keep its own copy of the old)
R_E, LAT0, LON0 = 6378137.0, 54.687157, 25.279652

# (u, t): u across to the right (east), t along the tunnel to the north, metres; the origin is between the south mouths
O = np.array([-1101.2, 286.25])
D = np.array([.2047, .9788]) / math.hypot(.2047, .9788)
R = np.array([D[1], -D[0]])

# the map's two decks, measured 2026-12-23: t, west deck's edges and height, east deck's edges and height
DECK = np.array([
    # t     WL     WR    zW     EL     ER    zE
    (-3, -13.8, -0.1, 88.67, -0.1, 13.2, 87.66), (1, -13.9, -0.1, 88.69, -0.1, 13.1, 87.69),
    (10, -14.3, -0.4, 88.75, -0.4, 13.1, 87.78), (22, -14.6, -0.7, 88.84, -0.7, 12.8, 87.90),
    (40, -15.0, -1.0, 88.97, -1.0, 12.6, 88.09), (58, -15.3, -1.2, 89.09, -1.2, 12.5, 88.27),
    (76, -15.4, -1.2, 89.22, -1.2, 12.7, 88.46), (94, -15.4, -1.0, 89.35, -1.0, 13.0, 88.64),
    (112, -15.3, -0.8, 89.48, -0.8, 13.4, 88.83), (127, -15.2, -0.5, 89.59, -0.5, 13.9, 88.98),
    (136, -15.2, -1.8, 89.65, 0.8, 14.1, 89.07), (160, -15.0, -1.7, 89.82, 1.5, 14.9, 89.32),
    (184, -14.9, -1.5, 89.99, 2.2, 15.6, 89.57), (193, -14.8, -1.5, 90.06, 2.5, 15.8, 89.66),
    (202, -14.8, -1.4, 90.12, 0.6, 16.1, 89.75), (205, -14.7, 0.8, 90.14, 0.8, 16.2, 89.78),
    (214, -14.7, 0.9, 90.21, 0.9, 16.5, 89.90), (235, -14.5, 1.2, 90.36, 1.2, 17.1, 90.30),
    (250, -14.4, 1.5, 90.46, 1.5, 17.5, 90.30), (256, -14.4, 0.8, 90.51, 0.8, 19.6, 90.31),
    (283, -14.2, 0.8, 90.70, 0.8, 19.6, 90.61), (304, -14.1, 0.9, 90.85, 0.9, 19.4, 90.85),
    (318, -14.0, 0.8, 90.96, 0.8, 19.2, 91.02), (330, -15.9, 1.0, 91.05, 2.0, 19.1, 91.16),
    (353, -16.0, 1.0, 91.18, 1.8, 19.0, 91.40)])
INSET = 0.45                    # the walls stand this far in from the decks' edges
CLEAR = 5.0                     # ceiling over the road
COVER = 0.25                    # ... and at least this far under the ground above
TILES = {"g17_74733_41652": ["tunnel"], "g17_74733_41653": ["tunnel", "bld"], "g17_74734_41652": ["tunnel", "bld"],
         "g17_74734_41653": ["tunnel"]}         # (bld there: a guessed 5 m tower and a sliver over the north mouth)


def ut(xy):
    q = np.asarray(xy, float)[..., :2] - O
    return np.stack([q @ R, q @ D], -1)


def xy(u, t):
    u, t = np.broadcast_arrays(np.asarray(u, float), np.asarray(t, float))
    return O + u[..., None] * R + t[..., None] * D


def lonlat(x, y):
    return LON0 + math.degrees(x / (R_E * math.cos(math.radians(LAT0)))), LAT0 + math.degrees(y / R_E)


def col(k, t):
    return np.interp(t, DECK[:, 0], DECK[:, k])


def front_s(u):                 # the south portal's line (t), square to the road
    return np.zeros_like(np.asarray(u, float)) - 0.4


_NF = ut([(-1047.1, 635.7), (-1010.3, 626.6)])


def front_n(u):                 # the north one: the face of the glass building on it, and a hand in front
    return _NF[0, 1] + (np.asarray(u, float) - _NF[0, 0]) * (_NF[1, 1] - _NF[0, 1]) / (_NF[1, 0] - _NF[0, 0]) + 0.45


class Ground:
    """The game's own ground there (1 m, heights under the server's holes too), 2026-12-23."""

    def __init__(self, path=GROUND, what="h"):                     # ("road": the roads' own level in the north mouths)
        d = np.load(path)
        self.x0, self.y0, self.h = float(d["x0"]), float(d["y0"]), d[what].astype(float)

    def __call__(self, p):
        p = np.asarray(p, float)
        i, j = p[..., 0] - self.x0, p[..., 1] - self.y0
        a = np.clip(np.floor(i).astype(int), 0, self.h.shape[1] - 2)
        b = np.clip(np.floor(j).astype(int), 0, self.h.shape[0] - 2)
        f, g, h = np.clip(i - a, 0, 1), np.clip(j - b, 0, 1), self.h
        return (h[b, a] * (1 - f) + h[b, a + 1] * f) * (1 - g) + (h[b + 1, a] * (1 - f) + h[b + 1, a + 1] * f) * g


# ---------------------------------------------------------------- mesh
MATS = {  # name: (as this material of the CUP model, colour wanted, metres per repeat, ground model)
    "gv_concrete": ("cup_concrete_old", (.60, .585, .555), 5.0, "CONCRETE"),
    "gv_wall": ("cup_concrete", (.66, .65, .63), 4.0, "CONCRETE"),
    "gv_ceiling": ("cup_concrete", (.42, .415, .405), 4.0, "CONCRETE"),
    "gv_asphalt": ("cup_asphalt", (.40, .40, .40), 2.5, "ASPHALT"),
    "gv_paving": ("cup_paving", (.55, .545, .53), 2.0, "CONCRETE"),
    "gv_grass": ("cup_grass", (.40, .46, .27), 3.0, "GRASS"),
    "gv_steel": ("cup_galv", (.42, .43, .44), 1.0, "METAL"),
    "gv_light": ("cup_light", None, 1.0, None)}
NAMES = list(MATS)


class Mesh:
    def __init__(self):
        self.P, self.N, self.UV, self.T, self.M, self.n = [], [], [], [], [], 0

    def poly(self, pts, mat, face, col=True):
        """A flat convex polygon, its front towards `face`."""
        p = np.asarray(pts, float)
        n = np.zeros(3)
        for i in range(1, len(p) - 1):
            n = n + np.cross(p[i] - p[0], p[i + 1] - p[0])
        if np.linalg.norm(n) < 1e-7:
            return
        n /= np.linalg.norm(n)
        if n @ np.asarray(face, float) < 0:
            p, n = p[::-1], -n
        s = MATS[mat][2]
        q = ut(p[:, :2])
        if abs(n[2]) > .7:
            uv = q / s
        elif abs(n[:2] @ R) > abs(n[:2] @ D):
            uv = np.c_[q[:, 1], p[:, 2]] / s
        else:
            uv = np.c_[q[:, 0], p[:, 2]] / s
        k = len(p)
        self.P.append(p)
        self.N.append(np.repeat(n[None], k, 0))
        self.UV.append(uv)
        self.T.append(np.array([(0, i, i + 1) for i in range(1, k - 1)]) + self.n)
        self.M.append(np.full(k - 2, NAMES.index(mat)))
        self.n += k

    def quad(self, a, b, c, d, mat, face):
        self.poly((a, b, c, d), mat, face)

    def box(self, u0, u1, t0, t1, z0, z1, mat, bottom=False):
        """An upright box in (u, t); z1 may be (at t0, at t1)."""
        za, zb = z1 if isinstance(z1, (tuple, list)) else (z1, z1)
        c = [xy(u, t) for u, t in ((u0, t0), (u1, t0), (u1, t1), (u0, t1))]
        zt = (za, za, zb, zb)
        for i, f in enumerate((-D, R, D, -R)):
            j = (i + 1) % 4
            self.quad([*c[i], z0], [*c[j], z0], [*c[j], zt[j]], [*c[i], zt[i]], mat, [*f, 0])
        self.poly([[*c[i], zt[i]] for i in range(4)], mat, (0, 0, 1))
        if bottom:
            self.poly([[*c[i], z0] for i in range(4)], mat, (0, 0, -1))

    def arrays(self):
        return (np.vstack(self.P), np.vstack(self.N), np.vstack(self.UV), np.vstack(self.T), np.concatenate(self.M))


def p3(u, t, z):
    return [*xy(u, t), float(z)]


# ---------------------------------------------------------------- the tunnel's shape
def stations():
    s = list(np.arange(6.0, 330.0, 6.0))
    return s


def walls(t):
    """The bores' inner faces at t: west left, west right, east left, east right; the roads' heights."""
    wr, el = col(2, t), col(4, t)
    if el - wr < 0.9:                      # (one wall of 0.5 m where the decks touch)
        m = (wr + el) / 2
        wr, el = m - .25, m + .25
    else:
        wr, el = wr - .3, el + .3
    return col(1, t) + INSET, wr, el, col(5, t) - INSET, col(3, t), col(6, t)


def ceiling(gr, t):
    """The ceilings' heights at t (west, east): CLEAR over the road, less where the ground above is lower."""
    a, b, c, d, zw, ze = walls(t)
    out = []
    for u0, u1, z in ((a, b, zw), (c, d, ze)):
        top = min(np.min(gr(xy(np.linspace(u0 - 1, u1 + 1, 15), t + k))) for k in (-3, 0, 3)) if 12 < t < 300 else 1e9
        out.append(min(z + CLEAR, top - COVER))
    return out


class Roof:
    """The ground over a mouth: the levels round it carried on over it. Squares of 1 m in (u, t)."""

    def __init__(self, gr, u0, u1, t0, t1, low, front, cut, floor):
        self.u, self.t = np.arange(u0, u1 + .5), np.arange(t0, t1 + .5)
        U, T_ = np.meshgrid(self.u, self.t)
        self.front, self.south = front, front is front_s
        g = gr(xy(U, T_))
        near = np.minimum.reduce([gr(xy(U + a, T_ + b)) for a in (-1.5, 0, 1.5) for b in (-1.5, 0, 1.5)])
        self.inside = (T_ >= front(U) - .5) if self.south else (T_ <= front(U) + .5)
        open_ = (near < low) | cut(U, T_)
        ring = open_.copy()                                     # (two squares of overlap on the uncut ground)
        for _ in range(2):
            ring = dilate(ring)
        z = np.where(open_, np.nan, g)
        known = ~open_
        z[~known] = np.nanmedian(z)
        lo = floor(U, T_)
        for _ in range(6000):                                   # levels between: a skin stretched over the opening
            p = np.pad(z, 1, mode="edge")
            q = (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]) / 4
            q = np.where(known, g, np.maximum(q, lo))
            if np.abs(q - z).max() < 1e-4:
                break
            z = q
        last = ring & ~dilate(~ring, inv=True)
        edge = ring & (dilate(~ring))                           # its outermost points dip under the ground
        self.z = np.where(known, g + .03, z)
        self.z = np.where(edge, g - .12, self.z)
        self.on, self.open = ring, open_
        del last

    def height(self, u, t):
        i = np.clip(np.asarray(u, float) - self.u[0], 0, len(self.u) - 1.001)
        j = np.clip(np.asarray(t, float) - self.t[0], 0, len(self.t) - 1.001)
        a, b = i.astype(int), j.astype(int)
        f, g = i - a, j - b
        z = self.z
        return (z[b, a] * (1 - f) + z[b, a + 1] * f) * (1 - g) + (z[b + 1, a] * (1 - f) + z[b + 1, a + 1] * f) * g

    def draw(self, m, mat):
        n = 0
        for j in range(len(self.t) - 1):
            for i in range(len(self.u) - 1):
                if not self.on[j:j + 2, i:i + 2].all():
                    continue
                ua, ub = self.u[i], self.u[i + 1]
                ts = []
                for u, t in ((ua, self.t[j]), (ub, self.t[j]), (ub, self.t[j + 1]), (ua, self.t[j + 1])):
                    f = float(self.front(u))
                    ts.append((u, max(t, f) if self.south else min(t, f)))
                if abs(ts[0][1] - ts[3][1]) < 1e-6 and abs(ts[1][1] - ts[2][1]) < 1e-6:
                    continue
                q = [p3(u, t, self.height(u, t)) for u, t in ts]
                m.poly(q[:3], mat(ua, self.t[j]), (0, 0, 1))
                m.poly([q[0], q[2], q[3]], mat(ua, self.t[j]), (0, 0, 1))
                n += 2
        return n


def dilate(a, inv=False):
    p = np.pad(a, 1, mode="constant", constant_values=False)
    o = np.zeros_like(a)
    for di in (0, 1, 2):
        for dj in (0, 1, 2):
            o |= p[di:di + a.shape[0], dj:dj + a.shape[1]]
    return o


# the squares of the engine's ground that stand in the mouths, in (u, t): the only ones cut
def mouth_cuts():
    a, _b, _c, d, _zw, _ze = walls(3.0)
    return [("gv_south", [(a - .3, -1.2), (d + .3, -1.2), (d + .3, 8.5), (a - .3, 8.5)]),
            ("gv_north_west", [(-14.4, 312.0), (1.6, 312.0), (1.6, 353.8), (-5.2, 353.8), (-5.2, 320.0), (-14.4, 319.0)]),
            ("gv_north_east", [(1.0, 344.0), (19.4, 344.0), (19.4, 353.8), (1.0, 353.8)])]


def in_poly(u, t, poly, grow=0.0):
    p = np.asarray(poly, float)
    if grow:
        c = p.mean(0)
        p = p + np.sign(p - c) * grow
    x, y = np.asarray(u, float), np.asarray(t, float)
    ins = np.zeros(x.shape, bool)
    j = len(p) - 1
    for i in range(len(p)):
        (xa, ya), (xb, yb) = p[j], p[i]
        with np.errstate(divide="ignore", invalid="ignore"):
            c_ = ((ya > y) != (yb > y)) & (x < xa + (y - ya) / (yb - ya) * (xb - xa))
        ins ^= c_
        j = i
    return ins


def roofs(gr):
    cuts = dict(mouth_cuts())

    def lid(U, T_):                                             # never lower than the ceiling and its slab
        out = np.full(U.shape, -1e9)
        a, b, c, d, zw, ze = walls_grid(T_)
        out = np.where((U > a - .8) & (U < (b + c) / 2), zw + CLEAR + COVER, out)
        return np.where((U >= (b + c) / 2) & (U < d + .8), ze + CLEAR + COVER, out)
    south = Roof(gr, -38, 42, -3, 22, 94.55, front_s, lambda U, T_: in_poly(U, T_, cuts["gv_south"], 1.5), lid)
    north = Roof(gr, -34, 32, 292, 360, 94.85, front_n,
                 lambda U, T_: (in_poly(U, T_, cuts["gv_north_west"], 1.5) | in_poly(U, T_, cuts["gv_north_east"], 1.5)), lid)
    return south, north


def walls_grid(T_):
    v = np.array([walls(t) for t in T_[:, 0]])
    return [np.repeat(v[:, k:k + 1], T_.shape[1], 1) for k in range(6)]


# ---------------------------------------------------------------- building it
def build(gr):
    m = Mesh()
    south, north = roofs(gr)
    ts = [None] + stations() + [None]                            # None: at the portal's own line
    pts = []
    for k, t in enumerate(ts):
        ref = 0.0 if k == 0 else 346.0 if t is None else t
        a, b, c, d, zw, ze = walls(ref)
        cw, ce = ceiling(gr, ref)
        f = (front_s if k == 0 else front_n) if t is None else (lambda u, t=t: np.full_like(np.asarray(u, float), t))
        if t is None and k:
            a, b, c, d, zw, ze = walls(float(front_n(2.0)))
            cw, ce = zw + CLEAR, ze + CLEAR
        pts.append([(a, float(f(a)), zw, cw), (b, float(f(b)), zw, cw), (c, float(f(c)), ze, ce), (d, float(f(d)), ze, ce)])
    r3, l3 = [*R, 0], [*-R, 0]
    for p, q in zip(pts, pts[1:]):
        for i, face, side in ((0, r3, 1), (1, l3, -1), (2, r3, 1), (3, l3, -1)):
            (u0, t0, f0, c0), (u1, t1, f1, c1) = p[i], q[i]
            m.quad(p3(u0, t0, f0 - .9), p3(u1, t1, f1 - .9), p3(u1, t1, c1), p3(u0, t0, c0), "gv_wall", face)
            k = .5 * side                                         # the raised edge along the wall
            m.quad(p3(u0, t0, f0 + .16), p3(u1, t1, f1 + .16), p3(u1 + k, t1, f1 + .16), p3(u0 + k, t0, f0 + .16),
                   "gv_concrete", (0, 0, 1))
            m.quad(p3(u0 + k, t0, f0 - .3), p3(u1 + k, t1, f1 - .3), p3(u1 + k, t1, f1 + .16), p3(u0 + k, t0, f0 + .16),
                   "gv_concrete", face)
        for i in (0, 2):
            A, B, C_, E_ = p[i], p[i + 1], q[i + 1], q[i]
            m.quad(p3(A[0], A[1], A[3]), p3(B[0], B[1], B[3]), p3(C_[0], C_[1], C_[3]), p3(E_[0], E_[1], E_[3]),
                   "gv_ceiling", (0, 0, -1))
            if q is not pts[-1] and p is not pts[0]:              # two rows of lamps
                for f in (.3, .7):
                    u = A[0] + (B[0] - A[0]) * f
                    t = A[1] + 2.0
                    z = A[3] + (E_[3] - A[3]) * 2.6 / 6 - .1
                    m.poly([p3(u - .16, t, z), p3(u + .16, t, z), p3(u + .16, t + 1.4, z), p3(u - .16, t + 1.4, z)],
                           "gv_light", (0, 0, -1))
                    for ua, ub, face in ((u - .16, u - .16, l3), (u + .16, u + .16, r3)):
                        m.quad(p3(ua, t, z), p3(ub, t + 1.4, z), p3(ub, t + 1.4, z + .13), p3(ua, t, z + .13), "gv_steel", face)
    # floor where the engine's ground is cut in the north mouths past the ends of the map's decks: 3 cm under the road's
    # level, square by square, so that the road's own skin lies on it everywhere (its open edges dipping under)
    road = Ground(what="road")

    def floor(us, ts, k, t_deck, t_road, lo, hi):                  # (t_road: from there on the road's level is known)
        z = np.array([road(xy(np.clip(us, lo, hi), max(t, t_road))) - .03 for t in ts])
        f = np.clip((ts - t_deck) / 2.5, 0, 1)[:, None]            # (from the deck's end over to the ground)
        z = (col(k, ts) - .03)[:, None] * (1 - f) + z * f
        z[-1] -= .12
        for a in range(len(ts) - 1):
            for b in range(len(us) - 1):
                q = [p3(us[b], ts[a], z[a, b]), p3(us[b + 1], ts[a], z[a, b + 1]), p3(us[b + 1], ts[a + 1], z[a + 1, b + 1]),
                     p3(us[b], ts[a + 1], z[a + 1, b])]
                m.poly(q[:3], "gv_asphalt", (0, 0, 1))
                m.poly([q[0], q[2], q[3]], "gv_asphalt", (0, 0, 1))
    floor(np.arange(-7.8, 1.3, 1.0), np.r_[318.2, np.arange(319.0, 357.1)], 3, 318.5, 322.0, -13.0, -0.5)
    floor(np.arange(-15.9, -7.7, .9), np.arange(318.2, 322.5), 3, 318.5, 322.0, -13.0, -0.5)
    floor(np.linspace(1.2, 20.6, 20), np.arange(350.0, 357.1), 6, 350.0, 354.0, 2.6, 19.0)
    # ... and in the south ones, before the decks begin
    for us, k in ((np.linspace(-15.4, -.1, 9), 3), (np.linspace(-.1, 15.0, 9), 6)):
        rows = [(t, gr(xy(us, np.full(9, t))) + o) for t, o in ((-4.0, -.06), (-3.0, .015), (-2.2, .02))]
        rows += [(.9, np.full(9, col(k, .9) + .012)), (2.2, np.full(9, col(k, 2.2) - .05))]
        for (t0, z0), (t1, z1) in zip(rows, rows[1:]):
            for i in range(8):
                q = [p3(us[i], t0, z0[i]), p3(us[i + 1], t0, z0[i + 1]), p3(us[i + 1], t1, z1[i + 1]), p3(us[i], t1, z1[i])]
                m.poly(q[:3], "gv_asphalt", (0, 0, 1))
                m.poly([q[0], q[2], q[3]], "gv_asphalt", (0, 0, 1))
    # the portals: one flat wall with the two openings
    portal(m, gr, south, front_s, pts[0], -1, wide(gr, south, front_s, -1), .95)
    portal(m, gr, north, front_n, pts[-1], 1, wide(gr, north, front_n, 1), .0)
    south.draw(m, lambda u, t: "gv_asphalt" if -20 < u < 18 else "gv_paving")
    north.draw(m, lambda u, t: "gv_paving")
    runs = []
    for side, s, u0, t1 in ((-1, south, -17.0, -44), (-1, north, -16.6, 44), (1, north, 20.2, 44)):
        runs.append(trench(m, gr, s, side, u0, t1))
    stairs(m, gr, south, runs[0])
    return m, south, north, runs


def wide(gr, roof, front, out):
    """How far the portal's wall goes to each side: until the ground outside is up at the roof's level."""
    lim = []
    for s in (-1, 1):
        u = -15.8 if s < 0 else (13.5 if out < 0 else 19.5)
        while abs(u) < (24 if out > 0 or s > 0 else 36):
            t = float(front(u)) + out * .6
            if gr(xy(u, t)) > roof.height(u, float(front(u))) - .25:
                break
            u += s * .5
        lim.append(u + s * .8)
    return lim


def portal(m, gr, roof, front, p, out, lim, rail):
    """The face, `out` towards the road (-1 south, 1 north), .45 m proud of the roof's edge, and its top."""
    TH = .45
    face = [*(D * out), 0]
    us = sorted(set([lim[0], lim[1]] + [q[0] for q in p] + list(np.arange(math.ceil(lim[0]), lim[1], 2.0))))
    for ua, ub in zip(us, us[1:]):
        if ub - ua < 1e-6:
            continue
        mid = (ua + ub) / 2
        hole = 0 if p[0][0] < mid < p[1][0] else 2 if p[2][0] < mid < p[3][0] else None
        ta, tb = float(front(ua)), float(front(ub))
        za, zb = roof.height(ua, ta) + rail + .02, roof.height(ub, tb) + rail + .02
        if hole is not None:
            ba = bb = p[hole][3]
            m.quad(p3(ua, ta, ba), p3(ub, tb, bb), p3(ub, tb + out * TH, bb), p3(ua, ta + out * TH, ba), "gv_concrete", (0, 0, -1))
        else:
            ba, bb = (float(min(gr(xy(u, t + out * k)) for k in (0, .5, 1.2))) - .8 for u, t in ((ua, ta), (ub, tb)))
        ta, tb = ta + out * TH, tb + out * TH
        m.quad(p3(ua, ta, ba), p3(ub, tb, bb), p3(ub, tb, zb), p3(ua, ta, za), "gv_concrete", face)
        m.quad(p3(ua, ta, za), p3(ub, tb, zb), p3(ub, tb - out * (TH + .05), zb), p3(ua, ta - out * (TH + .05), za), "gv_concrete", (0, 0, 1))
        if rail:
            m.quad(p3(ua, ta - out * (TH + .05), za - rail - .2), p3(ub, tb - out * (TH + .05), zb - rail - .2),
                   p3(ub, tb - out * (TH + .05), zb), p3(ua, ta - out * (TH + .05), za), "gv_concrete", [*(-D * out), 0])
    for q, s in ((p[0], 1), (p[1], -1), (p[2], 1), (p[3], -1)):    # the openings' cheeks
        t = float(front(q[0]))
        m.quad(p3(q[0], t, q[2] - .9), p3(q[0], t + out * TH, q[2] - .9), p3(q[0], t + out * TH, q[3]), p3(q[0], t, q[3]),
               "gv_concrete", [*(R * s), 0])
    for u, s in ((lim[0], -1), (lim[1], 1)):                       # the ends
        t = float(front(u))
        z = roof.height(u, t) + rail + .02
        m.quad(p3(u, t, z - 7), p3(u, t + out * TH, z - 7), p3(u, t + out * TH, z), p3(u, t, z), "gv_concrete", [*(R * s), 0])


def trench(m, gr, roof, side, u0, t1):
    """A retaining wall at the foot of the bank beside the road outside a mouth, the ground carried level to it."""
    out = 1 if t1 > 0 else -1
    front = roof.front
    foot, top, st = [], [], []
    for t in np.arange(0, abs(t1) + .1, 4.0):
        us = u0 + side * np.arange(0, 20, .25)
        base = float(front(u0)) + out * (t + 1.6)
        h = gr(xy(us, np.full(len(us), base)))
        road = float(h[:5].min())
        i = np.flatnonzero(h > road + .45)
        if not len(i):
            break
        j = np.flatnonzero(h > min(road + 3.4, h.max() - .3))
        up = [k for k in j if k >= i[0] and h[min(k + 6, len(h) - 1)] - h[k] < .35]
        if not up:
            break
        st.append(t + 1.6)
        foot.append(us[i[0]])
        top.append((us[up[0]] + side * .5, float(h[min(up[0] + 2, len(h) - 1)])))
    if len(st) < 3:
        return None
    st = np.array(st)
    k = np.polyfit(st, foot, 1)                                    # one straight line, no bend in the road's way
    line = np.polyval(k, st)
    r = np.array(foot) - line
    line = line + (r.min() if side > 0 else r.max())
    P = []
    for t, u, (ut_, z) in zip(st, line, top):
        ut_ = ut_ if side * (ut_ - u) > .6 else u + side * .6
        P.append((u, float(front(u)) + out * t, z, ut_, float(gr(xy(u - side * .3, float(front(u)) + out * t)))))
    P[0] = (P[0][0], float(front(P[0][0])) + out * .4, *P[0][2:])
    inw = [*(-side * R), 0]
    CAP = .35
    for a, b in zip(P, P[1:]):
        m.quad(p3(a[0], a[1], a[4] - .8), p3(b[0], b[1], b[4] - .8), p3(b[0], b[1], b[2] + CAP), p3(a[0], a[1], a[2] + CAP), "gv_concrete", inw)
        w = side * .4
        m.quad(p3(a[0], a[1], a[2] + CAP), p3(b[0], b[1], b[2] + CAP), p3(b[0] + w, b[1], b[2] + CAP), p3(a[0] + w, a[1], a[2] + CAP), "gv_concrete", (0, 0, 1))
        m.quad(p3(a[0] + w, a[1], a[2] - .3), p3(b[0] + w, b[1], b[2] - .3), p3(b[0] + w, b[1], b[2] + CAP), p3(a[0] + w, a[1], a[2] + CAP), "gv_concrete", [*(side * R), 0])
        g = [p3(a[0] + w * .5, a[1], a[2]), p3(b[0] + w * .5, b[1], b[2]), p3(b[3] + side * .5, b[1], b[2] + .02), p3(a[3] + side * .5, a[1], a[2] + .02)]
        for tri in ((0, 1, 2), (0, 2, 3)):
            m.poly([g[i] for i in tri], "gv_grass", (0, 0, 1))
        g2 = [g[3], g[2], p3(b[3] + side * 2.2, b[1], float(gr(xy(b[3] + side * 2.2, b[1]))) - .12), p3(a[3] + side * 2.2, a[1], float(gr(xy(a[3] + side * 2.2, a[1]))) - .12)]
        for tri in ((0, 1, 2), (0, 2, 3)):
            m.poly([g2[i] for i in tri], "gv_grass", (0, 0, 1))
        n = max(1, int(round(abs(b[1] - a[1]) / 2)))               # a railing on it
        for i in range(n):
            f = i / n
            u, t, z = a[0] + (b[0] - a[0]) * f + w / 2, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f + CAP
            m.box(u - .025, u + .025, t - .025, t + .025, z, z + .9, "gv_steel")
        for h in (.45, .9):
            q = [p3(x[0] + w / 2 + s * .02, x[1], x[2] + CAP + h + o) for x, s, o in ((a, -1, 0), (b, -1, 0), (b, -1, .05), (a, -1, .05))]
            m.poly(q, "gv_steel", [*-R, 0])
            m.poly([np.add(v, [*(R * .04), 0]) for v in q], "gv_steel", [*R, 0])
            m.poly([q[3], q[2], np.add(q[2], [*(R * .04), 0]), np.add(q[3], [*(R * .04), 0])], "gv_steel", (0, 0, 1))
    e = P[-1]                                                      # its far end, back into the bank
    m.quad(p3(e[0], e[1], e[4] - .8), p3(e[3] + side * 2.2, e[1], e[4] - .8), p3(e[3] + side * 2.2, e[1], e[2] + .02), p3(e[0], e[1], e[2] + CAP), "gv_concrete", [*(D * out), 0])
    return P


def stairs(m, gr, south, run):
    """The stair up the west retaining wall to the south portal's top, as on the photos."""
    if not run:
        return
    u1 = max(p[0] for p in run[:6]) + .05
    u0, w = u1 + 1.7, 1.7
    z1 = float(south.height(u1 + .8, 0.0))
    z0 = float(gr(xy(u1 + .8, -16.0)))
    n = int(round((z1 - z0) / .165))
    t_top = float(front_s(u1)) - .5
    run_ = .36
    for i in range(n):
        t = t_top - (n - i) * run_ + 0
        m.box(u1, u0, t, t_top, z0 + i * (z1 - z0) / n - (.4 if i == 0 else 0), z0 + (i + 1) * (z1 - z0) / n, "gv_concrete")
    return w


# ---------------------------------------------------------------- the ground's own squares (vilniusholes.lua)
FILL = [("beamngEarthDirt", 2, 20), ("bngEarthGroundCobble", 20, 34), ("bngEarthGroundPavers", 34, 79),
        ("bngEarthGroundGrass", 79, 131), ("beamngEarthDirt", 131, 154), ("bngEarthGroundGrass", 154, 166),
        ("bngEarthGroundAsphalt", 166, 250), ("beamngEarthDirt", 250, 352),
        ("bngEarthGroundAsphalt", 352, 358)]


def holes_json(d):
    """terrain_holes.json with this tunnel's entries put in (every other model's kept)."""
    def ring(poly):
        return [[round(v, 8) for v in lonlat(*xy(u, t))[::-1]] for u, t in poly]
    for k in ("holes", "paint", "fill"):
        d[k] = [e for e in d.get(k, []) if not str(e.get("id", "")).startswith("gv_")]
    d["holes"] += [{"id": k, "poly": ring(p)} for k, p in mouth_cuts()]
    d["fill"] += [{"id": "gv_%d" % i, "material": mat, "poly": ring([(-19, a), (24, a), (24, b), (-19, b)])}
                  for i, (mat, a, b) in enumerate(FILL)]
    d.setdefault("tiles", {}).update({k: {"drop": v} for k, v in TILES.items()})
    return d


# ---------------------------------------------------------------- the buildings above
def surface(gr, south, north):
    """f(points (n, 2)) -> the ground's height once all is in place: the roofs over the mouths, else the engine's."""
    def f(p):
        q, z = ut(p), gr(p)
        for r in (south, north):
            i = np.rint(q[:, 0] - r.u[0]).astype(int)
            j = np.rint(q[:, 1] - r.t[0]).astype(int)
            ok = (i >= 0) & (i < len(r.u)) & (j >= 0) & (j < len(r.t))
            on = np.zeros(len(q), bool)
            on[ok] = (r.open & r.inside)[j[ok], i[ok]]
            z = np.where(on, r.height(q[:, 0], q[:, 1]), z)
        return z
    return f


ZONES = ((-40, 60, -60, 40), (-45, 45, 240, 365))               # (u0, u1, t0, t1) where walls are taken down
REACH = 9.0                                                      # m: more than this above the ground is no cut wall


def lining(P, T):
    """The bake lined its cut with flat pieces along the map's road: a lid 5.5 m up and sides. True for those."""
    tr = P[T]
    n = np.cross(tr[:, 1] - tr[:, 0], tr[:, 2] - tr[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    q, z = ut(tr[:, :, :2]), tr[:, :, 2]
    m = q.mean(1)
    s_, n_ = (m[:, 1] > 3) & (m[:, 1] < 24), (m[:, 1] > 304) & (m[:, 1] < 342)
    turn = -((np.degrees(np.arctan2(n[:, 1], n[:, 0])) + 90) % 180 - 90)
    side = (np.abs(n[:, 2]) < .05) & (turn > 10.5) & (turn < 12.4) & (z.max(1) < np.where(s_, 100.6, 103.1))
    lid = (np.abs(n[:, 2]) > .995) & ((s_ & (np.abs(z.mean(1) - 100.45) < .12)) | (n_ & (np.abs(z.mean(1) - 102.95) < .12)))
    return (np.abs(m[:, 0]) < 21) & (s_ | n_) & (side | lid)


def low_edges(P, T):
    """The open lower edges of the upright triangles: (triangle, its two corners, its normal)."""
    tr = P[T]
    n = np.cross(tr[:, 1] - tr[:, 0], tr[:, 2] - tr[:, 0])
    ln = np.linalg.norm(n, axis=1)
    n /= ln[:, None] + 1e-12
    q = ut(tr.mean(1)[:, :2])
    near = np.zeros(len(T), bool)
    for u0, u1, t0, t1 in ZONES:
        near |= (q[:, 0] > u0) & (q[:, 0] < u1) & (q[:, 1] > t0) & (q[:, 1] < t1)
    _k, inv = np.unique(np.round(P / .02).astype(np.int64), axis=0, return_inverse=True)
    inv = inv.ravel()
    from collections import defaultdict
    use = defaultdict(int)
    for i in np.flatnonzero(near):
        for a in range(3):
            u, v = inv[T[i, a]], inv[T[i, (a + 1) % 3]]
            use[(min(u, v), max(u, v))] += 1
    out = []
    for i in np.flatnonzero(near & (np.abs(n[:, 2]) < .3) & (ln > 1e-5)):
        for a in range(3):
            j, k, o = T[i, a], T[i, (a + 1) % 3], T[i, (a + 2) % 3]
            u, v = inv[j], inv[k]
            if use[(min(u, v), max(u, v))] != 1:
                continue
            d = math.hypot(*(P[k] - P[j])[:2])
            if d < .08 or abs(P[j][2] - P[k][2]) > .3 * d or P[o][2] < min(P[j][2], P[k][2]):
                continue
            out.append((i, j, k, n[i]))
    lo, hi = tr.min(1), tr.max(1)                                 # (not where the wall goes on below in other triangles)
    keep = []
    for i, j, k, nn in out:
        a, b = P[j], P[k]
        pl = np.flatnonzero((n @ nn > .99) & (np.abs((tr[:, 0] - a) @ nn) < .08) & (lo[:, 2] < min(a[2], b[2]) - .05)
                            & (lo[:, 0] < max(a[0], b[0]) + .1) & (hi[:, 0] > min(a[0], b[0]) - .1)
                            & (lo[:, 1] < max(a[1], b[1]) + .1) & (hi[:, 1] > min(a[1], b[1]) - .1))
        on = 0
        for f in (.2, .5, .8):
            p = a + (b - a) * f - (0, 0, .1)
            on += any(inside(tr[t], p) for t in pl)
        if on < 2:
            keep.append((i, j, k, nn))
    return keep


def inside(q, p):
    e1, e2, w = q[1] - q[0], q[2] - q[0], p - q[0]
    d11, d12, d22, w1, w2 = e1 @ e1, e1 @ e2, e2 @ e2, w @ e1, w @ e2
    den = d11 * d22 - d12 * d12
    if den < 1e-10:
        return False
    v, u = (d22 * w1 - d12 * w2) / den, (d11 * w2 - d12 * w1) / den
    return min(u, v, 1 - u - v) > -.01


def walls_down(P, N, UV, C, T, TM, surf, E=None):
    """New triangles under the cut walls: the strip of wall right above each cut is repeated below it. E: the open lower
    edges to take down (vilnius_chunk_repair.py), else the ones over the tunnel."""
    E = low_edges(P, T) if E is None else E
    if not E:
        return None, []
    ends = np.array([[P[j][:2], P[k][:2]] for _i, j, k, _n in E])
    # (the ground at five points of each edge: the lowest counts)
    f = np.linspace(0, 1, 5)
    at = ends[:, None, 0] * (1 - f)[None, :, None] + ends[:, None, 1] * f[None, :, None]
    g = surf(at.reshape(-1, 2)).reshape(-1, 5)
    tr = P[T]
    lo, hi = tr.min(1), tr.max(1)
    nn = np.cross(tr[:, 1] - tr[:, 0], tr[:, 2] - tr[:, 0])
    nn /= np.linalg.norm(nn, axis=1, keepdims=True) + 1e-12
    nP, nN, nUV, nC, nT, nM, done = [], [], [], [], [], [], []
    base = len(P)
    for (i, j, k, n), gg in zip(E, g):
        a, b = P[j], P[k]
        z = min(a[2], b[2])
        if z - gg.min() < .06 or z - gg.min() > REACH:
            continue
        need = max(a[2], b[2]) - gg.min() + .12
        d = b - a
        L = math.hypot(d[0], d[1])
        dd = d / L
        # the wall's own picture above the cut: which triangles of the same plane hold it, one map for all of them
        pl = np.flatnonzero((nn @ n > .995) & (np.abs((tr[:, 0] - a) @ n) < .06) & (TM == TM[i])
                            & (lo[:, 0] < max(a[0], b[0]) + .1) & (hi[:, 0] > min(a[0], b[0]) - .1)
                            & (lo[:, 1] < max(a[1], b[1]) + .1) & (hi[:, 1] > min(a[1], b[1]) - .1) & (hi[:, 2] > z + .05))
        t0 = P[T[i]]

        def bary(ti, pt):
            q = P[T[ti]]
            e1, e2, w = q[1] - q[0], q[2] - q[0], pt - q[0]
            d11, d12, d22, w1, w2 = e1 @ e1, e1 @ e2, e2 @ e2, w @ e1, w @ e2
            den = d11 * d22 - d12 * d12
            if den < 1e-10:
                return None
            v, u = (d22 * w1 - d12 * w2) / den, (d11 * w2 - d12 * w1) / den
            return np.array([1 - v - u, v, u])

        def uv_at(pt, strict=True):
            for ti in pl:
                w = bary(ti, pt)
                if w is not None and w.min() > -.02:
                    return w @ UV[T[ti]], (None if C is None else w @ C[T[ti]].astype(float))
            return None
        up = np.array([0, 0, 1.0])
        mid = (a + b) / 2
        best = None
        slant = abs(a[2] - b[2]) > .25
        for h in () if slant else (need, need / 2, need / 3, 2.8, 1.4, .7, .35):
            if h > need + 1e-6 or h < .3:
                continue
            pts = [a + dd * .02 * L + up * .02, b - dd * .02 * L + up * .02, b - dd * .02 * L + up * h, a + dd * .02 * L + up * h]
            r = [uv_at(p) for p in pts]
            if any(x is None for x in r):
                continue
            m_ = uv_at(mid + up * h / 2)
            avg = sum(x[0] for x in r) / 4                        # (one flat map over the strip: no seam in it)
            if m_ is None or np.abs(m_[0] - avg).max() > .004:
                continue
            best = (h, r)
            break
        if best is None:                                          # (no whole strip above: the edge's own colours drawn down)
            r0 = (UV[j], None if C is None else C[j].astype(float)), (UV[k], None if C is None else C[k].astype(float))
            c = t0.mean(0)
            w = bary(i, mid * .6 + c * .4)
            uvm = w @ UV[T[i]]
            best = (need, [(r0[0][0] * .7 + uvm * .3, r0[0][1]), (r0[1][0] * .7 + uvm * .3, r0[1][1]),
                           (r0[1][0], r0[1][1]), (r0[0][0], r0[0][1])])
        h, r = best
        if slant:                                                 # (a slanting cut: one piece down to a level foot)
            zz = gg.min() - .12
            nP += [np.array([a[0], a[1], zz]), np.array([b[0], b[1], zz]), b, a]
            nN += [n] * 4
            nUV += [x[0] for x in r]
            if C is not None:
                nC += [x[1] for x in r]
            nT += [(base, base + 1, base + 2), (base, base + 2, base + 3)]
            nM += [TM[i]] * 2
            base += 4
            done.append((a, b, float(gg.min()), False))
            continue
        s = 0.0
        while s < need - 1e-6:
            hh = min(h, need - s)
            q = [a - up * (s + hh), b - up * (s + hh), b - up * s, a - up * s]
            f1 = 1 - hh / h                                       # (a part of the strip: its upper part stays at the top)
            uvq = [r[0][0] + (r[3][0] - r[0][0]) * f1, r[1][0] + (r[2][0] - r[1][0]) * f1, r[2][0], r[3][0]]
            nP += q
            nN += [n] * 4
            nUV += uvq
            if C is not None:
                nC += [r[0][1], r[1][1], r[2][1], r[3][1]]
            # same front as the wall's: corners j -> k run along its triangle, below them the quad turns with it
            nT += [(base, base + 1, base + 2), (base, base + 2, base + 3)]
            nM += [TM[i]] * 2
            base += 4
            s += hh
        done.append((a, b, float(gg.min()), h >= need - 1e-6))
    if not nP:
        return None, []
    nT = np.array(nT)
    nT -= len(P)
    out = (np.array(nP), np.array(nN), np.array(nUV), None if C is None else np.clip(np.rint(np.array(nC)), 0, 255).astype(np.uint8),
           nT, np.array(nM))
    return out, done


# ---------------------------------------------------------------- the three tests
def engine_ground(gr, off=(0.0, 0.0)):
    """(cell corners x, y; cut) of the engine's 1 m squares, laid `off` from ours, with the mouths' cuts made as
    vilniusholes.lua makes them: every square a polygon touches."""
    ny, nx = gr.h.shape
    X, Y = np.meshgrid(np.arange(nx - 3) + gr.x0 + 1 + off[0], np.arange(ny - 3) + gr.y0 + 1 + off[1])
    cut = np.zeros(X.shape, bool)
    f = np.linspace(0, 1, 6)
    for _i, p in mouth_cuts():
        for a in f:
            for b in f:
                q = ut(np.stack([X + a, Y + b], -1))
                cut |= in_poly(q[..., 0], q[..., 1], p)
    return X, Y, cut


def ground_tris(gr, off=(0.0, 0.0)):
    X, Y, cut = engine_ground(gr, off)
    X, Y = X[~cut], Y[~cut]

    def c(a, b):
        p = np.stack([X + a, Y + b], -1)
        return np.concatenate([p, gr(p)[:, None]], 1)
    p00, p10, p11, p01 = c(0, 0), c(1, 0), c(1, 1), c(0, 1)
    return np.concatenate([np.stack([p00, p10, p11], 1), np.stack([p00, p11, p01], 1)])


def test_clear(tris, names):
    """What stands in a car's or a lorry's way: 0.3 to 4.5 m over the road, over all lanes, 45 m out of each mouth."""
    lo, hi = tris.min(1), tris.max(1)
    hits = {}
    st = np.arange(-45.0, 397.0, 4.0)
    for bore in (0, 1):
        def line(t):
            tt = min(max(t, 0.0), 352.0)
            w = walls(tt)
            a, b = (w[0], w[1]) if bore == 0 else (w[2], w[3])
            if t < 0 or t > 352:
                a, b = (max(a, -13.4), min(b, -.8)) if bore == 0 else (max(a, .8), b)
                if t > 352:
                    a = max(a, -15.2)
            z = float(GR(xy((a + b) / 2, t))) if (t < -2 or t > 354) else (w[4] if bore == 0 else w[5])
            return a + .75, b - .75, z
        for t0, t1 in zip(st, st[1:]):
            a0, b0, z0 = line(t0)
            a1, b1, z1 = line(t1)
            box = np.array([p3(u, t, z) for u, t, z in ((a0, t0, z0), (b0, t0, z0), (a1, t1, z1), (b1, t1, z1))])
            k = np.flatnonzero((lo <= box.max(0) + (0, 0, 4.6)).all(1) & (hi >= box.min(0) + (0, 0, .2)).all(1))
            if not len(k):
                continue
            v0, e1, e2 = tris[k, 0], tris[k, 1] - tris[k, 0], tris[k, 2] - tris[k, 0]
            for f in np.linspace(0, 1, 25):
                for h in (.35, .8, 1.5, 2.2, 3.0, 3.8, 4.5):
                    o = np.array(p3(a0 + (b0 - a0) * f, t0, z0 + h))
                    d = np.array(p3(a1 + (b1 - a1) * f, t1, z1 + h)) - o
                    pv = np.cross(d, e2)
                    det = (e1 * pv).sum(1)
                    ok = np.abs(det) > 1e-9
                    inv = 1 / np.where(ok, det, 1)
                    tv = o - v0
                    u = (tv * pv).sum(1) * inv
                    qv = np.cross(tv, e1)
                    v = (qv @ d) * inv
                    s = (e2 * qv).sum(1) * inv
                    for i in k[ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (s >= 0) & (s <= 1)]:
                        key = (names[i], bore, int(t0))
                        hits[key] = hits.get(key, 0) + 1
    return hits


def test_ground(gr, P, T, M, step=.25):
    """Places over the tunnel where one looks down through the ground into it, for the engine's squares laid four ways."""
    lid = np.isin(M, [NAMES.index(n) for n in ("gv_asphalt", "gv_paving", "gv_grass", "gv_concrete")])
    tr = P[T[lid]]
    q = ut(tr[:, :, :2])
    us, ts = np.arange(-30, 24, step) + .01, np.arange(-.3, 353.0, step) + .01
    top = np.full((len(ts), len(us)), -1e9)
    for a, z in zip(q, tr[:, :, 2]):
        i0, i1 = np.searchsorted(us, a[:, 0].min()), np.searchsorted(us, a[:, 0].max())
        j0, j1 = np.searchsorted(ts, a[:, 1].min()), np.searchsorted(ts, a[:, 1].max())
        if i1 <= i0 or j1 <= j0:
            continue
        U, V = np.meshgrid(us[i0:i1], ts[j0:j1])
        det = (a[1, 1] - a[2, 1]) * (a[0, 0] - a[2, 0]) + (a[2, 0] - a[1, 0]) * (a[0, 1] - a[2, 1])
        if abs(det) < 1e-9:
            continue
        w0 = ((a[1, 1] - a[2, 1]) * (U - a[2, 0]) + (a[2, 0] - a[1, 0]) * (V - a[2, 1])) / det
        w1 = ((a[2, 1] - a[0, 1]) * (U - a[2, 0]) + (a[0, 0] - a[2, 0]) * (V - a[2, 1])) / det
        ok = (w0 >= -1e-6) & (w1 >= -1e-6) & (w0 + w1 <= 1 + 1e-6)
        zz = np.where(ok, w0 * z[0] + w1 * z[1] + (1 - w0 - w1) * z[2], -1e9)
        top[j0:j1, i0:i1] = np.maximum(top[j0:j1, i0:i1], zz)
    U, V = np.meshgrid(us, ts)
    inside = (V > front_s(U) + .02) & (V < front_n(U) - .02)
    w = walls_grid(V)
    over = inside & (U > w[0] - .3) & (U < w[3] + .3)
    ceil = np.where(U < (w[1] + w[2]) / 2, w[4], w[5]) + 3.5
    out = []
    p = xy(U, V)
    for off in ((0, 0), (.37, .21), (.7, .55), (.13, .86)):
        X, Y, cut = engine_ground(gr, off)
        i, j = np.floor(p[..., 0] - X[0, 0]).astype(int), np.floor(p[..., 1] - Y[0, 0]).astype(int)
        z = np.where(cut[j, i], -1e9, gr(p))
        z = np.maximum(z, top)
        gap = inside & (z < -1e8) | over & (z < ceil)
        out.append((int(gap.sum()), [tuple(np.round((U[gap][k], V[gap][k]), 1)) for k in range(0, gap.sum(), max(1, gap.sum() // 6))]))
    return out


GR = None


def test_walls(P, T, surf, limit=REACH):
    """Walls near the tunnel whose foot hangs in the air: (corner, corner, how far)."""
    E = low_edges(P, T)
    if not E:
        return []
    mid = np.array([(P[j] + P[k]) / 2 for _i, j, k, _n in E])
    gap = mid[:, 2] - surf(mid[:, :2])
    return [(P[E[i][1]].round(1).tolist(), P[E[i][2]].round(1).tolist(), round(float(gap[i]), 2)) for i in np.flatnonzero((gap > .1) & (gap < limit))]


# ---------------------------------------------------------------- installing it
def _write(path, raw):
    with open(path + ".tmp", "wb") as f:
        f.write(raw)
    os.replace(path + ".tmp", path)


def _json(path, change):
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    change(d)
    _write(path, json.dumps(d, indent=1, ensure_ascii=False).encode("utf-8"))


def materials(d):
    """Our surfaces: the game's own textures as the CUP model wears them, in this place's greys."""
    import vilnius_cup_textures as ct
    for name, (like, want, _s, ground) in MATS.items():
        e = json.loads(json.dumps(d[like]))
        e.update(name=name, mapTo=name, persistentId="vilnius-lm-" + name)
        if want:
            mean = ct.SRC[ct.LOOK[like][0]][2]
            e["Stages"][0]["baseColorFactor"] = [round(min(1.0, w / (c / 255.0)), 3) for w, c in zip(want, mean)] + [1.0]
        if ground:
            e["groundmodelName"] = ground
        d[name] = e


def encode(m):
    import cdae
    P, N, UV, T, M = m.arrays()
    solid = ~np.isin(M, [NAMES.index("gv_steel"), NAMES.index("gv_light")])
    Tc, cols = T[solid], []
    for k in range(0, len(Tc), 400):
        used, t = np.unique(Tc[k:k + 400], return_inverse=True)
        cols.append((P[used], t.reshape(-1, 3), np.zeros(len(t.reshape(-1, 3)), np.int64)))
    return cdae.encode(P, T, normals=N, uvs=UV, material=NAMES, tri_materials=M, object_name="landmark", collisions=cols,
                       packed=False), int(solid.sum())


def main():
    import cdae
    import vilnius_passthroughs as vpt
    global GR
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="build and test, write nothing")
    a = ap.parse_args()
    gr = GR = Ground()
    m, south, north, _runs = build(gr)
    P, N, UV, T, M = m.arrays()
    surf = surface(gr, south, north)
    raw, solid = encode(m)
    print("1 of 4  tunnel: %d triangles, %d of them solid, %.1f MB" % (len(T), solid, len(raw) / 1e6))
    tris, names, new, bad = [ground_tris(gr), P[T]], ["ground"] * 0, {}, 0
    names = ["ground"] * len(tris[0]) + [NAMES[i] for i in M]
    for c in CHUNKS:
        path = os.path.join(LOD2, c + ".cdae")
        p, n, uv, col_, t, tm, mats = vpt.chunk_read(path)
        gone = lining(p, t)
        if gone.sum() < 50:                                       # (done before: a few pieces of our own strips look like it)
            gone[:] = False
        t, tm = t[~gone], tm[~gone]
        add, done = walls_down(p, n, uv, col_, t, tm, surf)
        if add is not None:
            t = np.vstack([t, add[4] + len(p)])
            tm = np.concatenate([tm, add[5]])
            p, n, uv = np.vstack([p, add[0]]), np.vstack([n, add[1]]), np.vstack([uv, add[2]])
            col_ = None if col_ is None else np.vstack([col_, add[3]])
        hang = test_walls(p, t, surf)
        bad += len(hang)
        print("2 of 4  %s: %d walls taken down to the ground, %d pieces of the old cut's lining out, %d walls still short"
              % (c, len(done), gone.sum(), len(hang)))
        for h in hang[:5]:
            print("        short:", h)
        tris.append(p[t])
        names += [c] * len(t)
        if gone.any() or done:
            used, tt = np.unique(t, return_inverse=True)
            nn = n[used] / np.maximum(np.linalg.norm(n[used], axis=1, keepdims=True), 1e-9)
            new[path] = cdae.encode(p[used].astype(np.float32), tt.reshape(-1, 3).astype(np.int32), normals=nn.astype(np.float32),
                                    uvs=uv[used].astype(np.float32), material=mats, tri_materials=np.asarray(tm).astype(np.int32),
                                    colors=None if col_ is None else col_[used], close=False, split_drawn=len(used) > cdae.VERTS_MAX)
    hits = test_clear(np.concatenate(tris), names)
    gaps = test_ground(gr, P, T, M)
    print("3 of 4  in the road's way (0.35 to 4.5 m up, 45 m out of each mouth): %s" % (hits or "nothing"))
    print("        places without ground over the tunnel: %s" % ", ".join(str(g[0]) for g in gaps))
    ok = not hits and not bad and not any(g[0] for g in gaps)
    if a.check or not ok:
        print("4 of 4  " + ("all tests passed, nothing written" if ok else "TESTS FAILED, nothing written"))
        return 0 if ok else 1
    lm = os.path.join(LOD2, "landmarks")
    _write(os.path.join(LOD2, *FILE.split("/")), raw)
    _json(os.path.join(lm, "vilnius_landmark_models.materials.json"), materials)
    _json(os.path.join(LOD2, "terrain_holes.json"), holes_json)
    lo, hi = P[:, :2].min(0), P[:, :2].max(0)

    def manifest(d):
        old = {e["id"]: e for e in d["landmarks"]}
        d["landmarks"] = [e for e in d["landmarks"] if e["id"] != ID] + [{
            "id": ID, "file": FILE, "origin_m": [round(float(v), 2) for v in lo],
            "size_m": round(float((hi - lo).max()), 2), "collide": True, "version": old.get(ID, {}).get("version", 0) + 1}]
    _json(os.path.join(LOD2, "landmarks_manifest.json"), manifest)
    for path, raw in new.items():
        _write(path, raw)
        for q in vpt._temp_dirs():                                # (the engine's own copy of the older chunk would be shown)
            q = os.path.join(q, os.path.basename(path))
            if os.path.isfile(q):
                os.replace(q, q + ".old")
    print("4 of 4  installed, the next start of the game shows it")
    return 0


if __name__ == "__main__":
    sys.exit(main())
