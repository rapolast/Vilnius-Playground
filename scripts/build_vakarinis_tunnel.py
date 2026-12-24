#!/usr/bin/env python3
"""The Vakarinis aplinkkelis underpass (54.6747 N 25.1961 E) as one model of our own.

The map draws each carriageway's tunnel by itself. Here the two run together (27 m apart at the south end, 17 m at the
north), so the walls and wing walls of one tube stood across the lanes of the other. In reality it is one flat concrete deck
over both roads with a row of slanted columns between them (street photos 2024-2026).

    python scripts/build_vakarinis_tunnel.py [--check]          safe to repeat

  1  landmarks/vak_tunnel.cdae   ribbed side walls, ceiling with beams and lamps, the columns, guard rails, one deck edge
                                 with its railing per end, the ground carried up to it
  2  terrain_holes.json          the engine's ground cut in the two mouths, whole over the roof; the map's own tunnel part
                                 of the two road tiles left out
The road itself (decks, markings) stays the map's. --check builds and tests, and writes nothing.
The same way of building as build_gv_tunnel.py, whose tools it uses. Undo: _backup_before_claude_fixes/round_vakarinis_tunnel
"""
import argparse
import json
import math
import os
import sys

import numpy as np

import build_gv_tunnel as gv

ID = "vak_tunnel"
GROUND = os.path.join(gv.ROOT, "..", "data", "lithuania", "city", "vakarinis_tunnel_ground.npz")
TILES = {"g17_74709_41662": {"drop": ["tunnel"]},
         # (props: a street lamp of the road above that stood in the air before the south mouth)
         "g17_74709_41663": {"drop": ["tunnel"], "props": [[31.9, -46.2], [32.1, -43.5]]}}
# (u, t): metres to the east and north of this point (the middle of road tile 74709_41663), on the ellipsoid
LAT, LON = 54.674625036675, 25.195770263671875
_E2 = 0.00669437999014
_s = math.sin(math.radians(LAT))
_N = gv.R_E / math.sqrt(1 - _E2 * _s * _s)
_M = gv.R_E * (1 - _E2) / (1 - _E2 * _s * _s) ** 1.5
SCALE = np.array([gv.R_E * math.cos(math.radians(gv.LAT0)) / (_N * math.cos(math.radians(LAT))), gv.R_E / _M])
O = np.array([math.radians(LON - gv.LON0) * gv.R_E * math.cos(math.radians(gv.LAT0)), math.radians(LAT - gv.LAT0) * gv.R_E])


def ut(xy):
    return (np.asarray(xy, float)[..., :2] - O) / SCALE


def xy(u, t):
    u, t = np.broadcast_arrays(np.asarray(u, float), np.asarray(t, float))
    return O + np.stack([u, t], -1) * SCALE


gv.ut, gv.xy, gv.D, gv.R = ut, xy, np.array([0.0, 1.0]), np.array([1.0, 0.0])      # (its tools, laid over this place)
gv.NAMES = gv.NAMES + ["vak_red"]
gv.MATS["vak_red"] = ("cup_concrete", (.60, .33, .27), 4.0, "CONCRETE")
p3 = gv.p3


def line(rows):
    a = np.array(rows, float)
    return lambda t: np.interp(t, a[:, 0], a[:, 1])


# the map's two decks, measured 2026-12-23: the outer edges, the inner ones, the roads' heights
WEST = line([(-55, -.55), (-44.3, -.31), (-23.6, .24), (-2.9, .79), (13.8, 1.16), (30.1, 1.31), (49.8, .98), (69.5, .09), (87.8, -1.12),
             (100.3, -2.1), (110, -2.9)])
EAST = line([(-55, 43.8), (-46.3, 43.09), (-28.4, 41.59), (-14.2, 40.4), (9.5, 38.46), (33.3, 36.51), (45.2, 35.53), (59.2, 34.38),
             (67.7, 33.66), (85.1, 32.2), (100, 30.9), (110, 30.1)])
SW_IN = line([(-55, 15.4), (-44.75, 15.68), (-24.1, 16.23), (-3.4, 16.78), (6, 17.8), (13.5, 19.0), (30, 19.0), (43.8, 18.3), (66.3, 16.9),
              (87.7, 15.3), (100, 14.6), (110, 14.0)])
NB_IN = line([(-55, 27.8), (-47.7, 27.15), (-37, 26.25), (-15.7, 24.46), (8.1, 21.52), (16.8, 19.36), (31.8, 18.82), (43.8, 18.3),
              (66.3, 16.9), (87.7, 15.3), (100, 14.6), (110, 14.0)])
Z_SB = line([(-54, 126.47), (-50, 126.6), (-44.5, 126.66), (-41.1, 126.83), (-19.7, 127.87), (1.2, 128.89), (20.1, 129.81), (35.1, 130.54),
             (50, 131.27), (65, 132.0), (81.9, 132.82), (101, 133.75), (108, 133.88), (112, 133.92)])
Z_NB = line([(-54, 125.82), (-50, 125.92), (-47, 126.06), (-30.7, 127.04), (-10.9, 128.24), (8.9, 129.44), (28.7, 130.64), (48.5, 131.83),
             (67.7, 133.0), (84.8, 134.03), (99.7, 134.94), (104, 135.09), (112, 135.11)])
INSET = .3                      # the walls stand this far in from the decks' edges
FASCIA, RAIL = .35, 1.05        # the deck edge's parapet over the ground, the railing on it
HALF = .8                       # half the width of the strip between the roads
BAY = 8.0                       # the columns' repeat


def front_s(u):
    return -41.7 - .045 * (np.asarray(u, float) - 4.0)


def front_n(u):
    return 98.4 + .085 * np.asarray(u, float)


gv.front_s, gv.front_n = front_s, front_n
S0, S1 = float(front_s(21)), float(front_n(15))


def mid(t):
    return (SW_IN(t) + NB_IN(t)) / 2


def floor(u, t):
    """The roads' surface at (u, t), carried across the strip between them."""
    a, b = np.minimum(SW_IN(t), mid(t) - .05), np.maximum(NB_IN(t), mid(t) + .05)
    f = np.clip((np.asarray(u, float) - a) / (b - a), 0, 1)
    return Z_SB(t) * (1 - f) + Z_NB(t) * f


def walls(t):
    return float(WEST(t)) + INSET, float(EAST(t)) - INSET


class Lid:
    """The ground over the tunnel once all is built: the mouths' own pieces, else the engine's."""

    def __init__(self, gr):
        self.gr = gr
        cuts = dict(mouth_cuts())
        roof_s, roof_n = line([(-16, 136.4), (2, 136.1), (14, 135.5), (26, 134.95), (38, 134.4), (50, 133.7), (62, 133.2)]), 140.0

        def least(U, T_):
            return np.where((U > WEST(T_) - .5) & (U < EAST(T_) + .5), floor(U, T_) + 5.6, -1e9)
        self.s = gv.Roof(gr, -20, 62, -58, -28, roof_s(np.arange(-20, 62.5))[None] - .5, front_s,
                         lambda U, T_: gv.in_poly(U, T_, cuts["vak_south"], 1.5), least)
        self.n = gv.Roof(gr, -16, 46, 84, 108, roof_n - .35, front_n,
                         lambda U, T_: gv.in_poly(U, T_, cuts["vak_north"], 1.5), least)

    def __call__(self, u, t):
        u, t = np.broadcast_arrays(np.asarray(u, float), np.asarray(t, float))
        z = self.gr(xy(u, t))
        for r in (self.s, self.n):
            m = (u >= r.u[0]) & (u <= r.u[-1]) & (t >= r.t[0]) & (t <= r.t[-1])
            z = np.where(m, r.height(u, t), z)
        return z


def mouth_cuts():
    """The squares of the engine's ground that stand in the mouths, in (u, t): the only ones cut."""
    s = [(-11, -9.0), (-1.2, -9.0), (-.6, -6.0), (43.6, -6.0), (43.9, -14.0), (57, -14.0), (57, 3.4), (-11, 3.4)]
    n = [(-2.6, -6.0), (32.0, -6.0), (32.0, 4.0), (-2.6, 4.0)]
    return [("vak_south", [(u, float(front_s(u)) + k) for u, k in s]), ("vak_north", [(u, float(front_n(u)) + k) for u, k in n])]


def ceiling(lid, u, t):
    """1.5 m under the ground above, less where that would leave under 5.3 m over the road."""
    t = min(max(t, float(front_s(u)) + .3), float(front_n(u)) - .3)
    top = min(float(lid(u + a, t + b)) for a in (-1, 0, 1) for b in (-1, 0, 1))
    return min(top - .42, max(top - 1.5, float(floor(u, t)) + 5.3))


def stations():
    return [None] + list(np.arange(-39.0, 97.0, 3.0)) + [None]


class Build(gv.Mesh):
    def __init__(self):
        super().__init__()
        self.solid = []

    def poly(self, pts, mat, face, col=True):
        n = len(self.M)
        super().poly(pts, mat, face)
        if len(self.M) > n:
            self.solid.append(np.full(len(self.M[-1]), col and mat not in ("gv_steel", "gv_light")))

    def bar(self, a, b, side, up, mat, col=True):
        """A beam from a to b (points), half sizes `side` and `up` (vectors)."""
        a, b, s, h = (np.asarray(v, float) for v in (a, b, side, up))
        c = [s + h, s - h, -s - h, h - s]
        for i in range(4):
            j = (i + 1) % 4
            self.poly([a + c[i], a + c[j], b + c[j], b + c[i]], mat, c[i] + c[j], col)


def build(gr):
    m, lid = Build(), Lid(gr)
    ts = stations()
    rows = []
    for k, t in enumerate(ts):
        f = (front_s if k == 0 else front_n) if t is None else (lambda u, t=t: np.full_like(np.asarray(u, float), t))
        ref = (S0 if k == 0 else S1) if t is None else t
        a, d = walls(ref)
        a, d = walls(float(f(a)))[0], walls(float(f(d)))[1]
        c = float(mid(ref))
        us = [a, (a + c) / 2, c, (c + d) / 2, d]
        rows.append([(u, float(f(u)), float(floor(u, float(f(u)))), ceiling(lid, u, float(f(u)))) for u in us])
    for p, q in zip(rows, rows[1:]):
        for i, s in ((0, 1), (4, -1)):                             # side walls
            (u0, t0, f0, c0), (u1, t1, f1, c1) = p[i], q[i]
            m.quad(p3(u0, t0, f0 - .9), p3(u1, t1, f1 - .9), p3(u1, t1, c1), p3(u0, t0, c0), "gv_wall", (s, 0, 0))
            n = max(1, int(round((t1 - t0) / 1.5)))                # ... ribbed
            for j in range(n):
                g = (j + .5) / n
                u, t, z0, z1 = (x + (y - x) * g for x, y in zip(p[i], q[i]))
                rib(m, u, t, z0 - .3, z1, s)
            k = .55 * s                                            # a kerb and a guard rail along it
            m.quad(p3(u0, t0, f0 + .14), p3(u1, t1, f1 + .14), p3(u1 + k, t1, f1 + .14), p3(u0 + k, t0, f0 + .14), "gv_concrete", (0, 0, 1))
            m.quad(p3(u0 + k, t0, f0 - .3), p3(u1 + k, t1, f1 - .3), p3(u1 + k, t1, f1 + .14), p3(u0 + k, t0, f0 + .14), "gv_concrete", (s, 0, 0))
            rail(m, (u0 + k * .8, t0, f0 + .14), (u1 + k * .8, t1, f1 + .14), s)
        for i in range(4):                                         # ceiling
            A, B, C_, E_ = p[i], p[i + 1], q[i + 1], q[i]
            for tri in ((A, B, C_), (A, C_, E_)):
                m.poly([p3(v[0], v[1], v[3]) for v in tri], "gv_ceiling", (0, 0, -1))
        if p is not rows[0]:                                       # beams across it, two rows of lamps a road
            for g in ((0.0, .5) if q is not rows[-1] else (0.0,)):
                r = [tuple(x + (y - x) * g for x, y in zip(v, w)) for v, w in zip(p, q)]
                for A, B in zip(r, r[1:]):
                    h = [min(.42, max(.1, v[3] - v[2] - 4.85)) for v in (A, B)]
                    lo = [p3(v[0], v[1], v[3] - x) for v, x in zip((A, B), h)]
                    hi = [p3(v[0], v[1], v[3]) for v in (A, B)]
                    for o, face in ((-.16, (0, -1, 0)), (.16, (0, 1, 0))):
                        w = np.array([0, o, 0])
                        m.poly([lo[0] + w, lo[1] + w, hi[1] + w, hi[0] + w], "gv_ceiling", face, False)
                    w = np.array([0, .16, 0])
                    m.poly([lo[0] - w, lo[1] - w, lo[1] + w, lo[0] + w], "gv_ceiling", (0, 0, -1), False)
            for (A, B), (E_, C_) in ((p[0:2], q[0:2]), (p[1:3], q[1:3]), (p[2:4], q[2:4]), (p[3:5], q[3:5])):
                g = .6 if A is p[0] or A is p[2] else .4
                u, z = A[0] + (B[0] - A[0]) * g, A[3] + (B[3] - A[3]) * g
                z1 = E_[3] + (C_[3] - E_[3]) * g
                t = A[1] + .45
                z = z + (z1 - z) * .25 - .12
                m.poly([p3(u - .17, t, z), p3(u + .17, t, z), p3(u + .17, t + .7, z), p3(u - .17, t + .7, z)], "gv_light", (0, 0, -1))
                m.bar(p3(u, t, z + .07), p3(u, t + .7, z + .07), (.17, 0, 0), (0, 0, .068), "gv_steel")
    middle(m, lid)
    patches(m, gr)
    edge(m, gr, lid, lid.s, front_s, rows[0], -1)
    edge(m, gr, lid, lid.n, front_n, rows[-1], 1)
    lid.s.draw(m, lambda u, t: "gv_asphalt" if -40.9 < t < -35.5 else "gv_grass")
    lid.n.draw(m, lambda u, t: "gv_grass")
    return m, lid


def rib(m, u, t, z0, z1, s, axis=0, w=.28, d=.24):
    """One upright rib on a wall that looks to `s` along u (axis 0) or t (axis 1). Drawn only: the wall is what is solid."""
    q = [(-w, 0), (-w * .6, d), (w * .6, d), (w, 0)]
    pt = [(u + s * b, t + a) if axis == 0 else (u + a, t + s * b) for a, b in q]
    for (a, b), face in zip(zip(pt, pt[1:]), ((0, -1), (s, 0), (0, 1))):
        face = face if axis == 0 else face[::-1]
        m.poly([p3(*a, z0), p3(*b, z0), p3(*b, z1), p3(*a, z1)], "gv_concrete", (*face, 0), False)


def rail(m, a, b, s, solid=False):
    """A steel guard rail over a line, its face to `s` along u."""
    A, B = p3(*a), p3(*b)
    for z0, z1, o in ((.44, .56, .05), (.56, .62, .0), (.62, .74, .05)):
        w = np.array([s * o, 0, 0])
        m.poly([A + w + (0, 0, z0), B + w + (0, 0, z0), B + w + (0, 0, z1), A + w + (0, 0, z1)], "gv_steel", (s, 0, 0))
        m.poly([A - .3 * w + (0, 0, z0), B - .3 * w + (0, 0, z0), B - .3 * w + (0, 0, z1), A - .3 * w + (0, 0, z1)], "gv_steel", (-s, 0, 0))
    m.bar(A, A + np.array([0, 0, .7]), (.05, 0, 0), (0, .05, 0), "gv_steel")


def middle(m, lid):
    """The strip between the roads: its ground, a kerb, the rails and the slanted columns under a long beam."""
    ts = [float(front_s(21)) - 1.0] + list(np.arange(-40.0, 98.5, 2.0)) + [S1 + 1.0]
    P = []
    for t in ts:
        c = float(mid(t))
        a, b = min(float(SW_IN(t)) - .15, c - HALF), max(float(NB_IN(t)) + .15, c + HALF)
        P.append((t, a, b, float(Z_SB(t)), float(Z_NB(t)), c))
    for p, q in zip(P, P[1:]):
        top = [max(v[3], v[4]) + .16 if v[2] - v[1] < 2.5 else None for v in (p, q)]
        z = [((v[3] + .16, v[4] + .16) if h is None else (h, h)) for v, h in zip((p, q), top)]
        m.quad(p3(p[1], p[0], z[0][0]), p3(p[2], p[0], z[0][1]), p3(q[2], q[0], z[1][1]), p3(q[1], q[0], z[1][0]), "gv_concrete", (0, 0, 1))
        m.quad(p3(p[1], p[0], p[3] - .4), p3(q[1], q[0], q[3] - .4), p3(q[1], q[0], z[1][0]), p3(p[1], p[0], z[0][0]), "gv_concrete", (-1, 0, 0))
        m.quad(p3(p[2], p[0], p[4] - .4), p3(q[2], q[0], q[4] - .4), p3(q[2], q[0], z[1][1]), p3(p[2], p[0], z[0][1]), "gv_concrete", (1, 0, 0))
        for i, s, e in ((1, -1, .2), (2, 1, -.2)):
            k = 0 if i == 1 else 1
            A, B = (p[i] + e, p[0], z[0][k]), (q[i] + e, q[0], z[1][k])
            rail(m, A, B, s)
            m.quad(p3(A[0], A[1], A[2]), p3(B[0], B[1], B[2]), p3(B[0], B[1], B[2] + .74), p3(A[0], A[1], A[2] + .74), "gv_steel", (s, 0, 0))
            m.solid[-1][:] = True                                  # (cars stop at the rail, not at a column behind it)
            m.poly([p3(A[0], A[1], A[2]), p3(B[0], B[1], B[2]), p3(B[0], B[1], B[2] + .02), p3(A[0], A[1], A[2] + .02)], "gv_steel", (-s, 0, 0))
    for v, f in ((P[0], -1), (P[-1], 1)):                          # its two ends
        m.quad(p3(v[1], v[0], v[3] - .5), p3(v[2], v[0], v[4] - .5), p3(v[2], v[0], v[4] + .16), p3(v[1], v[0], max(v[3] + .16, v[4] + .16 if v[2] - v[1] < 2.5 else 0)),
               "gv_concrete", (0, f, 0))
    n = int(round((S1 - S0 - 2.0) / BAY))
    step = (S1 - S0 - 2.0) / n

    def foot(t):
        return np.array(p3(float(mid(t)), t, max(float(floor(mid(t) - .3, t)), float(floor(mid(t) + .3, t))) - .1))

    def head(t):
        c = float(mid(t))
        return np.array(p3(c, t, ceiling(lid, c, t) - .3))
    for k in range(n):
        t = S0 + 1.0 + k * step
        mat = "vak_red" if k == 0 or k == n - 1 else "gv_wall"
        for a, b in ((t + .5, t + step / 2 - .3), (t + step - .5, t + step / 2 + .3)):
            A, B = foot(a), head(b)
            v = (B - A) / np.linalg.norm(B - A)
            m.bar(A, B, (.33, 0, 0), .42 * np.cross(v, (1, 0, 0)), mat)
    q = [S0 + .3] + list(np.arange(-39, 98, 6.0)) + [S1 - .3]
    for a, b in zip(q, q[1:]):
        m.bar(head(a) - (0, 0, .05), head(b) - (0, 0, .05), (.5, 0, 0), (0, 0, .3), "gv_wall")


def off_poly(u, t, poly):
    """Metres from (u, t) to the polygon's outline, negative outside it."""
    p, x = np.asarray(poly, float), np.stack([np.asarray(u, float), np.asarray(t, float)], -1)
    d = np.full(x.shape[:-1], 1e9)
    for a, b in zip(p, np.roll(p, -1, 0)):
        f = np.clip(((x - a) @ (b - a)) / ((b - a) @ (b - a)), 0, 1)
        d = np.minimum(d, np.hypot(*np.moveaxis(x - a - f[..., None] * (b - a), -1, 0)))
    return np.where(gv.in_poly(u, t, p), d, -d)


def patches(m, gr):
    """The floor where the engine's ground is cut before the mouths: on the roads just under the road's own skin, beside
    them the banks as the laser scan has them (the map leaves lumps of the old roof there), at the cut's edge the engine's."""
    raw = Ground(GROUND, "raw")
    cuts = dict(mouth_cuts())
    for poly, front, out, far in ((cuts["vak_south"], front_s, -1, 20), (cuts["vak_north"], front_n, 1, 8)):
        us = np.arange(math.floor(min(p[0] for p in poly)) - 2.0, max(p[0] for p in poly) + 3.0)
        ks = np.r_[np.arange(far, 0.5, -1.0), 0.0, -1.0, -2.0, -3.0]
        U, K = np.meshgrid(us, ks)
        T_ = front(U) + out * K
        d = off_poly(U, T_, poly)
        w = np.clip(d / 2.5, 0, 1)
        p = xy(U, T_)
        out_ = xy(U, front(U) + out * np.maximum(K, 2.6))                   # (nearer the scan has the deck's edge in it)
        bank = gr(p) * (1 - w) + np.minimum(raw(p), raw(out_)) * w - np.where(d < -1.0, .15, 0.0)
        side = np.clip(np.maximum(WEST(T_) - .6 - U, U - EAST(T_) - .6) / 1.2, 0, 1)       # 0 on the roads, 1 on the banks
        z = (floor(U, T_) - .035 - np.where(d < -1.0, .1, 0.0)) * (1 - side) + bank * side
        for j in range(len(ks) - 1):
            for i in range(len(us) - 1):
                if d[j:j + 2, i:i + 2].max() < -1.6 or ks[j] <= 0 and side[j:j + 2, i:i + 2].max() > 0:
                    continue
                c = [p3(U[a, b], T_[a, b], z[a, b]) for a, b in ((j, i), (j, i + 1), (j + 1, i + 1), (j + 1, i))]
                mat = "gv_grass" if side[j:j + 2, i:i + 2].mean() > .3 else "gv_asphalt"
                m.poly(c[:3], mat, (0, 0, 1))
                m.poly([c[0], c[2], c[3]], mat, (0, 0, 1))


def reach(gr, lid, front, out, side):
    """How far the deck edge goes past a side wall: until the ground before it is up at its top."""
    raw = Ground(GROUND, "raw")
    u = walls(float(front(0 if side < 0 else 40)))[0 if side < 0 else 1]
    for _ in range(60):
        u += side * .5
        t = float(front(u))
        if min(float(min(gr(xy(u, t + out * k)), raw(xy(u, t + out * k)))) for k in (.6, 1.5)) > float(lid(u, t)) - .15:
            break
    return u + side * 1.0


def edge(m, gr, lid, roof, front, p, out):
    """One end: the deck's flat concrete edge across both roads, its parapet and railing, the ribbed walls beside them."""
    TH = .5
    lim = [reach(gr, lid, front, out, -1), reach(gr, lid, front, out, 1)]
    face = (0, out, 0)
    a, d = p[0][0], p[-1][0]
    us = sorted(set(lim + [q[0] for q in p] + list(np.arange(math.ceil(lim[0]), lim[1], 1.5))))
    top = lambda u: float(roof.height(u, float(front(u)))) + FASCIA
    under = lambda u: float(np.interp(u, [q[0] for q in p], [q[3] for q in p]))
    for ua, ub in zip(us, us[1:]):
        if ub - ua < 1e-6:
            continue
        ta, tb, za, zb = float(front(ua)), float(front(ub)), top(ua), top(ub)
        ea, eb, ia, ib = ta + out * TH, tb + out * TH, ta - out * .05, tb - out * .05
        ba, bb = under(ua) - .05, under(ub) - .05
        m.quad(p3(ua, ta, ba), p3(ub, tb, bb), p3(ub, eb, bb), p3(ua, ea, ba), "gv_ceiling", (0, 0, -1))
        m.quad(p3(ua, ea, ba), p3(ub, eb, bb), p3(ub, eb, zb), p3(ua, ea, za), "gv_concrete", face)
        m.quad(p3(ua, ea, za), p3(ub, eb, zb), p3(ub, ib, zb), p3(ua, ia, za), "gv_concrete", (0, 0, 1))
        m.quad(p3(ua, ia, za - FASCIA - .25), p3(ub, ib, zb - FASCIA - .25), p3(ub, ib, zb), p3(ua, ia, za), "gv_concrete", (0, -out, 0))
        if not a - 1e-6 <= (ua + ub) / 2 <= d:                     # beside the roads: the wall under it, down into the bank
            w = [float(floor(u, t)) - 1.0 for u, t in ((ua, ta), (ub, tb))]
            m.quad(p3(ua, ta + out * .15, w[0]), p3(ub, tb + out * .15, w[1]), p3(ub, tb + out * .15, bb), p3(ua, ta + out * .15, ba), "gv_wall", face)
            if ub - ua > .9:
                rib(m, (ua + ub) / 2, (ta + tb) / 2 + out * .15, min(w), (ba + bb) / 2, out, axis=1)
        for h in (.35, .7, RAIL):                                  # the railing
            m.bar(p3(ua, ta + out * .25, za + h), p3(ub, tb + out * .25, zb + h), (0, .025, 0), (0, 0, .025), "gv_steel")
        m.bar(p3(ua, ta + out * .25, za), p3(ua, ta + out * .25, za + RAIL), (.03, 0, 0), (0, .03, 0), "gv_steel")
    for u, s in ((a, 1), (d, -1)):                                 # the side walls' ends
        t, z0, z1 = float(front(u)), float(floor(u, front(u))) - .9, under(u)
        m.quad(p3(u, t, z0), p3(u, t + out * .15, z0), p3(u, t + out * .15, z1), p3(u, t, z1), "gv_wall", (s, 0, 0))
    for u, s in ((lim[0], -1), (lim[1], 1)):
        t = float(front(u))
        m.quad(p3(u, t - out * .05, top(u) - 5), p3(u, t + out * TH, top(u) - 5), p3(u, t + out * TH, top(u)), p3(u, t - out * .05, top(u)),
               "gv_concrete", (s, 0, 0))


# ---------------------------------------------------------------- the ground's own squares (vilniusholes.lua)
FILL = [("bngEarthGroundAsphalt", -49, -35.5), ("bngEarthGroundGrass", -35.5, 97), ("bngEarthGroundAsphalt", 97, 104)]


def holes_json(d):
    """terrain_holes.json with this tunnel's entries put in (every other model's kept)."""
    def ring(poly):
        return [[round(v, 8) for v in gv.lonlat(*xy(u, t))[::-1]] for u, t in poly]
    for k in ("holes", "paint", "fill"):
        d[k] = [e for e in d.get(k, []) if not str(e.get("id", "")).startswith("vak_")]
    d["holes"] += [{"id": k, "poly": ring(p)} for k, p in mouth_cuts()]
    d["fill"] += [{"id": "vak_%d" % i, "material": mat, "poly": ring([(-3, a), (44.5, a), (44.5, b), (-3, b)])}
                  for i, (mat, a, b) in enumerate(FILL)]
    d.setdefault("tiles", {}).update(json.loads(json.dumps(TILES)))
    return d


# ---------------------------------------------------------------- the tests
def ground_tris(gr, off):
    mc, gv.mouth_cuts = gv.mouth_cuts, mouth_cuts
    try:
        return gv.ground_tris(Shifted(gr), off)
    finally:
        gv.mouth_cuts = mc


class Shifted:
    """The ground's grid as gv.engine_ground wants it, in (u, t) turned to grid metres (the 1 m squares keep their size)."""

    def __init__(self, gr):
        a = xy(gr.x0, gr.y0)
        self.x0, self.y0, self.h, self.gr = float(a[0]), float(a[1]), gr.h, gr

    def __call__(self, p):
        return self.gr(p)


class Ground(gv.Ground):
    """1 m heights over (u, t), asked in grid metres: the engine's ("h"), or the laser scan's ("raw")."""

    def __init__(self, path=GROUND, what="h"):
        d = np.load(path)
        self.x0, self.y0, self.h = float(d["x0"]), float(d["y0"]), d[what].astype(float)

    def __call__(self, p):
        return super().__call__(ut(p))


def test_clear(tris, names):
    """What stands 0.3 to 4.4 m over the lanes, 45 m out of each mouth: {what: rays that hit it}."""
    lo, hi = tris.min(1), tris.max(1)
    hits = {}
    st = np.arange(-86.0, 146.0, 3.0)
    for side in (0, 1):
        def at(t):
            q = min(max(t, -54), 110)
            a, b = (WEST(q) + 1.3, min(SW_IN(q), mid(q)) - (1.2 if t < 100 else 2.4)) if side == 0 else (max(NB_IN(q), mid(q)) + 1.2, EAST(q) - 1.3)
            if not -52 < t < 108:
                k = {(0, 0): -.02, (1, 0): -.085, (0, 1): -.14, (1, 1): -.16}[side, int(t > 0)] * (t - q)
                a, b = a + k + 1.5, b + k - 1.5
                return a, b, float(np.max(GR(xy(np.linspace(a, b, 7), t))))
            return a, b, float((Z_SB if side == 0 else Z_NB)(t))
        for t0, t1 in zip(st, st[1:]):
            (a0, b0, z0), (a1, b1, z1) = at(t0), at(t1)
            box = np.array([p3(u, t, z) for u, t, z in ((a0, t0, z0), (b0, t0, z0), (a1, t1, z1), (b1, t1, z1))])
            k = np.flatnonzero((lo <= box.max(0) + (0, 0, 4.5)).all(1) & (hi >= box.min(0) + (0, 0, .2)).all(1))
            if not len(k):
                continue
            v0, e1, e2 = tris[k, 0], tris[k, 1] - tris[k, 0], tris[k, 2] - tris[k, 0]
            for f in np.linspace(0, 1, 25):
                for h in (.3, .8, 1.5, 2.2, 3.0, 3.8, 4.3):
                    o = np.array(p3(a0 + (b0 - a0) * f, t0, z0 + h))
                    d = np.array(p3(a1 + (b1 - a1) * f, t1, z1 + h)) - o
                    pv = np.cross(d, e2)
                    det = (e1 * pv).sum(1)
                    inv = 1 / np.where(np.abs(det) > 1e-9, det, np.inf)
                    tv = o - v0
                    qv = np.cross(tv, e1)
                    u, v, s = (tv * pv).sum(1) * inv, (qv @ d) * inv, (e2 * qv).sum(1) * inv
                    for i in k[(np.abs(det) > 1e-9) & (u >= 0) & (v >= 0) & (u + v <= 1) & (s >= 0) & (s <= 1)]:
                        key = (names[i], side, int(t0))
                        hits[key] = hits.get(key, 0) + 1
    return hits


def test_cover(tris):
    """Looking straight down at every spot in and round the tunnel: spots with nothing at all under them, and spots over the
    roof where one looks past the ground into the tunnel."""
    us, ts = np.arange(-14, 50, .25) + .01, np.arange(-60, 116, .25) + .01
    top = np.full((len(ts), len(us)), -1e9)
    q, zz = ut(tris[:, :, :2]), tris[:, :, 2]
    lo, hi = q.min(1), q.max(1)
    for k in np.flatnonzero((hi[:, 0] > us[0]) & (lo[:, 0] < us[-1]) & (hi[:, 1] > ts[0]) & (lo[:, 1] < ts[-1])):
        a, z = q[k], zz[k]
        i0, i1 = np.searchsorted(us, lo[k, 0]), np.searchsorted(us, hi[k, 0])
        j0, j1 = np.searchsorted(ts, lo[k, 1]), np.searchsorted(ts, hi[k, 1])
        det = (a[1, 1] - a[2, 1]) * (a[0, 0] - a[2, 0]) + (a[2, 0] - a[1, 0]) * (a[0, 1] - a[2, 1])
        if i1 <= i0 or j1 <= j0 or abs(det) < 1e-9:
            continue
        U, V = us[None, i0:i1], ts[j0:j1, None]
        w0 = ((a[1, 1] - a[2, 1]) * (U - a[2, 0]) + (a[2, 0] - a[1, 0]) * (V - a[2, 1])) / det
        w1 = ((a[2, 1] - a[0, 1]) * (U - a[2, 0]) + (a[0, 0] - a[2, 0]) * (V - a[2, 1])) / det
        ok = (w0 >= -1e-6) & (w1 >= -1e-6) & (w0 + w1 <= 1 + 1e-6)
        s = top[j0:j1, i0:i1]
        np.maximum(s, np.where(ok, w0 * z[0] + w1 * z[1] + (1 - w0 - w1) * z[2], -1e9), out=s)
    U, V = np.meshgrid(us, ts)
    roof = (V > front_s(U) + .05) & (V < front_n(U) - .05) & (U > WEST(V)) & (U < EAST(V))
    none, thru = top < -1e8, roof & (top < floor(U, V) + 4.9)
    return [(int(g.sum()), [(round(float(U[g][i]), 1), round(float(V[g][i]), 1)) for i in range(0, g.sum(), max(1, g.sum() // 5))]) for g in (none, thru)]


GR = None


def encode(m):
    import cdae
    P, N, UV, T, M = m.arrays()
    Tc, cols = T[np.concatenate(m.solid)], []
    for k in range(0, len(Tc), 400):                               # (small pieces: the engine finds a car's ground faster)
        used, t = np.unique(Tc[k:k + 400], return_inverse=True)
        t = t.reshape(-1, 3)
        cols.append((P[used], t, np.zeros(len(t), np.int64)))
    return cdae.encode(P, T, normals=N, uvs=UV, material=gv.NAMES, tri_materials=M, object_name="landmark", collisions=cols, packed=False), len(Tc)


def materials(d):
    keep = {k: v for k, v in gv.MATS.items()}
    try:
        gv.MATS.clear()
        gv.MATS["vak_red"] = keep["vak_red"]                       # (the others are the Gelezinio Vilko tunnel's, there already)
        gv.materials(d)
    finally:
        gv.MATS.clear()
        gv.MATS.update(keep)


def main():
    global GR
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="build and test, write nothing")
    a = ap.parse_args()
    gr = GR = Ground(GROUND)
    m, _lid = build(gr)
    P, _N_, _UV, T, M = m.arrays()
    raw, solid = encode(m)
    print("1 of 3  tunnel: %d triangles, %d of them solid, %.1f MB" % (len(T), solid, len(raw) / 1e6))
    ok = True
    for off in ((0, 0), (.37, .21), (.7, .55), (.13, .86)):        # (the engine's squares may lie anywhere: four ways)
        g = ground_tris(gr, off)
        tris = np.concatenate([g, P[T]])
        hits = test_clear(tris, ["ground"] * len(g) + [gv.NAMES[i] for i in M])
        none, thru = test_cover(tris)
        ok &= not hits and not none[0] and not thru[0]
        print("2 of 3  squares %s: in the lanes' way: %s; nothing below: %s; roof open: %s" % (off, hits or "nothing", none, thru))
    if a.check or not ok:
        print("3 of 3  " + ("all tests passed, nothing written" if ok else "TESTS FAILED, nothing written"))
        return 0 if ok else 1
    lm = os.path.join(gv.LOD2, "landmarks")
    gv._write(os.path.join(lm, ID + ".cdae"), raw)
    gv._json(os.path.join(lm, "vilnius_landmark_models.materials.json"), materials)
    gv._json(os.path.join(gv.LOD2, "terrain_holes.json"), holes_json)
    lo, hi = P[:, :2].min(0), P[:, :2].max(0)

    def manifest(d):
        old = {e["id"]: e for e in d["landmarks"]}
        d["landmarks"] = [e for e in d["landmarks"] if e["id"] != ID] + [{
            "id": ID, "file": "landmarks/%s.cdae" % ID, "origin_m": [round(float(v), 2) for v in lo],
            "size_m": round(float((hi - lo).max()), 2), "collide": True, "version": old.get(ID, {}).get("version", 0) + 1}]
    gv._json(os.path.join(gv.LOD2, "landmarks_manifest.json"), manifest)
    print("3 of 3  installed, the next start of the game shows it")
    return 0


if __name__ == "__main__":
    sys.exit(main())
