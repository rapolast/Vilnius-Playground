"""CUP's multi-storey garage (Rapolas, 2026-12-22): four driveable decks (floors 2, 3, 4 and the roof, 5) joined by the
curved two-way ramp, the entry ramp from Upes g., the two-way tunnel under it to the sunken ramp on the plaza side.

Heights and outline from the city's surface model (DSM_2025) and the map's ways, in the frame of vilnius_landmark_cup.py
(a, b metres, z absolute). The terrain under the garage is cut away in the mod (lua vilniusholes.lua) by the polygons of
terrain_holes() below: they are written to vilnius_lod2/terrain_holes.json and must follow this geometry.

    build_garage(F, gz)  -> vis, col, info        the garage, the front wing over the tunnel mouth, the stair cores
    add_tunnel(vis, col, F, gz, info)             the tunnel box (part of the cup_site shape)
"""
import json
import math
import os

import numpy as np

# ---------------------------------------------------------------- layout
Z = {2: 103.25, 3: 106.65, 4: 110.05, 5: 113.45}        # floor tops (5 = the roof deck, parking too)
SLAB = 0.30
GUARD = 1.0                                              # m: height of the guard walls
WT = 0.2                                                 # m: their thickness
A0, A1, B0, B1 = 10.0, 55.0, 20.0, 54.0                  # main block
WA0, WB0 = 33.0, 2.0                                     # east wing: a 33..55, b 2..20
RC, RR, RW = (32.0, 19.5), 12.0, 5.0                     # curved ramp: centre, centreline radius, half width
R_START_B, R_END_A = 26.0, 43.0                          # it leaves the deck at b 26 and lands at a 43
E_HALF = 3.7                                             # entry ramp half width (two 3.5 m lanes)
E_A0, E_A1, E_B0, E_B1 = -7.5, 44.5, 15.0, 7.0           # it starts on Upes g. and lands on floor 2
E_WALL_B = (E_B1 - E_HALF, E_B1 + E_HALF)
WING = (0.0, 10.0, 20.0, 59.5)                           # front wing (Upes g. 9) and its roof terrace height
Z_WING = 106.6
T_HALF, T_H = 3.2, 3.6                                   # tunnel half width, clear height
T_A0, T_A1 = -5.0, 121.6                                 # tunnel floor
T_MOUTH_E = 120.2                                        # its plaza-side portal
TR_B, TR_HALF = 25.0, 3.6                                 # the sunken ramp: centre, half width; its floor (a, z)
TR_Z = [(121.6, 101.10), (130.0, 101.80), (140.0, 102.65), (150.0, 103.49), (160.0, 104.35), (168.0, 104.98), (174.0, 105.37),
        (178.0, 105.54), (182.0, 105.68)]
TR_WALL, TR_HOLE, TR_TOP = 175.8, 177.0, 106.0           # its walls end, the terrain cut ends, the plaza beside it
COLLAR = 1.8                                             # m: the ground strip that hides the terrain hole's 1 m steps
TILE = "g17_74739_41651"                                 # the road tile with the solid CUP box and the old tunnel
TILE_PROPS = [[-8.99, 51.42], [-4.5, 46.59]]               # its two street lamps that stand in the sunken ramp (tile x, y)
TILE_DROP = ["bldcol", "tunnel", "deck", "deckCol1", "deckCol2", "deckCol3", "deckCol4"]

COLUMNS = [(16.2, 31.0), (16.2, 38.5), (16.2, 46.0), (23.6, 33.2), (31.2, 33.2), (38.6, 33.2), (43.5, 33.2),
           (23.6, 44.8), (31.2, 44.8), (38.6, 44.8), (43.5, 44.8), (26.2, 26.3), (33.7, 26.3), (41.2, 26.3),
           (50.5, 25.1), (50.5, 32.6), (50.5, 40.1), (50.5, 47.4), (42.7, 19.6)]


def tunnel_b(a):
    return 23.6 + (a + 5.0) * (1.4 / 126.0)


def tunnel_z(a):
    return 96.70 + 0.03476 * (a + 5.0)


# ---------------------------------------------------------------- centrelines: (n, 3) points, (n, 2) unit left normals
def _prof(x, x0, x1, z0, z1, blend):
    L = x1 - x0
    g = (z1 - z0) / (L - blend)
    t = np.clip(np.asarray(x, float) - x0, 0, L)
    z = np.where(t < blend, z0 + g * t * t / (2 * blend), z0 + g * (blend / 2 + (t - blend)))
    return np.where(t > L - blend, z1 - g * (L - t) ** 2 / (2 * blend), z)


def _normals(P):
    d = np.gradient(P, axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    return np.c_[-d[:, 1], d[:, 0]]


def ring_line(n, step=1.25):
    """The curved ramp from floor n up to n + 1: from (20, 26) towards -b, round to +a, ending at (43, 7.5)."""
    a_w = RC[0] - RR
    L1, L2, L3 = R_START_B - RC[1], RR * math.pi / 2, R_END_A - RC[0]
    L = L1 + L2 + L3
    s = np.unique(np.r_[np.linspace(0, L1, 7), np.linspace(L1, L1 + L2, max(8, int(L2 / step)) + 1),
                        np.linspace(L1 + L2, L, max(4, int(L3 / step)) + 1)].round(6))
    P, N = [], []
    for v in s:
        if v <= L1:
            P.append((a_w, R_START_B - v)); N.append((1.0, 0.0))
        elif v <= L1 + L2:
            t = math.pi + (v - L1) / RR
            P.append((RC[0] + RR * math.cos(t), RC[1] + RR * math.sin(t))); N.append((-math.cos(t), -math.sin(t)))
        else:
            P.append((RC[0] + (v - L1 - L2), RC[1] - RR)); N.append((0.0, 1.0))
    z = _prof(s, 0, L, Z[n], Z[n + 1], 4.0)
    return s, np.c_[np.array(P), z], np.array(N)          # (the left normal points to the inner eye)


def entry_line(z0, step=1.0):
    """The entry ramp from Upes g. (a -6, b 15) in an S-curve to b 7, up to floor 2 at a 46."""
    a = np.arange(E_A0, E_A1 + 1e-6, step)
    t = np.clip((a - 11.0) / 22.0, 0, 1)
    b = E_B0 + (E_B1 - E_B0) * t * t * (3 - 2 * t)
    P = np.c_[a, b]
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
    return s, np.c_[P, _prof(s, 0, s[-1], z0, Z[2], 3.0)], _normals(P)


# ---------------------------------------------------------------- terrain cut, asphalt paint (for the mod)
def terrain_holes():
    """[(id, [(a, b)...])]: every terrain square that touches one of these is cut away."""
    return [
        ("decks", [(A0, B0), (WA0, B0), (WA0, E_WALL_B[0]), (E_A1, E_WALL_B[0]), (E_A1, WB0), (A1, WB0), (A1, B1), (A0, B1)]),
        ("tunnel_west", [(-3.4, 20.46), (A0, 20.6), (A0, 27.0), (-3.4, 26.8)]),
        ("tunnel_east", [(112.0, 21.6), (118.8, 21.4), (TR_HOLE, 21.4), (TR_HOLE, 28.6), (118.8, 28.6), (112.0, 28.2)]),
    ]


def asphalt():
    """Ground repainted as asphalt (no grass blades through the lot's surface)."""
    return [("lot", [(-41.0, 28.0), (-0.3, 28.0), (-0.3, 138.0), (-41.0, 138.0)]),
            ("lot_south", [(-41.0, 6.0), (-6.0, 6.0), (-6.0, 28.0), (-41.0, 28.0)])]


# ---------------------------------------------------------------- mesh helpers
class B:
    """vis + col builder in the (a, b, z) frame."""

    def __init__(self, vis, col, F):
        self.v, self.c, self.F = vis, col, F

    def face(self, pts, mat, out, vis=True, col=True):
        """Convex face through (a, b, z) points, facing out = (na, nb, nz)."""
        F = self.F
        d = F.u * out[0] + F.n * out[1]
        o = [float(d[0]), float(d[1]), float(out[2])]
        q = [F.p(*p) for p in pts]
        for m, on in ((self.v, vis), (self.c, col)):
            if on:
                if len(q) == 4:                         # (two triangles: a ramp's quad is not quite flat)
                    m.poly([q[0], q[1], q[2]], mat, out=o)
                    m.poly([q[0], q[2], q[3]], mat, out=o)
                else:
                    m.poly(q, mat, out=o)

    def rect(self, a0, a1, b0, b1, z, mat, up=True, cell=9.0, **kw):
        na, nb = max(1, math.ceil((a1 - a0) / cell)), max(1, math.ceil((b1 - b0) / cell))
        A, Bb = np.linspace(a0, a1, na + 1), np.linspace(b0, b1, nb + 1)
        for i in range(na):
            for j in range(nb):
                self.face([(A[i], Bb[j], z), (A[i + 1], Bb[j], z), (A[i + 1], Bb[j + 1], z), (A[i], Bb[j + 1], z)], mat,
                          (0, 0, 1 if up else -1), **kw)

    def box(self, a0, a1, b0, b1, z0, z1, mat, top=True, bottom=False, **kw):
        for (p, q, o) in (((a0, b0), (a1, b0), (0, -1)), ((a1, b0), (a1, b1), (1, 0)), ((a1, b1), (a0, b1), (0, 1)),
                          ((a0, b1), (a0, b0), (-1, 0))):
            self.wall1(p, q, z0, z1, mat, o, **kw)
        if top:
            self.face([(a0, b0, z1), (a1, b0, z1), (a1, b1, z1), (a0, b1, z1)], mat, (0, 0, 1), **kw)
        if bottom:
            self.face([(a0, b0, z0), (a1, b0, z0), (a1, b1, z0), (a0, b1, z0)], mat, (0, 0, -1), **kw)

    def wall1(self, p, q, z0, z1, mat, out, z0q=None, z1q=None, **kw):
        """One vertical face p -> q (z..q: the heights at q)."""
        z0q, z1q = z0 if z0q is None else z0q, z1 if z1q is None else z1q
        pts = [(*p, z0), (*q, z0q), (*q, z1q), (*p, z1)]
        if z1 - z0 < 0.01:
            pts = pts[:3]
        elif z1q - z0q < 0.01:
            pts = [pts[0], pts[1], pts[3]]
        if max(z1 - z0, z1q - z0q) > 0.01:
            self.face(pts, mat, (*out, 0), **kw)

    def guard(self, p, q, inward, z, h=GUARD, mat="cup_concrete", z_out=None, t=WT, **kw):
        """A wall along the deck edge p -> q, on its inner side (inward: unit (a, b)), from z up h; the outer face from
        z_out (the slab's underside)."""
        zo = z - SLAB if z_out is None else z_out
        pi, qi = (p[0] + inward[0] * t, p[1] + inward[1] * t), (q[0] + inward[0] * t, q[1] + inward[1] * t)
        self.wall1(pi, qi, z, z + h, mat, inward, **kw)
        self.wall1(p, q, zo, z + h, mat, (-inward[0], -inward[1]), **kw)
        self.face([(*p, z + h), (*q, z + h), (*qi, z + h), (*pi, z + h)], mat, (0, 0, 1), **kw)

    def strip(self, P, N, h0, h1, mat, dz=0.0, up=True, **kw):
        """A band along a centreline between the lateral offsets h0 < h1."""
        z = P[:, 2] + dz
        L, R = P[:, :2] + N * h1, P[:, :2] + N * h0
        for i in range(len(P) - 1):
            self.face([(*R[i], z[i]), (*R[i + 1], z[i + 1]), (*L[i + 1], z[i + 1]), (*L[i], z[i])], mat,
                      (0, 0, 1 if up else -1), **kw)

    def landing(self, P, N, h0, h1, mat, gz, w, bands=4):
        """A band as strip(), across in `bands`, whose surface turns into the ground's own where w (0..1 per point) is 1:
        its end meets the street without a lip however the street leans."""
        H = np.linspace(h0, h1, bands + 1)
        Q = [[(*(p[:2] + v * h), p[2] * (1 - k) + (gz(*(p[:2] + v * h)) + 0.012) * k if k > 0 else p[2]) for h in H]
             for p, v, k in zip(P, N, w)]
        for i in range(len(P) - 1):
            for j in range(bands):
                self.face([Q[i][j], Q[i + 1][j], Q[i + 1][j + 1], Q[i][j + 1]], mat, (0, 0, 1))

    def side(self, P, N, h, top, bot, mat, sign, i0=0, i1=None, **kw):
        """Vertical faces along the offset h, facing sign * N, between the arrays bot and top."""
        E = P[:, :2] + N * h
        for i in range(i0, (len(P) if i1 is None else i1) - 1):
            n = (N[i] + N[i + 1]) * 0.5 * sign
            self.wall1(tuple(E[i]), tuple(E[i + 1]), bot[i], top[i], mat, tuple(n), z0q=bot[i + 1], z1q=top[i + 1], **kw)

    def path_guard(self, P, N, h, sign, top, foot, base, i0=0, i1=None, mat="cup_concrete"):
        """A guard wall on a ramp's edge (offset h, the ramp on the -sign side): inner face foot..top, outer base..top."""
        inner = h - sign * WT
        self.side(P, N, inner, top, foot, mat, -sign, i0, i1)
        self.side(P, N, h, top, base, mat, sign, i0, i1)
        E, I = P[:, :2] + N * h, P[:, :2] + N * inner
        for i in range(i0, (len(P) if i1 is None else i1) - 1):
            self.face([(*E[i], top[i]), (*E[i + 1], top[i + 1]), (*I[i + 1], top[i + 1]), (*I[i], top[i])], mat, (0, 0, 1))


def collar(m, gz, p, q, out, mat="cup_concrete", z_min=None, step=1.5, width=COLLAR):
    """The strip of ground beside a terrain hole: follows the ground, its outer edge closed by a skirt."""
    L = math.hypot(q[0] - p[0], q[1] - p[1])
    k = max(1, int(math.ceil(L / step)))
    off = (0.0, width / 2, width)
    G = []
    for i in range(k + 1):
        t = i / k
        a, b = p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t
        row = []
        for o in off:
            x, y = a + out[0] * o, b + out[1] * o
            zz = max(gz(x + u, y + v) for u in (-0.8, 0.0, 0.8) for v in (-0.8, 0.0, 0.8)) + 0.03
            row.append((x, y, zz if z_min is None else max(zz, z_min)))
        G.append(row)
    for i in range(k):
        for j in range(len(off) - 1):
            m.face([G[i][j], G[i + 1][j], G[i + 1][j + 1], G[i][j + 1]], mat, (0, 0, 1))
        e0, e1 = G[i][-1], G[i + 1][-1]
        m.wall1(e0[:2], e1[:2], e0[2] - 1.6, e0[2], mat, out, z0q=e1[2] - 1.6, z1q=e1[2], col=False)


def _slab(m, rects, z, under=True):
    for r in rects:
        m.rect(*r, z, "cup_concrete")
        if under:
            m.rect(*r, z - SLAB, "cup_concrete_old", up=False, cell=60.0, col=False)


def _text(m, *a, **k):
    from vilnius_landmark_cup import text
    return text(m.v, m.F, *a, **k)


def slabs(n):
    """The flat floor rectangles of floor n."""
    main = [(A0, A1, R_START_B, B1), (A0, RC[0] - RR - RW, B0, R_START_B), (RC[0] - RR + RW, A1, B0, R_START_B)]
    if n == 5:
        main = [(A0, A1, B0, B1)]
    if n == 2:
        return main + [(E_A1, A1, WB0, B0), (WA0, E_A1, E_WALL_B[1], B0)]
    return main + [(R_END_A, A1, WB0, B0), (WA0, R_END_A, RC[1] - RR + RW, B0)]


def bays():
    """[(a0, a1, b0, b1, axis)] parking rows: bays side by side along the axis, 2.5 m each."""
    return [(23.8, 43.3, 33.4, 38.9, "a"), (23.8, 43.3, 39.1, 44.6, "a"), (26.4, 43.3, 20.8, 26.1, "a"),
            (10.4, 15.9, 27.0, 53.0, "b"), (50.7, 54.8, 15.2, 45.4, "b")]


# ---------------------------------------------------------------- the garage
def build_garage(F, gz, vis, col):
    m = B(vis, col, F)
    info = dict(frame=F, kind="cup_garage", bays=0, routes={})
    dark, conc = "cup_concrete_old", "cup_concrete"

    # ---- decks and the curved ramp
    for n in (2, 3, 4, 5):
        _slab(m, slabs(n), Z[n])
    ring_z = {}
    for n in (2, 3, 4):
        s, P, N = ring_line(n)
        ring_z[n] = P
        info["routes"][f"ring{n}"] = P
        m.strip(P, N, -RW, RW, conc)
        m.strip(P, N, -RW, RW, dark, dz=-SLAB, up=False, col=False)
        k0 = int(np.searchsorted(s, 1.5))
        zt = P[:, 2] + GUARD
        m.path_guard(P, N, -RW, -1, zt, P[:, 2], P[:, 2] - SLAB, k0)
        k_in = int(np.argmin(np.abs(P[:, 0] - WA0) + (P[:, 1] > RC[1]) * 100))
        ti = np.where(np.arange(len(P)) >= k_in, np.maximum(zt, Z[n + 1] + GUARD), zt)
        k_end = int(np.searchsorted(P[k_in:, 0], R_END_A - 1.6)) + k_in + 1
        m.path_guard(P, N, RW, 1, ti, P[:, 2], P[:, 2] - SLAB, k0, k_end)
        # closing faces where the ramp's sides stand over the floor it leaves (b 20..24.5)
        m.strip(P, N, -0.06, 0.06, "cup_line_white", dz=0.012, col=False)
        info["ring_grade"] = float(np.abs(np.diff(P[:, 2]) / np.diff(s)).max())

    # ---- the entry ramp
    z0 = max(gz(E_A0 + x, E_B0 + y) for x in (-0.5, 0.0, 0.5) for y in (-3, 0, 3)) + 0.015
    s, P, N = entry_line(z0)
    info["routes"]["entry"] = P
    info["entry_grade"] = float(np.abs(np.diff(P[:, 2]) / np.diff(s)).max())
    m.landing(P[:5], N[:5], -E_HALF, E_HALF, "cup_asphalt", gz, [1.0, 0.75, 0.5, 0.25, 0.0])
    m.strip(P[4:], N[4:], -E_HALF, E_HALF, "cup_asphalt")
    k_a = lambda a: int(np.searchsorted(P[:, 0], a - 1e-6))         # noqa: E731
    ground_l = np.array([gz(*(p[:2] + v * (E_HALF + 0.3))) for p, v in zip(P, N)])
    ground_r = np.array([gz(*(p[:2] - v * (E_HALF + 0.3))) for p, v in zip(P, N)])
    zt = P[:, 2] + 0.9
    ka, kw, ke = k_a(1.0), k_a(WA0), k_a(42.4)
    bl, br = np.minimum(ground_l, P[:, 2]) - 1.6, np.minimum(ground_r, P[:, 2]) - 1.6
    m.side(P, N, E_HALF, P[:, 2], bl, dark, 1, 0, ka + 1, col=False)
    m.side(P, N, -E_HALF, P[:, 2], br, dark, -1, 0, ka + 1, col=False)
    m.path_guard(P, N, E_HALF, 1, zt, P[:, 2], bl, ka, kw + 1)
    m.path_guard(P, N, -E_HALF, -1, np.maximum(zt, np.where(P[:, 0] > 30, ground_r + 0.5, 0)), P[:, 2], br, ka, len(P))
    # inside the wing: the north wall holds floor 2, the guard stands on it
    top = np.full(len(P), Z[2] + GUARD)
    m.path_guard(P, N, E_HALF, 1, top, P[:, 2], np.full(len(P), Z[2] - SLAB), kw, ke + 1)
    # yellow centre kerb line, dashes, barrier (arms up), the 2.1 m sign, bollards
    k1 = k_a(20.0)
    m.strip(P[4:k1], N[4:k1], -0.18, 0.18, "cup_line_yellow", dz=0.012, col=False)
    m.strip(P[k1:], N[k1:], -0.06, 0.06, "cup_line_white", dz=0.012, col=False)
    for h in (E_HALF - 0.45, -E_HALF + 0.3):
        m.strip(P[4:], N[4:], h, h + 0.15, "cup_line_yellow", dz=0.012, col=False)
    zb = float(P[k_a(3.0), 2])
    m.box(2.6, 3.4, 14.82, 15.18, zb, zb + 1.25, "cup_hvac")
    m.box(2.55, 2.6, 14.86, 15.14, zb + 0.75, zb + 1.15, "cup_blue", col=False)
    for sg in (-1, 1):
        for k in range(6):
            t0, t1 = 0.55 * k, 0.55 * (k + 1)
            c, w = math.cos(math.radians(82)), math.sin(math.radians(82))
            vis.tube([*F.xy(3.0, 15.0 + sg * (0.2 + t0 * c)), zb + 1.0 + t0 * w],
                     [*F.xy(3.0, 15.0 + sg * (0.2 + t1 * c)), zb + 1.0 + t1 * w], 0.045, 0.045,
                     "cup_red" if k % 2 else "cup_white", n=4)
    sa, sb = -1.0, 10.7
    zs = gz(sa, sb)
    vis.tube([*F.xy(sa, sb), zs], [*F.xy(sa, sb), zs + 3.5], 0.05, 0.05, "cup_galv", n=5)
    _disc(m, sa - 0.07, sb, zs + 3.1, 0.42, "cup_red")
    _disc(m, sa - 0.09, sb, zs + 3.1, 0.34, "cup_white")
    _text(m, (sa - 0.10, sb + 0.24), (0, -1), (-1, 0), zs + 2.98, 0.26, "2,1", 0.02, "cup_frame")
    m.box(sa - 0.06, sa - 0.02, sb - 0.36, sb + 0.36, zs + 1.75, zs + 2.5, "cup_blue", col=False)
    _text(m, (sa - 0.07, sb + 0.17), (0, -1), (-1, 0), zs + 1.87, 0.5, "P", 0.02, "cup_white")
    for x in (-6.0, -4.4, -2.8):
        z_ = gz(x, 10.9)
        for k in range(3):
            vis.tube([*F.xy(x, 10.9), z_ + 0.3 * k], [*F.xy(x, 10.9), z_ + 0.3 * k + 0.3], 0.05, 0.05,
                     "cup_white" if k == 1 else "cup_red", n=5)

    # ---- walls and guards round the decks
    eb = E_WALL_B[1]
    full = Z[3] - SLAB - Z[2]
    for (p, q, i) in (((A1, WB0), (A1, B1), (-1, 0)), ((A0, B1), (A1, B1), (0, -1)), ((E_A1, WB0), (A1, WB0), (0, 1))):
        m.guard(p, q, i, Z[2], h=full, mat=dark)
    m.guard((E_A1, WB0), (E_A1, E_WALL_B[0] + WT), (1, 0), Z[2], h=full, mat=dark)
    for n in (3, 4, 5):
        m.guard((A1, WB0), (A1, B1), (-1, 0), Z[n])
        m.guard((A0, B1), (A1, B1), (0, -1), Z[n])
        m.guard((R_END_A, WB0), (A1, WB0), (0, 1), Z[n])
        m.guard((R_END_A, WB0), (R_END_A, RC[1] - RR - RW + WT), (1, 0), Z[n])
    for n in (2, 3, 4):
        m.guard((A0, B0), (A0, B1), (1, 0), Z[n], h=Z[n + 1] - SLAB - Z[n], mat=dark)
    m.guard((A0, B0), (A0, B1), (1, 0), Z[5])
    for n in (2, 3, 4, 5):
        a_w0, a_w1 = RC[0] - RR - RW, RC[0] - RR + RW
        segs = [(A0, WA0)] if n == 5 else [(A0, a_w0), (a_w1, WA0)]
        for (x0, x1) in segs:
            m.guard((x0, B0), (x1, B0), (0, 1), Z[n])
        m.guard((WA0, eb if n == 2 else RC[1] - RR + RW), (WA0, B0), (1, 0), Z[n])
    # under floor 2: closed towards the eye of the ramp (the hill is cut away behind these)
    for (p, q, o) in (((A0, B0), (WA0, B0), (0, -1)), ((WA0, eb), (WA0, B0), (-1, 0))):
        m.wall1(p, q, 96.5, Z[2] - SLAB, dark, o)
    for (p, q, o) in (((E_A1, WB0), (A1, WB0), (0, -1)), ((E_A1, WB0), (E_A1, E_WALL_B[0]), (-1, 0)),
                      ((A1, WB0), (A1, 20.0), (1, 0)), ((A1, 30.0), (A1, B1), (1, 0)), ((A0, B1), (A1, B1), (0, 1))):
        m.wall1(p, q, 98.0, Z[2] - SLAB, dark, o)
    m.wall1((A1, 20.0), (A1, 30.0), tunnel_z(A1) + T_H + 0.1, Z[2] - SLAB, dark, (1, 0))              # (over the tunnel)
    # the sides of the entry ramp under floor 2, down to its surface (inside faces are the path guards above)
    m.wall1((WA0, E_WALL_B[0] - 0.015), (E_A1, E_WALL_B[0] - 0.015), 99.5, Z[2] - SLAB, dark, (0, -1), col=False)

    # ---- ground strips round the cut
    for (p, q, o) in (((A1, WB0 - COLLAR), (A1, B1 + 1.8), (1, 0)), ((E_A1, WB0), (A1, WB0), (0, -1)),
                      ((WA0 - COLLAR, E_WALL_B[0]), (E_A1, E_WALL_B[0]), (0, -1)), ((E_A1, WB0 - COLLAR), (E_A1, E_WALL_B[0]), (-1, 0)),
                      ((WA0, E_WALL_B[0]), (WA0, B0), (-1, 0)), ((-5.0, B0), (WA0, B0), (0, -1))):
        collar(m, gz, p, q, o)

    # ---- columns, lights, bays, arrows
    for n in (2, 3, 4):
        z1 = Z[n + 1] - SLAB
        for (a, b) in COLUMNS:
            m.box(a - 0.2, a + 0.2, b - 0.2, b + 0.2, Z[n], z1, "cup_yellow", top=False)
        for a in (20.0, 47.0):
            for b in np.arange(28.0, 50.0, 5.0):
                m.rect(a - 0.1, a + 0.1, b, b + 2.6, z1 - 0.02, "cup_light", up=False, col=False)
        for b in (30.0, 48.0):
            for a in np.arange(25.0, 43.0, 6.0):
                m.rect(a, a + 2.6, b - 0.1, b + 0.1, z1 - 0.02, "cup_light", up=False, col=False)
    info["columns"] = 3 * len(COLUMNS)
    for n in (2, 3, 4, 5):
        z = Z[n] + 0.012
        for (a0, a1, b0, b1, ax) in bays():
            lo, hi = (a0, a1) if ax == "a" else (b0, b1)
            k = int((hi - lo) / 2.45)
            w = (hi - lo) / k
            info["bays"] += k
            for i in range(k + 1):
                x = lo + i * w
                r = (x - 0.05, x + 0.05, b0, b1) if ax == "a" else (a0, a1, x - 0.05, x + 0.05)
                m.rect(*r, z, "cup_line_white", col=False, cell=60)
            if n in (2, 3) and b0 == 39.1:                          # places for the disabled by the mall doors
                for i in (2, 3, 4):
                    m.rect(lo + i * w + 0.35, lo + (i + 1) * w - 0.35, b0 + 1.0, b0 + 3.4, z, "cup_blue", col=False, cell=60)
            if n == 2 and b0 == 39.1:                               # courier places
                for i in (5, 6):
                    m.rect(lo + i * w + 0.35, lo + (i + 1) * w - 0.35, b0 + 1.0, b0 + 3.4, z, "cup_line_yellow", col=False, cell=60)
        for (a, b, da, db) in ((45.6, 28.0, 0, 1), (45.6, 40.0, 0, 1), (48.4, 34.0, 0, -1), (36.0, 49.4, -1, 0), (28.0, 46.6, 1, 0),
                               (18.6, 42.0, 0, -1), (21.4, 34.0, 0, 1)):
            _arrow(m, a, b, da, db, z + 0.002)

    # ---- mall doors on floors 2 and 3, the pay desk, stair cores, the link to the mall
    for n in (2, 3):
        for (x0, x1) in ((27.5, 30.0), (30.2, 32.7)):
            m.wall1((x0, B1 - WT - 0.03), (x1, B1 - WT - 0.03), Z[n], Z[n] + 2.35, "cup_glass_shop", (0, -1), col=False)
        for x in (27.4, 30.0, 32.7):
            m.box(x, x + 0.12, B1 - WT - 0.07, B1 - WT - 0.01, Z[n], Z[n] + 2.45, "cup_frame", col=False)
        m.box(27.4, 32.82, B1 - WT - 0.09, B1 - WT - 0.01, Z[n] + 2.35, Z[n] + 2.75, "cup_red", col=False)
        _text(m, (31.5, B1 - WT - 0.09), (-1, 0), (0, -1), Z[n] + 2.41, 0.28, "CUP", 0.02, "cup_white")
    m.box(34.0, 35.0, 53.1, 53.75, Z[2], Z[2] + 1.9, "cup_blue")                          # kasa
    m.box(34.15, 34.85, 53.06, 53.1, Z[2] + 0.95, Z[2] + 1.45, "cup_white", col=False)
    _text(m, (34.65, 53.1), (-1, 0), (0, -1), Z[2] + 1.5, 0.32, "P", 0.02, "cup_white")
    wa0, wa1, wb0, wb1 = WING
    m.box(A0, A1, B1, wb1, 95.8, Z_WING, "cup_cream")                                     # the link's lower part
    m.box(13.0, 46.0, B1, 57.5, Z_WING, 116.3, "cup_louver")
    m.box(12.8, 46.2, B1, 57.7, 116.3, 116.6, "cup_red", col=False)
    for zz in np.arange(Z_WING + 0.6, 116.0, 0.9):
        m.wall1((13.0, 57.55), (46.0, 57.55), zz, zz + 0.3, "cup_slat", (0, 1), col=False)
    m.box(52.4, 54.75, 2.3, 9.6, Z[2], 116.7, "cup_cream")                                # stairs in the east corner
    m.box(52.2, 54.95, 2.1, 9.8, 116.7, 116.95, "cup_red", col=False)

    _wing(m, gz)
    _skin(m, gz)
    info.update(levels=dict(Z))
    return info


def _disc(m, a, b, z, r, mat, n=16):
    pts = [(a, b + r * math.cos(t), z + r * math.sin(t)) for t in np.arange(n) * 2 * math.pi / n]
    m.face(pts, mat, (-1, 0, 0), col=False)


def _arrow(m, a, b, da, db, z, L=2.6):
    d, n = np.array([da, db], float), np.array([-db, da], float)
    c = np.array([a, b], float)
    q = lambda u, v: (*(c + d * u + n * v), z)                                            # noqa: E731
    m.face([q(-L / 2, -0.09), q(L / 2 - 0.8, -0.09), q(L / 2 - 0.8, 0.09), q(-L / 2, 0.09)], "cup_line_white", (0, 0, 1), col=False)
    m.face([q(L / 2 - 0.8, -0.32), q(L / 2, 0), q(L / 2 - 0.8, 0.32)], "cup_line_white", (0, 0, 1), col=False)


def _wing(m, gz):
    """Upes g. 9: the front wing over the tunnel mouth, the louvred plant box on it, its facades."""
    a0, a1, b0, b1 = WING
    zt = 100.55                                              # underside over the tunnel mouth
    tb = 27.15
    m.box(a0, a1, tb, b1, 95.8, Z_WING, "cup_cream")
    m.box(a0, a1, b0, tb, zt, Z_WING, "cup_cream")
    m.rect(a0, a1, b0, tb, zt, "cup_burgundy", up=False, cell=60, col=False)
    m.box(a0, a1, b0, b0 + 0.3, 95.8, zt, "cup_burgundy", top=False)
    e = 0.03
    # front (a 0): burgundy base, cream panels above with ribbon windows
    m.wall1((a0 - e, tb), (a0 - e, b1), 96.4, 100.55, "cup_burgundy", (-1, 0), col=False)
    for b in np.arange(b0 + 2.4, b1 - 0.3, 2.4):
        m.box(a0 - e, a0, b - 0.02, b + 0.02, 100.6, Z_WING, "cup_cream_seam", top=False, col=False)
    m.wall1((a0 - e, b0), (a0 - e, b1), 103.0, 103.05, "cup_cream_seam", (-1, 0), col=False)
    for (w0, w1) in ((20.6, 23.4), (29.0, 36.0), (38.0, 45.0), (47.0, 54.0)):
        m.wall1((a0 - 2 * e, w0 - 0.08), (a0 - 2 * e, w1 + 0.08), 103.32, 105.58, "cup_frame", (-1, 0), col=False)
        m.wall1((a0 - 3 * e, w0), (a0 - 3 * e, w1), 103.4, 105.5, "cup_glass_green", (-1, 0), col=False)
    for (w0, w1) in ((30.0, 34.0), (36.0, 40.0), (44.0, 48.0), (50.0, 54.0)):
        m.wall1((a0 - 2 * e, w0), (a0 - 2 * e, w1), 97.4, 99.9, "cup_glass_shop", (-1, 0), col=False)
    # side (b 20) along the ramp
    m.wall1((a0, b0 - e), (a1, b0 - e), 96.0, 100.9, "cup_burgundy", (0, -1), col=False)
    for a in np.arange(a0 + 2.4, a1, 2.4):
        m.box(a - 0.02, a + 0.02, b0 - e, b0, 100.95, Z_WING, "cup_cream_seam", top=False, col=False)
    m.wall1((a0 + 0.6, b0 - 2 * e), (a0 + 3.4, b0 - 2 * e), 103.4, 105.5, "cup_glass_green", (0, -1), col=False)
    for a in (4.6, 6.4, 8.2):
        m.wall1((a, b0 - 2 * e), (a + 1.1, b0 - 2 * e), 102.6, 105.0, "cup_glass_green", (0, -1), col=False)
    # terrace edge + the louvred box with its red trim
    m.box(a0, a0 + 0.2, b0, b1, Z_WING, Z_WING + 1.0, "cup_cream")
    m.box(a0, 4.0, b0, b0 + 0.2, Z_WING, Z_WING + 1.0, "cup_cream")
    m.box(4.0, A0, b0 + 0.2, 53.5, Z_WING, 115.3, "cup_louver")
    m.box(3.6, A0 + 0.3, b0 - 0.2, 53.9, 115.3, 115.6, "cup_red", col=False)
    for z in np.arange(Z_WING + 0.7, 115.1, 0.6):
        m.wall1((4.0 - e, b0 + 0.2), (4.0 - e, 53.5), z, z + 0.24, "cup_slat", (-1, 0), col=False)
        m.wall1((4.0, b0 + 0.2 - e), (A0, b0 + 0.2 - e), z, z + 0.24, "cup_slat", (0, -1), col=False)
    # the mouth: yellow and black posts, the 3.5 m gauge bar
    b_c = tunnel_b(a0)
    zf = tunnel_z(a0)
    for sg in (-1, 1):
        x = b_c + sg * (T_HALF - 0.06)
        for k in range(8):
            m.box(a0 - 0.10, a0 + 0.02, x - 0.10, x + 0.10, zf + 0.4 * k, zf + 0.4 * k + 0.4,
                  "cup_yellow" if k % 2 == 0 else "cup_frame", top=False, col=False)
    for k in range(10):
        w = 2 * T_HALF / 10
        m.wall1((a0 - 0.08, b_c - T_HALF + k * w), (a0 - 0.08, b_c - T_HALF + (k + 1) * w), zf + 3.5, zf + 3.85,
                "cup_yellow" if k % 2 == 0 else "cup_frame", (-1, 0), col=False)
    _text(m, (a0 - 0.05, 29.6), (0, -1), (-1, 0), 101.2, 1.2, "P", 0.06, "cup_blue")


def _skin(m, gz):
    """The perforated-metal screens on the outside, their frame, the columns under the curve, the P and 5 4 3 2 signs."""
    F, vis = m.F, m.v
    r = RR + RW + 0.6
    z0, z1 = 102.75, 114.75
    ang = np.linspace(math.pi, 1.5 * math.pi, 11)
    arc = [(RC[0] + r * math.cos(t), RC[1] + r * math.sin(t)) for t in ang]
    line = arc + [(37.5, arc[-1][1]), (R_END_A + 0.3, arc[-1][1])]
    for p, q in zip(line[:-1], line[1:]):
        mid = (0.5 * (p[0] + q[0]), 0.5 * (p[1] + q[1]))
        o = (mid[0] - RC[0], mid[1] - RC[1]) if mid[0] < RC[0] else (0, -1)
        k = math.hypot(*o)
        m.wall1(p, q, z0, z1, "cup_mesh", (o[0] / k, o[1] / k), col=False)
        for z in (Z[3], Z[4], Z[5]):
            vis.tube([*F.xy(*p), z], [*F.xy(*q), z], 0.06, 0.06, "cup_galv", n=4)
    for p in line:
        vis.tube([*F.xy(*p), z0], [*F.xy(*p), z1], 0.05, 0.05, "cup_galv", n=4)
    for (p, q, o) in (((R_END_A + 0.3, WB0 - 0.12), (A1, WB0 - 0.12), (0, -1)), ((A1 + 0.12, WB0), (A1 + 0.12, B1), (1, 0))):
        L = math.hypot(q[0] - p[0], q[1] - p[1])
        k = max(1, round(L / 5.0))
        for i in range(k):
            u = tuple(p[j] + (q[j] - p[j]) * i / k for j in (0, 1))
            v = tuple(p[j] + (q[j] - p[j]) * (i + 1) / k for j in (0, 1))
            m.wall1(u, v, Z[3] + 1.0, z1, "cup_mesh", o, col=False)
            vis.tube([*F.xy(*u), Z[3]], [*F.xy(*u), z1], 0.05, 0.05, "cup_galv", n=4)
    for (a, b) in ((14.75, 19.6), (19.1, 8.0), (24.0, 4.1), (32.0, 2.2), (25.3, 19.4), (26.9, 14.4)):
        g = gz(a, b)
        m.box(a - 0.18, a + 0.18, b - 0.18, b + 0.18, g - 1.8, Z[3] - SLAB if a > 25 else Z[5] - SLAB, "cup_yellow", top=False)
    # signs on the curve, facing Upes g.
    _text(m, (14.42, 18.2), (0, -1), (-1, 0), 106.0, 5.6, "P", 0.12, "cup_blue", glyphs=["P5"])          # a white P with a blue rim
    _text(m, (14.42, 18.2), (0, -1), (-1, 0), 106.0, 5.6, "P", 0.18, "cup_white", glyphs=["Pin"])
    for sg in (-1, 1):
        vis.tube([*F.xy(14.3, 16.1 + sg * 2.0), 112.0], [*F.xy(14.3, 16.1), 112.9], 0.14, 0.14, "cup_white", n=4)
    m.box(15.0, 15.2, 10.9, 12.3, 104.4, 111.6, "cup_blue", col=False)
    for k, d in enumerate("5432"):
        _text(m, (15.0, 11.98), (0, -1), (-1, 0), 109.95 - 1.75 * k, 1.25, d, 0.05, "cup_white")


# ---------------------------------------------------------------- the tunnel
def add_tunnel(vis, col, F, gz, info):
    m = B(vis, col, F)
    a = np.r_[np.linspace(T_A0, 0.0, 3), np.linspace(0.0, T_MOUTH_E, 25)[1:], T_A1]
    P = np.array([(x, tunnel_b(x), tunnel_z(x)) for x in a])
    N = np.tile([0.0, 1.0], (len(P), 1))
    info["tunnel"] = P
    m.strip(P, N, -T_HALF, T_HALF, "cup_asphalt")
    i0, i1 = 2, len(P) - 1                                                  # covered from a 0 to the plaza portal
    for sg in (-1, 1):
        zf = P[:, 2]
        m.side(P, N, sg * T_HALF, zf + 1.1, zf, "cup_burgundy", -sg, i0, i1)
        m.side(P, N, sg * T_HALF, zf + T_H, zf + 1.1, "cup_cream", -sg, i0, i1)
        m.side(P, N, sg * (T_HALF - 0.01), zf + 0.16, zf, "cup_line_yellow", -sg, i0, i1, col=False)
        # the open bit before the mouth: low kerb walls up to the ground
        top = np.array([max(gz(p[0], p[1] + sg * (T_HALF + 0.1)) + 0.05, p[2] + 0.02) for p in P])
        m.side(P, N, sg * T_HALF, top, zf, "cup_concrete", -sg, 0, i0 + 1)
    m.strip(P[i0:i1], N[i0:i1], -T_HALF, T_HALF, "cup_concrete_old", dz=T_H, up=False)
    for x in np.arange(2.0, T_MOUTH_E - 2.0, 6.0):
        b, z, z2 = tunnel_b(x), tunnel_z(x), tunnel_z(x + 2.2)
        for sg in (-1, 1):
            m.face([(x, b + sg * 1.9 - 0.1, z + T_H - 0.02), (x + 2.2, b + sg * 1.9 - 0.1, z2 + T_H - 0.02),
                    (x + 2.2, b + sg * 1.9 + 0.1, z2 + T_H - 0.02), (x, b + sg * 1.9 + 0.1, z + T_H - 0.02)], "cup_light",
                   (0, 0, -1), col=False)
        m.face([(x, b - 0.06, z + 0.012), (x + 2.2, b - 0.06, z2 + 0.012), (x + 2.2, b + 0.06, z2 + 0.012), (x, b + 0.06, z + 0.012)],
               "cup_line_white", (0, 0, 1), col=False)
    collar(m, gz, (-5.0, tunnel_b(0) + T_HALF), (0.0, tunnel_b(0) + T_HALF), (0, 1))
    collar(m, gz, (-5.0, tunnel_b(0) - T_HALF), (4.0, tunnel_b(0) - T_HALF), (0, -1), width=1.0)
    # ---- plaza side: the plaza's surface over the cut, the portal wall, the gauge stripes
    c0, c1, d0, d1 = 110.3, T_MOUTH_E, 19.9, 30.1
    A, D = np.linspace(c0, c1, 7), np.linspace(d0, d1, 7)
    G = np.array([[max(gz(x, y) + 0.03, 106.08) for y in D] for x in A])
    for i in range(6):
        for j in range(6):
            m.face([(A[i], D[j], G[i, j]), (A[i + 1], D[j], G[i + 1, j]), (A[i + 1], D[j + 1], G[i + 1, j + 1]),
                    (A[i], D[j + 1], G[i, j + 1])], "cup_paving", (0, 0, 1))
    zf = tunnel_z(c1)
    b_ = tunnel_b(c1)
    zp = 107.1
    _trench(m, gz, info)
    for (y0, y1, z0) in ((d0, b_ - T_HALF, 100.2), (b_ - T_HALF, b_ + T_HALF, zf + T_H), (b_ + T_HALF, d1, 100.2)):
        m.wall1((c1, y0), (c1, y1), z0, zp, "cup_concrete", (1, 0))
        m.wall1((c1 - 0.3, y0), (c1 - 0.3, y1), 106.0, zp, "cup_concrete", (-1, 0))
        m.face([(c1 - 0.3, y0, zp), (c1, y0, zp), (c1, y1, zp), (c1 - 0.3, y1, zp)], "cup_concrete", (0, 0, 1))
    w = 2 * T_HALF / 10
    for k in range(10):
        m.wall1((c1 + 0.03, b_ - T_HALF + k * w), (c1 + 0.03, b_ - T_HALF + (k + 1) * w), zf + T_H, zf + T_H + 0.35,
                "cup_yellow" if k % 2 == 0 else "cup_frame", (1, 0), col=False)


def _trench(m, gz, info):
    """The sunken ramp from the tunnel up to the plaza streets: paved floor, concrete walls with rails."""
    from vilnius_landmark_cup import rail_line
    k = np.array(TR_Z)
    a = np.r_[T_MOUTH_E, np.arange(T_A1, TR_Z[-1][0] + 0.01, 2.35)]
    a[-1] = TR_Z[-1][0]
    z = np.interp(a, np.r_[T_MOUTH_E, k[:, 0]], np.r_[tunnel_z(T_MOUTH_E), k[:, 1]])
    P, N = np.c_[a, np.full(len(a), TR_B), z], np.tile([0.0, 1.0], (len(a), 1))
    info["trench"] = P
    w = np.clip((a - 172.0) / 7.0, 0, 1)
    c = int(np.argmax(w > 0)) - 1
    m.strip(P[:c + 1], N[:c + 1], -TR_HALF, TR_HALF, "cup_asphalt")
    m.landing(P[c:], N[c:], -TR_HALF, TR_HALF, "cup_asphalt", gz, w[c:])
    n = int(np.searchsorted(a, TR_WALL)) + 1
    for i in range(1, len(a) - 1):
        m.strip(P[i:i + 2] + [[0.6, 0, 0], [-0.6, 0, 0]], N[:2], -0.06, 0.06, "cup_line_white", dz=0.012, col=False)
    zp = TR_TOP + 0.45
    for sg in (-1, 1):
        y, yo = TR_B + sg * TR_HALF, TR_B + sg * (TR_HALF + 0.3)
        for i in range(n - 1):
            m.wall1((a[i], y), (a[i + 1], y), z[i], zp, "cup_concrete_old", (0, -sg), z0q=z[i + 1])
        m.wall1((a[0], yo), (a[n - 1], yo), TR_TOP - 1.0, zp, "cup_concrete", (0, sg))
        m.face([(a[0], y, zp), (a[n - 1], y, zp), (a[n - 1], yo, zp), (a[0], yo, zp)], "cup_concrete", (0, 0, 1))
        m.wall1((a[n - 1], y), (a[n - 1], yo), z[n - 1] - 0.3, zp, "cup_concrete", (1, 0))
        rail_line(m.v, m.F, (a[0], TR_B + sg * (TR_HALF + 0.15)), (a[n - 1], TR_B + sg * (TR_HALF + 0.15)), lambda x, w: zp, 0.65,
                  mat="cup_galv", post_gap=4.0, rails=(1.0,))
        collar(m, gz, (a[0], y), (a[n - 1], y), (0, sg), mat="cup_paving", z_min=TR_TOP, step=6.0, width=COLLAR + 0.2)
        m.side(P, N, sg * TR_HALF, P[:, 2], P[:, 2] - 0.5, "cup_concrete_old", sg, n - 1, len(P), col=False)
    for x in (122.6, 124.4, 126.2):                                       # red and white posts between the lanes
        zz = float(np.interp(x, a, z))
        for q in range(3):
            m.v.tube([*m.F.xy(x, TR_B), zz + 0.3 * q], [*m.F.xy(x, TR_B), zz + 0.3 * q + 0.3], 0.05, 0.05,
                     "cup_white" if q == 1 else "cup_red", n=5)


def game_ground(F, fallback):
    """The ground as the game shows it round CUP (the terrain block of 20 Dec 2026 with the server's road cuts, 0.5 m grid
    in (a, b)), the DTM outside it: the garage's strips and ramps must meet what is drawn, not the raw survey."""
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cup_game_ground.npz")
    if not os.path.isfile(p):
        return fallback
    with np.load(p) as d:
        z, a0, b0, st = d["z"].astype(float), float(d["a0"]), float(d["b0"]), float(d["step"])

    def gz(a, b):
        x, y = (a - a0) / st, (b - b0) / st
        i, j = int(math.floor(x)), int(math.floor(y))
        if not (0 <= i < z.shape[1] - 1 and 0 <= j < z.shape[0] - 1):
            return fallback(a, b)
        f, g = x - i, y - j
        v = (z[j, i] * (1 - f) + z[j, i + 1] * f) * (1 - g) + (z[j + 1, i] * (1 - f) + z[j + 1, i + 1] * f) * g
        return float(v) if np.isfinite(v) else fallback(a, b)
    return gz


def add_neighbour_walls(col, F):
    """The neighbour buildings' collision walls of the road tile whose own collision the mod drops (TILE_DROP)."""
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cup_neighbour_walls.json")
    with open(p, encoding="utf-8") as f:
        T = json.load(f)["tris"]
    for t in T:
        col.poly([F.p(*q) for q in t], "cup_concrete")
    return len(T)


def write_holes(path, to_lonlat):
    """vilnius_lod2/terrain_holes.json for vilniusholes.lua. to_lonlat(a, b) -> (lon, lat)."""
    def ring(poly):
        return [[round(v, 8) for v in to_lonlat(a, b)[::-1]] for a, b in poly]
    d = {"_note": "Written by scripts/vilnius_landmark_models.py (vilnius_cup_garage.py). holes: terrain cut away; paint: "
                  "ground repainted; tiles: parts of a road tile the CUP models replace. [lat, lon]",
         "holes": [{"id": k, "poly": ring(p)} for k, p in terrain_holes()],
         "paint": [{"id": k, "material": "bngEarthGroundAsphalt", "poly": ring(p)} for k, p in asphalt()],
         "tiles": {TILE: {"drop": TILE_DROP, "props": TILE_PROPS}}}
    if os.path.isfile(path):                                    # (the Gelezinio Vilko tunnel's entries stay: build_gv_tunnel.py)
        with open(path, encoding="utf-8") as f:
            old = json.load(f)
        for k in ("holes", "paint", "fill"):
            d[k] = d.get(k, []) + [e for e in old.get(k, []) if str(e.get("id", "")).startswith("gv_")]
        d["tiles"].update({k: v for k, v in old.get("tiles", {}).items() if k != TILE})
    with open(path + ".tmp", "w", encoding="utf-8", newline="\n") as f:
        json.dump(d, f, indent=1)
    os.replace(path + ".tmp", path)
    return d
