"""Drive check of the CUP garage (no game needed): a car-sized box (1.9 x 4.6 x 2.05 m) driven along every route, on the
collision meshes of the three CUP shapes and the terrain left after the cut of vilnius_cup_garage.terrain_holes().

Along each route, both lanes: the wheels always have ground, no step over 5 cm, nothing drawn or solid in the box.

    python scripts\\qc_cup_garage.py            (the PC's DTM as the ground)
"""
import math
import sys

import numpy as np

import vilnius_cup_garage as g

CAR = (1.9, 4.6, 2.05)
WHEEL = (0.8, 1.35)
STEP = 0.05


def fillet(pts, r=5.0, step=0.25):
    """A polyline of (a, b) with its corners rounded, resampled every `step` m."""
    P = [np.array(p, float) for p in pts]
    out = [P[0]]
    for p, q, s in zip(P[:-2], P[1:-1], P[2:]):
        u, v = (p - q) / np.linalg.norm(p - q), (s - q) / np.linalg.norm(s - q)
        ang = math.acos(float(np.clip(u @ v, -1, 1)))
        if ang > math.pi - 0.02:
            out.append(q)
            continue
        t = min(r / math.tan(ang / 2), 0.49 * np.linalg.norm(p - q), 0.49 * np.linalg.norm(s - q))
        for k in np.linspace(0, 1, 12):
            out.append((1 - k) ** 2 * (q + u * t) + 2 * k * (1 - k) * q + k * k * (q + v * t))
    out.append(P[-1])
    Q = np.array(out)
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(Q, axis=0).T))]
    keep = np.r_[True, np.diff(d) > 1e-9]
    n = np.arange(0, d[-1], step)
    return np.c_[np.interp(n, d[keep], Q[keep, 0]), np.interp(n, d[keep], Q[keep, 1])]


def offset(P, h):
    d = np.gradient(P, axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    return P + np.c_[-d[:, 1], d[:, 0]] * h


def routes():
    """name -> (points (a, b), start height, both lanes?)."""
    e = g.entry_line(97.0)[1][:, :2]
    ring = g.ring_line(2)[1][:, :2]
    aisle = [(47.2, 48.2), (20.0, 48.2), (20.0, 27.0)]
    R = {"entry": (np.vstack([[(-13.0, 15.0)], e[:-4], fillet([(e[-5][0] + 0.3, 7.0), (47.3, 7.0), (47.3, 20.0)])]), 96.8, 1.75),
         "tunnel": (np.array([(-9.0, 23.6), (-5.0, 23.6), (40.0, g.tunnel_b(40.0)), (g.T_A1, g.tunnel_b(g.T_A1)), (184.0, 25.0)]),
                    96.7, 1.6)}
    for n in (2, 3, 4):
        R[f"floor{n}"] = (fillet([(47.2, 18.0)] + aisle), g.Z[n], 0.0)
        R[f"floor{n}_middle"] = (fillet([(47.2, 20.0), (47.2, 30.0), (20.0, 30.0), (20.0, 27.0)], r=4.0), g.Z[n], 0.0)
        R[f"ramp{n}to{n + 1}"] = (np.vstack([[(20.0, 34.0)], ring[:-1], fillet([(43.0, 7.5), (47.4, 7.5), (47.4, 22.0)])]), g.Z[n], 2.2)
    R["floor5_roof"] = (fillet([(47.2, 18.0)] + aisle + [(20.0, 23.5), (47.2, 23.5)], r=4.0), g.Z[5], 0.0)
    return R


def resample(P, step=0.25):
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
    k = np.r_[True, np.diff(d) > 1e-9]
    n = np.arange(0, d[-1], step)
    return np.c_[np.interp(n, d[k], P[k, 0]), np.interp(n, d[k], P[k, 1])]


class Tris:
    def __init__(self, T, tag):
        n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
        L = np.linalg.norm(n, axis=1)
        k = L > 1e-9
        self.T, self.tag, self.nz = T[k], np.asarray(tag, object)[k], n[k, 2] / L[k]
        self.lo, self.hi = self.T.min(1), self.T.max(1)
        self.floor = np.abs(self.nz) > 0.3

    def heights(self, x, y):
        w = self.floor & (self.lo[:, 0] <= x) & (self.hi[:, 0] >= x) & (self.lo[:, 1] <= y) & (self.hi[:, 1] >= y)
        T = self.T[w]
        if not len(T):
            return np.zeros(0)
        p, q, r = T[:, 0], T[:, 1], T[:, 2]
        d = (q[:, 0] - p[:, 0]) * (r[:, 1] - p[:, 1]) - (r[:, 0] - p[:, 0]) * (q[:, 1] - p[:, 1])
        u = ((x - p[:, 0]) * (r[:, 1] - p[:, 1]) - (r[:, 0] - p[:, 0]) * (y - p[:, 1])) / d
        v = ((q[:, 0] - p[:, 0]) * (y - p[:, 1]) - (x - p[:, 0]) * (q[:, 1] - p[:, 1])) / d
        k = (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6)
        return (p[:, 2] + u * (q[:, 2] - p[:, 2]) + v * (r[:, 2] - p[:, 2]))[k]

    def hits(self, c, R, half):
        """Triangles that cut the box (centre c, axes the rows of R, half sizes)."""
        rad = float(np.linalg.norm(half))
        w = np.where(((self.lo <= c + rad) & (self.hi >= c - rad)).all(1))[0]
        if not len(w):
            return []
        V = (self.T[w] - c) @ R.T
        E = np.stack([V[:, 1] - V[:, 0], V[:, 2] - V[:, 1], V[:, 0] - V[:, 2]], 1)
        ax = [np.tile(e, (len(w), 1)) for e in np.eye(3)] + [np.cross(E[:, 0], E[:, 1])]
        ax += [np.cross(np.eye(3)[i], E[:, j]) for i in range(3) for j in range(3)]
        ok = np.ones(len(w), bool)
        for A in ax:
            p = np.einsum("nij,nj->ni", V, A)
            r = np.abs(A) @ half
            ok &= ~((p.min(1) > r + 1e-9) | (p.max(1) < -r - 1e-9))
        return [self.tag[k] for k in w[ok]]


def drive(P, z0, solid, seen):
    """(largest step, lowest wheel support missing?, [(a, b, z, what)] hits, end height)."""
    P = resample(P)
    d = np.gradient(P, axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    z, worst, hits, holes = z0, 0.0, [], []
    prev = None
    for i, (p, t) in enumerate(zip(P, d)):
        n = np.array([-t[1], t[0]])
        zs = []
        for sx in (1, -1):
            for sy in (1, -1):
                q = p + t * WHEEL[1] * sx + n * WHEEL[0] * sy
                h = solid.heights(*q)
                h = h[h < z + 0.6]
                zs.append(h.max() if len(h) else -1e9)
        zs = np.array(zs)
        if zs.min() < z - 1.0:
            holes.append((round(p[0], 1), round(p[1], 1), round(z, 2), [round(float(v), 2) for v in zs]))
            zs = np.maximum(zs, z)
        z = float(zs.mean())
        if prev is not None:
            worst = max(worst, float(np.abs((zs - prev) - (zs - prev).mean()).max()), float(np.abs(zs - prev).max()) - 0.25 * 0.14)
        prev = zs
        f = np.array([t[0], t[1], (zs[:2].mean() - zs[2:].mean()) / (2 * WHEEL[1])])
        f /= np.linalg.norm(f)
        s = np.array([n[0], n[1], 0.0])
        u = np.cross(f, s)
        c = np.array([p[0], p[1], z]) + u * (0.22 + (CAR[2] - 0.22) / 2)
        for tag in set(seen.hits(c, np.stack([f, s, u]), np.array([CAR[1] / 2, CAR[0] / 2, (CAR[2] - 0.22) / 2]))):
            hits.append((round(p[0], 1), round(p[1], 1), round(z, 2), tag))
    return worst, holes, hits, z


def in_poly(x, y, poly):
    c = False
    for (x0, y0), (x1, y1) in zip(poly, poly[1:] + poly[:1]):
        if (y0 > y) != (y1 > y) and x < (x1 - x0) * (y - y0) / (y1 - y0) + x0:
            c = not c
    return c


def cell_cut(sq, poly):
    """Does the terrain square (4 (a, b) corners) touch the polygon (separating axes; the polygon in convex parts)?"""
    from shapely.geometry import Polygon
    return Polygon(sq).intersects(poly)


def run(shapes, terrain, log=print, only=None):
    """shapes {id: (vis T, vis tag, col T)} in (a, b, z); terrain (T, tag) after the cut. -> all routes pass?"""
    solid = Tris(np.concatenate([s[2] for s in shapes.values()] + [terrain[0]]),
                 np.concatenate([[k + ":solid"] * len(s[2]) for k, s in shapes.items()] + [terrain[1]]))
    seen = Tris(np.concatenate([s[0] for s in shapes.values()] + [s[2] for s in shapes.values()] + [terrain[0]]),
                np.concatenate([s[1] for s in shapes.values()] + [[k + ":solid"] * len(s[2]) for k, s in shapes.items()] + [terrain[1]]))
    ok = True
    z_end = 0.0
    for name, (P, z0, lane) in routes().items():
        if only and name not in only:
            continue
        for h in ((-lane, lane) if lane else (0.0,)):
            Q = offset(resample(P, 0.5), h)
            for way, W, zz in (("up", Q, z0), ("down", Q[::-1], None)):
                if zz is None:
                    zz = z_end + 0.05
                w, holes, hits, z_end = drive(W, zz, solid, seen)
                good = w <= STEP and not holes and not hits
                ok = ok and good
                log(f"{'PASS' if good else 'FAIL'} {name} lane {h:+.2f} {way}: step {100 * w:.1f} cm, ends at {z_end:.2f}"
                    + (f", no ground {len(holes)}: {holes[:2]}" if holes else "") + (f", touches {len(hits)}: {hits[:4]}" if hits else ""))
    return ok


def ab_tris(m, F):
    P, T, M, _ = m.arrays()
    d = P[:, :2] - F.o
    Q = np.c_[d @ F.u, d @ F.n, P[:, 2]]
    return Q[T], M


def build_shapes(ground):
    import vilnius_landmark_cup as cup
    import vilnius_landmark_models as vlm
    out = {}
    for k, fn in (("cup_building", cup.build_cup_building), ("cup_garage", cup.build_cup_garage), ("cup_site", cup.build_cup_site)):
        v, c, info = fn(ground)
        T, M = ab_tris(v, info["frame"])
        out[k] = (T, np.array([k + ":" + vlm.MAT_NAMES[i] for i in M], object), ab_tris(c, info["frame"])[0])
    return out


def terrain_tris(ground, F, corner=None, box=(-20, 190, 0, 60)):
    """The ground as 1 m squares in the game's own axes (corner(i, j) -> grid x, y; the plain grid when None), those that
    touch a terrain_holes() polygon left out."""
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    from shapely.prepared import prep
    holes = prep(unary_union([Polygon(p) for _, p in g.terrain_holes()]))
    a0, a1, b0, b1 = box
    c = np.array([F.xy(a, b) for a in (a0, a1) for b in (b0, b1)]).reshape(-1, 2)
    x0, y0 = np.floor(c.min(0))
    x1, y1 = np.ceil(c.max(0))
    X, Y = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1))
    if corner is not None:
        X, Y = corner(X, Y)
    d = np.stack([X, Y], -1) - F.o
    A, D = d @ F.u, d @ F.n
    Zg = np.vectorize(lambda x, y: float(ground(x, y)))(X, Y)
    G = np.stack([A, D, Zg], -1)
    T, cut = [], 0
    for j in range(G.shape[0] - 1):
        for i in range(G.shape[1] - 1):
            q = G[j, i], G[j, i + 1], G[j + 1, i + 1], G[j + 1, i]
            m = (q[0] + q[2]) / 2
            if not (a0 < m[0] < a1 and b0 < m[1] < b1):
                continue
            if holes.intersects(Polygon([v[:2] for v in q])):
                cut += 1
                continue
            T += [(q[0], q[1], q[2]), (q[0], q[2], q[3])]
    return np.array(T), np.array(["terrain"] * len(T), object), cut


def main():
    import vilnius_landmark_cup as cup
    import vilnius_landmark_models as vlm
    ground = vlm.ground_fn()
    F = cup.CFrame()
    gz = g.game_ground(F, cup._gz(F, ground))

    def xy(x, y):
        d = np.array([x, y]) - F.o
        return gz(float(d @ F.u), float(d @ F.n))
    T, tag, cut = terrain_tris(xy, F)
    print(f"terrain squares cut away: {cut}")
    ok = run(build_shapes(ground), (T, tag))
    print("ALL ROUTES PASS" if ok else "SOME ROUTES FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
