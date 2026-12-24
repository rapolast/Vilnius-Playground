#!/usr/bin/env python3
"""The river bank under the Neris bridges, put right in the game's ground.

The city's LiDAR ground (data/lithuania/terrarium) has a tongue of earth under every bridge end: the bank top was carried
out under the deck to the river (Žaliasis tiltas: 9 m over the promenade that runs under it). Here the bank goes on under
the deck as it stands on both sides of it: every level in the deck's strip is read off left and right of the bridge, at
the same distance from the river, and joined by a straight line. Ground is only ever taken away, never added.

Also the strip of earth inside the north mouth of the Gelezinio Vilko tunnel (TunnelMouth, 2026-12-23): the southbound
road is dug out there, but its last 4 m beside the northbound tunnel stood 4.6 m high and the road was laid over it.

The LiDAR tiles themselves stay as they are: corrected copies go to data/lithuania/terrarium_under_bridges, which
server/dem.py reads first. Take that folder away and the old ground is back.

  python scripts/vilnius_under_bridges.py --check      measure only, write nothing
  python scripts/vilnius_under_bridges.py              write the tiles
"""
import argparse
import io
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, os.path.join(os.path.dirname(HERE), "server")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import vilnius_riverbank as vr  # noqa: E402  (Ground, to_grid, to_lonlat)

OUT_NAME = "terrarium_under_bridges"
END_M = 3.0             # the ground under the first metres of the deck stays: the abutment
SIDE_M = 7.0            # the strip goes this far past the outer lines of the bridge (deck edge + the LiDAR's rounding)
STEP_M = 0.5
MIN_CUT_M = 0.15        # less than this over the joined bank is left alone
ZOOMS = (13, 14, 15, 16)
# The drawn lines of each bridge (carriageways and walks), only their part on the bridge. OpenStreetMap / Overture, [lat, lon]
BRIDGES = [
    ("Žaliasis tiltas", [
        [[54.690993, 25.27989], [54.691281, 25.279934], [54.691943, 25.280056]],
        [[54.690987, 25.280024], [54.691939, 25.280174]],
        [[54.691006, 25.279691], [54.691954, 25.279863]],
    ]),
    ("Karaliaus Mindaugo tiltas", [
        [[54.689463, 25.288263], [54.688553, 25.288015]],
        [[54.689433, 25.2885], [54.688534, 25.288254]],
        [[54.68854, 25.288145], [54.689451, 25.288391]],
    ]),
    ("Žvėryno tiltas", [
        [[54.690447, 25.25804], [54.690392, 25.25965]],
        [[54.690494, 25.258046], [54.690444, 25.259656]],
        [[54.690531, 25.258051], [54.690478, 25.25966]],
    ]),
    ("Liubarto tiltas", [
        [[54.688968, 25.257504], [54.688629, 25.259912], [54.688255, 25.262504]],
        [[54.68906, 25.257513], [54.68882, 25.259226]],
        [[54.688883, 25.257507], [54.688643, 25.259194]],
    ]),
    ("Geležinio Vilko g.", [
        [[54.696443, 25.26378], [54.694786, 25.263885], [54.69414, 25.263893]],
        [[54.694133, 25.264134], [54.69439, 25.264142], [54.694589, 25.264135], [54.696447, 25.263984]],
        [[54.69644, 25.263652], [54.694896, 25.26377], [54.694481, 25.263786], [54.694146, 25.263759]],
        [[54.696453, 25.264118], [54.6949, 25.264242], [54.694487, 25.264258], [54.694128, 25.264258]],
    ]),
    ("Šilo tiltas", [
        [[54.705256, 25.308267], [54.705569, 25.305308]],
        [[54.705341, 25.308295], [54.705605, 25.305817], [54.70565, 25.305332]],
        [[54.705736, 25.305362], [54.705425, 25.30832]],
    ]),
    ("Žirmūnų tiltas", [
        [[54.694097, 25.302887], [54.694993, 25.300671]],
        [[54.695052, 25.300743], [54.694158, 25.30296]],
        [[54.694214, 25.303026], [54.695107, 25.300811]],
    ]),
]


def river_dir(river, p, reach=40.0):
    """The way the bank runs near p: the main direction of the river's outline within reach of it."""
    q = river[np.hypot(*(river - p).T) < reach]
    if len(q) < 3:
        return None
    _u, _s, vt = np.linalg.svd(q - q.mean(0))
    return vt[0]


class Bridge:
    """One bridge: its strip, and the ground that belongs there."""

    def __init__(self, name, lines, river, gz):
        import shapely
        self.name, self.gz = name, gz
        L = [vr.to_grid([(lo, la) for la, lo in ln]) for ln in lines]
        a = L[0][-1] - L[0][0]
        L = [p if np.dot(p[-1] - p[0], a) > 0 else p[::-1] for p in L]
        self.a = a / np.hypot(*a)
        self.n = np.array([-self.a[1], self.a[0]])
        self.o = L[0][0]
        S = [((p - self.o) @ self.a, (p - self.o) @ self.n) for p in L]
        self.s0, self.s1 = max(s[0] for s, _ in S) + END_M, min(s[-1] for s, _ in S) - END_M
        self.t0, self.t1 = min(t.min() for _, t in S) - SIDE_M, max(t.max() for _, t in S) + SIDE_M
        # which way the bank runs, where the axis meets each bank
        mid = (self.t0 + self.t1) / 2
        axis = shapely.LineString([self.at(self.s0 - 30, mid), self.at(self.s1 + 30, mid)])
        hit = shapely.get_coordinates(axis.intersection(shapely.LinearRing(river)))
        hs = sorted(float((h - self.o) @ self.a) for h in hit)
        dense = shapely.get_coordinates(shapely.segmentize(shapely.LinearRing(river), 3.0))
        self.mid_s = (hs[0] + hs[-1]) / 2
        self.slope = []                             # ds per dt along the bank, at the two banks
        for h in (hs[0], hs[-1]):
            u = river_dir(dense, self.at(h, mid))
            k = 0.0 if u is None else float(np.dot(u, self.a) / (np.dot(u, self.n) or 1e-9))
            self.slope.append(k if abs(k) < 1.2 else 0.0)

    def at(self, s, t):
        s, t = np.broadcast_arrays(np.asarray(s, float), np.asarray(t, float))
        return self.o + s[..., None] * self.a + t[..., None] * self.n

    def cut(self, x, y):
        """Metres of ground to take away at grid metres x, y (0 outside the strip)."""
        P = np.stack([np.asarray(x, float), np.asarray(y, float)], -1) - self.o
        s, t = P @ self.a, P @ self.n
        out = np.zeros(s.shape)
        m = (s > self.s0) & (s < self.s1) & (t > self.t0) & (t < self.t1)
        if not m.any():
            return out
        s, t = s[m], t[m]
        k = np.where(s < self.mid_s, *self.slope)
        z = []
        for te in (self.t0, self.t1):
            e = self.at(s + k * (te - t), np.full(len(t), te))
            z.append(self.gz(e[:, 0], e[:, 1]))
        f = (t - self.t0) / (self.t1 - self.t0)
        want = z[0] * (1 - f) + z[1] * f
        p = self.at(s, t)
        c = self.gz(p[:, 0], p[:, 1]) - want
        c = np.where(np.isfinite(c) & (c > MIN_CUT_M), c, 0.0)
        # (the first two metres past the abutment ease in: a steep face, not a slit in the ground)
        ease = np.clip(np.minimum(s - self.s0, self.s1 - s) / 2.0, 0, 1)
        out[m] = c * ease
        return out

    def box(self):
        c = self.at([self.s0, self.s0, self.s1, self.s1], [self.t0, self.t1, self.t0, self.t1])
        return c.min(0), c.max(0)


class TunnelMouth:
    """The southbound road's floor carried on to the middle wall inside the tunnel's north mouth, only in the finest tiles.
    (u, t) metres of build_gv_tunnel.py: across to the east, along to the north."""
    name = "Geležinio Vilko tunnel, north mouth"
    zooms = (16,)
    U, T = (-4.6, 1.35), (318.8, 346.0)
    FLOOR = ((318.0, 91.0), (330.0, 91.05), (346.0, 91.15))         # (t, the graded road beside the strip)

    def __init__(self, gz):
        import build_gv_tunnel as gv
        self.gv, self.gz = gv, gz

    def cut(self, x, y):
        q = self.gv.ut(np.stack([np.asarray(x, float), np.asarray(y, float)], -1))
        u, t = q[..., 0], q[..., 1]
        out = np.zeros(u.shape)
        m = (u > self.U[0]) & (u < self.U[1]) & (t > self.T[0]) & (t < self.T[1])
        if m.any():
            c = self.gz(np.asarray(x, float)[m], np.asarray(y, float)[m]) - np.interp(t[m], *np.transpose(self.FLOOR))
            out[m] = np.where(np.isfinite(c) & (c > MIN_CUT_M), c, 0.0)
        return out

    def box(self):
        c = self.gv.xy(np.array([self.U[0], self.U[0], self.U[1], self.U[1]]), np.array([*self.T, *self.T]))
        return c.min(0), c.max(0)


def bridges(gz):
    import json
    river = vr.to_grid(json.load(open(vr.SRC_JSON, encoding="utf-8"))["river"])
    return [Bridge(n, ln, river, gz) for n, ln in BRIDGES]


def tile_xy(lon, lat, z):
    n = 1 << z
    return (lon + 180) / 360 * n, (1 - np.arcsinh(np.tan(np.radians(lat))) / math.pi) / 2 * n


def pixels(z, x, y, n=512):
    """Grid metres of a tile's pixel centres."""
    u = x + (np.arange(n) + 0.5) / n
    v = y + (np.arange(n) + 0.5) / n
    lon = u / (1 << z) * 360 - 180
    lat = np.degrees(np.arctan(np.sinh(math.pi * (1 - 2 * v / (1 << z)))))
    lon, lat = np.meshgrid(lon, lat)
    g = vr.to_grid(np.c_[lon.ravel(), lat.ravel()])
    return g[:, 0].reshape(n, n), g[:, 1].reshape(n, n)


def write_tiles(bs, src, out):
    from PIL import Image
    todo = {}
    for b in bs:
        lo, hi = b.box()
        lon, lat = vr.to_lonlat(np.array([lo[0], hi[0]]), np.array([lo[1], hi[1]]))
        for z in getattr(b, "zooms", ZOOMS):
            X, Y = tile_xy(lon, lat, z)
            for x in range(int(X.min()), int(X.max()) + 1):
                for y in range(int(Y.min()), int(Y.max()) + 1):
                    todo.setdefault((z, x, y), []).append(b)
    wrote = 0
    for (z, x, y), near in sorted(todo.items()):
        p = os.path.join(src, str(z), str(x), f"{y}.webp")
        if not os.path.isfile(p):
            continue
        a = np.asarray(Image.open(p).convert("RGB"), np.int64)
        v = (a[..., 0] << 16) + (a[..., 1] << 8) + a[..., 2]            # (1/256 m over -32768 m)
        gx, gy = pixels(z, x, y, len(a))
        c = np.zeros(v.shape)
        for b in near:
            c = np.maximum(c, b.cut(gx, gy))
        c[v < (32768 - 1000) * 256] = 0                                 # (no ground there)
        if not (c > 0).any():
            continue
        v = v - np.round(c * 256).astype(np.int64)
        q = np.stack([v >> 16, (v >> 8) & 255, v & 255], -1).astype(np.uint8)
        f = io.BytesIO()
        Image.fromarray(q, "RGB").save(f, "WEBP", lossless=True, quality=60, exact=True)
        if not (np.asarray(Image.open(io.BytesIO(f.getvalue())).convert("RGB")) == q).all():
            raise SystemExit(f"tile {z}/{x}/{y} does not read back as written")
        d = os.path.join(out, str(z), str(x))
        os.makedirs(d, exist_ok=True)
        t = os.path.join(d, f"{y}.webp")
        with open(t + ".tmp", "wb") as h:
            h.write(f.getvalue())
        os.replace(t + ".tmp", t)
        wrote += 1
    return wrote


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="measure only, write nothing")
    a = ap.parse_args(argv)
    import vilnius_paths as vp
    src = os.path.join(vp.DATA_LT, "terrarium")
    gz = vr.Ground(os.path.join(src, "16"))
    bs = bridges(gz)
    for b in bs:
        s, t = np.meshgrid(np.arange(b.s0, b.s1, STEP_M), np.arange(b.t0, b.t1, STEP_M))
        P = b.at(s, t)
        c = b.cut(P[..., 0], P[..., 1])
        print(f"{b.name}: {b.s1 - b.s0:.0f} x {b.t1 - b.t0:.0f} m, up to {c.max():.1f} m taken away on {(c > 0).sum() * STEP_M ** 2:.0f} m2"
              f" (bank turned {', '.join(f'{math.degrees(math.atan(k)):.0f}' for k in b.slope)} deg)")
    mouth = TunnelMouth(gz)
    P = mouth.gv.xy(*np.meshgrid(np.arange(*mouth.U, STEP_M), np.arange(*mouth.T, STEP_M)))
    c = mouth.cut(P[..., 0], P[..., 1])
    print(f"{mouth.name}: up to {c.max():.1f} m taken away on {(c > 0).sum() * STEP_M ** 2:.0f} m2")
    if a.check:
        return 0
    bs.append(mouth)
    print(f"wrote {write_tiles(bs, src, os.path.join(vp.DATA_LT, OUT_NAME))} tiles")
    return 0


if __name__ == "__main__":
    sys.exit(main())
