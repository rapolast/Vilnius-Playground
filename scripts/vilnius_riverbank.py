#!/usr/bin/env python3
"""The Neris quays of central Vilnius: concrete edge, flat paved promenade and the stairs up to the streets.

Replaces two older banks (Rapolas, 2026-12-22, "not aligned with the Neris river"): the river wall of the Baltasis park
model (its build_wall, gone from vilnius_landmark_park.py: east of t = -188 it ran across the river and along the far bank) and the
raised path ribbons of server/nerisembankment.py (drawn over the ground-painted paths of vilniuscity.walk_paint).

Where: along the OpenStreetMap outline of the river, only where the city's LiDAR shows a quay: a flat ledge 0.6 - 2 m
over the water within 3.5 m of the edge, with a mapped path on it. A natural bank is left alone.
Section, from the water (Mapillary street photos, Tolerancijos g.): concrete wall and a light concrete edge 0.9 m wide,
a 0.7 m band of dark setts, large grey slabs, a sett band against the foot of the grass slope. The ground cannot be cut,
so the paving lies just over the LiDAR's ledge and ends where the slope rises out of it.
The materials are the game's own (/assets/materials), UVs in metres.

  python scripts/vilnius_riverbank.py --check         build and check, write nothing
  python scripts/vilnius_riverbank.py                 write landmarks/neris_quay_*.cdae, the materials, the manifest
                                                      entries and data/lithuania/city/vilnius_riverbank.json (the zones
                                                      server/surface.py paints: paving, and grass in place of mud)
Needs shapely (the venv has it). Input: scripts/vilnius_riverbank_src.json (river outline, steps), data/lithuania/terrarium.
"""
import argparse
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, os.path.join(os.path.dirname(HERE), "server")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import vilnius_landmark_models as vlm  # noqa: E402  (grid_xy, the DTM tiles' place)

SRC_JSON = os.path.join(HERE, "vilnius_riverbank_src.json")
STATION_M = 3.0             # m between cross-sections
SHAPE_M = 360.0             # m of quay in one shape
FACE_OUT_M = 0.8            # the wall stands this far out from the LiDAR's edge (the game's bank slopes into the water)
FACE_DEPTH_M = 1.6          # the wall goes this far under the water
LIFT_M = 0.10               # paving over the LiDAR ledge
MAX_GRADE = 0.04            # along the promenade
EDGE_M, SETT_M, BACK_M = 0.9, 0.7, 0.6      # concrete edge, sett band at the water, sett band at the slope
WIDTH_M = (3.6, 7.0)        # promenade width from the wall's face
STAIR_W, RISER_M = 3.0, 0.15
STAIR_REACH_M = 9.0         # a flight's foot this near the promenade is led onto it
RADIUS_M = 1000             # shown within
A = "/assets/materials/tileable/"
# name: (colour, normal, roughness map or None, ao or None, baseColorFactor, m per repeat along / across, ground model)
MATS = {
    "vilnius_quay_slabs": ("concrete/slabs_brutalist/t_slabs_brutalist_b.color.dds",
                           "concrete/slabs_brutalist/t_slabs_brutalist_nm.normal.dds",
                           "concrete/slabs_brutalist/t_slabs_brutalist_r.data.dds",
                           "concrete/slabs_brutalist/t_slabs_brutalist_ao.data.dds", (0.50, 0.50, 0.50), 2.4, 1.2, "CONCRETE"),
    "vilnius_quay_edge": ("concrete/concrete_plain/t_concrete_plain_b.color.dds",
                          "concrete/concrete_plain/t_concrete_plain_nm.normal.dds",
                          "concrete/concrete_plain/t_concrete_plain_r.data.dds",
                          "concrete/concrete_plain/t_concrete_plain_ao.data.dds", (0.86, 0.84, 0.79), 4.0, 4.0, "CONCRETE"),
    "vilnius_quay_wall": ("concrete/concrete_insitu/concrete_insitu_d.dds",
                          "concrete/concrete_insitu/concrete_insitu_n.dds", None, None, (0.58, 0.57, 0.53), 4.0, 4.0, "CONCRETE"),
    "vilnius_quay_setts": ("paving/t_italy_cobblestone/t_italy_cobblestone_d.color.dds",
                           "paving/t_italy_cobblestone/t_italy_cobblestone_n.normal.dds", None, None,
                           (0.62, 0.62, 0.62), 1.6, 1.6, "COBBLESTONE"),
}
NAMES = list(MATS)
SLAB, EDGE, WALL, SETT = range(4)


# ---------------------------------------------------------------- ground
class Ground:
    """The LiDAR ground (terrarium z16 tiles) at grid metres, vectorised, bilinear."""

    def __init__(self, folder=None):
        if folder is None:
            import vilnius_paths as vp
            folder = os.path.join(vp.DATA_LT, "terrarium", "16")
        self.dir, self.tiles = folder, {}

    def _tile(self, k):
        if k not in self.tiles:
            from PIL import Image
            p = os.path.join(self.dir, str(k[0]), f"{k[1]}.webp")
            a = None
            if os.path.isfile(p):
                a = np.asarray(Image.open(p).convert("RGB"), np.float64)
                a = a[..., 0] * 256 + a[..., 1] + a[..., 2] / 256 - 32768
                a[a < -1000] = np.nan
            self.tiles[k] = a
        return self.tiles[k]

    def _px(self, c, r, n):
        out = np.full(c.shape, np.nan)
        tx, ty = c // n, r // n
        for k in {(int(a), int(b)) for a, b in zip(tx.ravel(), ty.ravel())}:
            t = self._tile(k)
            if t is not None:
                m = (tx == k[0]) & (ty == k[1])
                out[m] = t[r[m] - k[1] * n, c[m] - k[0] * n]
        return out

    def __call__(self, x, y):
        x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
        lon, lat = to_lonlat(x, y)
        n = 512
        u = (lon + 180) / 360 * 65536 * n - 0.5
        v = (1 - np.arcsinh(np.tan(np.radians(lat))) / math.pi) / 2 * 65536 * n - 0.5
        c, r = np.floor(u).astype(np.int64), np.floor(v).astype(np.int64)
        f, g = u - c, v - r
        return ((self._px(c, r, n) * (1 - f) + self._px(c + 1, r, n) * f) * (1 - g)
                + (self._px(c, r + 1, n) * (1 - f) + self._px(c + 1, r + 1, n) * f) * g)


def to_lonlat(x, y):
    lat = vlm.ORIGIN_LAT + np.degrees(np.asarray(y) / vlm.R_EARTH)
    lon = vlm.ORIGIN_LON + np.degrees(np.asarray(x) / (vlm.R_EARTH * math.cos(math.radians(vlm.ORIGIN_LAT))))
    return lon, lat


def to_grid(lonlat):
    return np.array([vlm.grid_xy(la, lo) for lo, la in lonlat], np.float64)


# ---------------------------------------------------------------- the banks
def _roll(v, k, fn, wrap=False):
    p = np.pad(v, k // 2, mode="wrap" if wrap else "edge")
    return fn(np.lib.stride_tricks.sliding_window_view(p, k), -1)


def _runs(m):
    d = np.diff(np.r_[0, np.asarray(m, int), 0])
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def _tangents(P):
    t = np.gradient(P, axis=0)
    return t / np.maximum(np.hypot(*t.T), 1e-9)[:, None]


def find_quays(river, paths, gz, step=2.0):
    """[(P edge points, N landward normals, water level)] of every stretch of bank with a flat ledge at the water."""
    import shapely
    from shapely.geometry import LinearRing, LineString, Point, Polygon
    ring = LinearRing(river)
    S = np.arange(0, ring.length, step)
    P = np.array([ring.interpolate(s).coords[0] for s in S])
    T = np.roll(P, -3, 0) - np.roll(P, 3, 0)
    T /= np.hypot(*T.T)[:, None]
    N = np.c_[T[:, 1], -T[:, 0]]
    if Polygon(river).contains(Point(P[50] + 2 * N[50])):
        N = -N
    d = np.arange(-10, 6.01, 0.5)
    Z = gz(P[:, None, 0] + N[:, None, 0] * d, P[:, None, 1] + N[:, None, 1] * d)
    have = np.isfinite(Z).all(1)
    Z = np.where(have[:, None], Z, 0.0)
    W = _roll(np.median(Z[:, d <= -5], 1), 61, np.median, wrap=True)
    ledge = Z[:, (d >= 1) & (d <= 3.5)]
    h = np.median(ledge, 1) - W
    ok = have & (h > 0.6) & (h < 2.0) & (np.ptp(ledge, axis=1) < 0.35)
    tree = shapely.STRtree([LineString(p) for p in paths])
    walk = np.zeros(len(P), bool)
    walk[tree.query(shapely.points(P), predicate="dwithin", distance=7.0)[0]] = True
    ok &= walk
    for a, b in _runs(~ok):                         # (a moored boat, a stair's foot, a bridge: the quay runs on)
        if (b - a) * step <= 40 and have[a:b].all():
            ok[a:b] = True
    # the LiDAR's own edge: where the ground first stands 0.6 m over the water
    over = Z > W[:, None] + 0.6
    first = np.where(over.any(1), d[np.argmax(over, 1)], 0.0)
    out = []
    for a, b in _runs(ok):
        if (b - a) * step < 50:
            continue
        off = np.clip(_roll(_roll(first[a:b], 15, np.median), 9, np.mean), -1.5, 1.5)
        Q = P[a:b] + N[a:b] * off[:, None]
        for c in range(2):                          # (no corners of the drawn outline)
            Q[:, c] = _roll(Q[:, c], 9, np.mean)
        out.append((Q, N[a:b], _roll(W[a:b], 31, np.mean)))
    return out


def build_quay(Q, N, W, gz):
    """Cross-sections of one stretch: face points, normals, paving height, width, water level."""
    L = np.r_[0, np.cumsum(np.hypot(*np.diff(Q, axis=0).T))]
    n = max(4, int(L[-1] / STATION_M) + 1)
    s = np.linspace(0, L[-1], n)
    C = np.c_[np.interp(s, L, Q[:, 0]), np.interp(s, L, Q[:, 1])]
    w = np.interp(s, L, W)
    t = _tangents(C)
    nn = np.c_[t[:, 1], -t[:, 0]]
    ref = np.c_[np.interp(s, L, N[:, 0]), np.interp(s, L, N[:, 1])]
    if (nn * ref).sum() < 0:
        nn = -nn
    F = C - nn * FACE_OUT_M
    d = np.arange(0, 9.01, 0.25)
    # (the ground half a station either side counts too: nothing pokes through between two cross-sections)
    Z = np.stack([gz(F[:, None, 0] + nn[:, None, 0] * d + t[:, None, 0] * o, F[:, None, 1] + nn[:, None, 1] * d + t[:, None, 1] * o)
                  for o in (-1.5, -0.75, 0, 0.75, 1.5)])
    Z = np.nanmax(Z, 0)
    core = Z[:, (d >= 1.2) & (d <= 3.4)]
    base = _roll(np.percentile(core, 50, axis=1), 7, np.median)
    rel = base - w
    far = np.abs(rel - np.median(rel)) > 0.6         # (a bridge's deck or a boat in the LiDAR: the paving runs on)
    base = np.where(far, w + np.interp(s, s[~far], rel[~far]), base)
    core = np.where(far[:, None], base[:, None], core)
    z = _roll(base, 7, np.mean) + LIFT_M
    top = np.minimum(core.max(1), base + 0.25) + 0.03       # (a boat's gangway or a person is not the ledge)
    z = np.maximum(z, top)
    gap = np.abs(s[:, None] - s[None, :]) * MAX_GRADE
    z = (z[None, :] - gap).max(1)                    # (never steeper than MAX_GRADE, never under the ledge)
    z = np.maximum(_roll(z, 5, np.mean), z)
    z = (z[None, :] - gap).max(1)
    # the slope's foot: where the ground stands over the paving for good
    toe = np.empty(n)
    for i in range(n):
        up = Z[i] > z[i] + 0.10
        k = [j for j in range(len(d) - 3) if d[j] >= 3.0 and up[j:j + 3].all()]
        toe[i] = d[k[0]] if k else 5.0
    B = np.clip(_roll(_roll(toe, 9, np.median), 5, np.mean) + 0.15, *WIDTH_M)
    return dict(F=F, N=nn, z=z, B=B, W=w, s=s)


class Geo:
    def __init__(self):
        self.P, self.T, self.M, self.UV, self.CP, self.CT = [], [], [], [], [], []
        self.n = self.cn = 0

    def strip(self, a, b, mat, ua, ub, va, vb, up=None, col=False):
        """Quads between two polylines a and b (n, 3), u along (ua, ub: (n,)), v across. up: the side it faces."""
        k = len(a)
        P = np.vstack([a, b])
        i = np.arange(k - 1)
        T = np.vstack([np.c_[i, i + 1, k + i + 1], np.c_[i, k + i + 1, k + i]])
        nrm = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]).sum(0) if np.ndim(up) == 1 else None
        if nrm is not None and np.dot(nrm, up) < 0:
            T = T[:, ::-1]
        su, sv = MATS[NAMES[mat]][5:7]
        uv = np.vstack([np.c_[ua / su, np.broadcast_to(va, k) / sv], np.c_[ub / su, np.broadcast_to(vb, k) / sv]])
        self.P.append(P); self.T.append(T + self.n); self.M.append(np.full(len(T), mat)); self.UV.append(uv)
        self.n += len(P)
        if col:
            self.CP.append(P); self.CT.append(T + self.cn)
            self.cn += len(P)

    def arrays(self):
        return np.vstack(self.P), np.vstack(self.T), np.concatenate(self.M), np.vstack(self.UV)

    def col_arrays(self):
        return np.vstack(self.CP), np.vstack(self.CT)


def quay_geo(g, q, a, b):
    """Cross-sections a..b (inclusive) of a stretch into g."""
    F, N, z, B, W, s = (q[k][a:b + 1] for k in ("F", "N", "z", "B", "W", "s"))
    at = lambda d, h: np.c_[F + N * np.broadcast_to(d, len(F))[:, None], h]
    for i in range(0, len(F) - 1):                  # (the wall faces the water: turned per quad, the bank bends)
        out = [*(-N[i]), 0.0]
        lo, hi = at(0.0, W - FACE_DEPTH_M)[i:i + 2], at(0.0, z)[i:i + 2]
        g.strip(lo, hi, WALL, s[i:i + 2], s[i:i + 2], lo[:, 2], hi[:, 2], up=out, col=True)
    up = [0, 0, 1.0]
    rows = [(0.0, EDGE_M, EDGE), (EDGE_M, EDGE_M + SETT_M, SETT), (EDGE_M + SETT_M, B - BACK_M, SLAB), (B - BACK_M, B, SETT)]
    for d0, d1, m in rows:
        g.strip(at(d0, z), at(d1, z), m, s, s, d0, d1, up=up)
    col0, col1 = at(0.0, z), at(B, z)
    k = len(F)
    i = np.arange(k - 1)
    T = np.vstack([np.c_[i, i + 1, k + i + 1], np.c_[i, k + i + 1, k + i]])
    P = np.vstack([col0, col1])
    if np.cross(P[T[0, 1]] - P[T[0, 0]], P[T[0, 2]] - P[T[0, 0]])[2] < 0:
        T = T[:, ::-1]
    g.CP.append(P); g.CT.append(T + g.cn); g.cn += len(P)
    # the back edge down into the ground
    for i in range(0, len(F) - 1):
        g.strip(at(B, z - 0.5)[i:i + 2], at(B, z)[i:i + 2], WALL, s[i:i + 2], s[i:i + 2], 0.0, 0.5, up=[*N[i], 0.0])
    # closed ends of the stretch
    for e, j, sg in ((a == 0, 0, -1), (b == len(q["s"]) - 1, -1, 1)):
        if e:
            d = np.array([0.0, B[j]])
            t = np.array([N[j][1], -N[j][0], 0.0])
            along = np.r_[F[1] - F[0], 0.0] if j == 0 else np.r_[F[-1] - F[-2], 0.0]
            top = np.c_[F[j] + N[j] * d[:, None], np.full(2, z[j])]
            bot = np.c_[F[j] + N[j] * d[:, None], [W[j] - FACE_DEPTH_M, z[j] - 0.6]]
            g.strip(bot, top, WALL, d, d, bot[:, 2], top[:, 2], up=t * np.sign(np.dot(t, along)) * sg, col=True)


# ---------------------------------------------------------------- stairs
def lead_onto(line, quays):
    """A mapped flight (n, 2), foot first, its foot led onto the promenade; None when it does not come down to one."""
    best = None
    for q in quays:
        back = q["F"] + q["N"] * (q["B"] - 0.35)[:, None]
        for end in (0, -1):
            dd = np.hypot(*(back - line[end]).T)
            i = int(np.argmin(dd))
            if best is None or dd[i] < best[0]:
                best = (dd[i], end, q, i, back[i])
    dist, end, q, i, _p = best
    if end == -1:
        line = line[::-1]
    d_foot = float(np.dot(line[0] - q["F"][i], q["N"][i]))
    d_head = float(np.dot(line[-1] - q["F"][i], q["N"][i]))
    if dist > STAIR_REACH_M or d_head < q["B"][i] + 2.0 or i in (0, len(q["F"]) - 1):
        return None
    u = line[1] - line[0]
    u = u / np.hypot(*u)
    fall = float(np.dot(u, q["N"][i]))
    want = q["B"][i] - 0.35
    if fall > 0.35:                                 # straight on (or cut back) to the paving's back edge
        line = np.vstack([line[0] + u * (want - d_foot) / fall, line[1:]])
    elif d_foot > want:
        line = np.vstack([line[0] - q["N"][i] * (d_foot - want), line])
    if np.hypot(*(line[1] - line[0])) < 0.3 or (np.diff(line, axis=0) @ u).min() < 0:
        return None
    return line, float(q["z"][i])


def build_stairs(g, line, z0, gz):
    L = np.r_[0, np.cumsum(np.hypot(*np.diff(line, axis=0).T))]
    s = np.arange(0, L[-1] + 1e-6, 0.1)
    C = np.c_[np.interp(s, L, line[:, 0]), np.interp(s, L, line[:, 1])]
    t = _tangents(np.c_[_roll(C[:, 0], 11, np.mean), _roll(C[:, 1], 11, np.mean)])
    n = np.c_[-t[:, 1], t[:, 0]]
    o = np.linspace(-STAIR_W / 2, STAIR_W / 2, 7)
    Z = np.nanmax(gz(C[:, None, 0] + n[:, None, 0] * o, C[:, None, 1] + n[:, None, 1] * o), 1)
    Z = _roll(Z, 5, np.max) + 0.03
    env = np.maximum.accumulate(np.maximum(Z, z0))
    if env[-1] - z0 < 0.45:
        return None
    lev = np.ceil((env - z0) / RISER_M - 1e-6).astype(int)
    cut = np.flatnonzero(np.diff(lev)) + 1
    a = np.r_[0, cut]
    b = np.r_[cut, len(s) - 1]
    edge = lambda k, sg, z: [*(C[k] + n[k] * sg * STAIR_W / 2), z]
    prev = z0 - 0.4
    for i, j in zip(a, b):
        zt = z0 + lev[i] * RISER_M
        if zt > prev:                               # the riser
            lo, hi = np.array([edge(i, 1, prev), edge(i, -1, prev)]), np.array([edge(i, 1, zt), edge(i, -1, zt)])
            g.strip(lo, hi, EDGE, np.array([0, STAIR_W]), np.array([0, STAIR_W]), prev, zt, up=[*(-t[i]), 0.0])
        if j > i:
            l, r = np.array([edge(i, 1, zt), edge(j, 1, zt)]), np.array([edge(i, -1, zt), edge(j, -1, zt)])
            u = s[[i, j]]
            g.strip(l, r, EDGE, u, u, 0.0, STAIR_W, up=[0, 0, 1.0])
            for sg, e in ((1, l), (-1, r)):         # the cheeks, into the slope
                bot = e.copy()
                bot[:, 2] = np.minimum(gz(e[:, 0], e[:, 1]) - 0.3, zt - 0.3)
                g.strip(bot, e, WALL, u, u, bot[:, 2], e[:, 2], up=[*(n[i] * sg), 0.0])
        prev = zt
    # one smooth ramp to drive and walk on, through the steps' noses
    k = np.unique(np.r_[np.arange(0, len(s), 10), len(s) - 1])
    top = z0 + lev[k] * RISER_M
    l = np.array([edge(i, 1, z) for i, z in zip(k, top)])
    r = np.array([edge(i, -1, z) for i, z in zip(k, top)])
    m = len(k)
    i = np.arange(m - 1)
    T = np.vstack([np.c_[i, i + 1, m + i + 1], np.c_[i, m + i + 1, m + i]])
    P = np.vstack([l, r])
    if np.cross(P[T[0, 1]] - P[T[0, 0]], P[T[0, 2]] - P[T[0, 0]])[2] < 0:
        T = T[:, ::-1]
    g.CP.append(P); g.CT.append(T + g.cn); g.cn += len(P)
    return dict(C=C, z=z0 + lev * RISER_M, rise=float(env[-1] - z0), len=float(L[-1]), slope=float((env[-1] - z0) / L[-1]))


# ---------------------------------------------------------------- everything
def build(gz, src):
    river = to_grid(src["river"])
    if np.allclose(river[0], river[-1]):
        river = river[:-1]
    quays = [build_quay(Q, N, W, gz) for Q, N, W in find_quays(river, [to_grid(p) for p in src["paths"]], gz)]
    shapes, stairs, skipped = [], [], []
    for qi, q in enumerate(quays):
        k = len(q["s"]) - 1
        parts = max(1, int(round(q["s"][-1] / SHAPE_M)))
        cuts = np.linspace(0, k, parts + 1).round().astype(int)
        for a, b in zip(cuts[:-1], cuts[1:]):
            g = Geo()
            quay_geo(g, q, a, b)
            shapes.append(dict(g=g, mid=q["F"][(a + b) // 2]))
    for wid, ll in src["steps"].items():
        got = lead_onto(to_grid(ll), quays)
        if got is None:
            skipped.append(wid)
            continue
        line, z0 = got
        near = min(shapes, key=lambda sh: np.hypot(*(sh["mid"] - line[0])))
        info = build_stairs(near["g"], line, z0, gz)
        (stairs.append(dict(info, id=wid)) if info else skipped.append(wid))
    return river, quays, shapes, stairs, skipped


def zones(river, quays, stairs):
    """Lon / lat rings for the server's ground paint: the paving, and the band beside the river where mud is grass."""
    pave = []
    for q in quays:
        ring = np.vstack([q["F"], (q["F"] + q["N"] * q["B"][:, None])[::-1]])
        pave.append(ring)
    for st in stairs:
        C = st["C"][::5]
        t = _tangents(C)
        n = np.c_[-t[:, 1], t[:, 0]] * STAIR_W / 2
        pave.append(np.vstack([C + n, (C - n)[::-1]]))
    r6 = lambda a: [[round(float(x), 6), round(float(y), 6)] for x, y in np.c_[to_lonlat(a[:, 0], a[:, 1])]]
    return {"version": 1, "source": "scripts/vilnius_riverbank.py", "paving": [r6(a) for a in pave], "river": [r6(river)],
            "grass_reach_m": 60, "steps": sorted(s["id"] for s in stairs)}


def check(river, quays, shapes, stairs, gz):
    from shapely.geometry import Polygon
    ok, lines = True, []

    def need(c, msg):
        nonlocal ok
        ok = ok and bool(c)
        lines.append(("PASS " if c else "FAIL ") + msg)
    poly = Polygon(river)
    import shapely
    F = np.vstack([q["F"] for q in quays])
    dist = shapely.distance(poly.exterior, shapely.points(F))
    need(dist.max() < 3.5, f"the wall follows the river's outline (median {np.median(dist):.2f} m, worst {dist.max():.2f} m)")
    B = np.vstack([q["F"] + q["N"] * q["B"][:, None] for q in quays])
    need(not shapely.contains_xy(poly.buffer(-0.5), B[:, 0], B[:, 1]).any(), "the paving's land side is on land everywhere")
    poke = []
    for q in quays:
        d = np.arange(1.0, 3.6, 0.25)
        z = gz(q["F"][:, None, 0] + q["N"][:, None, 0] * d, q["F"][:, None, 1] + q["N"][:, None, 1] * d)
        poke.append((z - q["z"][:, None]).max(1))
    poke = np.concatenate(poke)
    deck = poke > 1.0           # (a bridge's deck or abutment in the LiDAR, metres high: the paving runs on under it)
    need((poke[~deck] > 0).mean() < 0.02, f"ground over the paving at {100 * (poke[~deck] > 0).mean():.1f} % of the cross-sections"
         f" (and bridge decks or abutments at {100 * deck.mean():.1f} %)")
    gr = np.concatenate([np.abs(np.diff(q["z"]) / np.diff(q["s"])) for q in quays])
    need(gr.max() <= MAX_GRADE + 1e-6, f"paving level across, at most {100 * gr.max():.1f} % along (median {100 * np.median(gr):.2f} %)")
    up = np.concatenate([q["z"] - q["W"] for q in quays])
    need(up.min() > 0.5 and up.max() < 2.6, f"paving {up.min():.2f} .. {up.max():.2f} m over the water")
    w = np.concatenate([q["B"] for q in quays])
    lines.append(f"INFO {len(quays)} stretches, {sum(q['s'][-1] for q in quays):.0f} m of quay, {w.min():.1f} - {w.max():.1f} m wide")
    lines.append(f"INFO {len(stairs)} stairs, rises {min(s['rise'] for s in stairs):.1f} - {max(s['rise'] for s in stairs):.1f} m")
    need(max(s["slope"] for s in stairs) < 1.0, f"steepest stair {max(s['slope'] for s in stairs):.2f}")
    nt = [sum(map(len, s["g"].T)) for s in shapes]
    nc = [sum(map(len, s["g"].CT)) for s in shapes]
    need(max(nt) <= vlm.TRI_BUDGET, f"drawn triangles {sum(nt)}, at most {max(nt)} a shape; collision {sum(nc)}, at most {max(nc)}")
    need(all(np.isfinite(s["g"].arrays()[0]).all() for s in shapes), "every vertex finite")
    return ok, lines


def materials():
    out = {}
    for n, (col, nrm, rough, ao, fac, _u, _v, gm) in MATS.items():
        st = {"baseColorMap": A + col, "normalMap": A + nrm, "baseColorFactor": [*fac, 1.0], "metallicFactor": 0.0, "useAnisotropic": True}
        if rough:
            st["roughnessMap"] = A + rough
        else:
            st["roughnessFactor"] = 0.9
        if ao:
            st["ambientOcclusionMap"] = A + ao
        out[n] = {"name": n, "mapTo": n, "class": "Material", "persistentId": "vilnius-quay-" + n, "version": 1.5,
                  "Stages": [st, {}, {}, {}], "translucentBlendOp": "None", "groundmodelName": gm}
    return out


def encode(g):
    import cdae
    P, T, M, UV = g.arrays()
    Pc, Tc = g.col_arrays()
    cols = []
    for k in range(0, len(Tc), 400):                # (<= 400 triangles a piece: vilnius_landmark_models.encode_shape)
        used, idx = np.unique(Tc[k:k + 400], return_inverse=True)
        cols.append((Pc[used], idx.reshape(-1, 3), np.zeros(len(idx.reshape(-1, 3)), np.int64)))
    return cdae.encode(P, T, uvs=UV, material=NAMES, tri_materials=M.astype(np.int64), object_name="landmark", collisions=cols, packed=False)


def _put(path, data):
    with open(path + ".tmp", "wb") as f:
        f.write(data)
    os.replace(path + ".tmp", path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="build and check only, write nothing")
    ap.add_argument("--lod2-dir", default=None)
    ap.add_argument("--city-dir", default=None)
    ap.add_argument("--dtm-dir", default=None)
    a = ap.parse_args(argv)
    gz = Ground(a.dtm_dir)
    river, quays, shapes, stairs, skipped = build(gz, json.load(open(SRC_JSON, encoding="utf-8")))
    ok, lines = check(river, quays, shapes, stairs, gz)
    print("\n".join(lines))
    print("INFO flights not built (they do not come down to a quay):", ", ".join(skipped) or "none")
    if a.check or not ok:
        return 0 if ok else 1
    import vilnius_paths as vp
    lod2 = a.lod2_dir or vp.LOD2_OUT
    import vilniuscity
    city = a.city_dir or os.path.dirname(vilniuscity.path())        # (where the server reads it)
    entries = []
    for i, sh in enumerate(shapes):
        name = f"neris_quay_{i:02d}"
        _put(os.path.join(lod2, "landmarks", name + ".cdae"), encode(sh["g"]))
        P = sh["g"].arrays()[0]
        lo, hi = P[:, :2].min(0) - 5, P[:, :2].max(0) + 5
        entries.append({"id": name, "file": f"landmarks/{name}.cdae", "materials": "landmarks/vilnius_riverbank.materials.json",
                        "origin_m": [round(float(v), 2) for v in lo], "size_m": round(float(max(hi - lo)), 2),
                        "radius_m": RADIUS_M, "collide": True, "version": 1})
    _put(os.path.join(lod2, "landmarks", "vilnius_riverbank.materials.json"), json.dumps(materials(), indent=2).encode())
    _put(os.path.join(city, "vilnius_riverbank.json"), json.dumps(zones(river, quays, stairs), separators=(",", ":")).encode())
    mp = os.path.join(lod2, "landmarks_manifest.json")
    man = json.load(open(mp, encoding="utf-8"))
    man["landmarks"] = [e for e in man["landmarks"] if not str(e.get("id", "")).startswith("neris_quay_")] + entries
    _put(mp, json.dumps(man, indent=2).encode())
    print(f"wrote {len(entries)} shapes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
