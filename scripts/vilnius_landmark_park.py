"""Baltojo tilto aikštynas: the sports park on the north bank by Baltasis tiltas (Rapolas, 2026-12-10).

Built like the bridge (vilnius_landmark_models.py: same frame, materials, Mesh, .cdae output), as two shapes:
  baltasis_park_skate   skatepark (one smooth heightfield following the DTM's real bowls and plazas, pink bowl,
                        steel coping on the rims, ledges and a rail), the embankment terrace steps with ramps, the two playgrounds,
                        the concrete river wall along the Neris
  baltasis_park_courts  3 basketball courts (rubber, painted lines, hoops), 9 sand volleyball courts (timber kerbs,
                        posts, nets) with the main court's L-shaped 9-row stands, the outdoor gym strip

Layout: measured on the city's 2024 orthophoto (cache\\imagery\\vilnius_2024, z17) in the bridge frame (s metres
along the bridge from its south end, t metres to its left; the park is east of the deck, t < 0); heights from the
Lithuanian DTM (every pad sits on its own median ground, skirted down to its lowest ground). The open event lawn
west of the bridge is left to the game's terrain.
"""
import math

import numpy as np

import vilnius_landmark_models as vlm
from vilnius_landmark_models import Mesh, Frame, BT_A, BT_B

# zone boxes (s0, s1, t0, t1) in the bridge frame, from the orthophoto
SKATE = (161.0, 211.0, -34.0, -5.0)
BB = (161.0, 211.0, -65.0, -36.0)
VB_MAIN = (186.0, 208.0, -103.0, -75.0)
STAND_E = (186.0, 209.0, -115.0, -104.0)      # east stand (rows rise towards -t; the north stand has the corner)
STAND_N = (209.0, 216.0, -103.0, -75.0)       # north stand (rows rise towards +s)
VB6 = (176.0, 209.0, -201.0, -126.0)
VB2 = (150.0, 175.0, -157.0, -126.0)
GYM = (150.5, 159.5, -114.0, -37.0)
TERRACE = (95.0, 105.0, -70.0, -34.0)
PLAY = [(100.0, 117.0, -30.0, -8.0), (100.0, 117.0, 8.0, 30.0)]
WALL_T = (40.0, -290.0)                       # river wall along the water from t=+40 to t=-290

ZONES = {"skate": SKATE, "basketball": BB, "volley_main": VB_MAIN, "stand_e": STAND_E, "stand_n": STAND_N,
         "volley_6": VB6, "volley_2": VB2, "gym": GYM, "terrace": TERRACE, "play_e": PLAY[0], "play_w": PLAY[1]}

PARK_MATERIALS = {
    "bt_skate":       ((0.76, 0.75, 0.72), 0.80, 0.0),
    "bt_skate_pink":  ((0.90, 0.50, 0.66), 0.75, 0.0),
    "bt_coping":      ((0.78, 0.79, 0.81), 0.30, 0.90),
    "bt_court":       ((0.42, 0.48, 0.56), 0.85, 0.0),    # poured rubber, blue-grey
    "bt_court_line":  ((0.95, 0.95, 0.93), 0.60, 0.0),
    "bt_sand":        ((0.88, 0.78, 0.58), 0.95, 0.0),
    "bt_timber":      ((0.60, 0.46, 0.31), 0.80, 0.0),
    "bt_vb_line":     ((0.28, 0.52, 0.90), 0.60, 0.0),
    "bt_net":         ((0.22, 0.22, 0.24), 0.70, 0.0),
    "bt_seat":        ((0.80, 0.78, 0.74), 0.75, 0.0),
    "bt_rubber":      ((0.47, 0.55, 0.49), 0.90, 0.0),
    "bt_play_yellow": ((0.95, 0.78, 0.22), 0.55, 0.1),
    "bt_play_red":    ((0.86, 0.32, 0.26), 0.55, 0.1),
}
DARK_OK = {"bt_glass", "bt_net"}


def register_materials():
    for k, v in PARK_MATERIALS.items():
        if k not in vlm.MATERIALS:
            vlm.MATERIALS[k] = v
            vlm.MAT_NAMES.append(k)


def _ground(F, ground):
    def gz(s, t):
        if ground is None:
            return 93.3
        v = ground(*F.xy(s, t))
        return v if np.isfinite(v) else 93.3
    return gz


def _pad_levels(gz, box, step=2.0, robust=True):
    s0, s1, t0, t1 = box
    v = np.array([[gz(s, t) for t in np.arange(t0, t1 + 0.01, step)] for s in np.arange(s0, s1 + 0.01, step)])
    # (the "median" a pad seats on: the median, raised to the 95th percentile so no terrain pokes through it)
    med = float(np.median(v))
    return (max(med, float(np.percentile(v, 95)) - 0.05) if robust else med), float(v.min()), float(v.max())


def _rect(F, s0, s1, t0, t1):
    return F.xy([s0, s1, s1, s0], [t0, t0, t1, t1])


def _pad(vis, col, F, box, ztop, zbot, mat, skirt_mat="bt_concrete"):
    """A flat pad: top at ztop, skirt walls down to zbot (under the lowest ground)."""
    s0, s1, t0, t1 = box
    r = _rect(F, s0, s1, t0, t1)
    vis.box(r, zbot, ztop, skirt_mat, top=False)
    vis.poly([[*p, ztop] for p in r], mat, out=[0, 0, 1])
    if col is not None:
        col.poly([[*p, ztop] for p in r], mat, out=[0, 0, 1])


def _strip(vis, F, a, b, z, w, mat):
    """A painted line from (s, t) a to b, w wide, at height z."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    L = np.hypot(*d)
    if L < 1e-6:
        return
    nrm = np.array([-d[1], d[0]]) / L * w / 2
    pts = [a - nrm, b - nrm, b + nrm, a + nrm]
    vis.poly([F.p(p[0], p[1], z) for p in pts], mat, out=[0, 0, 1])


def _arc(vis, F, c, r, a0, a1, z, w, mat, n=16):
    ang = np.linspace(a0, a1, n + 1)
    for i in range(n):
        p = [c[0] + r * math.cos(ang[i]), c[1] + r * math.sin(ang[i])]
        q = [c[0] + r * math.cos(ang[i + 1]), c[1] + r * math.sin(ang[i + 1])]
        _strip(vis, F, p, q, z, w, mat)


# ---------------------------------------------------------------- skatepark heightfield
def _dilate(A, k=1):
    """Max over a (2k+1) square neighbourhood (edges padded)."""
    P = np.pad(A, k, mode="edge")
    out = np.full_like(A, -np.inf)
    for di in range(2 * k + 1):
        for dj in range(2 * k + 1):
            out = np.maximum(out, P[di:di + A.shape[0], dj:dj + A.shape[1]])
    return out


def _blur(A, k=1):
    P = np.pad(A, k, mode="edge")
    out = np.zeros_like(A)
    for di in range(2 * k + 1):
        for dj in range(2 * k + 1):
            out += P[di:di + A.shape[0], dj:dj + A.shape[1]]
    return out / (2 * k + 1) ** 2


def skate_surface(gz, step=1.0):
    """The skatepark surface from the DTM itself: the Lithuanian LiDAR DTM already holds the real skatepark (the pink
    bowl ~2 m deep at s 165-181, the lower street plaza at s 195-208, the shallow plaza at s 177-189), so the
    concrete follows it instead of an invented layout (an invented bowl would sit under the game's terrain, which
    can't be cut). Dilated by one sample and lightly smoothed, then lifted 0.10 m: always over the terrain."""
    s0, s1, t0, t1 = SKATE
    S = np.arange(s0, s1 + 1e-6, step)
    T = np.arange(t0, t1 + 1e-6, step)
    G = np.array([[gz(s, t) for t in T] for s in S])
    D = _dilate(G, 1)
    Z = np.maximum(_blur(D, 1), D) + 0.10
    return S, T, G, Z


def build_skate(vis, col, F, gz):
    s0, s1, t0, t1 = SKATE
    S, T, G, Z = skate_surface(gz)
    zmed, zmin = float(np.median(G)), float(G.min())
    plaza = float(np.percentile(Z, 75))
    # pink where the deep bowl is (the photo's pink lobed bowl), grey concrete elsewhere
    M = np.empty((len(S) - 1, len(T) - 1), object)
    for i in range(len(S) - 1):
        for j in range(len(T) - 1):
            zc = Z[i:i + 2, j:j + 2].mean()
            M[i, j] = "bt_skate_pink" if (zc < plaza - 1.0 and S[i] < 186.0) else "bt_skate"
    _grid(vis, F, S, T, Z, M)
    _grid(col, F, S, T, Z, None)
    # skirt round the edge down under the ground
    zb = zmin - 0.5
    ns, nt = len(S), len(T)
    edge = [(i, 0) for i in range(ns)] + [(ns - 1, j) for j in range(nt)] + \
        [(i, nt - 1) for i in range(ns - 1, -1, -1)] + [(0, j) for j in range(nt - 1, -1, -1)]
    cen = np.array([(s0 + s1) / 2, (t0 + t1) / 2])
    for k in range(len(edge) - 1):
        (ia, ja), (ib, jb) = edge[k], edge[k + 1]
        if (ia, ja) == (ib, jb):
            continue
        a, b = (S[ia], T[ja]), (S[ib], T[jb])
        mid = (np.array(a) + np.array(b)) / 2 - cen
        out = np.r_[F.u * mid[0] + F.n * mid[1], 0]
        vis.quad(F.p(a[0], a[1], zb), F.p(b[0], b[1], zb), F.p(b[0], b[1], Z[ib, jb]), F.p(a[0], a[1], Z[ia, ja]),
                 "bt_skate", out=out)

    def zat(s, t):
        i = int(np.clip(round((s - s0)), 0, ns - 1))
        j = int(np.clip(round((t - t0)), 0, nt - 1))
        return float(Z[i, j])
    # steel coping where the surface drops into the bowl (rim cells: plaza next to a > 0.8 m drop)
    for i in range(1, ns - 1):
        for j in range(1, nt - 1):
            if Z[i, j] > plaza - 0.25 and Z[i - 1:i + 2, j - 1:j + 2].min() < Z[i, j] - 0.8 and S[i] < 186.0:
                vis.box(_rect(F, S[i] - 0.15, S[i] + 0.15, T[j] - 0.15, T[j] + 0.15), Z[i, j] - 0.05, Z[i, j] + 0.04,
                        "bt_coping")
    # ledges with coping (concrete blocks 0.45 m) and a flat rail, on the flat plazas
    ledges = [(200.0, 205.0, -12.0, -11.2), (180.0, 186.0, -9.0, -8.2)]
    for (a0, a1, b0, b1) in ledges:
        zl = max(zat(a0, b0), zat(a1, b0), zat(a0, b1), zat(a1, b1))
        r = _rect(F, a0, a1, b0, b1)
        vis.box(r, zl - 0.5, zl + 0.45, "bt_skate")
        col.box(r, zl - 0.5, zl + 0.45, "bt_skate")
        vis.tube(F.p(a0, b1, zl + 0.45), F.p(a1, b1, zl + 0.45), 0.035, 0.035, "bt_coping", n=4)
    zr = zat(192.0, -31.0)
    for x in (189.0, 195.0):
        vis.tube(F.p(x, -31.0, zat(x, -31.0) - 0.1), F.p(x, -31.0, zr + 0.35), 0.03, 0.03, "bt_coping", n=4)
    vis.tube(F.p(189.0, -31.0, zr + 0.35), F.p(195.0, -31.0, zr + 0.35), 0.03, 0.03, "bt_coping", n=4)
    return dict(z=float(np.median(Z)), zmin=zmin, zmed=zmed, S=S, T=T, Z=Z, ledges=ledges,
                bowl=float(plaza - Z.min()))


def _grid(mesh, F, S, T, Z, M):
    """A heightfield over the grid S x T (shared vertices: smooth), cells' materials M (None: concrete)."""
    ns, nt = len(S), len(T)
    SS, TT = np.meshgrid(S, T, indexing="ij")
    XY = F.xy(SS.ravel(), TT.ravel())
    P = np.c_[XY, np.asarray(Z).ravel()]
    tris, mats = [], []
    for i in range(ns - 1):
        for j in range(nt - 1):
            a, b, c, d = i * nt + j, (i + 1) * nt + j, (i + 1) * nt + j + 1, i * nt + j + 1
            tris += [(a, b, c), (a, c, d)]
            m = "bt_skate" if M is None else M[i, j]
            mats += [m, m]
    T_ = np.asarray(tris)
    # orient up
    p = P[T_[0]]
    if np.cross(p[1] - p[0], p[2] - p[0])[2] < 0:
        T_ = T_[:, ::-1]
    # one _add per material (Mesh keeps a material per triangle)
    mats = np.asarray(mats)
    for m in dict.fromkeys(mats.tolist()):
        sel = T_[mats == m]
        used = np.unique(sel)
        remap = np.full(len(P), -1, np.int64)
        remap[used] = np.arange(len(used))
        mesh._add(P[used], remap[sel], m)


# ---------------------------------------------------------------- courts
def build_basketball(vis, col, F, gz):
    s0, s1, t0, t1 = BB
    zmed, zmin, _ = _pad_levels(gz, BB)
    z = zmed + 0.12
    _pad(vis, col, F, BB, z, zmin - 0.4, "bt_court")
    lz, w = z + 0.008, 0.05
    tc = (t0 + t1) / 2
    for k in range(3):                       # three courts along s, long axis along t (28 x 15)
        cs = s0 + 1.0 + 7.5 + k * 16.5
        a0, a1, b0, b1 = cs - 7.5, cs + 7.5, tc - 14.0, tc + 14.0
        for p, q in (((a0, b0), (a1, b0)), ((a1, b0), (a1, b1)), ((a1, b1), (a0, b1)), ((a0, b1), (a0, b0)),
                     ((a0, tc), (a1, tc))):
            _strip(vis, F, p, q, lz, w, "bt_court_line")
        _arc(vis, F, (cs, tc), 1.8, 0, 2 * math.pi, lz, w, "bt_court_line", n=20)
        for end, sg in ((b0, 1), (b1, -1)):
            hoop_t = end + sg * 1.575
            # 3-point line: arc r 6.75 round the hoop, straight parts 0.9 m in from the sidelines
            ang = math.asin(6.6 / 6.75)
            base = 0.0 if sg > 0 else math.pi
            # arc in (s, t): centre (cs, hoop_t); angles measured from +t direction
            pts = []
            for a in np.linspace(-ang, ang, 17):
                pts.append((cs + 6.75 * math.sin(a), hoop_t + sg * 6.75 * math.cos(a)))
            for i in range(len(pts) - 1):
                _strip(vis, F, pts[i], pts[i + 1], lz, w, "bt_court_line")
            for side in (-1, 1):
                _strip(vis, F, (cs + side * 6.6, end), (cs + side * 6.6, pts[0 if side < 0 else -1][1]), lz, w,
                       "bt_court_line")
            # key 4.9 wide, 5.8 long, free-throw circle
            kt = end + sg * 5.8
            for p, q in (((cs - 2.45, end), (cs - 2.45, kt)), ((cs + 2.45, end), (cs + 2.45, kt)),
                         ((cs - 2.45, kt), (cs + 2.45, kt))):
                _strip(vis, F, p, q, lz, w, "bt_court_line")
            _arc(vis, F, (cs, kt), 1.8, 0, 2 * math.pi, lz, w, "bt_court_line", n=16)
            # hoop: post behind the end line, arm, backboard, rim
            pt = end - sg * 1.0
            vis.tube(F.p(cs, pt, z), F.p(cs, pt, z + 3.4), 0.08, 0.08, "bt_lamp", n=6, caps=True)
            bt = end + sg * 1.2
            vis.tube(F.p(cs, pt, z + 3.3), F.p(cs, bt, z + 3.3), 0.05, 0.05, "bt_lamp", n=4)
            vis.box(F.xy([cs - 0.9, cs + 0.9, cs + 0.9, cs - 0.9], [bt - 0.03, bt - 0.03, bt + 0.03, bt + 0.03]),
                    z + 2.9, z + 3.95, "bt_white_rail", bottom=True)
            _rim = [F.p(cs + 0.23 * math.sin(a), hoop_t + 0.23 * math.cos(a), z + 3.05)
                    for a in np.linspace(0, 2 * math.pi, 9)]
            for i in range(8):
                vis.tube(_rim[i], _rim[i + 1], 0.012, 0.012, "bt_play_red", n=3)
    # fence posts round the courts (no collision)
    for s in np.arange(s0, s1 + 0.1, 5.0):
        for t in (t0 + 0.2, t1 - 0.2):
            vis.tube(F.p(s, t, z), F.p(s, t, z + 3.0), 0.03, 0.03, "bt_lamp", n=3)
    return dict(z=z, zmed=zmed, zmin=zmin)


def _vb_court(vis, F, cs, ct, along_t, z):
    """One 8 x 16 m sand court's tape lines, posts and net, centred at (cs, ct)."""
    hl, hw = 8.0, 4.0
    if along_t:
        corners = [(cs - hw, ct - hl), (cs + hw, ct - hl), (cs + hw, ct + hl), (cs - hw, ct + hl)]
        post = [(cs - hw - 1.0, ct), (cs + hw + 1.0, ct)]
    else:
        corners = [(cs - hl, ct - hw), (cs + hl, ct - hw), (cs + hl, ct + hw), (cs - hl, ct + hw)]
        post = [(cs, ct - hw - 1.0), (cs, ct + hw + 1.0)]
    for i in range(4):
        _strip(vis, F, corners[i], corners[(i + 1) % 4], z + 0.01, 0.05, "bt_vb_line")
    for p in post:
        vis.tube(F.p(p[0], p[1], z), F.p(p[0], p[1], z + 2.55), 0.05, 0.05, "bt_white_rail", n=6, caps=True)
    a, b = post
    for h, hh in ((2.43, 0.07), (1.5, 0.03)):
        pa, pb = F.p(a[0], a[1], z + h), F.p(b[0], b[1], z + h)
        vis.quad(pa, pb, [pb[0], pb[1], pb[2] - hh], [pa[0], pa[1], pa[2] - hh], "bt_net")
        vis.quad(pb, pa, [pa[0], pa[1], pa[2] - hh], [pb[0], pb[1], pb[2] - hh], "bt_net")
    # the net mesh as a few thin vertical cords
    for k in np.linspace(0.1, 0.9, 7):
        p = (np.asarray(a) * (1 - k) + np.asarray(b) * k)
        vis.quad(F.p(p[0], p[1], z + 1.5), F.p(p[0] + 0.02, p[1] + 0.02, z + 1.5), F.p(p[0] + 0.02, p[1] + 0.02, z + 2.43),
                 F.p(p[0], p[1], z + 2.43), "bt_net")


def _sand_area(vis, col, F, gz, box, courts):
    zmed, zmin, _ = _pad_levels(gz, box)
    z = zmed + 0.10
    _pad(vis, col, F, box, z, zmin - 0.4, "bt_sand", skirt_mat="bt_timber")
    s0, s1, t0, t1 = box
    # timber kerb 0.25 wide, 0.12 over the sand
    for b in ((s0 - 0.25, s0, t0 - 0.25, t1 + 0.25), (s1, s1 + 0.25, t0 - 0.25, t1 + 0.25),
              (s0, s1, t0 - 0.25, t0), (s0, s1, t1, t1 + 0.25)):
        r = _rect(F, *b)
        vis.box(r, zmin - 0.4, z + 0.12, "bt_timber")
    for cs, ct, along_t in courts:
        _vb_court(vis, F, cs, ct, along_t, z)
    return dict(z=z, zmed=zmed, zmin=zmin)


def _stand(vis, col, F, box, z0, rows, rise_dir, gz=None):
    """A terraced stand of rows (0.8 m deep, 0.4 m high) rising along rise_dir ('-t' or '+s')."""
    s0, s1, t0, t1 = box
    depth, rise = 0.8, 0.4
    tops, prev = [], z0
    for k in range(rows):
        if rise_dir == "-t":
            b = (s0, s1, t1 - (k + 1) * depth, t1 - k * depth)
        else:
            b = (s0 + k * depth, s0 + (k + 1) * depth, t0, t1)
        # the real stands are terraces cut into the bank (the DTM rises ~3.5 m behind the court): each row at least
        # its own rise over the last, and 0.10 m over the highest ground under it, so no grass pokes through
        g = max(gz(s, t) for s in np.linspace(b[0], b[1], 5) for t in np.linspace(b[2], b[3], 9)) if gz else -1e9
        top = max(prev + rise, g + 0.10)
        prev = top
        tops.append(top)
        r = _rect(F, *b)
        vis.box(r, z0 - 0.5, top, "bt_concrete", top=False)
        # seat top (timber) and riser
        vis.poly([[*p, top] for p in r], "bt_seat", out=[0, 0, 1])
    # walkway behind the top row, level with it (and over the ground there)
    if rise_dir == "-t":
        b = (s0, s1, t0, t1 - rows * depth)
    else:
        b = (s0 + rows * depth, s1, t0, t1)
    zt = tops[-1]
    if b[1] > b[0] and b[3] > b[2] and gz:
        zt = max(zt, max(gz(s, t) for s in np.linspace(b[0], b[1], 5) for t in np.linspace(b[2], b[3], 5)) + 0.10)
    # smooth collision ramp over the rows (z0 at the court edge up to the top row)
    if rise_dir == "-t":
        tl = t1 - rows * depth
        col.quad(F.p(s0, t1, z0), F.p(s1, t1, z0), F.p(s1, tl, tops[-1]), F.p(s0, tl, tops[-1]),
                 "bt_concrete", out=[0, 0, 1])
    else:
        sl = s0 + rows * depth
        col.quad(F.p(s0, t0, z0), F.p(s0, t1, z0), F.p(sl, t1, tops[-1]), F.p(sl, t0, tops[-1]),
                 "bt_concrete", out=[0, 0, 1])
    if b[1] > b[0] and b[3] > b[2]:
        r = _rect(F, *b)
        vis.box(r, z0 - 0.5, zt, "bt_concrete")
        col.poly([[*p, zt] for p in r], "bt_concrete", out=[0, 0, 1])
    return dict(tops=tops, z0=z0, walk=zt)


def build_volleyball(vis, col, F, gz):
    out = {}
    # main tournament court, long axis along t, with the L-shaped 9-row stands (east and north)
    s0, s1, t0, t1 = VB_MAIN
    out["main"] = _sand_area(vis, col, F, gz, VB_MAIN, [((s0 + s1) / 2, (t0 + t1) / 2, True)])
    z = out["main"]["z"]
    out["stand_e"] = _stand(vis, col, F, STAND_E, z - 0.1, 9, "-t", gz)
    out["stand_n"] = _stand(vis, col, F, STAND_N, z - 0.1, 9, "+s", gz)
    # six courts: 3 along t x 2 along s, each row of three its own sand bed (the ground rises ~0.8 m to the north)
    s0, s1, t0, t1 = VB6
    cw = (t1 - t0) / 3
    sm = (s0 + s1) / 2
    for key, box in (("six_south", (s0, sm - 0.5, t0, t1)), ("six_north", (sm + 0.5, s1, t0, t1))):
        cs = (box[0] + box[1]) / 2
        out[key] = _sand_area(vis, col, F, gz, box, [(cs, t0 + cw * (j + 0.5), True) for j in range(3)])
    # two courts side by side, long axis along s
    s0, s1, t0, t1 = VB2
    cw = (t1 - t0) / 2
    out["two"] = _sand_area(vis, col, F, gz, VB2, [((s0 + s1) / 2, t0 + cw * (j + 0.5), False) for j in range(2)])
    return out


def build_gym(vis, col, F, gz):
    zmed, zmin, _ = _pad_levels(gz, GYM)
    z = zmed + 0.08
    _pad(vis, col, F, GYM, z, zmin - 0.3, "bt_rubber")
    s0, s1, t0, t1 = GYM
    sc = (s0 + s1) / 2
    for k, t in enumerate(np.arange(t0 + 6, t1 - 4, 9.0)):
        if k % 2 == 0:      # pull-up rig: 3 bars at 2.0 / 2.3 / 2.6 m
            for h, dt in ((2.0, 0.0), (2.3, 1.2), (2.6, 2.4)):
                a, b = F.p(sc - 1.0, t + dt, z), F.p(sc + 1.0, t + dt, z)
                vis.tube(a, [a[0], a[1], z + h], 0.05, 0.05, "bt_lamp", n=4)
                vis.tube(b, [b[0], b[1], z + h], 0.05, 0.05, "bt_lamp", n=4)
                vis.tube([a[0], a[1], z + h], [b[0], b[1], z + h], 0.03, 0.03, "bt_coping", n=4)
        else:               # parallel bars
            for ds in (-0.3, 0.3):
                a, b = F.p(sc + ds, t, z + 1.2), F.p(sc + ds, t + 2.5, z + 1.2)
                vis.tube(a, b, 0.03, 0.03, "bt_coping", n=4)
                for p in (a, b):
                    vis.tube([p[0], p[1], z], p, 0.04, 0.04, "bt_lamp", n=4)
    return dict(z=z, zmed=zmed, zmin=zmin)


def build_playgrounds(vis, col, F, gz):
    out = []
    for box in PLAY:
        zmed, zmin, _ = _pad_levels(gz, box)
        z = zmed + 0.05
        s0, s1, t0, t1 = box
        cs, ct = (s0 + s1) / 2, (t0 + t1) / 2
        # round rubber pad r 8 (as the night photo), sand pit, climbing frame, swing frame
        c = F.xy(cs, ct)
        vis.sector(c[0], c[1], 7.5, z, 0, 2 * math.pi, "bt_rubber", 24, up=True)
        vis.wall_arc(c[0], c[1], 7.5, 0, 2 * math.pi, zmin - 0.3, z, "bt_concrete", 24)
        p2 = F.xy(cs - 3.5, ct + 2.0)
        vis.sector(p2[0], p2[1], 2.4, z + 0.01, 0, 2 * math.pi, "bt_sand", 16, up=True)
        fr = _rect(F, cs + 1.0, cs + 4.0, ct - 1.5, ct + 1.5)
        for p in fr:
            vis.tube([*p, z], [*p, z + 2.2], 0.06, 0.06, "bt_play_yellow", n=4)
        vis.box(fr, z + 1.1, z + 1.25, "bt_play_red")
        vis.poly([[*fr[0], z + 2.2], [*fr[1], z + 2.2], [*(0.5 * (fr[1] + fr[2])), z + 3.0],
                  [*(0.5 * (fr[0] + fr[3])), z + 3.0]], "bt_play_red")
        sa, sb = F.p(cs - 2.0, ct - 5.0, z), F.p(cs + 2.0, ct - 5.0, z)
        for p in (sa, sb):
            vis.tube(p, [p[0], p[1], z + 2.4], 0.05, 0.05, "bt_play_yellow", n=4)
        vis.tube([sa[0], sa[1], z + 2.4], [sb[0], sb[1], z + 2.4], 0.05, 0.05, "bt_play_yellow", n=4)
        out.append(dict(z=z, zmed=zmed, zmin=zmin))
    return out


def build_terrace(vis, col, F, gz):
    """The lit stepped terrace down to the embankment path (s 95-105), ramps at both ends."""
    s0, s1, t0, t1 = TERRACE
    ztop = gz(s1, (t0 + t1) / 2)
    zbot = gz(s0 + 1.0, (t0 + t1) / 2)
    n = max(3, int(round((ztop - zbot) / 0.45)))
    run = (s1 - s0) / n
    for k in range(n):
        sa = s1 - (k + 1) * run
        zk = ztop - (k + 1) * (ztop - zbot) / n + (ztop - zbot) / n
        r = _rect(F, sa, sa + run, t0 + 3.0, t1 - 3.0)
        vis.box(r, zbot - 0.5, zk, "bt_concrete", top=False)
        vis.poly([[*p, zk] for p in r], "bt_white_rail" if k % 2 else "bt_concrete", out=[0, 0, 1])
    # ramps (3 m wide) at both ends, smooth
    for (a, b) in ((t0, t0 + 3.0), (t1 - 3.0, t1)):
        q = [F.p(s0, a, zbot), F.p(s0, b, zbot), F.p(s1, b, ztop), F.p(s1, a, ztop)]
        vis.poly(q, "bt_paving", out=[0, 0, 1])
        col.poly(q, "bt_paving", out=[0, 0, 1])
        vis.box(_rect(F, s0, s1, a, b), zbot - 0.5, [zbot - 0.02, zbot - 0.02, ztop - 0.02, ztop - 0.02],
                "bt_concrete", top=False)
    col.quad(F.p(s0, t0 + 3.0, zbot), F.p(s0, t1 - 3.0, zbot), F.p(s1, t1 - 3.0, ztop), F.p(s1, t0 + 3.0, ztop),
             "bt_concrete", out=[0, 0, 1])
    return dict(ztop=ztop, zbot=zbot, steps=n)


def water_edge(F, gz, t, water=86.4):
    """s of the north bank's water edge at t (the first DTM sample above water + 0.4 coming from the river)."""
    for s in np.arange(60.0, 200.0, 0.5):
        if gz(s, t) > water + 0.4:
            return float(s)
    return None


def build_wall(vis, col, F, gz, water=86.4):
    pts = []
    for t in np.arange(WALL_T[0], WALL_T[1] - 0.1, -6.0):
        if abs(t) < 4.5:
            continue        # (under the bridge)
        s = water_edge(F, gz, t)
        if s is not None:
            pts.append((s, t, gz(s + 1.0, t)))
    for a, b in zip(pts[:-1], pts[1:]):
        if abs(a[1] - b[1]) > 7:
            continue
        top0, top1 = a[2] + 0.25, b[2] + 0.25
        q = [F.p(a[0], a[1], water - 0.6), F.p(b[0], b[1], water - 0.6), F.p(b[0], b[1], top1), F.p(a[0], a[1], top0)]
        vis.poly(q, "bt_concrete", out=[*(-F.u), 0])
        col.poly(q, "bt_concrete", out=[*(-F.u), 0])
        # coping on top
        vis.quad(F.p(a[0], a[1], top0), F.p(b[0], b[1], top1), F.p(b[0] + 0.5, b[1], top1), F.p(a[0] + 0.5, a[1], top0),
                 "bt_paving", out=[0, 0, 1])
    return dict(points=len(pts))


# ---------------------------------------------------------------- models + checks
def build_park_skate(ground=None):
    register_materials()
    F = Frame(BT_A, BT_B)
    gz = _ground(F, ground)
    vis, col = Mesh(), Mesh()
    info = dict(frame=F, kind="park")
    info["skate"] = build_skate(vis, col, F, gz)
    info["terrace"] = build_terrace(vis, col, F, gz)
    info["play"] = build_playgrounds(vis, col, F, gz)
    info["wall"] = build_wall(vis, col, F, gz)
    return vis, col, info


def build_park_courts(ground=None):
    register_materials()
    F = Frame(BT_A, BT_B)
    gz = _ground(F, ground)
    vis, col = Mesh(), Mesh()
    info = dict(frame=F, kind="park")
    info["basketball"] = build_basketball(vis, col, F, gz)
    info["volleyball"] = build_volleyball(vis, col, F, gz)
    info["gym"] = build_gym(vis, col, F, gz)
    return vis, col, info


def _overlap(a, b, gap=0.0):
    return a[0] < b[1] - gap and b[0] < a[1] - gap and a[2] < b[3] - gap and b[2] < a[3] - gap


def check_park(vis, col, info, ground=None, roads=None):
    F = info["frame"]
    gz = _ground(F, ground)
    lines, ok = [], True

    def need(c, msg):
        nonlocal ok
        ok = ok and bool(c)
        lines.append(("PASS " if c else "FAIL ") + msg)
    _P, T, _M, _ = vis.arrays()
    Pc, Tc, _Mc, _ = col.arrays()
    need(len(T) <= vlm.TRI_BUDGET, f"drawn triangles {len(T)} <= {vlm.TRI_BUDGET}")
    need(len(Tc) <= 4500, f"collision triangles {len(Tc)} <= 4500")
    if "skate" in info:
        # the terrain (DTM, 0.5 m samples) never rises above the skatepark surface
        sk = info["skate"]
        S, T, Z = sk["S"], sk["T"], sk["Z"]
        worst = -1e9
        for s in np.arange(S[0], S[-1] + 1e-6, 0.5):
            for t in np.arange(T[0], T[-1] + 1e-6, 0.5):
                i = min(int(s - S[0]), len(S) - 2)
                j = min(int(t - T[0]), len(T) - 2)
                fs, ft = s - S[i], t - T[j]
                z = (Z[i, j] * (1 - fs) * (1 - ft) + Z[i + 1, j] * fs * (1 - ft) + Z[i, j + 1] * (1 - fs) * ft
                     + Z[i + 1, j + 1] * fs * ft)
                worst = max(worst, gz(s, t) - z)
        need(worst < -0.02, f"skatepark surface over the terrain everywhere (closest {-worst:.2f} m above)")
        lines.append(f"INFO skatepark follows the DTM's real bowls: deepest {sk['bowl']:.2f} m under the plaza")
    for name, (rgb, _r, _m) in PARK_MATERIALS.items():
        lum = 0.2126 * vlm.lin(rgb[0]) + 0.7152 * vlm.lin(rgb[1]) + 0.0722 * vlm.lin(rgb[2])
        if name not in DARK_OK:
            need(lum >= 0.18, f"{name} albedo luminance {lum:.2f} >= 0.18")
    # zones: no overlaps with each other (stands are meant to touch their court), the deck or the pavilions
    names = list(ZONES)
    touching = {("volley_main", "stand_e"), ("volley_main", "stand_n"), ("stand_e", "stand_n")}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            if (a, b) in touching or (b, a) in touching:
                continue
            need(not _overlap(ZONES[a], ZONES[b]), f"zones {a} / {b} do not overlap")
    for k, z in ZONES.items():
        need(z[2] >= vlm.BT["fascia_half"] + 0.5 or z[3] <= -(vlm.BT["fascia_half"] + 0.5),
             f"zone {k} clear of the bridge deck (t {z[2]:.0f}..{z[3]:.0f})")
        cs, r = vlm.BT["pav_s"], vlm.BT["pav_r_slab"] + 0.5
        sg = 1 if z[3] > 0 else -1
        ct = sg * (vlm.BT["fascia_half"] + 0.05)
        ds = max(z[0] - cs, cs - z[1], 0.0)
        dt = max(z[2] - ct, ct - z[3], 0.0)
        need(math.hypot(ds, dt) >= r, f"zone {k} clear of the {'west' if sg > 0 else 'east'} pavilion"
             f" ({math.hypot(ds, dt):.1f} m >= {r:.1f})")
    # seating: each pad's top just over its median ground, skirt under its lowest ground
    def seat(name, d, top_key="z"):
        top = d[top_key]
        need(0.02 <= top - d["zmed"] <= 0.6 and top > d["zmin"],
             f"{name} seated: top {top:.2f}, ground median {d['zmed']:.2f} (+{top - d['zmed']:.2f} m), lowest"
             f" {d['zmin']:.2f}")
    for key in ("skate", "basketball", "gym"):
        if key in info:
            seat(key, info[key])
    if "volleyball" in info:
        for k, d in info["volleyball"].items():
            if k.startswith("stand"):
                tops = d["tops"]
                lines.append(f"INFO {k}: rows {tops[0]:.2f} .. {tops[-1]:.2f} (rise {tops[-1] - tops[0]:.2f} m), walkway"
                             f" {d['walk']:.2f}")
                need(all(b - a >= 0.39 for a, b in zip(tops, tops[1:])), f"{k}: every row higher than the last")
                continue
            seat("volleyball " + k, d)
    if "play" in info:
        for i, d in enumerate(info["play"]):
            seat(f"playground {i + 1}", d)
    # smooth collision: no near-vertical face in the skatepark / terrace walkable surfaces taller than 0.3 m
    if len(Tc):
        tri = Pc[Tc]
        nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        nz = np.abs(nrm[:, 2]) / (np.linalg.norm(nrm, axis=1) + 1e-12)
        h = tri[:, :, 2].max(1) - tri[:, :, 2].min(1)
        walk = nz > 0.2
        steep = (~walk) & (h > 0.3)
        lines.append(f"INFO collision: {int(walk.sum())} walkable tris, {int(steep.sum())} wall tris (pad edges,"
                     f" ledges, river wall)")
        if "skate" in info:
            s0, s1, t0, t1 = SKATE
            cxy = tri.mean(1)[:, :2]
            cs, ct = F.st(cxy)
            inside = (cs > s0 + 0.5) & (cs < s1 - 0.5) & (ct > t0 + 0.5) & (ct < t1 - 0.5)
            ledges = np.zeros(len(tri), bool)
            for (a0, a1, b0, b1) in info["skate"]["ledges"]:
                ledges |= (cs > a0 - 0.5) & (cs < a1 + 0.5) & (ct > b0 - 0.5) & (ct < b1 + 0.5)
            bad = inside & ~ledges & (nz < 0.2)
            need(not bad.any(), f"skatepark collision surface has no vertical steps ({int(bad.sum())} found);"
                 f" steepest walkable normal z {nz[inside & ~ledges].min():.2f}")
    if "terrace" in info:
        t = info["terrace"]
        lines.append(f"INFO terrace: {t['steps']} steps from {t['zbot']:.2f} to {t['ztop']:.2f}, ramps both ends")
    if "wall" in info:
        need(info["wall"]["points"] > 20, f"river wall follows the water edge ({info['wall']['points']} points)")
    return ok, [x for x in lines if x]
