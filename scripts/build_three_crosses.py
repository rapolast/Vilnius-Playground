#!/usr/bin/env python3
"""
Three Crosses (Trys kryziai) on Plikasis kalnas, Kalnu parkas, Vilnius (54.6868 N, 25.2976 E).

A procedural landmark in the Antoni Wiwulski silhouette (1916; rebuilt 1989 by H. Silgalis), placed like
the other hand-built landmarks (build_gediminas_hilltop.py): absolute Vilnius grid metres, encoded with
vilnius_landmark_models.encode_shape(vis, col), listed in vilnius_lod2/landmarks_manifest.json with its one
textured material in landmarks/vilnius_landmark_models.materials.json.

  * two sweeping, curved concrete wings (~24 m tip to tip, ~7.5 m deep) that arch down from the pedestal into
    the hillside, with a coping band and two steps at each outer tip;
  * a low curved front retaining apron with a parapet;
  * a stepped pedestal (6.2 m -> 5.2 m -> 4.2 m) rising 5.2 m above the apron, the top tier cut by vertical
    recessed channels between pilasters, under a thin cornice;
  * three crosses in a shallow fan: the centre one forward and 13.0 m above the apron, the flanking ones 2.1 m
    to each side, set back, turned 15 deg outward, their finials level with the underside of the centre arms;
    every shaft has a raised front/back pilaster rib, stepped arm ends and a stepped finial;
  * a 3.0 m foundation skirt under every solid, below the lowest LiDAR ground it stands on.

Textures (1024 px, mipmapped DDS, written beside the shape): warm-white matte concrete #F0EEE9 with baked
crease AO in three atlas bands (base crease, pilaster-rib crease, soft edges), a normal map, a roughness map and
a faint warm "floodlight bounce" emissive map.

Build output goes to BeamNG.Earth/tmp/three_crosses/, then is synced into the unpacked mod (landmarks/), and the
manifest and materials JSON there are upserted (backed up first to _backup_before_claude_fixes/three_crosses/).
Generic chunk prisms overlapping the footprint (if any) are hidden (backed up first).

    python build_three_crosses.py [--no-sync] [--facing 250]
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

SCRIPT_DIR = Path(__file__).resolve().parent
REPO = SCRIPT_DIR.parent
EARTH = REPO.parent
TEXCONV = EARTH / "tools" / "texconv.exe"
MOD = Path(os.environ.get("BNE_THREE_CROSSES_MOD",
                          r"K:\SteamLibrary\steamapps\common\beamNG.drive.mods\current\mods\unpacked\beamng_earth"))
LOD2 = MOD / "levels" / "beamng_earth" / "art" / "shapes" / "vilnius_lod2"
LM_DIR = LOD2 / "landmarks"
STAGE = REPO / "tmp" / "three_crosses"
PLOTS = REPO / "tmp" / "debug_plots" / "three_crosses"
BACKUP = EARTH / "_backup_before_claude_fixes" / "three_crosses"
VFS = "/levels/beamng_earth/art/shapes/vilnius_lod2/landmarks"

for p in (SCRIPT_DIR, REPO / "tools", REPO / "server"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import cdae  # noqa: E402
import neris_corridor as nc  # noqa: E402
import vilnius_landmark_models as vlm  # noqa: E402

LM_ID = "three_crosses"
MAT = "tk_concrete_tex"
TEX_N = 1024
SITE = (54.6868, 25.2976)
FACING_DEG = 250.0          # compass bearing the monument faces (WSW: Gediminas Tower ~269, Cathedral ~258)
SKIRT = 1.0                 # foundation skirt: every bottom vertex sits this far below the lowest DEM ground near it
SKIRT_R = 0.6               # "near": the DEM is sampled at the vertex and +-SKIRT_R m around it
TIP_TAPER = 0.55            # the outer wingtip's bottom edge is pulled this far back in (sloped end face)
ALBEDO_SRGB = (240, 238, 233)   # #F0EEE9

# atlas bands (v, DAE convention: 0 = bottom of the image)
REG = {0: (0.02, 0.32),     # vertical faces standing on something: AO along the base crease
       1: (0.36, 0.64),     # shaft front/back: AO in the two creases beside the pilaster rib (u ~ 0.31 / 0.69)
       2: (0.68, 0.98)}     # everything else: plain, a faint AO-ish fall-off at the edges
RIB_U = (0.31, 0.69)

# ---------------------------------------------------------------- frame and ground
CX, CY = vlm.grid_xy(*SITE)
CTR = np.array([CX, CY])
FWD = np.zeros(2)
LAT = np.zeros(2)
Z0 = 0.0                    # apron top (set in main)


def set_facing(deg):
    b = math.radians(deg)
    FWD[:] = (math.sin(b), math.cos(b))       # grid x = east, y = north
    LAT[:] = (math.cos(b), -math.sin(b))      # the monument's own right hand


def xy(s, d):
    return CTR + LAT * s + FWD * d


_gcache: dict = {}


def ground(x, y):
    key = (round(float(x), 2), round(float(y), 2))
    z = _gcache.get(key)
    if z is None:
        la = vlm.ORIGIN_LAT + math.degrees(y / vlm.R_EARTH)
        lo = vlm.ORIGIN_LON + math.degrees(x / (vlm.R_EARTH * math.cos(math.radians(vlm.ORIGIN_LAT))))
        z = float(nc.sample_localdem_z(la, lo))
        if not math.isfinite(z):
            z = 162.0
        _gcache[key] = z
    return z


def ground_sd(s, d):
    p = xy(s, d)
    return ground(p[0], p[1])


def skirt_z(p, r=SKIRT_R):
    """Bottom of a foundation skirt at one plan point: the lowest DEM ground around it minus SKIRT."""
    return ground_min([p], r=r) - SKIRT


def ground_min(pts_xy, r=0.6):
    out = []
    for x, y in pts_xy:
        for dx, dy in ((0, 0), (r, 0), (-r, 0), (0, r), (0, -r)):
            out.append(ground(x + dx, y + dy))
    return min(out)


# ---------------------------------------------------------------- mesh builder (closed components, atlas UVs)
def newell(P):
    n = np.zeros(3)
    for i in range(len(P)):
        a, b = P[i], P[(i + 1) % len(P)]
        n += np.array([(a[1] - b[1]) * (a[2] + b[2]), (a[2] - b[2]) * (a[0] + b[0]), (a[0] - b[0]) * (a[1] + b[1])])
    return n


class Builder:
    def __init__(self, mesh):
        self.mesh = mesh
        self.components = []
        self._cur = None
        self.crease = None              # callable (x, y) -> z of the base crease for region-0 faces
        self.skirt = []                 # (3, 3) triangles of foundation-skirt bottoms (checked against the DEM)

    def begin(self, crease=None):
        self._cur = ([], [])
        self.crease = crease

    def end(self):
        V, T = self._cur
        self.components.append((np.asarray(V, np.float64), np.asarray(T, np.int64)))
        self._cur = None

    def poly(self, pts, ref, region, skirt=False):
        P = np.asarray(pts, np.float64)
        n = newell(P)
        if np.dot(n, P.mean(0) - np.asarray(ref, np.float64)) < 0:
            P = P[::-1]
            n = -n
        uv = self._uv(P, n, region)
        tris = [(0, i, i + 1) for i in range(1, len(P) - 1)]
        if skirt:
            self.skirt.extend(P[list(t)] for t in tris)
        self.mesh._add(P, tris, MAT, uv=uv)
        V, T = self._cur
        b = len(V)
        V.extend(P.tolist())
        T.extend([(b + a, b + c, b + e) for a, c, e in tris])

    def _uv(self, P, n, region):
        nn = n / (np.linalg.norm(n) or 1.0)
        lo, hi = REG[region]
        if abs(nn[2]) > 0.7:
            a, b = P[:, :2] @ LAT, P[:, :2] @ FWD
            u = (a - a.min()) / max(np.ptp(a), 1e-6)
            v = (b - b.min()) / max(np.ptp(b), 1e-6)
            if region == 0:
                region, (lo, hi) = 2, REG[2]
        else:
            h = np.array([-nn[1], nn[0]])
            h /= (np.linalg.norm(h) or 1.0)
            a = P[:, :2] @ h
            u = (a - a.min()) / max(np.ptp(a), 1e-6)
            if region == 0 and self.crease is not None:
                cz = np.array([self.crease(x, y) for x, y in P[:, :2]])
                hgt = P[:, 2] - cz
                v = hgt / max(float(hgt.max()), 0.3)          # 0 at the crease, may go below 0 underground
            else:
                v = (P[:, 2] - P[:, 2].min()) / max(np.ptp(P[:, 2]), 1e-6)
        return np.c_[u, lo + (hi - lo) * v]


def axes(yaw_deg):
    y = math.radians(yaw_deg)
    a = LAT * math.cos(y) + FWD * math.sin(y)
    n = FWD * math.cos(y) - LAT * math.sin(y)
    return a, n


def obox(b, c, a_ax, n_ax, ha, hn, z0, z1, reg_front=2, reg_side=2, reg_cap=2, crease=None):
    """Closed oriented box: centre c (grid xy), half extents along a_ax (lateral) and n_ax (its front)."""
    b.begin(crease)
    c = np.asarray(c, np.float64)
    q = [c - a_ax * ha - n_ax * hn, c + a_ax * ha - n_ax * hn, c + a_ax * ha + n_ax * hn, c - a_ax * ha + n_ax * hn]
    bot = [[*p, z0] for p in q]
    top = [[*p, z1] for p in q]
    ref = [c[0], c[1], 0.5 * (z0 + z1)]
    b.poly([bot[0], bot[1], top[1], top[0]], ref, reg_front)     # back  (-n)
    b.poly([bot[2], bot[3], top[3], top[2]], ref, reg_front)     # front (+n)
    b.poly([bot[1], bot[2], top[2], top[1]], ref, reg_side)      # +a
    b.poly([bot[3], bot[0], top[0], top[3]], ref, reg_side)      # -a
    b.poly(top, ref, reg_cap)
    b.poly(bot, ref, reg_cap)
    b.end()


def loft(b, rings, reg_side=0, reg_top=2, reg_bot=2, crease=None, skirt=False):
    """Closed solid through rings of 4 points [in_bottom, out_bottom, out_top, in_top]."""
    b.begin(crease)
    R = [np.asarray(r, np.float64) for r in rings]
    refs = [np.vstack((R[k], R[k + 1])).mean(0) for k in range(len(R) - 1)]
    for k in range(len(R) - 1):
        r0, r1, ref = R[k], R[k + 1], refs[k]
        b.poly([r0[0], r0[1], r1[1], r1[0]], ref, reg_bot, skirt=skirt)
        b.poly([r0[1], r0[2], r1[2], r1[1]], ref, reg_side)
        b.poly([r0[2], r0[3], r1[3], r1[2]], ref, reg_top)
        b.poly([r0[3], r0[0], r1[0], r1[3]], ref, reg_side)
    b.poly(R[0], refs[0], 2)
    b.poly(R[-1], refs[-1], 2)
    b.end()


# ---------------------------------------------------------------- the monument
PD = -0.6                   # pedestal centre (d)
S_ROOT, S_TIP = 2.3, 11.9   # wing centreline, lateral
D_ROOT, D_SWEEP = -0.9, 5.6
T_STEP1, T_STEP2 = 0.84, 0.92
APRON_S = 5.6


def wing_centre(t, side):
    s = side * (S_ROOT + (S_TIP - S_ROOT) * t)
    d = D_ROOT + D_SWEEP * t ** 1.7
    return s, d


def wing_rings(side, info, coping=False):
    ts = list(np.linspace(0.0, T_STEP1, 13)) + [T_STEP1 + 0.004, T_STEP2, T_STEP2 + 0.004, 1.0]
    tip_xy = [xy(*wing_centre(1.0, side))]
    g_tip = ground_min(tip_xy, r=0.8)
    z_root, z_knee = Z0 + 3.4, g_tip + 1.6
    rings, tops = [], []
    for t in ts:
        s, d = wing_centre(t, side)
        s2, d2 = wing_centre(min(t + 0.01, 1.0), side)
        s1, d1 = wing_centre(max(t - 0.01, 0.0), side)
        tan = xy(s2, d2) - xy(s1, d1)
        tan /= np.linalg.norm(tan)
        nrm = np.array([-tan[1], tan[0]])
        if np.dot(nrm, FWD) < 0:
            nrm = -nrm                       # "out" = the wing's front face
        w = 1.3 - 0.4 * t + (0.18 if coping else 0.0)
        c = xy(s, d)
        pi, po = c - nrm * w / 2, c + nrm * w / 2
        if t <= T_STEP1 + 1e-9:
            top = z_knee + (z_root - z_knee) * math.cos(0.5 * math.pi * t / T_STEP1) ** 1.25
        elif t <= T_STEP2 + 1e-9:
            top = g_tip + 1.05
        else:
            top = g_tip + 0.55
        gmax = max(ground(*pi), ground(*po), ground(*c))
        top = max(top, gmax + 0.45)
        if coping:
            rings.append([[*pi, top - 0.2], [*po, top - 0.2], [*po, top + 0.07], [*pi, top + 0.07]])
            continue
        bi, bo = pi, po
        if t >= 1.0 - 1e-9:                 # taper the outer tip: bottom edge pulled back in and narrowed
            back = -tan                     # (tan runs root -> tip)
            bi = c - nrm * w * 0.4 + back * TIP_TAPER
            bo = c + nrm * w * 0.4 + back * TIP_TAPER
        zi, zo = skirt_z(bi), skirt_z(bo)
        rings.append([[*bi, zi], [*bo, zo], [*po, top], [*pi, top]])
        tops.append((t, top, min(zi, zo), gmax, float(ground(*c))))
    if not coping:
        info.setdefault("wings", []).append(dict(side=side, g_tip=g_tip, rings=tops))
    return rings


def apron_front(s):
    return 1.9 - 1.6 * (s / APRON_S) ** 2


def build_vis(info):
    vis = vlm.Mesh()
    b = Builder(vis)
    gcrease = lambda x, y: ground(x, y)          # noqa: E731

    # wings + coping
    for side in (-1, 1):
        loft(b, wing_rings(side, info), reg_side=0, reg_top=2, crease=gcrease, skirt=True)
        loft(b, wing_rings(side, info, coping=True), reg_side=2, reg_top=2)

    # apron (rings across s), parapet (rings across the front arc)
    rings = []
    for s in np.linspace(-APRON_S, APRON_S, 11):
        pb, pf = xy(s, -0.3), xy(s, apron_front(s))
        rings.append([[*pb, skirt_z(pb, 1.0)], [*pf, skirt_z(pf, 1.0)], [*pf, Z0], [*pb, Z0]])
    loft(b, rings, reg_side=0, reg_top=2, crease=gcrease, skirt=True)
    rings = []
    for s in np.linspace(-APRON_S, APRON_S, 15):
        d = apron_front(s)
        tan = xy(s + 0.05, apron_front(s + 0.05)) - xy(s - 0.05, apron_front(s - 0.05))
        tan /= np.linalg.norm(tan)
        nrm = np.array([-tan[1], tan[0]])
        if np.dot(nrm, FWD) < 0:
            nrm = -nrm
        c = xy(s, d)
        pi, po = c - nrm * 0.225, c + nrm * 0.225
        rings.append([[*pi, skirt_z(pi)], [*po, skirt_z(po)], [*po, Z0 + 0.8], [*pi, Z0 + 0.8]])
    loft(b, rings, reg_side=0, reg_top=2, crease=lambda x, y: min(ground(x, y), Z0), skirt=True)

    # stepped pedestal
    a0, n0 = axes(0.0)
    pc = xy(0.0, PD)
    rings = []                                                     # plinth: lofted across s, bottom on the DEM
    for s in np.linspace(-3.1, 3.1, 9):
        pb, pf = xy(s, PD - 1.6), xy(s, PD + 1.6)
        rings.append([[*pb, skirt_z(pb, 1.0)], [*pf, skirt_z(pf, 1.0)], [*pf, Z0 + 2.6], [*pb, Z0 + 2.6]])
    loft(b, rings, reg_side=0, reg_top=2, crease=lambda x, y: max(ground(x, y), Z0), skirt=True)
    g_ped = min(min(r[0][2], r[1][2]) for r in rings)
    obox(b, pc, a0, n0, 2.6, 1.4, Z0 + 2.0, Z0 + 4.0, reg_front=0, reg_side=0, crease=lambda x, y: Z0 + 2.6)
    obox(b, pc, a0, n0, 2.05, 1.08, Z0 + 3.6, Z0 + 5.0, reg_front=0, reg_side=0, crease=lambda x, y: Z0 + 4.0)
    for s in (-1.8, -0.6, 0.6, 1.8):                               # pilasters; the gaps read as recessed channels
        obox(b, xy(s, PD), a0, n0, 0.3, 1.2, Z0 + 3.6, Z0 + 5.0, reg_front=0, reg_side=0,
             crease=lambda x, y: Z0 + 4.0)
    obox(b, pc, a0, n0, 2.2, 1.3, Z0 + 4.95, Z0 + 5.2)            # cornice
    info["g_ped"] = g_ped
    info["skirt"] = b.skirt

    # crosses
    crosses = [dict(s=0.0, d=PD + 0.25, yaw=0.0, base=Z0 + 5.1, top=Z0 + 13.0, arm_z=Z0 + 10.4, sec=0.8, arm=1.95)]
    under_c = crosses[0]["arm_z"] - crosses[0]["sec"] / 2
    for side in (-1, 1):
        base, top = Z0 + 3.95, under_c
        crosses.append(dict(s=2.1 * side, d=PD - 0.35, yaw=-15.0 * side, base=base, top=top,
                            arm_z=base + 0.72 * (top - base), sec=0.7, arm=1.55))
    for cr in crosses:
        add_cross(b, cr)
    info["crosses"] = crosses
    return vis, b


def add_cross(b, cr):
    a, n = axes(cr["yaw"])
    c = xy(cr["s"], cr["d"])
    sec, base, top, az, arm = cr["sec"], cr["base"], cr["top"], cr["arm_z"], cr["arm"]
    st = top - 0.55                                           # shaft top (finial above)
    obox(b, c, a, n, 0.65 * sec, 0.65 * sec, base - 0.1, base + 0.35)                 # collar
    obox(b, c, a, n, sec / 2, sec / 2, base, st, reg_front=1, reg_side=2)            # shaft
    for sg in (-1, 1):                                                                # front/back pilaster ribs
        obox(b, c + n * sg * (sec / 2 + 0.04), a, n, 0.15, 0.06, base + 0.35, st)
    obox(b, c, a, n, arm - 0.32, sec / 2 - 0.02, az - sec / 2, az + sec / 2)         # arms (2 cm behind faces)
    for sg in (-1, 1):                                                                # stepped arm ends
        obox(b, c + a * sg * (arm - 0.26), a, n, 0.14, 0.6 * sec, az - 0.6 * sec, az + 0.6 * sec)
        obox(b, c + a * sg * (arm - 0.08), a, n, 0.08, 0.425 * sec, az - 0.425 * sec, az + 0.425 * sec)
    obox(b, c, a, n, 0.65 * sec, 0.65 * sec, st, st + 0.25)                          # stepped finial
    obox(b, c, a, n, 0.42 * sec, 0.42 * sec, st + 0.25, top)


def build_col(info):
    col = vlm.Mesh()
    b = Builder(col)
    a0, n0 = axes(0.0)
    pc = xy(0.0, PD)
    obox(b, pc, a0, n0, 3.1, 1.6, info["g_ped"], Z0 + 2.6)
    obox(b, pc, a0, n0, 2.6, 1.4, Z0 + 2.0, Z0 + 4.0)
    obox(b, pc, a0, n0, 2.2, 1.3, Z0 + 3.6, Z0 + 5.2)
    for w in info["wings"]:                                   # wings: 5 chord boxes each
        side, rings = w["side"], w["rings"]
        for t0, t1 in zip(np.linspace(0, 1, 6)[:-1], np.linspace(0, 1, 6)[1:]):
            p0, p1 = xy(*wing_centre(t0, side)), xy(*wing_centre(t1, side))
            ch = p1 - p0
            L = float(np.linalg.norm(ch))
            ax = ch / L
            nx = np.array([-ax[1], ax[0]])
            seg = [r for r in rings if t0 - 1e-6 <= r[0] <= t1 + 1e-6]
            ztop = float(np.mean([r[1] for r in seg])) + 0.07
            zb = min(r[2] for r in seg)
            obox(b, 0.5 * (p0 + p1), ax, nx, L / 2 + 0.1, (1.3 - 0.4 * 0.5 * (t0 + t1)) / 2 + 0.09, zb, ztop)
    for s0, s1 in ((-APRON_S, -1.9), (-1.9, 1.9), (1.9, APRON_S)):   # apron
        df = float(np.mean([apron_front(s) for s in np.linspace(s0, s1, 5)]))
        zb = min(skirt_z(xy(s, d), 1.0) for s in (s0, s1) for d in (-0.3, df))
        obox(b, xy(0.5 * (s0 + s1), 0.5 * (df - 0.3)), a0, n0, 0.5 * (s1 - s0), 0.5 * (df + 0.3), zb, Z0)
    ss = np.linspace(-APRON_S, APRON_S, 5)                    # parapet chords
    for s0, s1 in zip(ss[:-1], ss[1:]):
        p0, p1 = xy(s0, apron_front(s0)), xy(s1, apron_front(s1))
        ch = p1 - p0
        L = float(np.linalg.norm(ch))
        ax = ch / L
        nx = np.array([-ax[1], ax[0]])
        obox(b, 0.5 * (p0 + p1), ax, nx, L / 2, 0.225, Z0 - 1.0, Z0 + 0.8)
    for cr in info["crosses"]:
        a, n = axes(cr["yaw"])
        c = xy(cr["s"], cr["d"])
        obox(b, c, a, n, cr["sec"] / 2 + 0.06, cr["sec"] / 2 + 0.06, cr["base"], cr["top"])
        obox(b, c, a, n, cr["arm"], cr["sec"] / 2, cr["arm_z"] - cr["sec"] / 2, cr["arm_z"] + cr["sec"] / 2)
    return col, b


# ---------------------------------------------------------------- gates
def check_components(b, label):
    open_e = bad_dir = inward = 0
    for V, T in b.components:
        q = np.round(V * 10000.0).astype(np.int64)
        _, inv = np.unique(q, axis=0, return_inverse=True)
        tw = inv.reshape(-1)[T]
        und, dire = {}, {}
        for a, c, e in tw:
            for u, v in ((a, c), (c, e), (e, a)):
                und[(min(u, v), max(u, v))] = und.get((min(u, v), max(u, v)), 0) + 1
                dire[(u, v)] = dire.get((u, v), 0) + 1
        open_e += sum(1 for k in und.values() if k != 2)
        bad_dir += sum(1 for k in dire.values() if k != 1)
        p0, p1, p2 = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
        if float(np.einsum("ij,ij->i", p0, np.cross(p1, p2)).sum()) <= 0.0:
            inward += 1
    print(f"[GATE] {label}: components={len(b.components)} open_edges={open_e} misoriented_edges={bad_dir} "
          f"inward_components={inward}")
    assert open_e == 0 and bad_dir == 0 and inward == 0, f"{label}: not closed / not outward"


def check_no_protrusion(skirt_tris):
    """Every downward face (the skirt bottoms, their edges included) must stay under the DEM surface: sampled on a
    barycentric grid, no point within 5 cm of the ground or above it. Also reports the skirt depth range."""
    down = skirt_tris
    W = np.array([(i / 6, j / 6, 1 - (i + j) / 6) for i in range(7) for j in range(7 - i)])
    worst, n_pts, n_bad, depths = -1e9, 0, 0, []
    for t in down:
        Q = W @ t
        g = np.array([ground(x, y) for x, y in Q[:, :2]])
        gap = Q[:, 2] - g                      # < 0: underground
        worst = max(worst, float(gap.max()))
        n_bad += int((gap > -0.05).sum())
        n_pts += len(Q)
        depths.extend(float(ground(x, y) - z) for x, y, z in t)
    print(f"[GATE] skirt bottoms: {len(down)} downward tris, {n_pts} samples, {n_bad} within 5 cm of / above the "
          f"DEM; highest point {worst:+.2f} m vs ground; vertex depth {min(depths):.2f}..{max(depths):.2f} m")
    assert n_bad == 0, "foundation geometry pokes out of the hillside"


def check_shape(vis, col, info):
    P, T, M, UV = vis.arrays()
    Pc, Tc, _, _ = col.arrays()
    area = 0.5 * np.linalg.norm(np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]), axis=1)
    degen = int((area < 1e-6).sum())
    s, d = (P[:, :2] - CTR) @ LAT, (P[:, :2] - CTR) @ FWD
    span, depth = float(np.ptp(s)), float(d.max() - d.min())
    print(f"[DIM] visual tris={len(T)} collision tris={len(Tc)} degenerate={degen}")
    print(f"[DIM] span tip-to-tip={span:.2f} m, depth={depth:.2f} m, apron Z0={Z0:.2f}, "
          f"pedestal top +{Z0 + 5.2 - Z0:.1f} m, centre cross top +{info['crosses'][0]['top'] - Z0:.2f} m, "
          f"flank top +{info['crosses'][1]['top'] - Z0:.2f} m (= centre arm underside)")
    for w in info["wings"]:
        clear_min = min(r[1] - r[3] for r in w["rings"])       # top above ground
        print(f"[GATE] wing {'+' if w['side'] > 0 else '-'}: tip ground {w['g_tip']:.2f}, "
              f"min top clearance {clear_min:.2f} m")
        assert clear_min >= 0.44
    check_no_protrusion(info["skirt"])
    assert degen == 0
    assert 800 <= len(T) <= 1400, f"visual tris {len(T)} outside 800-1400"
    assert 23.0 <= span <= 25.0 and 6.8 <= depth <= 8.2, (span, depth)
    cb = float(max(np.max(np.abs(Pc.min(0) - P.min(0))), np.max(np.abs(Pc.max(0) - P.max(0)))))
    print(f"[GATE] collision bbox delta {cb:.2f} m")
    assert cb <= 0.6
    assert UV[:, 0].min() >= -1e-6 and UV[:, 0].max() <= 1 + 1e-6
    return P, T, UV


# ---------------------------------------------------------------- textures
def _smooth_noise(rng, n, cells):
    a = np.clip(128 + rng.normal(0, 40, (cells, cells)), 0, 255).astype(np.uint8)
    return np.asarray(Image.fromarray(a).resize((n, n), Image.BICUBIC), np.float32) / 128.0 - 1.0


def bake_textures():
    N = TEX_N
    rng = np.random.default_rng(1916)
    u = (np.arange(N) + 0.5) / N
    U, V = np.meshgrid(u, u)                 # V: v-up (row 0 = v 0 = image bottom)
    lo0, hi0 = REG[0]
    h0 = np.clip((V - lo0) / (hi0 - lo0), 0, 1)
    ao0 = 1 - 0.24 * np.exp(-h0 / 0.08) - 0.06 * np.exp(-h0 / 0.35)
    dist = np.where(U < RIB_U[0], RIB_U[0] - U, np.where(U > RIB_U[1], U - RIB_U[1], 1.0))
    ao1 = 1 - 0.20 * np.exp(-dist / 0.045)
    lo2, hi2 = REG[2]
    hv = np.clip((V - lo2) / (hi2 - lo2), 0, 1)
    e = np.minimum.reduce([U, 1 - U, hv, 1 - hv])
    ao2 = 1 - 0.08 * np.exp(-e / 0.035)
    band0, band1 = V < 0.34, (V >= 0.34) & (V < 0.66)
    ao = np.where(band0, ao0, np.where(band1, ao1, ao2)).astype(np.float32)

    low = _smooth_noise(rng, N, 24)
    mid = _smooth_noise(rng, N, 96)
    pores = (rng.random((N, N)) < 0.005).astype(np.float32)
    pores = np.asarray(Image.fromarray((pores * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.7)),
                       np.float32) / 255.0
    base = np.array(ALBEDO_SRGB, np.float32)
    dirt = (1 - ao)[..., None] * np.array([0.0, 0.015, 0.045], np.float32)   # creases a touch warmer
    alb = base[None, None, :] * ao[..., None] * (1 + 0.016 * low[..., None] + 0.008 * mid[..., None]) \
        * (1 - dirt) + rng.normal(0, 1.8, (N, N, 1))
    alb -= 40.0 * pores[..., None]
    alb = np.clip(alb, 0, 255).astype(np.uint8)

    height = 128 + 5 * low + 3 * mid + rng.normal(0, 1.2, (N, N)) - 40 * pores
    gx = np.zeros_like(height)
    gy = np.zeros_like(height)
    gx[:, 1:-1] = (height[:, 2:] - height[:, :-2]) * 0.5
    gy[1:-1, :] = (height[2:, :] - height[:-2, :]) * 0.5
    k = 0.03
    nx, ny, nz = -gx * k, -gy * k, np.ones_like(height)
    il = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz)
    nrm = np.stack([(nx * il * 0.5 + 0.5), (ny * il * 0.5 + 0.5), (nz * il * 0.5 + 0.5)], -1)
    nrm = np.clip(nrm * 255, 0, 255).astype(np.uint8)

    rough = np.clip((0.885 + 0.025 * low + 0.05 * (1 - ao) + 0.04 * pores) * 255, 0, 255).astype(np.uint8)

    warm = np.array([255, 206, 152], np.float32)
    inten = np.where(band0, 0.30 + 0.70 * np.exp(-h0 / 0.30), 0.38)
    emi = np.clip(warm[None, None, :] * inten[..., None] * ao[..., None], 0, 255).astype(np.uint8)

    STAGE.mkdir(parents=True, exist_ok=True)
    PLOTS.mkdir(parents=True, exist_ok=True)
    outs = []
    for name, arr, fmt in (("albedo", alb, "BC7_UNORM_SRGB"), ("normal", nrm, "BC5_UNORM"),
                           ("roughness", rough, "BC4_UNORM"), ("emissive", emi, "BC7_UNORM_SRGB")):
        png = PLOTS / f"three_crosses_{name}.png"
        Image.fromarray(np.flipud(arr)).save(png)             # v-up -> image rows (DAE: v 0 = bottom)
        r = subprocess.run([str(TEXCONV), "-f", fmt, "-m", "0", "-y", "-o", str(STAGE), str(png)],
                           capture_output=True, text=True)
        dds = STAGE / f"three_crosses_{name}.dds"
        if r.returncode != 0 or not dds.exists():
            raise RuntimeError(f"texconv {name}: {r.stderr or r.stdout}")
        with open(dds, "rb") as f:
            hdr = f.read(128)
        mips = int.from_bytes(hdr[28:32], "little")
        print(f"[DDS] {dds.name}: {dds.stat().st_size} bytes, {fmt}, mips={mips}")
        assert mips >= 10, f"{dds.name}: only {mips} mips"
        outs.append(dds)
    return alb, outs


# ---------------------------------------------------------------- preview (float z-buffer, textured, PIL out)
def render_preview(P, T, UV, alb, path):
    gx = np.arange(-20, 20.01, 1.0)
    gd = np.arange(-12, 16.01, 1.0)
    G = np.array([[[*xy(s, d), ground_sd(s, d)] for s in gx] for d in gd])
    tg = []
    for i in range(len(gd) - 1):
        for j in range(len(gx) - 1):
            tg.append((G[i, j], G[i, j + 1], G[i + 1, j + 1]))
            tg.append((G[i, j], G[i + 1, j + 1], G[i + 1, j]))
    tris = [(P[t[0]], P[t[1]], P[t[2]], UV[t[0]], UV[t[1]], UV[t[2]]) for t in T] + [(a, b, c, None, None, None) for a, b, c in tg]
    W, H = 720, 720
    out = np.zeros((H, 2 * W, 3), np.uint8)
    out[:] = (255, 0, 255)
    up = np.array([0, 0, 1.0])
    light = np.array([*(-FWD * 0.45 + LAT * 0.55), 0.7])
    light /= np.linalg.norm(light)
    views = [np.array([*(-FWD), -0.16]), np.array([*(-FWD * 0.7 - LAT * 0.7), -0.32])]
    for vi, vd in enumerate(views):
        vd = vd / np.linalg.norm(vd)
        rt = np.cross(vd, up)
        rt /= np.linalg.norm(rt)
        upv = np.cross(rt, vd)
        allp = np.array([p for t in tris for p in t[:3]])
        px, py = allp @ rt, allp @ upv
        sc = 0.92 * min(W / np.ptp(px), H / np.ptp(py))
        ox, oy = px.mean(), py.mean()
        zb = np.full((H, W), np.inf)
        img = out[:, vi * W:(vi + 1) * W]
        for a, b, c, ua, ub, uc in tris:
            n = np.cross(b - a, c - a)
            nl = np.linalg.norm(n)
            if nl < 1e-9 or np.dot(n, vd) >= 0:
                continue
            n /= nl
            shade = 0.36 + 0.64 * max(0.0, float(np.dot(n, light)))
            V3 = np.array([a, b, c])
            sx = W / 2 + (V3 @ rt - ox) * sc
            sy = H / 2 - (V3 @ upv - oy) * sc
            dz = V3 @ vd
            x0, x1 = int(max(0, np.floor(sx.min()))), int(min(W - 1, np.ceil(sx.max())))
            y0, y1 = int(max(0, np.floor(sy.min()))), int(min(H - 1, np.ceil(sy.max())))
            if x1 < x0 or y1 < y0:
                continue
            X, Y = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
            den = (sy[1] - sy[2]) * (sx[0] - sx[2]) + (sx[2] - sx[1]) * (sy[0] - sy[2])
            if abs(den) < 1e-12:
                continue
            w0 = ((sy[1] - sy[2]) * (X - sx[2]) + (sx[2] - sx[1]) * (Y - sy[2])) / den
            w1 = ((sy[2] - sy[0]) * (X - sx[2]) + (sx[0] - sx[2]) * (Y - sy[2])) / den
            w2 = 1 - w0 - w1
            m = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
            if not m.any():
                continue
            z = w0 * dz[0] + w1 * dz[1] + w2 * dz[2]
            sub = zb[y0:y1 + 1, x0:x1 + 1]
            m &= z < sub
            if not m.any():
                continue
            sub[m] = z[m]
            if ua is None:
                col = np.array([96, 118, 78], float)[None, :] * np.ones((int(m.sum()), 1))
            else:
                u = w0[m] * ua[0] + w1[m] * ub[0] + w2[m] * uc[0]
                v = w0[m] * ua[1] + w1[m] * ub[1] + w2[m] * uc[1]
                col = alb[np.clip((v * TEX_N).astype(int), 0, TEX_N - 1), np.clip((u * TEX_N).astype(int), 0, TEX_N - 1)].astype(float)
            reg = img[y0:y1 + 1, x0:x1 + 1]
            reg[m] = np.clip(col * shade, 0, 255).astype(np.uint8)
    Image.fromarray(out).save(path)
    print(f"[PREVIEW] {path}")


# ---------------------------------------------------------------- overlapping chunk geometry
def _footprint_inside(P):
    s, d = (P[:, :2] - CTR) @ LAT, (P[:, :2] - CTR) @ FWD
    return (np.abs(s) <= 12.6) & (d >= -3.0) & (d <= 6.0)


def hide_overlaps():
    """Generic chunk/skyline geometry (an OSM prism for Trys kryziai) inside the footprint: back up, then hide."""
    corners = [xy(s, d) for s in (-12.6, 12.6) for d in (-3.0, 6.0)]
    names = set()
    for x, y in corners:
        names.add(f"vilnius_chunk250__{math.floor(x / 250)}_{math.floor(y / 250)}")
        names.add(f"vilnius_chunk_{math.floor(x / 500)}_{math.floor(y / 500)}")
        names.add(os.path.join("skyline", f"vilnius_skyline_{math.floor(x / 500)}_{math.floor(y / 500)}"))
    total = 0
    for stem in sorted(names):
        for ext in (".dae", ".cdae"):
            p = LOD2 / (stem + ext)
            if not p.exists():
                continue
            n = _hide_dae(p) if ext == ".dae" else _hide_cdae(p)
            print(f"[HIDE] {stem + ext}: {n} triangles inside the monument footprint" + (" hidden" if n else ""))
            total += n
    return total


def _backup(p):
    BACKUP.mkdir(parents=True, exist_ok=True)
    rel = p.relative_to(LOD2)
    dst = BACKUP / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        shutil.copy2(p, dst)


def _hide_dae(path):
    ns = "http://www.collada.org/2005/11/COLLADASchema"
    ET.register_namespace("", ns)
    Q = "{%s}" % ns
    tree = ET.parse(path)
    cut_total = 0
    for mesh in tree.getroot().iter(Q + "mesh"):
        vid = mesh.find(Q + "vertices").find(Q + "input").get("source")[1:]
        P = None
        for src in mesh.findall(Q + "source"):
            if src.get("id") == vid:
                P = np.array(src.find(Q + "float_array").text.split(), np.float64).reshape(-1, 3)
        if P is None:
            continue
        inside = _footprint_inside(P)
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
            if cut.any():
                cut_total += int(cut.sum())
                keep = idx[~cut]
                pe.text = " ".join(map(str, keep.reshape(-1).tolist()))
                tri.set("count", str(len(keep)))
    if cut_total:
        _backup(path)
        tree.write(str(path) + ".tmp", xml_declaration=True, encoding="utf-8")
        os.replace(str(path) + ".tmp", path)
    return cut_total


def _hide_cdae(path):
    """Collapse the vertices of triangles lying wholly inside the footprint (zero-area, not drawn)."""
    raw = path.read_bytes()
    d = cdae.decode(raw)
    hits = {}
    for k, m in enumerate(d["meshes"]):
        if m.get("type") != 0:
            continue
        a = cdae.mesh_arrays(m)
        v = np.asarray(a["verts"], np.float64)
        idx = np.asarray(a["indices"], np.int64)
        tris = [idx[s0:s0 + c].reshape(-1, 3) for s0, c, _f in np.asarray(a["primitives"]).reshape(-1, 3)]
        if not tris:
            continue
        tr = np.vstack(tris)
        ins = _footprint_inside(v)
        full = ins[tr].all(1)
        if not full.any():
            continue
        keep_v = np.zeros(len(v), bool)
        keep_v[tr[~full].ravel()] = True                     # shared with a triangle that stays: leave it
        coll = np.zeros(len(v), bool)
        coll[tr[full].ravel()] = True
        coll &= ~keep_v
        n_hidden = int(coll[tr[full]].all(1).sum())
        if n_hidden:
            hits[k] = (coll, n_hidden)
    if not hits:
        return 0

    def fn(k, verts):
        if k not in hits:
            return None
        coll = hits[k][0]
        out = verts.copy()
        out[coll] = verts[coll].mean(0)
        return out
    _backup(path)
    path.write_bytes(cdae.patch_verts(raw, fn))
    return sum(n for _, n in hits.values())


# ---------------------------------------------------------------- register + sync
def material_entry():
    return {
        "name": MAT, "mapTo": MAT, "class": "Material", "persistentId": f"vilnius-lm-{MAT}", "version": 1.5,
        "Stages": [{
            "baseColorMap": f"{VFS}/three_crosses_albedo.dds",
            "normalMap": f"{VFS}/three_crosses_normal.dds",
            "roughnessMap": f"{VFS}/three_crosses_roughness.dds",
            "emissiveMap": f"{VFS}/three_crosses_emissive.dds",
            "emissiveFactor": [0.11, 0.09, 0.07],
            "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
            "roughnessFactor": 1.0, "metallicFactor": 0.0, "useAnisotropic": True,
        }, {}, {}, {}],
        "translucentBlendOp": "None",
    }


def manifest_entry(P):
    lo = P[:, :2].min(0) - 5.0
    hi = P[:, :2].max(0) + 5.0
    return {"id": LM_ID, "file": f"landmarks/{LM_ID}.cdae", "origin_m": [round(float(lo[0]), 2), round(float(lo[1]), 2)],
            "size_m": round(float(max(hi - lo)), 2), "collide": True, "version": 1}


def sync(staged, P):
    LM_DIR.mkdir(parents=True, exist_ok=True)
    mat_p = LM_DIR / "vilnius_landmark_models.materials.json"
    man_p = LOD2 / "landmarks_manifest.json"
    for p in (mat_p, man_p):
        _backup(p)
    for f in staged:
        shutil.copy2(f, LM_DIR / f.name)
        print(f"[SYNC] {f.name} -> {LM_DIR}")
    mats = json.loads(mat_p.read_text(encoding="utf-8"))
    mats[MAT] = material_entry()
    mat_p.write_text(json.dumps(mats, indent=2), encoding="utf-8")
    man = json.loads(man_p.read_text(encoding="utf-8"))
    by_id = {e["id"]: e for e in man.get("landmarks", [])}
    by_id[LM_ID] = manifest_entry(P)
    man["landmarks"] = list(by_id.values())
    man_p.write_text(json.dumps(man, indent=2), encoding="utf-8")
    print(f"[MANIFEST] {man_p.name}: {by_id[LM_ID]}  ({len(man['landmarks'])} landmarks)")
    # resolve every map of the material on disk
    for k, v in mats[MAT]["Stages"][0].items():
        if k.endswith("Map"):
            disk = MOD / v.lstrip("/")
            assert disk.exists() and disk.suffix == ".dds", f"{k}: {disk} missing"
    print(f"[GATE] material {MAT}: every map resolves to a .dds in the mod")


def main(argv=None):
    global Z0
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--no-sync", action="store_true", help="build and check into tmp/three_crosses only")
    ap.add_argument("--facing", type=float, default=FACING_DEG, help="compass bearing the monument faces")
    args = ap.parse_args(argv)
    t0 = time.time()
    set_facing(args.facing)
    if MAT not in vlm.MATERIALS:
        vlm.MATERIALS[MAT] = ((1.0, 1.0, 1.0), 1.0, 0.0)
    if MAT not in vlm.MAT_NAMES:
        vlm.MAT_NAMES.append(MAT)

    g_c = ground(CX, CY)
    apron_pts = [xy(s, d) for s in np.linspace(-APRON_S, APRON_S, 9) for d in (-0.3, 0.5, 1.5)]
    Z0 = max(ground(*p) for p in apron_pts) + 0.15            # the apron clears the summit everywhere
    print(f"[SITE] grid ({CX:.2f}, {CY:.2f}), LiDAR ground {g_c:.2f} m, apron Z0 {Z0:.2f} m, facing {args.facing:.0f} deg")

    info = {}
    vis, bv = build_vis(info)
    col, bc = build_col(info)
    check_components(bv, "visual")
    check_components(bc, "collision")
    P, T, UV = check_shape(vis, col, info)

    alb, dds = bake_textures()
    data = vlm.encode_shape(vis, col)
    out = STAGE / f"{LM_ID}.cdae"
    out.write_bytes(data)
    back = cdae.decode(data)
    drawn = cdae.drawn_triangles([m for m in back["meshes"] if m.get("type") == 0 and m["verts"][0]])
    print(f"[CDAE] {out} ({len(data)} bytes); decoded meshes={len(back['meshes'])}, materials="
          f"{[m['name'] for m in back['materials']][-1:]}..., drawn+collision tris={len(drawn[2]) if drawn else 0}")
    render_preview(P, T, UV, alb, PLOTS / "three_crosses_preview.png")

    if not args.no_sync:
        n = hide_overlaps()
        print(f"[HIDE] {n} overlapping generic triangles hidden in total")
        sync([out] + dds, P)
    print(f"\nALL THREE CROSSES GATES PASSED in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
