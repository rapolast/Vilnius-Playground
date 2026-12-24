#!/usr/bin/env python3
"""Vilnius Town Hall (Rotuse, Didzioji g. 31) and the Contemporary Art Centre (SMC, Vokieciu g. 2) as new models.

Both replace their photo buildings in chunk 1_-5. Plans, roofs and eaves: the city model (3d.vilnius.lt); columns, windows,
ornament and glass: read by eye off street photos of 2020 and 2024 straightened onto the walls (Mapillary, reference only,
nothing of them is in the models). The halls behind the glass are modelled rooms (vilnius_shop_rooms.py), invented.
Not seen on a photo and guessed: the east side of the Town Hall (as the west one), the courtyard and the yard side of SMC.

    python scripts/build_rotuse_smc.py [--check]
Safe to repeat: the old buildings' triangles are kept in data/lithuania/city/rotuse_smc_source.npz.
Next start of the game shows it. Undo: _backup_before_claude_fixes/round_rotuse_smc/README.txt
"""
import argparse
import hashlib
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(ROOT, "server")]
import vilnius_baroque as vb  # noqa: E402
import vilnius_ground_floor as gf  # noqa: E402
import vilnius_shop_rooms as rooms  # noqa: E402
from vilnius_baroque import FAR, Kit, Mesh, Path, block, lathe, outline, pipe, roof  # noqa: E402

LOD2 = os.path.join(ROOT, "mod", "beamng_earth", "levels", "beamng_earth", "art", "shapes", "vilnius_lod2")
UNCUT = os.path.join(os.path.dirname(ROOT), "data", "lithuania", "lod2_uncut")
SOURCE = os.path.join(os.path.dirname(ROOT), "data", "lithuania", "city", "rotuse_smc_source.npz")
CHUNK = "1_-5"
FULL_M = 160.0                 # drawn in full nearer than about this
PL, ST, CL, ME, FL, GL = gf.M_PLASTER, gf.M_STONE, gf.M_CLAY, gf.M_METAL, gf.M_FLAT, vb.GLASS
ROOM, CLEAR = gf.M_ROOM, gf.M_GLASS
for _m in (ROOM, CLEAR):
    if _m not in vb.MATS:
        vb.MATS.append(_m)


def frame(deg, org):
    """(origin, u along the front, v out of it): right-handed, v points `deg` degrees from east."""
    a = math.radians(deg)
    return org, (math.sin(a), -math.cos(a)), (math.cos(a), math.sin(a))


R_FRAME = frame(64.4, (465.004, -1007.262))
S_FRAME = frame(62.8, (395.0, -1015.0))


# ---------------------------------------------------------------- rooms behind glass
class Behind:
    """What vilnius_shop_rooms.Room asks of a wall: p0 -> p1 its foot, left to right as seen from outside."""

    def __init__(self, m, p0, p1):
        self.o, d = np.asarray(p0, float), np.subtract(p1, p0)
        self.len = float(np.hypot(*d))
        self.t = d / self.len
        self.n = np.array((self.t[1], -self.t[0]))
        self.mesh, self.m = m, self

    def p(self, s, z, d):
        q = self.o + self.t * s + self.n * d
        return (q[0], q[1], z)

    def quad(self, p4, uv4, col, mat, far=False):
        p, m = np.asarray(p4, float), self.mesh
        n = np.cross(p[1] - p[0], p[2] - p[0])
        if np.linalg.norm(n) < 1e-9:
            n = np.cross(p[2] - p[0], p[3] - p[0])
        c = np.asarray(col, float)
        m.P.append(p)
        m.N.append(np.repeat((n / (np.linalg.norm(n) + 1e-12))[None], len(p), 0))
        m.UV.append(np.asarray(uv4, float))
        m.C.append(np.repeat(c[None], len(p), 0) if c.ndim == 1 else c)
        m.M.append(vb.MATS.index(mat))
        m.F.append(int(far))


def room(m, p0, p1, floor, high, deep, seed, back=0.0):
    """An empty Room whose front is `back` behind the line p0 -> p1."""
    w = Behind(m, p0, p1)
    return rooms.Room(w, ROOM, 0.0, w.len, floor, high, deep, -back, np.random.default_rng(seed))


def line(m, p0, p1):
    """A Kit on a straight wall from p0 to p1, left to right as seen from outside."""
    w = Behind(m, p0, p1)
    return Kit(m, Path([p0, p1], np.add(p0, p1) / 2 - w.n)), w.len


def glazing(m, p0, p1, z0, z1, panes, rail=(), col=(.66, .67, .67), foot=.12, bar=.035, see=True, deep=.09):
    """A glass wall with its posts and rails; see: a room is behind it (else dark glass)."""
    k, n = line(m, p0, p1)
    k.wall((0, n, z0, z1), -.03, (1, 1, 1), CLEAR if see else GL, far=not see)
    if see:
        k.wall((0, n, z0, z1), -.03, (1, 1, 1), GL, far=FAR)
    for i in range(panes + 1):
        x = min(max(n * i / panes, bar), n - bar)
        k.box(x - bar, x + bar, z0, z1, -.05, deep - .05, col, ME, top=False, bottom=False)
    for z, h in [(z0, foot), (z1 - .08, .08)] + [(z, .07) for z in rail]:
        k.box(0, n, z, z + h, -.05, deep - .055, col, ME, ends=False)
    return k, n


# ================================================================ the Town Hall
WALL, TRIM, GRANITE = (.83, .81, .775), (.905, .895, .87), (.60, .565, .54)
JOINT, DOOR, SHEET, DARK = (.70, .68, .645), (.27, .15, .10), (.50, .50, .515), (.16, .155, .16)
HW, VF, VB = 17.9, 14.0, -20.2                       # half width; front and back walls
FOOT, EAVE = 112.9, 130.42
STYLO, COLTOP = 115.25, 125.5                        # the portico's floor; the top of its capitals
COLS = (-12.6, -7.95, -3.15, 3.15, 7.95, 12.6)
AX_FRONT, AX_BACK = (-10.0, -5.0, 0.0, 5.0, 10.0), (-9.6, -4.8, 0.0, 4.8, 9.6)
AX_SIDE = (10.35, 5.45, 0.65, -5.85, -10.65, -15.55)
VP = 17.75                                           # v of the columns' axes


def hood(k, s, z, w, h=.42, out=.42):
    """The straight cornice on its frieze over a window."""
    k.cornice(s - w, s + w, [(0, z), (.08, z), (.1, z + .3 * h), (.65 * out, z + .5 * h), (out, z + .6 * h), (out, z + .85 * h), (0, z + h)],
              TRIM, PL, d0=.0, cap=(DARK, ME))


def upper_window(k, s):
    out = k.window(s - .58, s + .58, 121.15, 123.75, 0, "flat", 0, .26, .09, .32, .05, 0, (TRIM, PL), grid=(2, .65), bars=(TRIM, PL))
    k.box(s - .95, s + .95, 124.1, 124.75, 0, .05, TRIM, PL, top=False, bottom=False)
    hood(k, s, 124.75, 1.3)
    k.box(s - 1.08, s + 1.08, 120.86, 121.08, 0, .26, TRIM, PL, far=True)
    for x in (-.78, .78):
        k.box(s + x - .13, s + x + .13, 120.42, 120.86, 0, .17, TRIM, PL)
    return out


def lower_window(k, s):
    out = k.window(s - .66, s + .66, 115.95, 118.45, 0, "flat", 0, .32, .09, .34, .05, .12, (TRIM, PL), grid=(2, .62), bars=(TRIM, PL))
    k.box(s - 1.03, s + 1.03, 114.95, 115.85, 0, .05, TRIM, PL, far=True, bottom=False)
    k.box(s - .62, s + .62, 115.1, 115.66, .05, .08, WALL, PL)
    for i in range(9):                                            # the grille
        x = s - .6 + 1.2 * i / 8
        k.wall((x - .012, x + .012, 116.0, 118.4), -.12, TRIM, FL, far=False)
    for z in (116.4, 117.2, 118.0):
        k.wall((s - .66, s + .66, z - .015, z + .015), -.115, TRIM, FL, far=False)
    hood(k, s, 119.0, 1.42)
    return out


def door(k, s, z0, w, h, transom=.65, see=False):
    """A framed door of dark wood with glazed leaves; see: open to the room behind it."""
    out = k.window(s - w, s + w, z0, z0 + h, 0, "flat", 0, .3, .09, .34, .05, 0, (TRIM, PL), back=((1, 1, 1), CLEAR) if see else (DOOR, FL), grid=None)
    out = [(a, z0 - .3, c) for a, _b, c in out]
    d = -.3
    zt = z0 + h - transom
    if see:
        k.wall((s - w, s + w, z0, z0 + h), -.02, DOOR, FL, far=FAR)
    k.box(s - w, s + w, zt - .06, zt + .06, d, d + .1, DOOR, FL)
    for x in (-w + .06, 0, w - .06):
        k.box(s + x - .06, s + x + .06, z0, z0 + h, d, d + .09, DOOR, FL, top=False, bottom=False)
    k.box(s - w, s + w, z0, z0 + .55, d, d + .07, DOOR, FL)
    for x in (-w / 2, w / 2):
        if not see:
            for i in range(3):
                z = z0 + .7 + i * (zt - z0 - .8) / 3
                k.wall((s + x - w * .3, s + x + w * .3, z, z + (zt - z0 - .8) / 3 - .1), d + .01 - .04 + .06, (1, 1, 1), GL, far=False)
            k.wall((s + x - w * .38, s + x + w * .38, zt + .12, z0 + h - .08), d + .03, (1, 1, 1), GL, far=False)
        else:
            for i in range(1, 3):
                z = z0 + .55 + i * (zt - z0 - .55) / 3
                k.box(s + x - w / 2, s + x + w / 2, z - .025, z + .025, d + .02, d + .06, DOOR, FL)
    hood(k, s, z0 + h + .55, w + .72)
    return out


def ashlar(k, s0, s1, z0, z1, holes, hidden=()):
    """The joints of the wall's big stone slabs."""
    zs = np.arange(z0, z1 - .3, .93)
    for r, z in enumerate(zs):
        if r:
            k.wall((s0, s1, z - .011, z + .011), .006, JOINT, PL,
                   [h for h in holes if h[0][1] < z - .011 and max(p[2] for p in h) > z + .011], False)
        x = s0 + 1.1 + (1.25 if r % 2 else 0)
        while x < s1 - .4:
            if not any(h[0][0] - .05 < x < h[-1][0] + .05 and h[0][1] < z + .93 and max(p[2] for p in h) > z for h in holes):
                k.wall((x - .006, x + .006, z, min(z + .93, z1)), .006, JOINT, PL, far=False)
            x += 2.5


def eaves(k, s0, s1, ends=False, step=1.5):
    """Bed moulding, the row of blocks, corona and gutter edge."""
    k.cornice(s0, s1, [(0, 128.45), (.1, 128.5), (.16, 128.75), (.2, 129.0), (.2, 129.3)], TRIM, PL)
    k.cornice(s0, s1, [(.2, 129.3), (.92, 129.3), (.92, 129.75), (.97, 129.8), (.99, 130.1), (1.08, 130.3), (1.08, EAVE), (0, EAVE + .05)], TRIM, PL,
              cap=(DARK, ME))
    n = max(1, int(round((s1 - s0) / step)))
    for i in range(n):
        x = s0 + (i + .5) * (s1 - s0) / n
        k.box(x - .3, x + .3, 129.02, 129.3, .2, .84, TRIM, PL, top=False)


def hall_body(m):
    p = Path([(HW, VB), (HW, VF), (-HW, VF), (-HW, VB)], (0, -3), True)
    k = Kit(m, p)
    D, W = VF - VB, 2 * HW
    east, north, west, south = 0, D, D + W, 2 * D + W
    k.wall((0, p.L, FOOT, 114.85), .09, GRANITE, ST)
    k.sides(0, p.L, [(.09, 114.85), (0, 114.95)], GRANITE, ST, False)
    holes = []
    for v in AX_SIDE:
        for s in (east + (v - VB), west + (VF - v)):
            holes += [upper_window(k, s), lower_window(k, s)]
    for u in AX_BACK:
        s = south + (u + HW)
        holes.append(upper_window(k, s))
        holes.append(lower_window(k, s) if abs(u) > 9 else door(k, s, 115.75, .72, 2.95))
    for u in AX_FRONT:
        s = north + (HW - u)
        holes.append(upper_window(k, s))
        holes.append(door(k, s, STYLO, .85, 3.05, see=True))
    k.wall((0, p.L, 114.6, 128.5), 0, WALL, PL, holes)
    k.wall((0, p.L, 114.6, 128.5), -.35, (.62, .60, .57), PL, far=FAR)      # (no sky through the gaps the far model leaves)
    for a, b in ((0, D), (D, D + W), (D + W, 2 * D + W), (2 * D + W, p.L)):
        ashlar(k, a, b, 114.95, 126.95, holes)
    k.cornice(0, p.L, [(0, 126.95), (.07, 127.0), (.07, 127.15), (.13, 127.2), (.13, 127.28), (0, 127.33)], TRIM, PL)
    k.wall((0, p.L, 127.33, 128.45), .02, WALL, PL)
    # the eaves run round, but not through the portico's roof
    a, b = north + (HW - 13.4), north + (HW + 13.4)
    eaves(k, b, p.L)
    eaves(k, 0, a)
    for u in (-12.6, 12.6):                                       # the pilasters answering the end columns
        s = north + (HW - u)
        k.pilaster(s - .6, s + .6, STYLO, COLTOP, .22, WALL, PL, base=.35)
        k.box(s - .72, s + .72, COLTOP - .55, COLTOP, 0, .32, TRIM, PL)
    s = north + (HW + 15.7)                                       # the plaques by the west corner
    for z, h in ((117.6, .55), (117.0, .42), (116.35, .5)):
        k.box(s - .75, s + .75, z, z + h, 0, .05, DARK, ME, far=True)
    for s in (east + 11.6, east + 23.2, west + 11.0, west + 22.6, south + 5.9, south + 2 * HW - 5.9):
        q = [k.pt(s, z, d)[0] for z, d in ((129.9, 1.12), (129.3, 1.0), (127.9, .12), (115.2, .12))]
        pipe(m, q, .06, TRIM, ME)
    # the hall behind the five doors
    h = room(m, (12.2, VF), (-12.2, VF), STYLO, 4.6, 8.5, 5, .36)
    hall(h)


def hall(r):
    """A foyer: white walls, stone floor, pillars, a red carpet up a wide stair, chandeliers, portraits, a cloakroom counter."""
    W, D, H = r.W, r.D, r.H
    red, gold = np.array((.62, .10, .12)), np.array((.86, .68, .34))
    r.shell("w_white", "f_check", "c_white", col=np.array((1, .97, .91)))
    for u in (W * .5 - 4.2, W * .5 + 4.2):
        for v in (2.6, 5.6):
            r.lathe(u, v, [(0, .42), (.25, .40), (.3, .30), (3.6, .26), (3.65, .36), (3.9, .42)], col=np.array((.95, .93, .88)), n=7)
            r.box(u - .45, u + .45, v - .45, v + .45, 3.9, H, "plain", np.array((.95, .93, .88)), ends=True)
    r.quad([(W / 2 - 1.1, 0, .012), (W / 2 + 1.1, 0, .012), (W / 2 + 1.1, D - 3.2, .012), (W / 2 - 1.1, D - 3.2, .012)], "plain", red)
    for i in range(8):                                            # the stair at the back
        v, z = D - 3.2 + i * .36, i * .16
        r.quad([(W / 2 - 2, v, z), (W / 2 + 2, v, z), (W / 2 + 2, v, z + .16), (W / 2 - 2, v, z + .16)], "plain", np.array((.86, .84, .8)))
        r.quad([(W / 2 - 2, v, z + .16), (W / 2 + 2, v, z + .16), (W / 2 + 2, v + .36, z + .16), (W / 2 - 2, v + .36, z + .16)], "plain", np.array((.9, .88, .84)))
        r.quad([(W / 2 - 1.1, v - .01, z), (W / 2 + 1.1, v - .01, z), (W / 2 + 1.1, v - .01, z + .165), (W / 2 - 1.1, v - .01, z + .165)], "plain", red * .85)
        r.quad([(W / 2 - 1.1, v, z + .17), (W / 2 + 1.1, v, z + .17), (W / 2 + 1.1, v + .36, z + .17), (W / 2 - 1.1, v + .36, z + .17)], "plain", red)
        for x in (W / 2 - 2, W / 2 + 2):
            r.box(x - .05, x + .05, v + .1, v + .2, z + .16, z + 1.1, "plain", gold, ends=False)
    r.picture("back", W / 2 - 1.1, 2.0, 2.2, 1.9, "p_1")
    for x, c in ((W / 2 - 6.5, "p_4"), (W / 2 + 5.2, "p_4"), (W / 2 - 9.6, "p_2"), (W / 2 + 8.4, "p_3")):
        r.picture("back", x, 1.5, 1.3, 1.7, c)
    for u in (W * .5, W * .16, W * .84):                          # chandeliers
        r.box(u - .015, u + .015, 3.0, 3.0, 3.3, H, "plain", gold, ends=False)
        for a in range(8):
            x, y = .62 * math.cos(a * math.pi / 4), .62 * math.sin(a * math.pi / 4)
            r.lathe(u + x, 3.0 + y, [(3.2, .03), (3.28, .08), (3.42, .02)], "lamp", n=3, lit=True)
        r.lathe(u, 3.0, [(3.0, .03), (3.12, .5), (3.2, .64), (3.24, .1), (3.7, .05)], col=gold, n=8)
    r.counter(1.0, 4.6, 4.6, "wood_dark", "wood_light", 1.05)
    r.rail(1.0, 4.6, 7.4)
    r.sofa(W - 4.4, W - 2.2, 4.9, np.array((.42, .10, .14)))
    r.round_table(W - 3.3, 4.2, .42, .5)
    r.plant(W - 1.2, 1.0, 1.9)
    r.plant(1.0, 1.0, 1.9)


def column(m, c, z0, z1):
    """Roman Doric, a base of a slab and a round, a swelling shaft, a leafy neck, a square slab on top."""
    block(m, c, (.80, .80), z0, z0 + .2, TRIM, PL, True)
    lathe(m, c, [(.78, z0 + .2), (.80, z0 + .3), (.76, z0 + .4), (.70, z0 + .46), (.655, z0 + .56)], 20, TRIM, PL, False)
    h = z1 - z0 - 1.35
    shaft = [(.655 - .115 * max(0, (t - .3) / .7) ** 1.5, z0 + .56 + t * h) for t in np.linspace(0, 1, 7)]
    lathe(m, c, shaft, 20, TRIM, PL, False)
    lathe(m, c, [(.70, z0 + .2), (.655, z0 + .56), (.54, z1 - .8), (.72, z1 - .22)], 10, TRIM, PL, FAR)
    zc = z1 - .79
    lathe(m, c, [(.54, zc), (.59, zc + .03), (.59, zc + .09), (.545, zc + .12), (.555, zc + .34), (.60, zc + .37), (.64, zc + .42), (.72, zc + .53), (.74, zc + .58)],
          20, TRIM, PL, False)
    for i in range(12):                                           # the leaves on the neck
        a = i * math.pi / 6
        e, g = np.array((math.cos(a), math.sin(a))), np.array((-math.sin(a), math.cos(a)))
        b = np.asarray(c, float) + e * .56
        m.face([[*(b - g * .09), zc + .14], [*(b + g * .09), zc + .14], [*(b + g * .09 + e * .03), zc + .29], [*(b + e * .07), zc + .35], [*(b - g * .09 + e * .03), zc + .29]],
               [*e, .1], TRIM, PL, False)
    block(m, c, (.80, .80), z1 - .21, z1, TRIM, PL, True, bottom=True)


def portico(m):
    X, V1 = 13.25, VP + .62                                      # the beam's outer faces
    arch, fr, bed, cor = 126.35, 128.05, 128.5, 129.25
    # the podium, its steps between two blocks
    k, n = line(m, (13.9, VF), (13.9, 18.9))
    k.wall((0, n, FOOT, STYLO), 0, GRANITE, ST)
    k, n = line(m, (-13.9, 18.9), (-13.9, VF))
    k.wall((0, n, FOOT, STYLO), 0, GRANITE, ST)
    m.face([(-13.9, VF, STYLO), (13.9, VF, STYLO), (13.9, 18.9, STYLO), (-13.9, 18.9, STYLO)], [0, 0, 1], (.62, .60, .58), ST, True)
    k, n = line(m, (11.85, 18.9), (-11.85, 18.9))
    N = 9
    for i in range(N + 2):
        z, d = STYLO - .15 * i, .36 * i
        k.sides(0, n, [(d + .36, z - .15 - (1.2 if i > N else 0)), (d + .36, z - .15)], (.66, .64, .62), ST, True)
        k.sides(0, n, [(d + .36, z - .15), (d, z - .15)], (.60, .585, .57), ST, True)
        k.sides(0, n, [(d, z - .15), (d, z)], (.52, .505, .49), ST, True)
    for a, b in ((13.9, 11.85), (-11.85, -13.9)):
        block(m, ((a + b) / 2, 20.65), (1.025, 1.78), FOOT, STYLO + .02, GRANITE, ST, True)
        block(m, ((a + b) / 2, 20.65), (1.09, 1.84), STYLO + .02, STYLO + .16, (.64, .605, .58), ST, True, bottom=True)
    for x in COLS:
        column(m, (x, VP), STYLO, COLTOP)
    # the beam on three sides, triglyphs, blocks
    p = Path([(X, VF), (X, V1), (-X, V1), (-X, VF)], (0, VF))
    k = Kit(m, p)
    k.wall((0, p.L, COLTOP, arch), 0, TRIM, PL)
    k.cornice(0, p.L, [(0, arch - .02), (.07, arch), (.07, arch + .1), (0, arch + .12)], TRIM, PL)
    k.wall((0, p.L, arch + .1, bed), 0, WALL, PL)
    side, front = V1 - VF, 2 * X
    spots = [side + front / 2 + i * front / 2 / 9.35 for i in range(-9, 10)] + [side * .22, side * .62, p.L - side * .22, p.L - side * .62]
    for s in spots:
        for x in (-.24, 0, .24):
            k.box(s + x - .075, s + x + .075, arch + .18, fr - .06, 0, .055, TRIM, PL)
        k.box(s - .36, s + .36, fr - .06, fr + .04, 0, .07, TRIM, PL)
        for x in (-.24, -.08, .08, .24):                          # the drops under the band
            k.box(s + x - .035, s + x + .035, arch - .11, arch - .03, 0, .05, TRIM, PL)
        k.box(s - .3, s + .3, 128.78, 129.0, .2, .86, TRIM, PL, top=False)
    k.cornice(0, p.L, [(0, 128.2), (.1, 128.25), (.2, bed + .02), (.2, 129.0)], TRIM, PL)
    k.cornice(0, p.L, [(.2, 129.0), (.94, 129.0), (.94, cor - .02), (1.02, cor), (.2, cor + .12)], TRIM, PL)
    # inside: the beam's back, the ceiling with its sunk fields
    q = Path([(-X + 1.2, VF), (-X + 1.2, VP - .6), (X - 1.2, VP - .6), (X - 1.2, VF)], (0, VP + 9))
    Kit(m, q).wall((0, q.L, COLTOP, 126.45), 0, TRIM, PL)
    under = [(-X, VF, V1), (X - 1.2, VF, V1)]
    for a, lo, hi in under:
        m.face([(a, lo, COLTOP), (a + 1.2, lo, COLTOP), (a + 1.2, hi, COLTOP), (a, hi, COLTOP)], [0, 0, -1], TRIM, PL, True)
    m.face([(-X, VP - .6, COLTOP), (X, VP - .6, COLTOP), (X, V1, COLTOP), (-X, V1, COLTOP)], [0, 0, -1], TRIM, PL, True)
    m.face([(-X, VF, 126.45), (X, VF, 126.45), (X, VP - .6, 126.45), (-X, VP - .6, 126.45)], [0, 0, -1], (.80, .775, .74), PL, True)
    # the gable
    top, xe, ve = 134.45, X + 1.02, V1 + 1.02
    z = lambda x: top - (top - (cor + .62)) * abs(x) / xe                                         # noqa: E731
    k, n = line(m, (X, V1), (-X, V1))
    c = X
    k.fill([(.0, cor, z(X) - .5), (c, cor, top - .5), (2 * X, cor, z(X) - .5)], -.02, WALL, PL)
    for sg in (-1, 1):                                            # the raking cornice: a sloped beam with blocks beneath
        e = lambda x, v, dz: (sg * x, v, z(x) + dz)                                            # noqa: E731
        for v0, a0, v1, a1, far in ((V1, -.95, V1 + .2, -.8, True), (V1 + .2, -.8, V1 + .2, -.55, True), (V1 + .2, -.55, V1 + .94, -.55, True),
                                    (V1 + .94, -.55, V1 + .94, -.2, True), (V1 + .94, -.2, ve, 0, True)):
            m.face([e(0, v0, a0), e(xe, v0, a0), e(xe, v1, a1), e(0, v1, a1)], [0, a1 - a0, -(v1 - v0)] if a1 > a0 else [0, 0, -1], TRIM, PL, far)
        for i in range(9):
            x = .75 + i * 1.47
            f = [e(x, V1 + .2, -.78), e(x + .6, V1 + .2, -.78), e(x + .6, V1 + .86, -.78), e(x, V1 + .86, -.78)]
            g = [(a, b, d + .23) for a, b, d in f]
            m.face(f, [0, 0, -1], TRIM, PL, False)
            m.face([f[2], f[3], g[3], g[2]], [0, 1, 0], TRIM, PL, False)
            m.face([f[0], f[3], g[3], g[0]], [-sg, 0, 0], TRIM, PL, False)
            m.face([f[1], f[2], g[2], g[1]], [sg, 0, 0], TRIM, PL, False)
        # eaves along the portico's sides, then the roof back into the main one
        s = [(sg * xe, VF - 1, z(xe)), (sg * xe, ve, z(xe)), (sg * xe, ve, z(xe) - .5), (sg * xe, VF - 1, z(xe) - .5)]
        m.face(s, [sg, 0, 0], TRIM, PL, True)
        m.face([(sg * xe, VF - 1, z(xe) - .5), (sg * xe, ve, z(xe) - .5), (sg * X, ve, cor), (sg * X, VF - 1, cor)], [sg * .4, 0, -1], TRIM, PL, True)
        vr = ridge_meets(top)
        roof(m, [(0, ve, top + .04), (sg * xe, ve, z(xe) + .04), (sg * xe, VF - .6, z(xe) + .04), (0, vr, top + .04)], SHEET, ME)
    arms(k, n / 2)
    # flags: the state's on the ridge, the city's two at the door
    lathe(m, (0, 16.4), [(.05, top - .3), (.035, top + 5.2), (0, top + 5.3)], 6, (.82, .82, .82), ME, True)
    for i, col in enumerate(((.93, .72, .12), (.05, .42, .26), (.74, .12, .16))):
        flag(m, (0, 16.4), (-.93, .37), top + 5.0 - i * .42, .42, 2.1, col)
    for x in (-1.75, 1.75):
        a, b = np.array((x, VF, 118.7)), np.array((x * 1.12, VF + 1.5, 120.2))
        pipe(m, [a, b], .025, DARK, ME)
        for y in (1, -1):
            m.face([a + (b - a) * .35, b, b - (0, .1, 1.15), a + (b - a) * .35 - (0, -.1, 1.0)], [y, 0, 0], (.58, .07, .12), PL, False)


def ridge_meets(z):
    """v where the main roof's front slope reaches the height z."""
    return VF + 1.08 - (z - EAVE) / (137.6 - EAVE) * (VF + 1.08 + 3.6)


def flag(m, c, d, z, h, w, col):
    d, n = np.array(d) / np.hypot(*d), 8
    g = np.array((-d[1], d[0]))
    q = [np.array(c) + d * w * i / n + g * .11 * math.sin(i * 1.25) * i / n for i in range(n + 1)]
    sag = [.05 * i * i / n for i in range(n + 1)]
    for i in range(n):
        for y in (1, -1):
            m.face([[*q[i], z - h - sag[i]], [*q[i + 1], z - h - sag[i + 1]], [*q[i + 1], z - sag[i + 1]], [*q[i], z - sag[i]]], [*(g * y), 0], col, PL, True)


def arms(k, s):
    """The coat of arms in the gable: a shield and a rider on it, in stone."""
    z = 130.45
    sh = [(s + x * 1.0, z + lo, z + 2.05) for x, lo in ((-.82, .75), (-.78, .55), (-.6, .3), (-.3, .1), (0, 0), (.3, .1), (.6, .3), (.78, .55), (.82, .75))]
    inn = [(s + (a - s) * .84, lo + .13, hi - .13) for a, lo, hi in sh]
    k.fill(inn, .10, (.72, .69, .65), ST)
    k.between(sh, .17, inn, .10, TRIM, PL, False, True)
    k.between(sh, 0, sh, .17, TRIM, PL, True, False)
    col = (.84, .82, .78)
    for x, zz, a, b in ((0, .95, .42, .2), (-.36, 1.2, .14, .24), (-.47, 1.42, .17, .1), (.04, 1.32, .16, .24), (.06, 1.62, .1, .11), (.2, 1.18, .13, .16)):
        k.boss(s + x, z + zz, a, b, .1, .13, col, ST, n=8, rings=2)
    for x0, x1, z0, z1 in ((-.36, -.28, .42, .85), (-.16, -.08, .36, .85), (.2, .28, .36, .85), (.36, .44, .45, .85), (.2, .26, 1.5, 1.86), (.42, .5, .9, 1.25)):
        k.box(s + x0, s + x1, z + z0, z + z1, .1, .17, col, ST)


def hall_roof(m):
    x, a, b, e = HW + 1.08, VF + 1.08, VB - 1.08, EAVE + .04
    top = (0.0, -3.6, 137.6)
    c = [(x, b, e), (x, a, e), (-x, a, e), (-x, b, e)]
    for i in range(4):
        roof(m, [c[i], c[(i + 1) % 4], top], SHEET, ME)
    lathe(m, top[:2], [(.16, 137.4), (.16, 137.7), (0, 138.3)], 6, SHEET, ME, False)
    # the low storey over the back front
    p = Path([(8.6, -18.6), (8.6, -9.0), (-8.6, -9.0), (-8.6, -18.6)], (0, -14), True)
    k = Kit(m, p)
    s0 = p.S[3]
    holes = [k.window(s0 + 8.6 + u - .62, s0 + 8.6 + u + .62, 131.65, 132.5, 0, "flat", 0, .1, .04, .25, .03, .1, (TRIM, PL), grid=(2, .9)) for u in (-5, 0, 5)]
    k.wall((0, p.L, 130.0, 133.2), 0, WALL, PL, holes)
    k.cornice(0, p.L, [(0, 132.95), (.12, 133.0), (.5, 133.15), (.55, 133.3), (0, 133.36)], TRIM, PL, cap=(DARK, ME))
    c = [(9.15, -19.15), (9.15, -8.45), (-9.15, -8.45), (-9.15, -19.15)]
    r = [(3.8, -13.8), (3.8, -13.8), (-3.8, -13.8), (-3.8, -13.8)]
    for i in range(4):
        j = (i + 1) % 4
        roof(m, [(*c[i], 133.33), (*c[j], 133.33), (*r[j], 134.75), (*r[i], 134.75)], SHEET, ME)
    for u, v in ((-5.5, 1.5), (6.0, -1.0)):                       # two chimneys
        block(m, (u, v), (.5, .8), 134.0, 137.4, WALL, PL, True)
        block(m, (u, v), (.6, .9), 137.4, 137.55, DARK, ME, True, bottom=True)


# ================================================================ the Contemporary Art Centre
CONC, SEAM, GREY, ALU, POST = (.90, .90, .885), (.74, .74, .73), (.50, .49, .475), (.70, .71, .71), (.60, .595, .58)
BITUMEN, SOFFIT = (.40, .40, .41), (.80, .79, .77)
SOF = 117.7                    # the underside of the hanging blocks


def hanging(m, pts, z0, z1, col=CONC, seams=1.24, holes=(), walls=None, soffit=True, top=None, rough=False):
    """A block of concrete slabs. pts: its plan, counter-clockwise from above. holes: {side: [shapes]}, walls: the sides drawn."""
    c = np.mean(pts, 0)
    p = Path(pts, c, True)
    k = Kit(m, p)
    holes = dict(holes)
    for i in range(len(pts)):
        if walls is not None and i not in walls:
            continue
        a, b = p.S[i], p.S[i + 1]
        h = [[(a + s, lo, hi) for s, lo, hi in q] for q in holes.get(i, [])]
        k.wall((a, b, z0, z1), 0, col, PL, h)
        if h:
            k.wall((a, b, z0, z1), -.3, SEAM, PL, far=FAR)
        k.sides(a, b, [(0, z1 - .02), (.06, z1), (.06, z1 + .1), (-.35, z1 + .1)], ALU, ME, True)
        if seams and not rough:
            n = max(1, int(round((b - a) / seams)))
            for j in range(1, n):
                x = a + (b - a) * j / n
                if not any(q[0][0] - .1 < x < q[-1][0] + .1 for q in h):
                    k.wall((x - .014, x + .014, z0, z1 - .03), .008, SEAM, PL, far=False)
    if soffit:
        tris(m, pts, z0, -1, SOFFIT, PL)
    if top is not None:
        tris(m, pts, top, 1, BITUMEN, FL)
    return k, p


def tris(m, pts, z, up, col, mat):
    """A level polygon, cut into ears."""
    q = [tuple(map(float, x)) for x in pts]
    area = lambda a, b, c: (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])                # noqa: E731
    while len(q) > 2:
        for i in range(len(q)):
            a, b, c = q[i - 1], q[i], q[(i + 1) % len(q)]
            if area(a, b, c) > 1e-6 and not any(area(a, b, x) >= -1e-9 and area(b, c, x) >= -1e-9 and area(c, a, x) >= -1e-9
                                                for x in q if x not in (a, b, c)):
                m.face([(*a, z), (*b, z), (*c, z)], [0, 0, up], col, mat, True)
                q.pop(i)
                break
            if abs(area(a, b, c)) <= 1e-6:
                q.pop(i)
                break
        else:
            raise ValueError("not a simple outline")


def fins(m, p0, p1, z0, z1, zs, zt, n, out=.42, w=.06, col=(.80, .795, .78), panel=GREY):
    """A band of windows between upright concrete blades: grey panels below zs and above zt."""
    k, L = line(m, p0, p1)
    k.wall((0, L, z0, zs), -.12, panel, PL)
    k.wall((0, L, zt, z1), -.12, panel, PL)
    k.wall((0, L, zs, zt), -.2, (1, 1, 1), GL)
    k.sides(0, L, [(-.12, zs), (-.2, zs)], ALU, ME, False)
    k.box(0, L, zs + .42, zs + .48, -.2, -.14, ALU, ME)
    for i in range(n + 1):
        x = min(max(L * i / n, w), L - w)
        k.box(x - w, x + w, z0, z1, -.2, out - .12, col, PL, far=True)
        if i < n:
            for d in (.09, L / n - .09):
                k.box(x + d - .03, x + d + .03, zs, zt, -.2, -.13, ALU, ME, top=False, bottom=False)


def slit(k, a, s, z0, zs, zt, z1, w=.42, blind=False):
    """An upright strip in the slabs: window with grey panels under and over it. Returns its hole (from the side's start a)."""
    x0, x1 = a + s - w, a + s + w
    k.wall((x0, x1, zs, zt), -.22, (.70, .64, .52) if blind else (1, 1, 1), PL if blind else GL)
    for lo, hi in ((z0, zs), (zt, z1)):
        if hi > lo:
            k.wall((x0, x1, lo, hi), -.1, GREY, PL)
    for lo, hi in ((zs, zs + .05), (zs + .75, zs + .8), ((zs + zt) / 2, (zs + zt) / 2 + .05), (zt - .05, zt)):
        k.box(x0, x1, lo, hi, -.22, -.13, ALU, ME)
    for x in (x0, x1 - .05):
        k.box(x, x + .05, zs, zt, -.22, -.13, ALU, ME)
    for x, right in ((x0, 1), (x1, -1)):
        q = [k.pt(x, z, d)[0] for z, d in ((z0, 0), (z0, -.22), (z1, -.22), (z1, 0))]
        t = np.subtract(k.pt(x1, z0, 0)[0], k.pt(x0, z0, 0)[0]) * right
        m = k.m
        m.face(q, t, CONC, PL, False)
    return [(s - w, z0, z1), (s + w, z0, z1)]


def pillar(m, c, z1, r=.38):
    lathe(m, c, [(r, 113.2), (r, z1)], 14, POST, PL, False)
    lathe(m, c, [(r, 113.2), (r, z1)], 7, POST, PL, FAR)


def saw(m, u0, u1, v, zb=125.0, zt=126.6, w=1.12):
    """One glass tent of the gallery's roof."""
    for sg in (-1, 1):
        k = lambda u, t: (u, v + sg * (w - (w - .12) * t), zb + .25 + (zt - zb - .25) * t)                  # noqa: E731
        m.face([k(u0, 0), k(u1, 0), k(u1, 1), k(u0, 1)], [0, sg, .65], (1, 1, 1), GL, True)
        m.face([(u0, v + sg * w, zb - .15), (u1, v + sg * w, zb - .15), (u1, v + sg * w, zb + .25), (u0, v + sg * w, zb + .25)], [0, sg, 0], ALU, ME, True)
        n = max(1, int(round((u1 - u0) / 1.1)))
        for i in range(n + 1):
            u = u0 + (u1 - u0) * i / n
            a, b = np.array(k(u, 0)), np.array(k(u, 1))
            o, x = np.array((0, sg * .035, .02)), np.array((.03, 0, 0))
            m.face([a - x + o, a + x + o, b + x + o, b - x + o], [0, sg, .65], (.80, .81, .81), ME, False)
    for u, sg in ((u0, -1), (u1, 1)):
        m.face([(u, v - w, zb - .15), (u, v + w, zb - .15), (u, v + w, zb + .25), (u, v + .12, zt), (u, v - .12, zt), (u, v - w, zb + .25)], [sg, 0, 0], ALU, ME, True)
    m.face([(u0, v - .14, zt), (u1, v - .14, zt), (u1, v + .14, zt), (u0, v + .14, zt)], [0, 0, 1], ALU, ME, True)


LETTERS = {
    "Š": (17, [
        [3, 28, 3, 1], [11, 28, 3, 1], [4, 27, 3, 1], [10, 27, 3, 1], [5, 26, 7, 1], [6, 25, 5, 1], [5, 20, 8, 4], [3, 12, 2, 11], [13,
        19, 3, 4], [2, 13, 1, 9], [1, 13, 1, 8], [0, 15, 1, 5], [5, 18, 1, 2], [12, 19, 1, 1], [15, 18, 1, 1], [5, 11, 1, 6], [6, 11, 1,
        5], [7, 11, 5, 4], [12, 3, 3, 11], [15, 4, 1, 9], [16, 5, 1, 7], [9, 10, 3, 1], [11, 9, 1, 1], [0, 4, 2, 4], [2, 3, 2, 4], [11, 2,
        1, 5], [4, 2, 7, 4], [1, 3, 1, 1], [12, 2, 1, 1]]),
    "I": (5, [[0,2,5,22]]),
    "U": (19, [
        [0, 7, 5, 17], [13, 9, 6, 15], [5, 2, 1, 7], [13, 6, 5, 3], [12, 2, 1, 6], [1, 5, 4, 2], [6, 2, 1, 5], [11, 2, 1, 5], [7, 2, 4,
        4], [13, 5, 4, 1], [2, 4, 3, 1], [13, 4, 3, 1], [3, 3, 2, 1], [13, 3, 2, 1]]),
    "O": (22, [
        [7, 20, 7, 4], [4, 18, 3, 5], [14, 18, 3, 5], [3, 4, 1, 18], [17, 4, 1, 18], [2, 5, 1, 16], [18, 5, 1, 16], [1, 6, 1, 14], [7, 19,
        1, 1], [13, 19, 1, 1], [19, 6, 1, 14], [20, 7, 1, 12], [0, 8, 1, 10], [4, 15, 2, 3], [15, 17, 2, 1], [16, 3, 1, 14], [21, 9, 1,
        8], [4, 3, 1, 12], [5, 3, 1, 8], [15, 3, 1, 6], [6, 3, 1, 5], [14, 2, 1, 6], [7, 2, 1, 5], [13, 2, 1, 5], [8, 2, 5, 4]]),
    "L": (15, [[0,2,5,22],[5,2,10,4]]),
    "A": (23, [
        [8, 18, 7, 6], [15, 6, 1, 17], [7, 6, 1, 16], [16, 5, 1, 15], [6, 4, 1, 15], [8, 16, 3, 2], [12, 16, 3, 2], [5, 2, 1, 15], [17, 2,
        1, 15], [8, 13, 2, 3], [13, 13, 2, 3], [4, 2, 1, 12], [18, 2, 1, 12], [8, 6, 1, 7], [14, 6, 1, 7], [19, 2, 1, 10], [3, 2, 1, 9],
        [9, 6, 5, 4], [20, 2, 1, 7], [2, 2, 1, 6], [1, 2, 1, 4], [21, 2, 1, 4], [22, 2, 1, 2], [0, 2, 1, 1]]),
    "K": (21, [
        [0, 2, 5, 22], [13, 23, 7, 1], [12, 22, 7, 1], [11, 21, 7, 1], [10, 20, 7, 1], [9, 19, 7, 1], [8, 18, 7, 1], [7, 17, 7, 1], [5,
        16, 7, 1], [5, 15, 6, 1], [5, 10, 5, 5], [10, 6, 1, 7], [11, 5, 1, 7], [12, 4, 1, 7], [7, 9, 3, 1], [13, 3, 1, 7], [8, 8, 2, 1],
        [14, 2, 1, 7], [9, 7, 1, 1], [15, 2, 1, 6], [16, 2, 1, 5], [17, 2, 1, 4], [18, 2, 1, 3], [19, 2, 1, 2], [20, 2, 1, 1]]),
    "N": (19, [[0,16,6,8],[14,2,5,22],[6,14,1,9],[7,13,1,8],[8,11,1,8],[9,9,1,8],[0,2,5,14],[10,7,1,9],[11,5,1,9],[12,3,1,9],[13,2,1,8]]),
    "M": (24, [
        [0, 17, 7, 7], [17, 17, 7, 7], [7, 12, 1, 11], [16, 13, 1, 10], [15, 10, 1, 11], [8, 10, 1, 10], [9, 8, 1, 10], [14, 8, 1, 10],
        [0, 2, 5, 15], [6, 15, 1, 2], [17, 15, 1, 2], [19, 2, 5, 15], [13, 6, 1, 10], [10, 6, 1, 9], [11, 6, 2, 7]]),
    "E": (15, [[0,20,15,4],[0,2,5,18],[5,11,9,4],[5,2,10,4]]),
    "C": (18, [
        [7, 20, 8, 4], [5, 17, 2, 6], [15, 19, 3, 4], [3, 4, 2, 18], [2, 5, 1, 16], [1, 6, 1, 14], [7, 19, 2, 1], [17, 18, 1, 1], [0, 8,
        1, 10], [5, 15, 1, 2], [5, 3, 1, 8], [6, 3, 1, 6], [17, 3, 1, 5], [7, 2, 2, 5], [15, 3, 2, 4], [9, 2, 6, 4]]),
    "T": (20, [[0,20,20,4],[7,2,6,18]]),
    "R": (19, [
        [0, 20, 12, 4], [12, 13, 3, 10], [15, 14, 1, 8], [0, 2, 5, 18], [10, 19, 2, 1], [16, 16, 1, 4], [11, 6, 1, 13], [10, 8, 1, 7], [5,
        10, 5, 4], [12, 4, 2, 9], [14, 2, 1, 9], [9, 9, 1, 1], [15, 2, 1, 8], [16, 2, 1, 6], [17, 2, 1, 4], [13, 2, 1, 2], [18, 2, 1, 2]]),
    "S": (17, [
        [5, 20, 8, 4], [3, 12, 2, 11], [13, 19, 3, 4], [2, 13, 1, 9], [1, 13, 1, 8], [0, 15, 1, 5], [5, 18, 1, 2], [12, 19, 1, 1], [15,
        18, 1, 1], [5, 11, 1, 6], [6, 11, 1, 5], [7, 11, 5, 4], [12, 3, 3, 11], [15, 4, 1, 9], [16, 5, 1, 7], [9, 10, 3, 1], [11, 9, 1,
        1], [0, 4, 2, 4], [2, 3, 2, 4], [11, 2, 1, 5], [4, 2, 7, 4], [1, 3, 1, 1], [12, 2, 1, 1]]),
}


def sign(k, s, z, h, text):
    """Upright letters on the wall, h m tall, from s to the right."""
    e = h / 22
    for c in text:
        if c == " ":
            s += 11 * e
            continue
        w, r = LETTERS[c]
        for x, y, a, b in r:
            k.wall((s + x * e, s + (x + a) * e, z + (y - 2) * e, z + (y - 2 + b) * e), .05, (.13, .13, .14), FL, far=False)
        s += (w + 4.5) * e
    return s


def art_gallery(r, busy=0):
    """White walls with big pictures, partitions across the room, sculptures; busy: also a desk with books."""
    r.shell("w_white", ("f_stone", "f_oak", "f_terrazzo")[busy % 3], "c_white")
    P = ("p_1", "p_2", "p_3", "p_4", "b_travel", "screen")
    u = .8
    while u < r.W - 1.5:
        w = float(r.rng.uniform(1.2, 2.6))
        if u + w < r.W - .4:
            r.picture("back", u, .55, w, float(r.rng.uniform(1.2, 1.9)), r.pick(P[:4]))
        u += w + float(r.rng.uniform(.5, 1.2))
    for u in np.arange(2.2, r.W - 1.5, 4.4):                      # partitions seen face on
        v = float(r.rng.uniform(2.0, r.D - 1.8))
        r.box(u - 1.1, u + 1.1, v, v + .15, 0, 2.25, "plain", np.ones(3) * float(r.rng.uniform(.85, 1)))
        r.quad([(u - .75, v - .02, .65), (u + .75, v - .02, .65), (u + .75, v - .02, 1.85), (u - .75, v - .02, 1.85)], r.pick(P), lit=False)
    for u in np.arange(4.4, r.W - .8, 4.4):
        r.box(u - .22, u + .22, 1.4, 1.84, 0, .95, "plain", np.ones(3), "plain")
        c = r.pick(rooms.CLOTHES)
        if r.rng.random() < .5:
            r.lathe(u, 1.62, [(.95, .05)] + [(.95 + .15 * i, float(r.rng.uniform(.06, .2))) for i in range(1, 5)] + [(1.7, .02)], col=c)
        else:
            r.box(u - .2, u + .2, 1.45, 1.8, .95, 1.3, "plain", c, "plain")
            r.box(u - .08, u + .3, 1.5, 1.7, 1.3, 1.6, "plain", c * .8, "plain")
    if busy:
        r.counter(.6, 3.0, r.D - 1.6, "plain", "wood_light", 1.0, np.ones(3) * .95)
        r.shelves("left", 1.0, r.D - 1.8, "s_books2", 2.1)
    for u in np.arange(1.2, r.W - .5, 1.6):                       # spotlights on their rail
        r.box(u - .05, u + .05, 1.0, 1.1, r.H - .28, r.H - .1, "lamp", lit=True)
    r.box(.4, r.W - .4, .98, 1.12, r.H - .1, r.H - .06, "plain", rooms.INK, ends=False)


GAL = [(-26.3, -28.3), (-1.7, -28.3), (-1.7, -5.1), (22.2, -5.1), (22.2, 7.6), (10.0, 7.6), (10.0, 10.9), (-1.7, 10.9), (-1.7, 14.2), (-26.3, 14.2)]


def smc_gallery(m):
    top = 125.3
    p = Path(GAL, (-12, -8), True)
    k = Kit(m, p)
    end = slit(k, p.S[3], 9.2, SOF, 119.3, 123.9, top)            # on the end wall over the entrance
    hanging(m, GAL, SOF, top, holes={3: [end]}, soffit=False, top=124.95)
    tris(m, [(-26.3, 0), (22.2, 0), (22.2, 7.6), (10, 7.6), (10, 10.9), (-1.7, 10.9), (-1.7, 14.2), (-26.3, 14.2)], SOF, -1, SOFFIT, PL)
    for i, z in enumerate(np.arange(12.3, -28, -3.02)):
        saw(m, -25.2, (-2.8, 9.0, 21.0, 21.0, 21.0, 21.0)[i] if i < 6 else -2.8, float(z))
    # the glass line behind the round columns
    G = [(22.0, 4.0), (10.3, 4.0), (10.3, 7.4), (-1.4, 7.4), (-1.4, 10.7), (-14.2, 10.7)]
    for i, (a, b) in enumerate(zip(G[:-1], G[1:])):
        n = max(2, int(round(math.dist(a, b) / 1.65)))
        f = 115.12 if i == 0 else 114.95
        glazing(m, a, b, f - (1.2 if i % 2 else .05), SOF, n, (116.95,), (.42, .42, .42))
        lo, _n = line(m, a, b)
        lo.wall((0, _n, 113.2, f), .06, (.5, .5, .5), ST)
    for (a, b), z, d, s in (((G[0], G[1]), 115.12, 8.0, 3), ((G[2], G[3]), 114.95, 8.5, 4), ((G[4], G[5]), 114.95, 8.5, 6)):
        art_gallery(room(m, a, b, z, SOF - z - .02, d, s, .1), s % 3)
    k, n = line(m, (22.0, -5.0), (22.0, 4.0))                     # the wall by the entrance: boards
    k.wall((0, n, 113.2, SOF), 0, (.62, .60, .57), PL)
    for x in np.arange(.4, n, .4):
        k.wall((x - .012, x + .012, 113.2, SOF), .008, (.42, .40, .38), PL, far=False)
    for u, v in ((21.3, 6.7), (15.6, 6.7), (9.5, 9.9), (3.7, 9.9), (-2.3, 13.2), (-8.1, 13.2), (-13.6, 13.2), (21.3, .4)):
        pillar(m, (u, v), SOF)
    # the yard side, down to the ground
    for a, b in (((-26.3, 4.4), (-26.3, -28.3)), ((-1.7, -28.3), (-1.7, -5.1)), ((-1.7, -5.1), (22.2, -5.1))):
        k, n = line(m, a, b)
        k.wall((0, n, 113.2, SOF), 0, CONC, PL)


def smc_street(m):
    """The low part on Vokieciu g.: rough white slabs over the big shop windows, blades before the windows further on."""
    top, b = 122.3, -25.8
    hanging(m, [(-14.3, 14.1), (-14.3, 17.3), (b, 17.3), (b, 14.1)], SOF, top, walls=(0, 1, 2), rough=True)
    hanging(m, [(b, 4.4), (b, 17.3), (-42.6, 17.3), (-42.6, 4.4)], SOF - .1, 118.75, walls=(1,), rough=True)
    fins(m, (b, 17.35), (-42.6, 17.35), 118.7, top, 118.75, 121.55, 11)
    k, n = line(m, (b, 17.3), (-42.6, 17.3))
    k.sides(0, n, [(-.1, top), (.06, top), (.06, top + .1), (-.4, top + .1)], ALU, ME, True)
    m.face([(-42.6, 4.4, top), (-26.3, 4.4, top), (-26.3, 17.2, top), (-42.6, 17.2, top)], [0, 0, 1], BITUMEN, FL, True)
    m.face([(-26.3, 14.2, top), (-14.3, 14.2, top), (-14.3, 17.2, top), (-26.3, 17.2, top)], [0, 0, 1], BITUMEN, FL, True)
    for a, b2 in (((-26.3, 4.4), (-42.6, 4.4)), ((-42.6, 17.3), (-42.6, 4.4))):
        a, b2 = (b2, a) if a[0] != b2[0] else (a, b2)
        k, n = line(m, a, b2)
        k.wall((0, n, 113.2, top + .05), 0, CONC, PL)
        for i in range(6 if a[0] != b2[0] else 0):                # the yard's windows
            x = 1.4 + i * 2.6
            k.box(x, x + 1.7, 119.0, 121.0, 0, .03, (.2, .22, .24), FL, far=True)
    # the big windows at the corner
    f = 114.75
    lo, n = line(m, (-14.5, 16.6), (-25.4, 16.6))
    lo.wall((0, n, 113.2, f), .03, (.46, .46, .46), ST)
    glazing(m, (-14.5, 16.6), (-25.4, 16.6), f, SOF, 5, (116.7, 116.95), ALU)
    lo, n = line(m, (-14.5, 10.8), (-14.5, 16.6))
    lo.wall((0, n, 113.2, f), .03, (.46, .46, .46), ST)
    glazing(m, (-14.5, 10.8), (-14.5, 16.6), f, SOF, 3, (116.7, 116.95), ALU, see=False)
    r = room(m, (-14.5, 16.6), (-25.4, 16.6), f, SOF - f - .02, 6.5, 12, .1)
    art_gallery(r, 1)
    # further on the wall steps back: a shutter, a door, windows in wooden frames
    f, vb_ = 114.6, 14.6
    glazing(m, (-25.4, 16.6), (-25.4, vb_), f, SOF, 1, (116.7, 116.95), ALU, see=False)
    k, n = line(m, (-25.4, vb_), (-42.6, vb_))
    k.wall((0, 5.2, 113.2, SOF), 0, (.72, .71, .69), PL)
    k.box(1.4, 4.3, 113.2, 117.0, 0, .05, (.60, .61, .62), ME, far=True)
    for i in range(18):
        k.wall((1.42, 4.28, 114.5 + i * .14, 114.52 + i * .14), .056, (.42, .43, .44), ME, far=False)
    k.wall((5.2, n, 113.2, f), .02, (.46, .46, .46), ST)
    glazing(m, (-30.6, vb_), (-42.6, vb_), f, SOF - .1, 7, (117.0,), (.62, .48, .26))
    r = room(m, (-30.6, vb_), (-42.6, vb_), f, SOF - .12 - f, 5.5, 21, .1)
    r.cafe()
    m.face([(-42.6, vb_, SOF - .1), (-14.3, vb_, SOF - .1), (-14.3, 17.3, SOF - .1), (-42.6, 17.3, SOF - .1)], [0, 0, -1], SOFFIT, PL, True)
    for u in (-42.4,):
        pillar(m, (u, 16.8), SOF, .25)


def smc_entrance(m):
    """The glass link over the entrance and the flat roofs round the courtyard."""
    top = 122.05
    v0 = -2.0
    fins(m, (29.0, v0), (22.2, v0), SOF, top, 118.75, 121.1, 8, .26, .035, (.58, .57, .555))
    k, n = line(m, (31.2, v0 + .1), (29.0, v0 + .1))
    k.wall((0, n, SOF, top + .15), 0, CONC, PL)
    f = 115.45
    glazing(m, (31.6, -4.6), (22.0, -4.6), f, SOF, 6, (117.35,), (.5, .5, .5))
    k, n = line(m, (31.6, -4.6), (22.0, -4.6))
    k.wall((0, n, 113.2, f), .05, (.5, .5, .5), ST)
    m.face([(22, -5, f), (31.6, -5, f), (31.6, -1.6, f), (22, -1.6, f)], [0, 0, 1], (.56, .55, .54), ST, True)
    k2, n2 = line(m, (31.6, -1.6), (22.0, -1.6))
    k2.wall((0, n2, 113.2, f), 0, (.52, .51, .5), ST)
    m.face([(22, -5, SOF), (31.4, -5, SOF), (31.4, v0, SOF), (22, v0, SOF)], [0, 0, -1], SOFFIT, PL, True)
    r = room(m, (31.6, -4.6), (22.0, -4.6), f, SOF - f - .02, 9, 8, .1)
    r.shell("w_white", "f_terrazzo", "c_white")
    r.counter(r.W * .5, r.W - .8, 5.6, "plain", "wood_light", 1.05, np.array((.9, .30, .16)))
    r.shelves("left", 1.2, 6.5, "s_books2", 2.1)
    r.picture("back", 1.0, .6, 3.2, 1.5, "p_3")
    r.picture("back", 5.2, .6, 3.0, 1.5, "screen", True)
    r.sofa(1.0, 3.2, 2.4, np.array((.16, .42, .42)))
    r.lamps(kind=1, step=1.6)
    # the back: blades again, a flat white front with wide windows, a corner
    zb = 115.2
    fins(m, (22.3, -25.7), (31.0, -25.7), SOF, top, 118.6, 121.35, 10, .26, .035, (.58, .57, .555))
    k, n = line(m, (22.3, -24.6), (31.0, -24.6))
    k.wall((0, n, zb - 2, SOF), 0, (.34, .32, .30), PL)
    m.face([(22.3, -25.7, SOF), (31, -25.7, SOF), (31, -24.6, SOF), (22.3, -24.6, SOF)], [0, 0, -1], SOFFIT, PL, True)
    k, n = line(m, (-17.0, -31.8), (22.3, -31.8))
    holes, lo, hi = [], 118.0, 121.2
    for i in range(5):
        a = 16.0 + i * 4.62
        w = [(a, lo, hi), (a + 4.25, lo, hi)]
        holes.append(w)
        k.fill(w, -.4, (1, 1, 1), GL)
        k.between(w, 0, w, -.4, CONC, PL, False, True)
        for j in range(5):
            x = a + 4.25 * j / 4
            k.box(max(a, x - .035), min(a + 4.25, x + .035), lo, hi, -.4, -.32, ALU, ME, top=False, bottom=False)
        k.box(a, a + 4.25, 118.85, 118.92, -.4, -.32, ALU, ME)
    for i in range(4):                                            # upright blades between the blank wall and the windows
        k.box(13.4 + i * .45, 13.52 + i * .45, 115.6, 121.6, 0, .5, (.36, .35, .34), PL)
    k.box(13.3, 15.0, 115.6, 121.6, 0, .02, (.30, .30, .30), FL)
    for (u0, u1, v2, v3), zt in (((-2.3, .3, -38.7, -31.9), 120.0), ((-13.8, -11.2, -38.0, -32.6), 119.5)):      # roofs on thin posts
        block(m, ((u0 + u1) / 2, (v2 + v3) / 2), ((u1 - u0) / 2, (v3 - v2) / 2), zt - .28, zt, POST, PL, True, bottom=True)
        for v in np.linspace(v2 + .5, v3 - .8, 4):
            for u in (u0 + .4, u1 - .4):
                block(m, (u, float(v)), (.13, .13), 113.6, zt - .28, POST, PL, False)
    k.wall((0, n, 113.4, top), 0, CONC, PL, holes)
    k.sides(0, n, [(0, top - .02), (.06, top), (.06, top + .1), (-.35, top + .1)], ALU, ME, True)
    k, n = line(m, (22.3, -31.8), (22.3, -25.7))
    k.wall((0, n, 113.4, top + .05), 0, CONC, PL)
    # roofs round the courtyard, its walls and floor
    a, b, c, d, fl = 1.0, 18.8, -19.2, -7.5, 117.7
    z = top - .15
    for u0, u1, v2, v3 in ((-1.7, a, -31.8, -5.1), (b, 22.3, -31.8, -5.1), (a, b, d, -5.1), (a, b, -31.8, c), (22.3, 31.0, -25.7, v0), (-17, -1.7, -31.8, -28.3)):
        m.face([(u0, v2, z), (u1, v2, z), (u1, v3, z), (u0, v3, z)], [0, 0, 1], BITUMEN, FL, True)
    m.face([(a, c, fl), (b, c, fl), (b, d, fl), (a, d, fl)], [0, 0, 1], (.52, .51, .49), ST, True)
    for p0, p1 in (((b, c), (a, c)), ((a, c), (a, d)), ((a, d), (b, d)), ((b, d), (b, c))):
        k, n = line(m, p0, p1)
        k.wall((0, n, fl, z), 0, (.17, .19, .21), GL)
        k.wall((0, n, z - .7, z), .03, CONC, PL)
        for x in np.linspace(.15, n - .15, max(2, int(n / 2.2))):
            k.box(x - .1, x + .1, fl, z - .7, 0, .12, CONC, PL, top=False, bottom=False)
    block(m, (10, -24.3), (10.2, 1.1), z, 123.0, ALU, ME, True)   # a long rooflight
    # a tall part at the end of the gallery, the low rooms by it, the tower with its metal hat
    hanging(m, [(-26.3, -32.1), (-17.0, -32.1), (-17.0, -28.2), (-26.3, -28.2)], 113.4, 124.9, soffit=False, top=124.7)
    hanging(m, [(-32.1, -36.3), (-19.4, -36.3), (-19.4, -32.1), (-26.3, -32.1), (-26.3, -28.2), (-32.1, -28.2)], 113.4, 119.3, soffit=False, top=119.2)
    q, w = [(-19.4, -38.6), (-13.8, -38.6), (-13.8, -32.0), (-19.4, -32.0)], [(-18.4, -37.2), (-14.8, -37.2), (-14.8, -33.4), (-18.4, -33.4)]
    k, p = hanging(m, q, 113.4, 125.5, soffit=False, seams=0)
    for s in (1.5, 2.1, 3.6, 4.2):
        k.box(s - .1, s + .1, 114.5, 125.0, 0, .16, CONC, PL, far=True)
    for i in range(4):
        j = (i + 1) % 4
        roof(m, [(*q[i], 125.58), (*q[j], 125.58), (*w[j], 128.65), (*w[i], 128.65)], SHEET, ME)
    m.face([(*x, 128.65) for x in w], [0, 0, 1], SHEET, ME, True)


FC = [(30.7, -22.8), (42.0, -22.8), (47.1, -5.1), (45.4, -4.3), (44.3, .7), (36.0, 1.9), (33.4, -2.0), (30.7, -3.6)]


def smc_corner(m):
    """The tall block on the square, standing on round columns: slabs with upright strips of glass between them."""
    z0, z1 = 118.1, 127.2
    p = Path(FC, (38, -11), True)
    k = Kit(m, p)
    holes = {}
    L = p.len
    cut = (4.9, 8.3, 11.7, 15.1)
    holes[1] = [slit(k, p.S[1], s, z0, 119.6, 126.1, z1, .45, True) for s in cut]
    holes[4] = [slit(k, p.S[4], L[4] - 2.1, 122.2, 122.2, 125.6, z1)]
    hanging(m, FC, z0, z1, holes=holes, top=126.9)
    for a, b in zip((0, *(c + .45 for c in cut)), (*(c - .45 for c in cut), L[1])):        # each slab folds out towards its north end
        s0, s1, mid = p.S[1] + a, p.S[1] + b, p.S[1] + (a + b) / 2
        fold = s1 - .55 if b < L[1] else s1
        line_ = [(s0, .02), (fold, .72), (s1, .5)] if b < L[1] else [(s0, .02), (s1 - .05, .1)]
        for (x0, d0), (x1, d1) in zip(line_[:-1], line_[1:]):
            q = [k.pt(x, z, d, mid)[0] for x, z, d in ((x0, z0, d0), (x1, z0, d1), (x1, z1, d1), (x0, z1, d0))]
            m.face(q, [*(p.n[1] + p.t[1] * (d0 - d1) / (x1 - x0)), 0], CONC, PL, True)
        x, d = line_[-1]
        m.face([k.pt(x, z, e, mid)[0] for z, e in ((z0, 0), (z0, d), (z1, d), (z1, 0))], [*p.t[1], 0], CONC, PL, True)
        for z, u in ((z0, -1), (z1, 1)):
            m.face([k.pt(x, z, d, mid)[0] for x, d in [*line_, (s1, 0), (s0, 0)]], [0, 0, u], CONC if u < 0 else ALU, PL, True)
    s = p.S[4] + .25                                              # the name on the edge towards the square
    k.box(s - .1, s + 7.9, z0 + .08, z0 + .72, 0, .04, (.86, .86, .85), PL, far=True)
    x = sign(k, s + .1, z0 + .24, .32, "ŠIUOLAIKINIO MENO CENTRAS")
    assert x < s + 7.95, x - s
    # the lower box at its back
    hanging(m, [(31.0, -25.7), (35.6, -25.7), (36.6, -22.8), (31.0, -22.8)], SOF, 122.1, walls=(0, 1), top=122.0)
    k, n = line(m, (35.6, -25.7), (36.6, -22.8))
    k.wall((.7, 2.4, 118.7, 121.0), .02, (1, 1, 1), GL)
    for lo, hi in ((118.7, 118.78), (119.1, 119.16), (120.94, 121.0)):
        k.box(.7, 2.4, lo, hi, .02, .07, ALU, ME)
    for x in (.7, 2.33):
        k.box(x, x + .07, 118.7, 121.0, .02, .07, ALU, ME)
    k.wall((.7, 2.4, 121.0, 122.0), .02, GREY, PL)
    k.wall((.7, 2.4, 117.75, 118.7), .02, GREY, PL)
    for u, v in ((44.6, -5.6), (43.2, -1.0), (37.0, .6), (43.0, -11.2), (41.4, -16.8), (39.6, -21.8), (32.6, -21.8), (34.0, -4.2)):
        pillar(m, (u, v), z0, .42)
    # what stands under it: the wall of the ground floor, boarded
    q = Path([(31.2, -24.6), (36.6, -20.6), (37.6, -8.5), (31.6, -4.6)], (30, -12))
    k = Kit(m, q)
    k.wall((0, q.L, 113.2, z0), 0, (.27, .235, .215), PL)
    for x in np.arange(.5, q.L, .5):
        k.wall((x - .012, x + .012, 113.2, z0), .008, (.17, .145, .13), PL, far=False)


# ---------------------------------------------------------------- installing
SHAPES = {"rotuse_body": (R_FRAME, (hall_body,)), "rotuse_portico": (R_FRAME, (portico, hall_roof)),
          "smc_gallery": (S_FRAME, (smc_gallery,)), "smc_street": (S_FRAME, (smc_street,)), "smc_square": (S_FRAME, (smc_entrance, smc_corner))}
BOX = ((R_FRAME, (-20.5, 20.5, -22.5, 23.5)), (S_FRAME, (-42.85, 48.0, -39.2, 18.0)))         # where the photo buildings stand


def shapes():
    """{shape id: (its frame, Mesh)}, each under the engine's 16-bit vertex count."""
    out = {}
    for sid, (fr, parts) in SHAPES.items():
        m = Mesh()
        for f in parts:
            f(m)
        out[sid] = fr, m
    return out


def _write(path, data):
    with open(path + ".tmp", "wb") as f:
        f.write(data)
    os.replace(path + ".tmp", path)


def _json(path, change):
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    change(d)
    _write(path, json.dumps(d, indent=2, ensure_ascii=False).encode("utf-8"))


def is_ours(t):
    """Which triangles of the photo chunk are the two old buildings."""
    out = np.zeros(len(t), bool)
    for fr, (u0, u1, v0, v1) in BOX:
        d = t[:, :, :2] - np.array(fr[0])
        u, v = d @ np.array(fr[1]), d @ np.array(fr[2])
        out |= (u.min(1) > u0) & (u.max(1) < u1) & (v.min(1) > v0) & (v.max(1) < v1)
    return out


def take_out_of_chunk(check):
    """The old buildings out of the installed chunk and out of the uncut one the shop rooms are cut from."""
    import cdae
    import vilnius_passthroughs as vpt
    name = "vilnius_chunk250__" + CHUNK
    note, paths, d = os.path.join(UNCUT, name + ".json"), [os.path.join(LOD2, name + ".cdae")], None
    if os.path.isfile(note):
        with open(note, encoding="utf-8") as f:
            d = json.load(f)
        whole = os.path.join(UNCUT, d["whole"])
        if gf.shop_rooms.whole_chunk(paths[0], UNCUT) == whole:
            paths.append(whole)
        else:                                                     # (the chunk was made anew since: it is the uncut one)
            d = None
    for p in paths:
        P, N, UV, C, T, TM, mats = vpt.chunk_read(p)
        gone = is_ours(P[T])
        print("%s: %d of %d triangles are the old buildings" % (os.path.relpath(p, os.path.dirname(ROOT)), gone.sum(), len(T)))
        if check or not gone.any():
            continue
        if not os.path.isfile(SOURCE):
            np.savez_compressed(SOURCE, tri=P[T][gone])
        T, TM = np.asarray(T)[~gone], np.asarray(TM)[~gone]
        used, T = np.unique(T, return_inverse=True)
        raw = cdae.encode(P[used].astype(np.float32), T.reshape(-1, 3).astype(np.int32), normals=N[used].astype(np.float32),
                          uvs=UV[used].astype(np.float32), material=mats, tri_materials=TM.astype(np.int32),
                          colors=None if C is None else C[used], close=False, split_drawn=len(used) > cdae.VERTS_MAX)
        if d is not None and p == paths[0]:
            d["cut"] = hashlib.md5(raw).hexdigest()
        _write(p, raw)
        for q in vpt._temp_dirs():                                # (the engine's own copy of the older chunk would be shown instead)
            q = os.path.join(q, os.path.basename(p))
            if p == paths[0] and os.path.isfile(q):
                os.replace(q, q + ".old")
    if d is not None and not check:
        _write(note, json.dumps(d).encode("utf-8"))


def main():
    import build_st_catherine as church
    import cdae
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="build and count, write nothing")
    a = ap.parse_args()
    lm, entries, tot = os.path.join(LOD2, "landmarks"), [], [0, 0]
    todo = shapes()
    print("1 of 3  models built")
    for sid, (fr, m) in todo.items():
        P = m.arrays(False, fr)["positions"]
        size = float(np.linalg.norm(P.max(0) - P.min(0)))
        raw = vb.encode(m, fr, sid, int(size * 935 / FULL_M))
        if len(P) > cdae.VERTS_MAX or not np.isfinite(P).all():
            raise SystemExit("%s: %d vertices are too many for one shape" % (sid, len(P)))
        print("%-16s %6d triangles, %5d from afar, %6d corners, %.1f MB, z %.1f to %.1f"
              % (sid, m.ntris(), m.ntris(True), len(P), len(raw) / 1e6, P[:, 2].min(), P[:, 2].max()))
        tot = [tot[0] + m.ntris(), tot[1] + m.ntris(True)]
        lo, hi = P[:, :2].min(0), P[:, :2].max(0)
        entries.append({"id": sid, "file": "landmarks/%s.cdae" % sid, "origin_m": [round(float(v), 2) for v in lo],
                        "size_m": round(float((hi - lo).max()), 2), "collide": False, "version": 1})
        if not a.check:
            _write(os.path.join(lm, sid + ".cdae"), raw)
    print("both together: %d triangles, %d from afar" % tuple(tot))
    if not a.check:
        def mats(d):
            if vb.GLASS not in d:
                church.materials(d)
        _json(os.path.join(lm, "vilnius_landmark_models.materials.json"), mats)

        def manifest(d):
            old = {e["id"]: e for e in d["landmarks"]}
            for e in entries:
                e["version"] = old.get(e["id"], {}).get("version", 0) + 1
            d["landmarks"] = [e for e in d["landmarks"] if e["id"] not in SHAPES] + entries
        _json(os.path.join(LOD2, "landmarks_manifest.json"), manifest)
        print("2 of 3  models installed")
    take_out_of_chunk(a.check)
    print("3 of 3  " + ("checked, nothing written" if a.check else "done, the next start of the game shows both"))


if __name__ == "__main__":
    main()
