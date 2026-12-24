#!/usr/bin/env python3
"""St Catherine's church (Sv. Kotrynos baznycia, Vilniaus g. 30) as a new model, and out of the photo chunk 0_-3.

The city model has plain cones for its towers and one flat photo for its walls. This builds the whole church with the
parts of vilnius_baroque.py. Plan and main heights: the city model (3d.vilnius.lt) and the OpenStreetMap outline;
the storeys, windows and ornament: read by eye from six 360-degree street photos (Mapillary, reference only, nothing of
them is in the model). Never seen on a photo and guessed: the garden front between the towers and the north-east side.

    python scripts/build_st_catherine.py [--check]
Safe to repeat: the old church's triangles are kept in data/lithuania/city/st_catherine_source.npz.
Next start of the game shows it. Undo: _backup_before_claude_fixes/round_church_catherine/README.txt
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
from vilnius_baroque import FAR, Kit, Mesh, Path, block, cross, lathe, outline, pipe, roof, urn  # noqa: E402

LOD2 = os.path.join(ROOT, "mod", "beamng_earth", "levels", "beamng_earth", "art", "shapes", "vilnius_lod2")
UNCUT = os.path.join(os.path.dirname(ROOT), "data", "lithuania", "lod2_uncut")
SOURCE = os.path.join(os.path.dirname(ROOT), "data", "lithuania", "city", "st_catherine_source.npz")
CHUNK, ID = "0_-3", "st_catherine"
FRAME = ((80.115, -579.015), (0.67696, -0.73602), (-0.73602, -0.67696))      # u: garden front to apse, v: to Vilniaus g.

RED, SALMON, WHITE = (.765, .335, .265), (.80, .42, .30), (.885, .875, .845)
STONE, CARVED, PLINTH = (.62, .61, .585), (.585, .57, .545), (.54, .54, .535)
TILE, SHEET, BROWN, IRON = (.70, .335, .215), (.165, .165, .175), (.35, .265, .235), (.075, .075, .08)
PL, ST, CL, ME, FL = gf.M_PLASTER, gf.M_STONE, gf.M_CLAY, gf.M_METAL, gf.M_FLAT
CAP = (.62, CARVED, ST)
AXIS = -0.55                   # v of the nave's ridge
FOOT = 108.3


def scale(k):
    """A height read on the photos (they come out low) to the city survey's."""
    return lambda h: 110 + (h - 110) * k


def entablature(z0, z1, out):
    h = z1 - z0
    return [(d, z0 + t * h) for d, t in ((0, 0), (.05, 0), (.05, .16), (.09, .16), (.09, .26), (.03, .28), (.03, .5), (.12 * out + .03, .53),
                                         (.35 * out, .63), (.42 * out, .66), (.78 * out, .69), (.78 * out, .8), (.92 * out, .87), (out, .9),
                                         (out, .95), (0, 1.0))]


def moulding(z0, z1, out):
    h = z1 - z0
    return [(0, z0), (.35 * out, z0 + .15 * h), (.45 * out, z0 + .4 * h), (.9 * out, z0 + .5 * h), (out, z0 + .8 * h), (0, z1)]


def circle(c, z, r, n=12):
    return [(c - r * math.cos(t), z - r * math.sin(t), z + r * math.sin(t)) for t in np.linspace(0, math.pi, n + 1)]


def oculus(k, c, z, r, d=0.0, depth=.35, frame=.2):
    a, b = circle(c, z, r), circle(c, z, r + frame)
    k.fill(a, d - depth, (.05, .05, .055), FL)
    k.between(a, d + .06, a, d - depth, WHITE, PL, False, True)
    k.between(a, d + .06, b, d + .06, WHITE, PL, True)
    k.between(b, d, b, d + .06, WHITE, PL, False, False)
    return b


# ---------------------------------------------------------------- the towers
def tower(m, sign):
    Z = scale(1.055)
    u0, u1 = 1.5, 9.5
    vi, vo = (3.85, 12.05) if sign > 0 else (-4.65, -12.85)
    c = np.array([(u0 + u1) / 2, (vi + vo) / 2])
    p = Path([(u0, vi), (u0, vo), (u1, vo), (u1, vi)], c, True)
    k = Kit(m, p)
    mid = [(p.S[i] + p.S[i + 1]) / 2 for i in range(4)]           # front, outer, back, inner side
    corner = list(p.S[1:])
    over = [(s - 2.3, s + 2.3) for s in corner]
    ring = (mid[0], mid[0] + p.L)
    X = 1.68

    def corners(z0, z1, cap, base):
        for s in corner:
            k.box(s - 2.38, s + 2.38, z0, z1, 0, .07, WHITE, PL, far=True, top=False, bottom=False)
            for a, b in ((-2.24, -1.24), (-1.08, 1.08), (1.24, 2.24)):
                k.pilaster(s + a, s + b, z0, z1, .11, WHITE, PL, cap, base, .07)

    # first storey: a grey foot, a red field with door and window
    doors = [outline(c0 - 1.2, c0 + 1.2, FOOT, Z(113.25)) for c0 in mid[:2]]
    k.wall((0, p.L, FOOT, Z(110.95)), .1, PLINTH, ST, doors)
    for i in range(4):
        q0, q1 = corner[i] - (p.S[i + 1] - p.S[i]) / 2 + (1.2 if i < 2 else 0), corner[i] + (p.S[(i + 1) % 4 + 1] - p.S[(i + 1) % 4]) / 2 - (1.2 if i in (0, 3) else 0)
        k.cornice(q0, q1, [(.1, Z(110.85)), (.18, Z(110.95)), (.18, Z(111.05)), (0, Z(111.1))], PLINTH, ST, over, .14)
    for s in corner:
        k.box(s - 2.42, s + 2.42, FOOT, Z(110.9), .1, .24, PLINTH, ST, far=False, bottom=False)
    corners(Z(111), Z(121.2), None, .35)
    for i, c0 in enumerate(mid):
        a, b = c0 - X - .1, c0 + X + .1
        if i > 1:
            k.wall((a, b, Z(110.9), Z(121.2)), .0, WHITE, PL)
            continue
        win = k.window(c0 - .68, c0 + .68, Z(117.1), Z(120.2), 0, "arch", 0, .36, .08, .3, .08, .5, (WHITE, PL), grid=(4, .5))
        door = doors[i]
        k.wall((a, b, Z(110.9), Z(121.2)), 0, RED, PL, [win, door])
        leaf = outline(c0 - .8, c0 + .8, FOOT, Z(112.85))
        k.fill(leaf, -.3, (.21, .19, .18), FL)
        k.between(leaf, .16, leaf, -.3, WHITE, PL, False, True)
        k.wall(None, .16, WHITE, PL, [leaf], True, door)
        k.between(door, 0, door, .16, WHITE, PL, False, False)
        for x in (-.4, .4):                                       # its two leaves with their fields
            for q0, q1 in ((110.35, 111.2), (111.35, 112.6)):
                k.box(c0 + x - .28, c0 + x + .28, Z(q0), Z(q1), -.3, -.27, (.25, .225, .21), FL)
        k.cornice(c0 - 1.35, c0 + 1.35, moulding(Z(113.45), Z(113.8), .3), WHITE, PL)
    k.cornice(*ring, entablature(Z(121.1), Z(122.7), .62), WHITE, PL, over, .14, cap=(PLINTH, ME))

    # second and third storey: tall dark openings between red strips, carved capitals, a cartouche
    for z0, zc, zt, za, zs in ((122.7, 129.25, 131.0, 123.1, 127.45), (132.05, 138.95, 140.75, 132.75, 136.75)):
        if z0 > 130:                                              # the third stands on a low attic with pedestals
            k.wall((ring[0], ring[1], Z(131.0), Z(132.05)), .02, WHITE, PL)
            for s in corner:
                for a, b in ((-2.15, -1.3), (-1.0, 1.0), (1.3, 2.15)):
                    k.box(s + a, s + b, Z(131), Z(132), .02, .2, WHITE, PL, far=False, bottom=False)
                    for x in ((a + b) / 2,) if abs(a) != 1.0 else (-.55, .55):
                        k.box(s + x - .26, s + x + .26, Z(131.25), Z(131.8), .2, .215, CARVED, ST, bottom=False)
            for c0 in mid:
                k.box(c0 - .75, c0 + .75, Z(131.2), Z(131.8), .02, .05, CARVED, ST, bottom=False)
            k.cornice(*ring, moulding(Z(131.95), Z(132.15), .12), WHITE, PL, over, .1)
        corners(Z(z0), Z(zc), CAP, .4)
        for i, c0 in enumerate(mid):
            a, b = c0 - X - .1, c0 + X + .1
            if z0 < 130 and i > 1:
                k.wall((a, b, Z(z0), Z(zc)), 0, WHITE, PL)
                continue
            hole = k.louvre(c0 - .66, c0 + .66, Z(za), Z(zs), 0, .2, (WHITE, PL))
            red = [k.panel(outline(c0 + x - .33, c0 + x + .33, Z(za + .35), Z(zc - .85), "notch", .16, foot=1), RED, PL, 0, .06, (WHITE, PL))
                   for x in (-1.27, 1.27)]
            k.wall((a, b, Z(z0), Z(zc)), 0, WHITE, PL, [hole] + red)
            k.cartouche(c0, Z(zc - .55), 2.3, 1.75, .02, CARVED, ST, (.66, .53, .33) if z0 < 130 else None)
            k.cornice(c0 - .95, c0 + .95, moulding(Z(za - .3), Z(za - .08), .14), WHITE, PL)
        k.cornice(*ring, entablature(Z(zc - .05), Z(zt), .62), WHITE, PL, over, .16, cap=(PLINTH, ME))
    zt = Z(140.7)
    m.face([[*p.at(s, 0)[0], zt + .02] for s in corner], [0, 0, 1], PLINTH, ME)
    for i, s in enumerate(corner):                                # pedestals and urns on the great cornice
        d = (p.q[(i + 1) % 4] - c) / np.abs(p.q[(i + 1) % 4] - c)
        q = c + d * 3.75
        block(m, q, (.42, .42), zt, zt + 1.05, WHITE, PL)
        block(m, q, (.5, .5), zt + 1.05, zt + 1.2, WHITE, PL, bottom=True)
        for e, f in (((1, 0), (.24, .43)), ((0, 1), (.43, .24))):
            block(m, q, f, zt + .25, zt + .85, RED, PL)
        urn(m, q, zt + 1.2, 1.35, IRON, ME)
    # the octagon with the bells
    oct_ = lambda r, w: [c + np.array(x) for x in ((-r, -w), (-r, w), (-w, r), (w, r), (r, w), (r, -w), (w, -r), (-w, -r))]        # noqa: E731
    p = Path(oct_(3.35, 1.95), c, True)
    k = Kit(m, p)
    ring = (p.S[0] + 1.95, p.S[0] + 1.95 + p.L)
    k.wall((*ring, zt, Z(142.75)), .06, WHITE, PL)
    k.cornice(*ring, moulding(Z(142.6), Z(142.85), .16), WHITE, PL)
    for i in range(8):
        a, b = p.S[i], p.S[i + 1]
        c0 = (a + b) / 2
        if i % 2 == 0:                                            # the four broad faces
            hole = k.louvre(c0 - .68, c0 + .68, Z(143.1), Z(147.55), 0, .2, (WHITE, PL))
            red = [k.panel(outline(c0 + x - .19, c0 + x + .19, Z(143.0), Z(147.9)), RED, PL, 0, .05) for x in (-1.22, 1.22)]
            k.wall((a, b, Z(142.75), Z(148.2)), 0, WHITE, PL, [hole] + red)
            for x in (-1.7, 1.7):
                k.pilaster(c0 + x - .22, c0 + x + .22, Z(142.8), Z(148.25), .1, WHITE, PL, (.42, CARVED, ST), .25)
            k.cartouche(c0, Z(148.0), 1.7, .95, .04, WHITE, PL)
            for x in (-1.15, 0, 1.15):
                k.box(c0 + x - .2, c0 + x + .2, Z(141.2), Z(142.2), .06, .1, RED if x else CARVED, PL if x else ST, bottom=False)
        else:                                                     # the corners: a pilaster and a scroll at its foot
            k.wall((a, b, Z(142.75), Z(148.2)), 0, WHITE, PL)
            k.pilaster(c0 - .62, c0 + .62, Z(142.8), Z(148.25), .22, WHITE, PL, (.42, CARVED, ST), .25)
            k.box(c0 - .3, c0 + .3, Z(143.6), Z(147.2), .22, .235, RED, PL, bottom=False, far=True)
            prof = [(1.25, zt), (1.2, zt + .5), (.8, zt + 1.0), (.5, zt + 1.7), (.35, zt + 2.6), (.22, zt + 3.4)]
            k.sides(c0 - .38, c0 + .38, prof, WHITE, PL, True)
            k.ends(c0 - .38, c0 + .38, prof, 0, WHITE, PL, True)
    over = [(p.S[i] + .2, p.S[i + 1] - .2) for i in (1, 3, 5, 7)]
    k.cornice(*ring, entablature(Z(148.15), Z(149.6), .5), WHITE, PL, over, .2, cap=(PLINTH, ME))
    m.face([[*q, Z(149.55)] for q in p.p], [0, 0, 1], PLINTH, ME)
    for i in (1, 3, 5, 7):
        q, _n = p.at((p.S[i] + p.S[i + 1]) / 2, -.15)
        block(m, q, (.3, .3), Z(149.5), Z(150.1), WHITE, PL, turn=math.pi / 4)
        urn(m, q, Z(150.1), 1.15, IRON, ME)
    # the small stage with its round windows
    p = Path(oct_(2.25, 1.25), c, True)
    k = Kit(m, p)
    ring = (p.S[0] + 1.25, p.S[0] + 1.25 + p.L)
    for i in range(8):
        a, b = p.S[i], p.S[i + 1]
        c0 = (a + b) / 2
        if i % 2 == 0:
            hole = oculus(k, c0, Z(151.45), .5)
            red = [k.panel(outline(c0 + x - .16, c0 + x + .16, Z(150.3), Z(152.4)), RED, PL, 0, .05) for x in (-.9, .9)]
            k.wall((a, b, Z(149.5), Z(152.8)), 0, WHITE, PL, [hole] + red)
            k.cartouche(c0, Z(152.45), .9, .6, .03, CARVED, ST)
        else:
            k.wall((a, b, Z(149.5), Z(152.8)), 0, WHITE, PL)
            k.pilaster(c0 - .5, c0 + .5, Z(149.55), Z(152.75), .14, WHITE, PL, (.35, CARVED, ST), .2)
    k.cornice(*ring, entablature(Z(152.6), Z(153.35), .42), WHITE, PL)
    # helmet, neck, ball and cross
    prof = [(2.4, 153.2), (2.68, 153.3), (2.72, 153.5), (2.6, 153.95), (2.32, 154.5), (1.85, 155.0), (1.3, 155.4), (.9, 155.8), (.7, 156.25),
            (.62, 156.8), (.8, 156.95), (.8, 157.15), (.48, 157.35), (.22, 157.65), (.14, 157.95), (.14, 158.3)]
    lathe(m, c, [(r, Z(z)) for r, z in prof], 16, SHEET, ME, False)
    lathe(m, c, [(r, Z(z)) for r, z in (prof[1], prof[4], prof[7], prof[10], (.0, 158.3))], 8, SHEET, ME, FAR)
    for i in range(8):                                            # the seams of the sheets
        t = math.pi / 8 + i * math.pi / 4
        e, g = np.array([math.cos(t), math.sin(t)]), np.array([-math.sin(t), math.cos(t)]) * .05
        for (r0, z0), (r1, z1) in zip(prof[2:9], prof[3:10]):
            m.face([[*(c + e * (r0 + .04) - g), Z(z0)], [*(c + e * (r0 + .04) + g), Z(z0)], [*(c + e * (r1 + .04) + g), Z(z1)],
                    [*(c + e * (r1 + .04) - g), Z(z1)]], [*e, .6], (.11, .11, .12), ME, False)
    ball = [(.5 * math.sin(t), Z(158.85) - .55 * math.cos(t)) for t in np.linspace(0, math.pi, 9)]
    lathe(m, c, ball, 12, IRON, ME, False)
    lathe(m, c, ball[::4], 5, IRON, ME, FAR)
    cross(m, c, Z(159.3), Z(163.0) - Z(159.3), (0, 1), IRON, ME)


# ---------------------------------------------------------------- the nave
BAYS = ((9.55, 14.1, 11.9), (17.2, 22.3, 19.75), (25.7, 29.35, 27.55))
PIERS = ((14.1, 17.2), (22.3, 25.7), (29.35, 32.0))


def nave_side(m, v, low, eave_z, wide):
    Z = scale(1.065)
    k = Kit(m, Path([(9.5, v), (32.0, v)], (20, AXIS)))
    s = lambda u: u - 9.5                                                                                 # noqa: E731
    top = Z(129.7)
    for i, (a, b, c) in enumerate(BAYS):
        h = [k.window(s(c) - .86, s(c) + .86, Z(122.3), Z(126.3), 0, "arch", .3, .4, .09, .75, .3, .4, (WHITE, PL), grid=(4, .5), n=6)]
        if wide[i]:
            h.append(k.window(s(c) - 1.25, s(c) + 1.25, max(low + .25, Z(115.6)), Z(117.65), 0, "arch", .42, .3, .09, .7, .28, .1,
                              (WHITE, PL), grid=(6, .5), n=6))
        k.wall((s(a), s(b), 113.5, top), 0, RED, PL, h)
        c0 = (s(a) + s(b)) / 2                                     # the red field's sunk white edge
        for x in (s(a), s(b) - .09):
            k.box(x, x + .09, 113.5, top, 0, .05, WHITE, PL, bottom=False, top=False)
        k.box(c0 - .16, c0 + .16, Z(126.75), Z(127.35), .05, .2, WHITE, PL)
    for a, b in PIERS:
        a, b = s(a), min(s(b), k.w.L)
        k.box(a, b, 113.5, top, 0, .1, WHITE, PL, far=True, bottom=False, top=False)
        n = 1 if b - a < 2.8 else 2
        w = (b - a - .5 - .25 * (n - 1)) / n
        for i in range(n):
            x = a + .25 + i * (w + .25)
            k.pilaster(x, x + w, 113.5, top + .02, .12, WHITE, PL, None, 0, .1)
            k.cornice(x - .06, x + w + .06, [(q + .2, z) for q, z in moulding(Z(129.05), Z(129.3), .09)], WHITE, PL)
    k.cornice(0, k.w.L, entablature(Z(129.65), eave_z, .68), WHITE, PL, [(s(a), s(b)) for a, b in PIERS], .12)
    sg = 1 if v > 0 else -1
    for u in (13.95, 25.55):
        o = v + sg * .3
        pipe(m, [(u, v + sg * .8, eave_z - .1), (u, o, eave_z - 1.6), (u, o, low + .1)], .07, IRON, ME)


def nave(m):
    nave_side(m, 9.1, 115.7, 132.75, (True, False, True))
    nave_side(m, -10.2, 116.9, 132.45, (True, True, True))
    top, u0, u1 = 141.2, 2.9, 31.15
    for v, ve, ze, vt in ((9.1, 9.98, 132.72, 3.9), (-10.2, -11.08, 132.42, -4.7)):
        zt = top + (ze - top) * (vt - AXIS) / (ve - AXIS)
        roof(m, [(9.45, ve, ze), (u1, ve, ze), (u1, AXIS, top), (9.45, AXIS, top)], TILE, CL)
        roof(m, [(u0, vt, zt), (9.45, vt, zt), (9.45, AXIS, top), (u0, AXIS, top)], TILE, CL)
        sg = np.sign(v)                                            # the thickness of the eaves and the gutter
        m.face([(9.5, ve, ze), (u1, ve, ze), (u1, ve, ze - .1), (9.5, ve, ze - .1)], [0, sg, 0], IRON, ME)
        m.face([(9.5, ve, ze - .1), (u1, ve, ze - .1), (u1, v, ze - .1), (9.5, v, ze - .1)], [0, 0, -1], WHITE, PL, False)
    ridge = lambda a, b, z, v: m.face([(a, v - .16, z - .02), (b, v - .16, z - .02), (b, v, z + .1), (a, v, z + .1)], [0, -.6, .8], TILE, CL, False)  # noqa: E731,E501
    ridge(2.9, 31.1, top, AXIS)
    m.face([(2.9, AXIS + .16, top - .02), (31.1, AXIS + .16, top - .02), (31.1, AXIS, top + .1), (2.9, AXIS, top + .1)], [0, .6, .8], TILE, CL, False)


# ---------------------------------------------------------------- the garden front between the towers (guessed)
def front(m):
    Z = scale(1.055)
    p = Path([(2.0, 3.85), (2.0, -4.65)], (5, -.4))
    k = Kit(m, p)
    c, L = p.L / 2, p.L
    side = [(0, 1.35), (L - 1.35, L)]
    k.wall((0, L, FOOT, Z(111)), .1, PLINTH, ST, [outline(c - 1.1, c + 1.1, FOOT, Z(111))])
    portal = k.window(c - 1.1, c + 1.1, FOOT + .1, Z(114.6), 0, "arch", 0, .4, .12, .5, .05, 0.0, (WHITE, PL), back=((.23, .15, .1), FL), grid=(2, .9),
                      bars=((.13, .085, .06), FL))
    k.wall((0, L, Z(111), Z(121.2)), 0, RED, PL, [portal, k.window(c - 1.0, c + 1.0, Z(117.3), Z(119.8), 0, "arch", .5, .35, .08, .4, .1, .3,
                                                                    (WHITE, PL), grid=(5, .5))])
    for x in (-2.0, 2.0):
        k.pilaster(c + x - .35, c + x + .35, Z(110.2), Z(115.4), .32, WHITE, PL, CAP, .4)
    k.cornice(c - 2.7, c + 2.7, entablature(Z(115.4), Z(116.4), .55), WHITE, PL, [(c - 2.4, c - 1.6), (c + 1.6, c + 2.4)], .3)
    k.cartouche(c, Z(115.3), 1.4, 1.2, .1, CARVED, ST)
    k.cornice(0, L, entablature(Z(121.1), Z(122.7), .55), WHITE, PL, side, .12, cap=(PLINTH, ME))
    big = k.window(c - 1.35, c + 1.35, Z(123.5), Z(127.9), 0, "arch", 0, .4, .1, .5, .15, .4, (WHITE, PL), grid=(6, .5), n=12)
    k.wall((0, L, Z(122.7), Z(129.3)), 0, RED, PL, [big])
    k.cartouche(c, Z(129.0), 1.9, 1.3, .1, CARVED, ST)
    k.cornice(0, L, entablature(Z(129.2), Z(131.0), .55), WHITE, PL, side, .12, cap=(PLINTH, ME))
    for a, b in side:
        for z0, z1, cap in ((111, 121.2, None), (122.7, 129.25, CAP)):
            k.pilaster(a + .2, b - .2, Z(z0), Z(z1), .14, WHITE, PL, cap, .35)
    # the pediment: a white field with a niche under a curved top, its scrolls leaning on the towers
    y = np.linspace(-1, 1, 25)
    top = [Z(139.6) + 1.3 * math.cos(t * math.pi / 2 / .55) if abs(t) < .55 else Z(134.8) + (Z(138.8) - Z(134.8)) * ((1 - abs(t)) / .45) ** 1.7 for t in y]
    sh = [(c + t * L / 2, Z(131.0), z) for t, z in zip(y, top)]
    hole = k.louvre(c - .7, c + .7, Z(132.6), Z(136.4), 0, .25, (WHITE, PL))
    red = [k.panel(outline(c + x - .3, c + x + .3, Z(132.5), Z(137.0), "notch", .15, foot=1), RED, PL, 0, .06, (WHITE, PL)) for x in (-1.45, 1.45)]
    k.wall(None, 0, WHITE, PL, [hole] + red, True, sh)
    back = Kit(m, Path([(2.8, 3.85), (2.8, -4.65)], (1, -.4)))
    back.wall(None, 0, RED, PL, [], True, [(s, 133.0, z) for s, _a, z in sh])
    for (a, _x, za), (b, _y, zb) in zip(sh[:-1], sh[1:]):
        f = [(2.0 - .12, 3.85 - a, za), (2.0 - .12, 3.85 - b, zb), (2.85, 3.85 - b, zb), (2.85, 3.85 - a, za)]
        n = np.cross(np.subtract(f[1], f[0]), np.subtract(f[3], f[0]))
        m.face(f, n if n[2] > 0 else -n, WHITE, PL)
        g = [(q[0], q[1], q[2] - .22) for q in f[:2]]
        m.face([f[0], f[1], g[1], g[0]], [-1, 0, 0], WHITE, PL, False)
        m.face([g[0], g[1], (2.0, g[1][1], g[1][2]), (2.0, g[0][1], g[0][2])], [0, 0, -1], WHITE, PL, False)
    cross(m, (2.4, 3.85 - c), Z(140.8), 1.7, (0, 1), IRON, ME, False)


# ---------------------------------------------------------------- the great gable over the choir
def gable(m):
    Z = scale(1.045)
    u, back = 32.0, 31.1
    p = Path([(u, 9.45), (u, -10.55)], (20, AXIS))
    k = Kit(m, p)
    c = 9.45 - AXIS                                               # s of the axis
    b0, b1, L = 128.6, Z(130.95), p.L
    # the nave's end wall below: red fields between white pilasters over the sacristies' roofs
    for a, b in ((.35, 3.9), (L - 4.0, L - .35)):
        red = k.panel(outline(a + 1.1 if a < 1 else a + .5, b - .5 if a < 1 else b - 1.1, 121.5, Z(128.3)), RED, PL, 0, .06, (WHITE, PL))
        k.wall((a, b, 119.5, b0), 0, WHITE, PL, [red])
    k.cornice(0, L, entablature(b0, b1, .55), WHITE, PL, [(0, 1.3), (L - 1.3, L)], .1)
    # balustrade tier
    t0, t1 = b1, Z(132.3)
    k.wall((.4, L - .4, t0, t1), 0, WHITE, PL)
    for x in (-8.2, -6.55, -4.6, -2.9, -1.2, 1.2, 2.9, 4.6, 6.55, 8.2):
        big = abs(x) in (8.2, 4.6, 1.2)
        k.box(c + x - (.33 if big else .8), c + x + (.33 if big else .8), t0 + .3, t1 - .3, 0, .06, RED if big else CARVED, PL if big else ST, bottom=False)
    k.cornice(.4, L - .4, moulding(t1 - .18, t1 + .08, .2), WHITE, PL)
    # the middle storey: paired pilasters, niches, the arched bell opening
    H = 6.1
    q0, q1, q2 = t1, Z(138.75), Z(140.15)
    bell = k.louvre(c - .55, c + .55, Z(133.0), Z(136.95), 0, .22, (WHITE, PL))
    niche = []
    for x in (-3.55, 3.55):
        n = outline(c + x - .42, c + x + .42, Z(134.3), Z(137.2), "arch", 0)
        k.fill(n, -.28, (.72, .71, .69), PL)
        k.between(n, 0, n, -.28, WHITE, PL, False, True)
        k.boss(c + x, Z(136.8), .3, .3, -.2, .15, CARVED, ST)
        niche.append(n)
        k.box(c + x - .4, c + x + .4, Z(133.0), Z(133.7), 0, .05, RED, PL, bottom=False)
    red = [k.panel(outline(c + x - .2, c + x + .2, Z(133.0), Z(138.6)), RED, PL, 0, .05) for x in (-1.45, 1.45)]
    k.wall((c - H, c + H, q0, q1), 0, WHITE, PL, [bell] + niche + red)
    over = []
    for x in (-5.35, -2.4, 2.4, 5.35):
        k.pilaster(c + x - .55, c + x + .55, q0 + .05, q1, .2, WHITE, PL, (.6, CARVED, ST), .35)
        over.append((c + x - .62, c + x + .62))
    k.cartouche(c, Z(138.1), 1.5, 1.2, .05, CARVED, ST)
    k.cornice(c - H, c + H, entablature(q1 - .02, q2, .6), WHITE, PL, over, .16, cap=(TILE, CL))
    # the curved shoulders beside it
    sh_low = [(x, t1, t1 + .15 + 1.75 * ((x - .5) / (c - H - .5)) ** 1.6) for x in np.linspace(.5, c - H, 9)]
    # the top storey with its shield, the scrolls to its sides, and the round pediment
    T, r0, r1 = 2.85, q2, Z(143.0)
    k.cartouche(c, Z(142.95), 1.7, .8, .1, CARVED, ST)
    field = k.panel(outline(c - 1.55, c + 1.55, r0 + .35, Z(142.4), "notch", .3, foot=1), (.60, .46, .42), PL, 0, .08, (WHITE, PL))
    k.wall((c - T, c + T, r0, r1), 0, WHITE, PL, [field])
    for x in (-2.35, 2.35):
        k.pilaster(c + x - .35, c + x + .35, r0, r1, .16, WHITE, PL, (.45, CARVED, ST), .25)
    k.cornice(c - T, c + T, moulding(r1 - .02, r1 + .35, .38), WHITE, PL)
    ped = [(c + x, r1 + .3, r1 + .32 + 1.35 * math.cos(x / T * math.pi / 2) ** .8) for x in np.linspace(-T + .05, T - .05, 13)]
    k.wall(None, .02, WHITE, PL, [], True, ped)
    k.fill([(c + (s - c) * .6, lo + .22, lo + .22 + (hi - lo) * .5) for s, lo, hi in ped], .05, RED, PL, False)
    ramp = [(c - T - (1 - t) * 2.7, r0 - .05, r0 + .12 + 1.65 * t ** 2.2) for t in np.linspace(0, 1, 8)]
    mirror = lambda q: [(2 * c - s, lo, hi) for s, lo, hi in q[::-1]]                                     # noqa: E731
    shapes = [sh_low, mirror(sh_low), ramp, mirror(ramp), ped]
    for q in shapes[:4]:
        k.wall(None, .02, WHITE, PL, [], True, q)
    # thickness: tops of every step, the plain red west face
    at = lambda s: 9.45 - s                                                                               # noqa: E731
    tops = [(q, .22) for q in shapes]
    for q, th in tops:
        for (a, _l, za), (b, _m, zb) in zip(q[:-1], q[1:]):
            f = [(u + .14, at(a), za), (u + .14, at(b), zb), (back - .05, at(b), zb), (back - .05, at(a), za)]
            n = np.cross(np.subtract(f[1], f[0]), np.subtract(f[3], f[0]))
            m.face(f, n if n[2] > 0 else -n, WHITE, PL)
            for x, nx in ((u + .14, 1), (back - .05, -1)):
                m.face([(x, at(a), za), (x, at(b), zb), (x, at(b), zb - th), (x, at(a), za - th)], [nx, 0, 0], WHITE, PL, False)
    r = Kit(m, Path([(back, -10.55), (back, 9.45)], (33, AXIS)))
    flip = lambda q: [(L - s, lo, hi) for s, lo, hi in q[::-1]]                                           # noqa: E731
    r.wall((.4, L - .4, 131.5, t1 + .08), 0, WHITE, PL)
    r.wall((L - c - H, L - c + H, t1, q2), 0, RED, PL)
    r.wall((L - c - T, L - c + T, q2, r1 + .35), 0, RED, PL)
    for q in shapes:
        r.wall(None, 0, RED, PL, [], True, flip(q))
    r.cornice(L - c - H, L - c + H, moulding(q2 - .5, q2, .25), WHITE, PL)
    r.cornice(L - c - T, L - c + T, moulding(r1, r1 + .35, .2), WHITE, PL)
    for s0, s1 in ((0, .4), (L - .4, L)):                         # the lowest cornice's own ends
        for z, nz in ((b0, -1), (b1, 1)):
            m.face([(back, at(s0), z), (u, at(s0), z), (u, at(s1), z), (back, at(s1), z)], [0, 0, nz], WHITE, PL)
    for s, sg, z0, z1 in ((0, 1, b0, b1), (L, -1, b0, b1), (.4, 1, b1, t1), (L - .4, -1, b1, t1), (c - H, 1, t1, q2), (c + H, -1, t1, q2), (c - T, 1, q2, r1 + .3), (c + T, -1, q2, r1 + .3)):
        v = at(s)
        m.face([(back, v, z0), (u, v, z0), (u, v, z1), (back, v, z1)], [0, sg, 0], WHITE, PL)
    for s0, s1, z in ((0, c - H, t1), (c + H, L, t1), (c - H, c - T, q2), (c + T, c + H, q2)):
        m.face([(back, at(s0), z), (u, at(s0), z), (u, at(s1), z), (back, at(s1), z)], [0, 0, 1], PLINTH, ME, True)
    x = (u + back) / 2
    for s, z, h in ((.85, t1, 1.2), (L - .85, t1, 1.2), (c - H + .9, q2, 1.1), (c + H - .9, q2, 1.1), (c - T + .45, r1 + .35, .85), (c + T - .45, r1 + .35, .85)):
        block(m, (x, at(s)), (.35, .35), z - .3, z + .55, WHITE, PL)
        urn(m, (x, at(s)), z + .55, h, IRON, ME)
    z = max(q[2] for q in ped)
    lathe(m, (x, AXIS), [(.12, z - .1), (.12, z + .15), (.3, z + .4), (.3, z + .55), (0, z + .85)], 10, IRON, ME, False)
    cross(m, (x, AXIS), z + .7, 1.7, (0, 1), IRON, ME, False)


# ---------------------------------------------------------------- choir, apse and the two sacristies
def choir(m):
    Z = scale(1.09)
    vs, vn, ax, u0 = 5.75, -7.35, -.8, 32.0
    R = (vs - vn) / 2
    cu = 39.3
    ang = [90, 84, 78, 48, 41, 34, 27, 20, 15]                    # the flat pieces 78-48 and 15..-15 hold the windows
    ang += [-a for a in ang[::-1]]
    arc = [(cu + 1.02 * (R - .5) * math.cos(math.radians(a)) ** .9 if a not in (90, -90) else cu, ax + R * math.sin(math.radians(a))) for a in ang]
    p = Path([(u0, vs)] + arc + [(u0, vn)], (36, ax))
    k = Kit(m, p)
    top, eave = 128.1, 129.75
    s_of = lambda i: p.S[1 + i]                                                                           # noqa: E731
    west = p.S[1]
    low = 109.0
    # straight sides: a wide window over the sacristy roof
    for sg in (0, 1):
        q = (lambda x: x) if sg == 0 else (lambda x: p.L - x)
        a, b = sorted((q(0), q(west - 1.3)))
        w0, w1 = sorted((q(1.75), q(4.35)))
        h = k.window(w0, w1, 122.2, 124.75, 0, "arch", .6, .38, .09, .55, .22, .1, (WHITE, PL), grid=(7, .5), n=8)
        k.wall((a, b, 120, top), 0, RED, PL, [h])
        a, b = sorted((q(0), q(.45)))
        k.box(a, b, 120, top, 0, .1, WHITE, PL, far=True, bottom=False, top=False)
    idx = {a: i for i, a in enumerate(ang)}
    bays = [(78, 48), (15, -15), (-48, -78)]
    fields = [(s_of(idx[84]), s_of(idx[41])), (s_of(idx[20]), s_of(idx[-20])), (s_of(idx[-41]), s_of(idx[-84]))]
    for (a, b), (f0, f1) in zip(bays, fields):
        c = (s_of(idx[a]) + s_of(idx[b])) / 2
        h = k.window(c - .92, c + .92, Z(113.6), Z(118.5), 0, "arch", 0, .34, .1, .5, .15, .35, (WHITE, PL), grid=(5, .45), n=8)
        k.wall((f0, f1, low, top), 0, RED, PL, [h])
    piers = [(west - 1.3, fields[0][0]), (fields[0][1], fields[1][0]), (fields[1][1], fields[2][0]), (fields[2][1], p.L - west + 1.3)]
    for i, (a, b) in enumerate(piers):
        k.box(a, b, low, top, 0, .12, WHITE, PL, far=True, bottom=False, top=False)
        x0, x1 = a + .3, b - .3
        k.pilaster(x0, x1, low, top, .13, WHITE, PL, None, 0, .12)
    k.box(west - 1.3, p.L - west + 1.3, low, 110.35, 0, .3, PLINTH, ST, bottom=False, far=True)
    k.cornice(0, p.L, entablature(top - .05, eave, .62), WHITE, PL, piers, .13)
    # roof: two slopes and the fan over the apse
    apex, ridge = (cu - .2, ax, 134.7), [(31.9, ax, 134.7)]
    line = [[*p.at(s, .85)[0], eave - .02] for s in p.S]
    roof(m, [line[0], line[1], apex, ridge[0]], TILE, CL)
    roof(m, [line[-2], line[-1], ridge[0], apex], TILE, CL)
    for a, b in zip(line[1:-2], line[2:-1]):
        roof(m, [a, b, apex], TILE, CL)
    for i in (idx[78] + 1, idx[48] + 1, idx[15] + 1, idx[-15] + 1, idx[-48] + 1, idx[-78] + 1):    # hip tiles
        a, b = np.array(line[i]), np.array(apex)
        d = np.array([-(b - a)[1], (b - a)[0], 0])
        d /= np.linalg.norm(d)
        for sg in (1, -1):
            m.face([a + d * .15 * sg + [0, 0, .02], b + d * .06 * sg + [0, 0, .04], b + [0, 0, .12], a + [0, 0, .12]], [d[0] * sg, d[1] * sg, 1.5],
                   (.62, .29, .19), CL, False)
    for (a, b), s in zip(zip(line[:-1], line[1:]), p.S):
        nn = p.at(s + .01, 0)[1]
        m.face([a, b, [b[0], b[1], b[2] - .1], [a[0], a[1], a[2] - .1]], [*nn, 0], IRON, ME)
    pipe(m, [(38.0, vs + .75, eave - .15), (38.0, vs + .33, eave - 1.4), (38.0, vs + .33, 122.4)], .07, IRON, ME)


def sacristy(m, sign):
    Z = scale(1.19 if sign > 0 else 1.22)
    if sign > 0:
        vo, vi, u0, u1, eave, top = 11.8, 5.75, 30.9, 39.8, 120.3, 122.3
    else:
        vo, vi, u0, u1, eave, top = -13.3, -7.35, 30.7, 39.7, 120.7, 122.3
    p = Path([(u0, vo - sign * 2.75), (u0, vo), (u1, vo), (u1, vi)], ((u0 + u1) / 2, vi))
    k = Kit(m, p)
    s0, s1 = p.S[1], p.S[2]
    face = SALMON if sign > 0 else RED
    zt = eave - 1.0
    holes = []
    for u in (33.8, 36.95):
        c = s0 + u - u0
        for z0, z1 in ((111.75, 113.5), (115.85, 117.3)):
            holes.append(k.window(c - .56, c + .56, Z(z0), Z(z1), 0, "flat", 0, .3, .06, .22, .04, .3, (WHITE, PL), grid=(4, .45)))
            k.box(c - .14, c + .14, Z(z1) + .3, Z(z1) + .5, 0, .09, WHITE, PL)
    k.wall((s0, s1, FOOT, zt), 0, face, PL, holes)
    c = s1 + 3.4
    holes = [k.window(c - .5, c + .5, Z(z0), Z(z1), 0, "flat", 0, .28, .06, .22, .04, .28, (WHITE, PL), grid=(4, .45))
             for z0, z1 in ((111.9, 113.4), (115.6, 116.8))]
    k.wall(None, 0, face, PL, holes, True, [(s1, FOOT, zt), (p.L, FOOT, zt)])
    k.wall((0, s0, FOOT, zt), 0, WHITE, PL)
    for a, b in ((s0 - .2, s0 + .85), (s1 - .85, s1 + .85)):
        k.box(a, b, FOOT, zt, 0, .1, WHITE, PL, far=True, top=False, bottom=False)
    k.cornice(0, p.L, entablature(zt - .1, eave - .02, .42), WHITE, PL, [(s1 - .85, s1 + .85)], .1)
    # the lean-to roof with its hipped west end, up against the choir and the gable's foot
    e, w = vo + sign * .55, vi
    m_ = 122.4
    roof(m, [(u0 - .4, e, eave), (u1 + .4, e, eave), (u1 + .4, w, m_ + .6), (32.0, w, m_ + .6), (32.0, vo - sign * 2.75, eave + (vo - sign * 2.75 - e) / (w - e) * (m_ + .6 - eave))],
         TILE, CL)
    roof(m, [(u0 - .4, e, eave), (32.0, vo - sign * 2.75, eave + (vo - sign * 2.75 - e) / (w - e) * (m_ + .6 - eave)), (u0 - .4, vo - sign * 2.75, eave + .5)], TILE, CL)
    m.face([(u0 - .4, e, eave), (u1 + .4, e, eave), (u1 + .4, e, eave - .1), (u0 - .4, e, eave - .1)], [0, sign, 0], IRON, ME)
    # the triangle of the wall under the roof at the end
    k2 = Kit(m, Path([(u1, vo), (u1, vi)], (35, vi)))
    k2.wall(None, .0, face, PL, [], True, [(0, zt, eave - .03), (k2.w.L, zt, m_ + .55)])
    k2.sides(0, .01, [], WHITE, PL, True)
    m.face([(u1 + .4, e, eave), (u1 + .4, w, m_ + .6), (u1 + .4, w, m_ + .42), (u1 + .4, e, eave - .18)], [1, 0, 0], WHITE, PL)
    m.face([(u1 + .4, e, eave - .1), (u1 + .4, w, m_ + .5), (u1, w, m_ + .5), (u1, e, eave - .1)], [0, 0, -1], WHITE, PL, False)
    for u in (u0 + .95, u1 - .95):
        pipe(m, [(u, vo + sign * .5, eave - .1), (u, vo + sign * .17, eave - 1.0), (u, vo + sign * .17, 110.4)], .06, (.27, .13, .1), ME)


# ---------------------------------------------------------------- the low aisles beside the nave
def aisle(m, u0, u1, v, vw, eave, top, wins=(), doors=()):
    sg = 1 if v > 0 else -1
    p = Path([(u0, v), (u1, v)], ((u0 + u1) / 2, vw))
    k = Kit(m, p)
    holes = [k.window(u - u0 - .5, u - u0 + .5, 112.1, 113.6, 0, "flat", 0, .0, 0, .18, .02, .02, (WHITE, PL), grid=(4, .4)) for u in wins]
    for u in doors:
        d = outline(u - u0 - .5, u - u0 + .5, FOOT, 113.3)
        k.fill(d, -.18, (.24, .22, .215), FL)
        k.between(d, 0, d, -.18, WHITE, PL, False, True)
        holes.append(d)
    k.wall((0, p.L, FOOT, eave), 0, WHITE, PL, holes)
    e = v + sg * .35
    roof(m, [(u0, e, eave), (u1, e, eave), (u1, vw, top), (u0, vw, top)], BROWN, ME)
    m.face([(u0, e, eave), (u1, e, eave), (u1, e, eave - .16), (u0, e, eave - .16)], [0, sg, 0], (.25, .19, .17), ME)
    m.face([(u0, e, eave - .16), (u1, e, eave - .16), (u1, v, eave - .16), (u0, v, eave - .16)], [0, 0, -1], WHITE, PL, False)
    for u in np.arange(u0 + .55, u1, .6):                         # the sheets' standing seams
        z = lambda q: eave + (q - e) / (vw - e) * (top - eave)                                            # noqa: E731
        for s in (1, -1):
            m.face([(u, e, z(e) + .05), (u, vw, top + .05), (u + .03 * s, vw, top), (u + .03 * s, e, z(e))], [s, 0, .6], BROWN, ME, False)


# ---------------------------------------------------------------- the chapel towards Vilniaus g.
def chapel(m):
    Z = scale(1.12)
    c = np.array([20.0, 13.1])
    H = [(-5.05, -1.2), (-5.05, 1.35), (-2.05, 4.95), (2.05, 4.95), (5.05, 1.35), (5.05, -1.2)]           # hard corners
    pts = [np.array(H[0])]
    for i in range(1, 5):                                         # rounded off
        a, b, d = np.array(H[i - 1]), np.array(H[i]), np.array(H[i + 1])
        r = .75
        p0, p1 = b + (a - b) / np.linalg.norm(a - b) * r, b + (d - b) / np.linalg.norm(d - b) * r
        pts += [p0 * (1 - t) ** 2 + b * 2 * t * (1 - t) + p1 * t * t for t in (0, .33, .67, 1)]
    pts.append(np.array(H[5]))
    p = Path([c + q for q in pts], c)
    k = Kit(m, p)
    S = p.S
    faces = [(S[4], S[5]), (S[8], S[9]), (S[12], S[13])]          # the flat parts: west window, street face, east window
    mid = [(a + b) / 2 for a, b in faces]
    bend = [(S[1] + S[4]) / 2, (S[5] + S[8]) / 2, (S[9] + S[12]) / 2, (S[13] + S[16]) / 2]
    side = [(0, S[1]), (S[16], p.L)]
    L = p.L
    foot, cap0, corn, att = Z(111.1), Z(116.5), Z(118.25), Z(121.1)
    k.wall((0, L, FOOT, foot), .2, PLINTH, ST)
    over = [(b - 1.12, b + 1.12) for b in bend]
    k.cornice(0, L, [(.2, foot - .05), (.27, foot + .02), (.27, foot + .1), (.06, foot + .2)], PLINTH, ST, over, .16)
    for a, b in over:
        k.box(a - .05, b + .05, FOOT, foot, .2, .36, PLINTH, ST, bottom=False, far=False)
    base = foot + .7
    k.box(0, L, foot, base, 0, .06, WHITE, PL, bottom=False, far=True)
    red = k.panel(outline(mid[1] - .82, mid[1] + .82, Z(112.0), Z(116.2), "notch", .28, foot=1), RED, PL, 0, .06, (WHITE, PL))
    win = [k.window(x - .62, x + .62, Z(112.4), Z(115.75), 0, "arch", .22, .24, .09, .4, .1, .28, (WHITE, PL), grid=(4, .4), n=6) for x in (mid[0], mid[2])]
    low = []
    for x in (mid[0], mid[2]):
        low.append(k.panel(outline(x - .55, x + .55, Z(111.65) + .05, Z(112.0) + .05, "notch", .1, foot=1), RED, PL, 0, .04))
    k.wall((0, L, base, cap0 + .02), 0, WHITE, PL, [red] + win + low)
    for a, b in side:                                             # blind red fields towards the nave
        k.box(a + .5, b - .7 if a == 0 else b - .5, Z(112.3), Z(116.0), 0, .02, RED, PL, bottom=False, far=True)
    for b in bend:                                                # bundles of pilasters round every corner
        k.box(b - 1.05, b + 1.05, base, cap0, 0, .1, WHITE, PL, far=True, top=False, bottom=False)
        for x, w, d in ((-.74, .27, .14), (0, .4, .26), (.74, .27, .14)):
            k.pilaster(b + x - w, b + x + w, base, cap0 + .02, d, WHITE, PL, (.62, CARVED, ST), .3, .1)
    k.cornice(0, L, entablature(cap0, corn, .62), WHITE, PL, over, .2, cap=(PLINTH, ME))
    # the attic storey with its small windows, red fields and garlands
    a1 = att - .55
    holes = [k.window(x - .68, x + .68, corn + .3, corn + 1.85, 0, "arch", .32, .12, .07, .3, .08, .1, (WHITE, PL), grid=(5, .38), n=6) for x in mid]
    for x in mid:
        for q in (-1.22, 1.22):
            holes.append(k.panel(outline(x + q - .17, x + q + .17, corn + .35, a1 - .4, "notch", .1, foot=1), RED, PL, 0, .04))
        k.cartouche(x, corn + 2.25, 1.5, 1.0, .05, CARVED, ST, (.66, .5, .28))
    k.wall((0, L, corn - .1, a1), 0, WHITE, PL, holes)
    for b in bend:
        k.box(b - .72, b + .72, corn - .1, a1, 0, .16, WHITE, PL, far=True, top=False, bottom=False)
        k.fill(outline(b - .36, b + .36, corn + .4, a1 - .35, "notch", .14, foot=1), .175, RED, PL, True)
        for i in range(5):                                        # the garland hanging on it
            k.boss(b, a1 - .55 - i * .27, .2 - .025 * i, .17, .17, .14, CARVED, ST, n=7, rings=2)
        for x in (-.55, .55):
            for i in range(4):
                k.boss(b + x, a1 - .2 - i * .24, .1, .14, .15, .1, CARVED, ST, n=6, rings=2)
    k.cornice(0, L, moulding(a1 - .05, att, .42), WHITE, PL, [(b - .8, b + .8) for b in bend], .18, cap=(SHEET, ME))
    # the dome: from the wall's line to a circle under the lantern
    full = [c + q for q in pts]
    full = np.array(full + [c + np.array([5.05, -1.35]), c + np.array([2.2, -4.0]), c + np.array([-2.2, -4.0]), c + np.array([-5.05, -1.35])])
    rel = full - c
    r = np.hypot(*rel.T)
    rim = [(1.03, 0.0), (1.05, .2), (1.02, .75), (.93, 1.25), (.79, 1.6), (.86, 1.66), (.86, 1.78), (.72, 2.15), (.52, 2.5), (.40, 2.65), (.39, 2.95)]
    dz = Z(124.35) - att - .05
    L_ = []
    for f, z in rim:
        t = np.clip((1.04 - f) / .6, 0, 1) ** 1.5                 # rounder the higher it is
        L_.append(np.c_[c + rel * (f * (1 - t) + t * f * (4.9 / r))[:, None], np.full(len(rel), att - .02 + z / 2.95 * dz)])
    nn = [np.vstack([np.cross(np.roll(L_[i], -1, 0) - np.roll(L_[i], 1, 0), L_[min(i + 1, len(L_) - 1)] - L_[max(i - 1, 0)])]) for i in range(len(L_))]
    for i in range(len(L_) - 1):
        for j in range(len(rel)):
            h = (j + 1) % len(rel)
            f = [L_[i][j], L_[i][h], L_[i + 1][h], L_[i + 1][j]]
            n = [nn[i][j], nn[i][h], nn[i + 1][h], nn[i + 1][j]]
            n = [q * np.sign(q[0] * rel[j][0] + q[1] * rel[j][1] + 1e-9) for q in n]
            m.face(f, n, SHEET, ME, True)
    for b in list(bend) + mid:                                    # seams on the dome, urns over the attic
        q, _n = p.at(b, 0)
        j = np.argmin(np.hypot(*(full - q).T))
        w = np.array([-(q - c)[1], (q - c)[0]])
        w = w / np.linalg.norm(w) * .06
        for i in range(1, len(L_) - 2):
            a, e = L_[i][j] + [0, 0, .06], L_[i + 1][j] + [0, 0, .06]
            m.face([a - [*w, 0], a + [*w, 0], e + [*w, 0], e - [*w, 0]], nn[i][j] * np.sign(nn[i][j][0] * rel[j][0] + nn[i][j][1] * rel[j][1]), (.12, .12, .13), ME, False)
    for b in bend + mid[1:2]:
        q, _n = p.at(b, .1)
        block(m, q, (.25, .25), att - .1, att + .3, WHITE, PL)
        urn(m, q, att + .3, .95, IRON, ME)
    # the lantern
    z0, z1 = Z(124.25), Z(127.7)
    R, w = 1.55, .64
    g = Path([c + np.array(x) for x in ((-R, -w), (-R, w), (-w, R), (w, R), (R, w), (R, -w), (w, -R), (-w, -R))], c, True)
    k = Kit(m, g)
    k.wall((0, g.L, z0 - .3, z0 + .5), .12, WHITE, PL)
    k.cornice(.6, .6 + g.L, moulding(z0 + .4, z0 + .6, .16), WHITE, PL)
    for i in range(8):
        a, b = g.S[i], g.S[i + 1]
        x = (a + b) / 2
        h = k.window(x - .27, x + .27, z0 + .95, z1 - .75, 0, "arch", 0, .09, .04, .16, .03, .08, (WHITE, PL), grid=(2, .4), n=6)
        k.wall((a, b, z0 + .5, z1), 0, WHITE, PL, [h])
        k.box(a - .15, a + .15, z0 + .55, z1 - .1, 0, .07, WHITE, PL, bottom=False)
    k.cornice(.6, .6 + g.L, entablature(z1 - .1, z1 + .65, .34), WHITE, PL)
    zz = z1 + .6
    lathe(m, c, [(2.0, zz), (2.02, zz + .1), (1.7, zz + .3), (1.1, zz + .5), (.45, zz + .7), (.2, zz + 1.1), (.12, zz + 1.5)], 16, SHEET, ME, False)
    lathe(m, c, [(2.0, zz), (.45, zz + .7), (0, zz + 1.5)], 8, SHEET, ME, FAR)
    lathe(m, c, [(.26 * math.sin(t), zz + 1.7 - .28 * math.cos(t)) for t in np.linspace(0, math.pi, 7)], 10, IRON, ME, False)
    cross(m, c, zz + 1.9, 2.3, (1, 0), IRON, ME)


def build(only=None):
    m = Mesh()
    parts = []

    def step(name, f, *a):
        if only and name not in only:
            return
        n = m.ntris(), m.ntris(True)
        f(m, *a)
        parts.append((name, m.ntris() - n[0], m.ntris(True) - n[1]))
    step("tower SW", tower, 1)
    step("tower NE", tower, -1)
    step("nave", nave)
    step("front", front)
    step("gable", gable)
    step("choir", choir)
    step("sacristy SW", sacristy, 1)
    step("sacristy NE", sacristy, -1)
    step("aisle", aisle, 9.5, 14.98, 12.0, 9.1, 114.15, 115.65, (12.1,))
    step("link", aisle, 24.98, 30.9, 11.6, 9.1, 114.15, 115.65, (), (26.7,))
    step("aisle NE", aisle, 9.5, 30.7, -13.8, -10.2, 115.3, 116.85, (12.5, 17.2, 21.9, 26.6))
    step("chapel", chapel)
    return m, parts


# ---------------------------------------------------------------- installing
SHAPES = {"tower_sw": ("tower SW",), "tower_ne": ("tower NE",), "chapel": ("chapel",),
          "nave": ("nave", "front", "gable", "choir", "sacristy SW", "sacristy NE", "aisle", "link", "aisle NE")}
FULL_M = 160.0                 # drawn in full nearer than about this


def shapes():
    """{shape id: Mesh}: the church in four pieces, each under the engine's 16-bit vertex count."""
    out = {}
    for sid, names in SHAPES.items():
        out[ID + "_" + sid] = build(names)[0]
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


def is_church(t):
    """Which triangles of the photo chunk are the old church: its plan without the monastery built against it."""
    d = t[:, :, :2] - np.array(FRAME[0])
    u, v = d @ np.array(FRAME[1]), d @ np.array(FRAME[2])
    return (u.min(1) > 0.9) & (u.max(1) < 46.5) & (v.min(1) > -14.05) & (v.max(1) < 19.5)


def take_out_of_chunk(check):
    """The old church out of the installed chunk and out of the uncut one the shop rooms are cut from."""
    import cdae
    import vilnius_passthroughs as vpt
    name = "vilnius_chunk250__" + CHUNK
    note, paths, d = os.path.join(UNCUT, name + ".json"), [os.path.join(LOD2, name + ".cdae")], None
    if os.path.isfile(note):
        with open(note, encoding="utf-8") as f:
            d = json.load(f)
        paths.append(os.path.join(UNCUT, d["whole"]))
    for p in paths:
        P, N, UV, C, T, TM, mats = vpt.chunk_read(p)
        gone = is_church(P[T])
        print("%s: %d of %d triangles are the old church" % (os.path.relpath(p, os.path.dirname(ROOT)), gone.sum(), len(T)))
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
    if d is not None and not check:
        _write(note, json.dumps(d).encode("utf-8"))


def materials(d):
    """Old leaded glass: dark, a little uneven, mirrors the sky. The rest are the house fronts' materials."""
    d[vb.GLASS] = {"name": vb.GLASS, "mapTo": vb.GLASS, "class": "Material", "persistentId": "vilnius-lm-" + vb.GLASS, "version": 1.5,
                   "Stages": [{"baseColorFactor": [.035, .045, .055, 1.0], "roughnessFactor": .12, "metallicFactor": 0.0}, {}, {}, {}],
                   "translucentBlendOp": "None"}


def main():
    import cdae
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="build and count, write nothing")
    a = ap.parse_args()
    lm, entries, n = os.path.join(LOD2, "landmarks"), [], [0, 0]
    for sid, m in shapes().items():
        P = m.arrays(False, FRAME)["positions"]
        size = float(np.linalg.norm(P.max(0) - P.min(0)))
        raw = vb.encode(m, FRAME, sid, int(size * 935 / FULL_M))
        if len(P) > cdae.VERTS_MAX:
            raise SystemExit("%s: %d vertices are too many for one shape" % (sid, len(P)))
        print("%-24s %6d triangles, %5d from afar, %6d corners, %.1f MB, z %.1f to %.1f"
              % (sid, m.ntris(), m.ntris(True), len(P), len(raw) / 1e6, P[:, 2].min(), P[:, 2].max()))
        n = [n[0] + m.ntris(), n[1] + m.ntris(True)]
        lo, hi = P[:, :2].min(0), P[:, :2].max(0)
        entries.append({"id": sid, "file": "landmarks/%s.cdae" % sid, "origin_m": [round(float(v), 2) for v in lo],
                        "size_m": round(float((hi - lo).max()), 2), "collide": False, "version": 1})
        if not a.check:
            _write(os.path.join(lm, sid + ".cdae"), raw)
    print("the church: %d triangles, %d from afar" % tuple(n))
    if not a.check:
        _json(os.path.join(lm, "vilnius_landmark_models.materials.json"), materials)

        def manifest(d):
            old = {e["id"]: e for e in d["landmarks"]}
            for e in entries:
                e["version"] = old.get(e["id"], {}).get("version", 0) + 1
            d["landmarks"] = [e for e in d["landmarks"] if not str(e["id"]).startswith(ID + "_")] + entries
        _json(os.path.join(LOD2, "landmarks_manifest.json"), manifest)
    take_out_of_chunk(a.check)


if __name__ == "__main__":
    main()
