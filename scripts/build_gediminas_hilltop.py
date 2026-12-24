#!/usr/bin/env python3
"""Gedimino pilis and its hill: the west tower, the palace ruin, the curtain walls, the funicular and the wooden stairs.

Three shapes: gediminas_hilltop (tower, walls, yard), gediminas_palace (the ruin at the east end) and gediminas_lift
(funicular, stairs, railings, the wall at the hill's foot). Where things stand and how high they are is measured: the
city's height scan DSM_2025 / DTM_2025, the 2024 aerial photo and OpenStreetMap, kept in vilnius_gediminas_src.json.
How they look is read from the street panoramas of 2019 - 2026 (Mapillary contributors, CC BY-SA 4.0): brick from just over the ground
with a window in every face of every storey, a pale rubble palace with brick corners and two brick holes to the east.
The storeys over the first cornice (146.4 m) are the city model's shape; its lowest storey is torn and is built here.

    python scripts/build_gediminas_hilltop.py            builds, installs, takes the photo versions out of the chunks
    python scripts/build_gediminas_hilltop.py --check    says what it would do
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
for _p in (HERE, os.path.join(ROOT, "server")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import vilnius_landmark_models as vlm  # noqa: E402

LOD2 = os.path.join(ROOT, "mod", "beamng_earth", "levels", "beamng_earth", "art", "shapes", "vilnius_lod2")
UNCUT = os.path.join(os.path.dirname(ROOT), "data", "lithuania", "lod2_uncut")
SOURCE = os.path.join(UNCUT, "gediminas_tower_source.npz")      # the city's tower, kept when it left the chunk
MEASURED = os.path.join(HERE, "vilnius_gediminas_src.json")
CENTRE = np.array([709.66, -43.72])     # grid metres
TOWER_R = 13.0                          # everything of the chunk within this is the tower
# the tower's eight corners at its first cornice, 146.4 m (the city's model)
RING = np.array([(717.7, -42.4), (714.4, -37.0), (708.3, -35.6), (703.0, -38.9), (701.6, -45.0), (704.9, -50.4),
                 (711.0, -51.8), (716.3, -48.5)])
CORNICE_Z, DECK_Z, FOOT_Z = 146.4, 156.1, 133.0
PLINTH_Z = 140.9                        # fieldstone up to here (the yard's own height: seen from the west and south only)
TILE_M = 2.56
# what the photo chunks hold of the things built here: chunk -> boxes (x0, y0, x1, y1), triangles wholly inside go
PHOTO_PARTS = {"vilnius_chunk250__2_-1": [(740.0, -12.0, 757.0, 4.0)], "vilnius_chunk250__3_-1": [(792.0, -40.0, 819.0, 1.0)]}

# The palace ruin's walls: (outline, top): the scan's flat tops under their sheet metal caps
PALACE = [
    ([(802.2, -1.5), (811.6, -1.2), (812.6, -5.4), (802.2, -5.4)], 146.0),                              # north, high
    ([(808.9, -5.4), (812.6, -5.4), (816.5, -26.8), (813.1, -26.8), (813.0, -25.1)], 146.0),   # east, high
    ([(813.1, -26.8), (816.5, -26.8), (816.6, -28.1), (816.35, -33.5), (813.3, -33.5)], 143.0),         # east, low
    ([(799.1, -37.3), (816.3, -36.8), (816.35, -33.5), (799.1, -33.8)], 143.0),                         # south
    ([(799.05, -28.0), (802.9, -28.0), (803.1, -33.8), (799.1, -33.8)], 143.3),                         # south-west
    ([(794.7, -4.9), (798.7, -5.6), (802.8, -25.8), (802.9, -28.0), (799.05, -28.0), (799.0, -26.1)], 139.2),  # west
    ([(796.5, -1.7), (802.2, -1.5), (802.2, -5.4), (798.7, -5.6), (794.7, -4.9), (796.1, -2.6)], 138.9),       # north-west
]
PALACE_ROOF = ([(798.7, -5.6), (802.2, -5.4), (808.9, -5.4), (813.0, -25.1), (813.3, -33.5), (803.1, -33.8), (802.8, -25.8)],
               138.45)
PALACE_FOOT = 128.0
# openings: (wall index, x, y on the outer face, width, sill, height to the arch's top)
PALACE_HOLES = [(1, 815.7, -22.4, 1.3, 141.5, 1.7), (1, 814.59, -16.3, 1.3, 141.0, 1.7), (0, 807.1, -1.35, 1.7, 140.5, 3.0)]
# the real corners of the ruin: brick there, not at every joint of the outlines above
PALACE_CORNERS = [(802.2, -1.5), (811.6, -1.2), (816.5, -26.8), (816.35, -33.5), (816.3, -36.8), (799.1, -37.3)]
STATION = np.array([(745.4, 0.0), (749.7, 1.5), (753.0, -8.3), (748.7, -9.8)])     # the funicular's upper station
YARD_Z = 134.95
SOUTH_TOWER = [(759.6, -59.5), (758.3, -47.2), (769.6, -45.9), (771.0, -58.3)]       # the south tower's footing
BENCHES = [(759.5, -11.0, -32), (766.3, -14.4, -24), (773.0, -17.0, -18), (780.5, -27.2, -6), (750.6, -34.0, 0), (758.5, -34.0, 0)]
FOOT_WALL = [(860.8, 65.0), (870.8, 40.0), (880.0, 15.0), (888.3, -7.5), (889.2, -23.3), (881.7, -53.3), (876.7, -72.5), (850.8, -90.0)]
FOOT_WALL_Z = (92.0, 94.95)

PLAIN = {   # name: (sRGB, roughness, metal)
    "ged_deck": ((0.66, 0.46, 0.37), 0.9, 0.0),         # the tower's terracotta terrace (aerial photo)
    "ged_roof": ((0.33, 0.31, 0.30), 0.7, 0.0),
    "ged_dark": ((0.10, 0.10, 0.11), 0.6, 0.0),         # the rooms behind the windows
    "ged_glass": ((0.16, 0.20, 0.23), 0.12, 0.0),
    "ged_frame": ((0.30, 0.20, 0.13), 0.6, 0.0),
    "ged_cap": ((0.36, 0.28, 0.28), 0.55, 0.3),         # brown sheet metal on the ruin's walls
    "ged_wood": ((0.47, 0.29, 0.19), 0.85, 0.0),
    "ged_steel": ((0.24, 0.25, 0.27), 0.5, 0.6),
    "ged_slab": ((0.62, 0.61, 0.58), 0.85, 0.0),
    "ged_sheet": ((0.80, 0.82, 0.84), 0.45, 0.2),       # the station's pale roof
    "ged_flag_yellow": ((0.99, 0.72, 0.07), 0.8, 0.0),
    "ged_flag_green": ((0.0, 0.42, 0.27), 0.8, 0.0),
    "ged_flag_red": ((0.76, 0.15, 0.18), 0.8, 0.0),
}
TILED = ("ged_brick", "ged_stone", "ged_rubble")


def names():
    """The hill's materials known to the mesh builder (their entries are written here, not by its material_json)."""
    for m in (*TILED, *PLAIN):
        if m not in vlm.MAT_NAMES:
            vlm.MAT_NAMES.append(m)


# ---------------------------------------------------------------- masonry
def brick_tile(rng, n=1024):
    """(colour 0..1, height m, roughness): hand-made brick 29 x 9 cm in pale lime mortar, 2.56 m square, seamless."""
    from vilnius_facade_textures import _smooth, noise
    noise_ = lambda s: noise(rng, s, (n, n))                                                        # noqa: E731
    y, x = np.mgrid[0:n, 0:n] / n
    x = x + 0.0016 * noise_(60)
    y = y + 0.0012 * noise_(80)
    rows = 26
    r = np.floor(y * rows).astype(int) % rows
    k = np.where(r % 2, 18, 9)                                  # headers, stretchers
    u = x * k + np.where(r % 2, 0.5, 0.25)
    c = np.floor(u).astype(int) % k
    fx, fy = u % 1, (y * rows) % 1
    d = np.minimum(np.minimum(fx, 1 - fx) * TILE_M / k, np.minimum(fy, 1 - fy) * TILE_M / rows)      # m from the joint
    face = _smooth(d + 0.0025 * noise_(7), 0.004, 0.012)[..., None]
    tone, burnt = rng.random((rows, 18))[r, c][..., None], (rng.random((rows, 18))[r, c] < 0.06)[..., None]
    col = np.array([0.66, 0.41, 0.30]) * (0.80 + 0.36 * tone) + (tone - 0.5) * np.array([0.05, 0.03, 0.0])
    col = np.where(burnt, col * np.array([0.68, 0.64, 0.68]), col) * (1 + 0.09 * noise_(5) + 0.06 * noise_(45))[..., None]
    lime = np.array([0.74, 0.66, 0.56]) * (0.92 + 0.08 * noise_(20))[..., None]
    f = face[..., 0]
    return np.clip(col * face + lime * (1 - face), 0, 1), f * 0.010 + 0.002 * noise_(9), 0.93 - 0.08 * f


def _stones(rng, n, rows, cols, joint, tones, lime, chips, dome_m):
    """Field stones bedded in lime with brick chips, 2.56 m square, seamless: (colour, height, roughness).
    joint: m from the border between two stones where the stone's face starts and is whole."""
    from vilnius_facade_textures import _smooth, noise
    noise_ = lambda s: noise(rng, s, (n, n))                                                        # noqa: E731
    gy, gx = np.mgrid[0:rows, 0:cols]
    cx = ((gx + 0.5 * (gy % 2) + 0.5 + rng.uniform(-0.28, 0.28, gx.shape)) / cols % 1).ravel()
    cy = ((gy + 0.5 + rng.uniform(-0.25, 0.25, gx.shape)) / rows).ravel()
    y, x = np.mgrid[0:n, 0:n] / n
    x, y = x + 0.006 * noise_(40), y + 0.006 * noise_(40)
    near, second, who = np.full((n, n), 9.0), np.full((n, n), 9.0), np.zeros((n, n), int)
    for i, (a, b) in enumerate(zip(cx, cy)):                    # the two nearest stones round the seam
        dx, dy = (x - a + 0.5) % 1 - 0.5, (y - b + 0.5) % 1 - 0.5
        d = np.hypot(dx, dy * 1.15)
        closer = d < near
        second = np.where(closer, near, np.minimum(second, d))
        who = np.where(closer, i, who)
        near = np.where(closer, d, near)
    gap = (second - near) * TILE_M / 2                          # m to the border between two stones
    face = _smooth(gap, *joint)
    tones = np.array(tones)
    k = rng.integers(0, len(tones), rows * cols)
    col = tones[k][who] * (rng.uniform(0.82, 1.12, rows * cols)[who] * (1 + 0.10 * noise_(3) + 0.08 * noise_(25)))[..., None]
    mortar = np.array(lime) * (0.92 + 0.09 * noise_(16))[..., None]
    mortar = np.where((noise_(12) > chips)[..., None], np.array([0.60, 0.34, 0.25]), mortar)
    dome = np.sqrt(np.clip(gap / 0.12, 0, 1))
    return (np.clip(col * face[..., None] + mortar * (1 - face[..., None]), 0, 1), face * (0.012 + dome_m * dome) + 0.003 * noise_(8),
            0.94 - 0.12 * face)


def stone_tile(rng, n=1024):
    """The curtain walls and footings: grey boulders of 15-45 cm."""
    return _stones(rng, n, 9, 8, (0.016, 0.045), [[.60, .57, .52], [.52, .51, .49], [.64, .55, .49], [.57, .55, .48], [.50, .48, .46],
                                                  [.66, .62, .56]], [0.66, 0.62, 0.55], 0.95, 0.035)


def rubble_tile(rng, n=1024):
    """The palace: small stones deep in pale pinkish lime, with bits of brick (199 180 165 in the panorama of 2026-06)."""
    return _stones(rng, n, 15, 13, (0.018, 0.034), [[.72, .64, .57], [.64, .58, .52], [.76, .64, .56], [.68, .62, .54], [.60, .54, .50],
                                                    [.78, .71, .64]], [0.82, 0.73, 0.64], 0.80, 0.018)


TILES = {"ged_brick": brick_tile, "ged_stone": stone_tile, "ged_rubble": rubble_tile}


def write_textures(out):
    from vilnius_facade_textures import normal_from
    from vilnius_facades import _linear_dds
    for name, make in TILES.items():
        col, z, r = make(np.random.default_rng(1323))
        img = (np.clip(col, 0, 1) * 255 + 0.5).astype(np.uint8)
        rough = np.repeat((np.clip(r, 0, 1) * 255 + 0.5).astype(np.uint8)[..., None], 3, 2)
        for suffix, a in ((".color.dds", img), (".normal.dds", normal_from(z, TILE_M, TILE_M)), ("_r.data.dds", rough)):
            _write(os.path.join(out, name + suffix), _linear_dds(a))


# ---------------------------------------------------------------- mesh helpers
def source():
    """(n, 3, 3): the city's tower, from the kept copy or, the first time, out of the uncut chunk."""
    if os.path.isfile(SOURCE):
        with np.load(SOURCE) as z:
            return z["tri"]
    from vilnius_ground_floor import chunk_path
    from vilnius_chunk_footprints import triangles
    tri = triangles(chunk_path(LOD2, "2_-1"))
    return tri[is_tower(tri)]


def is_tower(tri):
    return (np.hypot(*(np.asarray(tri)[:, :, :2] - CENTRE).transpose(2, 0, 1)) < TOWER_R).all(axis=1)


def add_tri(mesh, tri, mat):
    """Triangles with metre-true masonry: along the wall and up it, or x / y on the flat."""
    for t in tri:
        n = np.cross(t[1] - t[0], t[2] - t[0])
        a = np.linalg.norm(n)
        if a < 1e-5:
            continue
        n = n / a
        if abs(n[2]) > 0.7:
            uv = t[:, :2]
        else:
            h = np.array([-n[1], n[0]]) / math.hypot(n[0], n[1])
            uv = np.column_stack((t[:, :2] @ h, t[:, 2]))
        mesh._add(t, [(0, 1, 2)], mat, uv / TILE_M)


def poly(mesh, pts, mat, out):
    pts = np.asarray(pts, np.float64)
    if np.dot(np.cross(pts[1] - pts[0], pts[2] - pts[0]), out) < 0:
        pts = pts[::-1]
    add_tri(mesh, np.array([[pts[0], pts[i], pts[i + 1]] for i in range(1, len(pts) - 1)]), mat)


def prism(mesh, low, high, z0, z1, mat, top=None):
    """Walls between the ring low at z0 and the ring high at z1, and a top of its own material."""
    low, high = np.asarray(low, np.float64), np.asarray(high, np.float64)
    c = high.mean(0)
    for i in range(len(low)):
        j = (i + 1) % len(low)
        mid = (high[i] + high[j]) / 2 - c
        poly(mesh, [[*low[i], z0], [*low[j], z0], [*high[j], z1], [*high[i], z1]], mat, [*mid, 0])
    if top:
        poly(mesh, [[*p, z1] for p in high], top, [0, 0, 1])


def box(mesh, centre, half, yaw, z0, z1, mat):
    c, s = math.cos(yaw), math.sin(yaw)
    ring = [(centre[0] + c * a - s * b, centre[1] + s * a + c * b) for a, b in
            ((-half[0], -half[1]), (half[0], -half[1]), (half[0], half[1]), (-half[0], half[1]))]
    prism(mesh, ring, ring, z0, z1, mat, top=mat)


def beam(mesh, a, b, w, h, mat):
    """A square bar from a to b (3D, its top on the line), w wide and h deep."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    d = (b - a)[:2]
    s = np.array([-d[1], d[0]]) / (np.linalg.norm(d) or 1.0) * w / 2
    s, dn = np.array([*s, 0.0]), np.array([0, 0, -h])
    for p, q, r, t, out in ((a - s, b - s, b + s, a + s, [0, 0, 1]), (a - s + dn, b - s + dn, b + s + dn, a + s + dn, [0, 0, -1]),
                            (a - s, b - s, b - s + dn, a - s + dn, -s), (a + s, b + s, b + s + dn, a + s + dn, s)):
        poly(mesh, [p, q, r, t], mat, out)
    for e, o in ((a, a - b), (b, b - a)):
        poly(mesh, [e - s, e + s, e + s + dn, e - s + dn], mat, o)


def scaled(ring, k):
    return CENTRE + (np.asarray(ring) - CENTRE) * k


def strip(mesh, line, width, top, foot, mat, cap=None, low=0.0):
    """A wall along a line of points with its own top and foot height at each: both faces, the top, the ends.
    low: how much wider the foot is on each side."""
    p = np.asarray(line, np.float64)
    top, foot = np.asarray(top, np.float64), np.asarray(foot, np.float64)
    d = np.gradient(p, axis=0)
    n = np.column_stack((-d[:, 1], d[:, 0]))
    n /= np.linalg.norm(n, axis=1)[:, None]
    along = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]

    def face(a, b, za, zb, out, flat=False):
        for i in range(len(p) - 1):
            q = np.array([[*a[i], za[i]], [*a[i + 1], za[i + 1]], [*b[i + 1], zb[i + 1]], [*b[i], zb[i]]])
            uv = np.array([[along[i], 0 if flat else za[i]], [along[i + 1], 0 if flat else za[i + 1]],
                           [along[i + 1], width if flat else zb[i + 1]], [along[i], width if flat else zb[i]]]) / TILE_M
            if np.dot(np.cross(q[1] - q[0], q[2] - q[0]), np.array([0, 0, 1.0]) if flat else np.array([*(n[i] * out), 0])) < 0:
                q, uv = q[::-1], uv[::-1]
            mesh._add(q, [(0, 1, 2), (0, 2, 3)], cap if flat and cap else mat, uv)
    lo, hi = width / 2 + low, width / 2
    for s in (1, -1):
        face(p + n * lo * s, p + n * hi * s, foot, top, s)
    face(p - n * hi, p + n * hi, top, top, 1, flat=True)
    for i, o in ((0, -1), (len(p) - 1, 1)):
        poly(mesh, [[*(p[i] - n[i] * lo), foot[i]], [*(p[i] + n[i] * lo), foot[i]], [*(p[i] + n[i] * hi), top[i]],
                    [*(p[i] - n[i] * hi), top[i]]], mat, [*(d[i] * o), 0])


def pierced(mesh, at, width, z0, z1, holes, mat, depth, edge=None, bands=(), through=None, splay=0.0):
    """A wall face with arched holes. at(u, z, d): the point u m along the face at height z, d m behind it.
    holes: (u centre, width, sill, arch top); edge: the material round a hole; bands: (u0, u1, material) strips of the
    whole height; through: the thickness of a wall seen through its holes (else dark glass depth m behind the face); splay: how much
    wider the hole is on each side (and higher) at that depth."""
    cuts_u = {0.0, width}
    cuts_z = {z0, z1}
    boxes = []
    for u, w, s, t in holes:
        r = w / 2
        boxes.append((u - r, u + r, s, t, t - r))
        m = 0.3 if edge else 0.0
        cuts_u |= {u - r - m, u - r, u + r, u + r + m}
        cuts_z |= {s - m, s, t - r, t + m if edge else t + 0.05}
    for a, b, _m in bands:
        cuts_u |= {a, b}
    us, zs = sorted(v for v in cuts_u if 0 <= v <= width), sorted(v for v in cuts_z if z0 <= v <= z1)
    out = np.cross(np.subtract(at(1.0, z0, 0), at(0.0, z0, 0)), np.subtract(at(0.0, z1, 0), at(0.0, z0, 0)))
    if np.dot(out, np.subtract(at(0.0, z0, 0), at(0.0, z0, 1.0))) < 0:
        out = -out
    P = lambda *q: [at(u, z, 0) for u, z in q]                                                      # noqa: E731
    for u0, u1 in zip(us, us[1:]):
        for a, b in zip(zs, zs[1:]):
            um, zm = (u0 + u1) / 2, (a + b) / 2
            hole = next((h for h in boxes if h[0] < um < h[1] and h[2] < zm < h[3] + (0.3 if edge else 0.05)), None)
            m = next((q for c, d, q in bands if c < um < d), mat)
            if edge and any(h[0] - 0.3 < um < h[1] + 0.3 and h[2] - 0.3 < zm < h[3] + 0.3 for h in boxes):
                m = edge
            if hole is None:
                poly(mesh, P((u0, a), (u1, a), (u1, b), (u0, b)), m, out)
            elif zm > hole[4]:                                  # beside and over the arch
                c, r = (hole[0] + hole[1]) / 2, (hole[1] - hole[0]) / 2
                t = np.linspace(0, math.pi, 9)
                for t0, t1 in zip(t, t[1:]):
                    p0, p1 = (c + r * math.cos(t0), hole[4] + r * math.sin(t0)), (c + r * math.cos(t1), hole[4] + r * math.sin(t1))
                    poly(mesh, P(p1, p0, (p0[0], b), (p1[0], b)), m, out)
    for u0, u1, s, _t, spring in boxes:
        c, r = (u0 + u1) / 2, (u1 - u0) / 2
        t = np.linspace(0, math.pi, 9)
        line = [(u0, s), (u1, s)] + [(c + r * math.cos(v), spring + r * math.sin(v)) for v in t]
        deep, mid = through or depth, np.array(at(c, (s + spring) / 2, 0))
        for p, q in zip(line, line[1:] + line[:1]):
            if math.dist(p, q) > 1e-6:
                a, b = np.array(at(*p, 0)), np.array(at(*q, 0))
                wide = lambda v: at(v[0] + splay * (v[0] - c) / r, v[1] + splay * max(0.0, v[1] - spring) / r, deep)   # noqa: E731
                poly(mesh, [a, b, wide(q), wide(p)], edge or mat, mid - (a + b) / 2)
        if through is None:
            poly(mesh, [at(*p, deep) for p in line], "ged_glass", out)
            for a, b in (((c - 0.04, s), (c + 0.04, spring + r)), ((u0, spring - 0.04), (u1, spring + 0.04))):
                poly(mesh, [at(a[0], a[1], deep - 0.05), at(b[0], a[1], deep - 0.05), at(b[0], b[1], deep - 0.05),
                            at(a[0], b[1], deep - 0.05)], "ged_frame", out)


def railing(mesh, line, z, mat="ged_steel", step=2.0, height=1.1, rails=(1.1, 0.62), r=0.03):
    """Posts and rails along a line; z: the ground's height at each of its points."""
    p, z = np.asarray(line, np.float64), np.asarray(z, np.float64)
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    t = np.linspace(0, s[-1], max(2, int(round(s[-1] / step)) + 1))
    q = np.column_stack((np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1]), np.interp(t, s, z)))
    for a in q:
        mesh.tube(a - (0, 0, 0.3), a + (0, 0, height), r, r, mat, n=4)
    for h in rails:
        for a, b in zip(q, q[1:]):
            mesh.tube(a + (0, 0, h), b + (0, 0, h), r * 0.8, r * 0.8, mat, n=4)


# ---------------------------------------------------------------- the tower
def tower(vis, col, tri):
    lo, c = tri[:, :, 2].min(1), tri.mean(1)
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    flat = np.abs(n[:, 2]) > 0.7 * (np.linalg.norm(n, axis=1) + 1e-9)
    turret = (tri[:, :, 0].min(1) > 708.8) & (tri[:, :, 0].max(1) < 713.6) & (tri[:, :, 1].min(1) > -39.0) & (c[:, 2] < 150.5)
    upper = lo > CORNICE_Z - 0.12
    lantern = (tri[:, :, 2].min(1) > DECK_Z + 1.2) | ((c[:, 2] > DECK_Z + 1.2) & (np.hypot(*(c[:, :2] - (710.9, -38.8)).T) < 3))
    deck = flat & (c[:, 2] > DECK_Z - 0.2) & (c[:, 2] < DECK_Z + 0.2)
    add_tri(vis, tri[(upper & ~lantern & ~deck) | (turret & ~upper & ~flat)], "ged_brick")
    add_tri(vis, tri[deck & upper], "ged_deck")
    add_tri(vis, tri[lantern], "ged_roof")
    # the lowest storey, leaning in from 8.76 m at 138.2 to 8.04 m under the cornice
    head, foot = scaled(RING, 0.98), scaled(RING, 1.068)
    zf = 138.2
    for i in range(8):
        j = (i + 1) % 8
        a0, b0, a1, b1 = foot[i], foot[j], head[i], head[j]
        mid = math.degrees(math.atan2(*((a1 + b1) / 2 - CENTRE)[::-1])) % 360
        L = np.linalg.norm(b0 - a0)
        inn = CENTRE - (a1 + b1) / 2
        inn = inn / np.linalg.norm(inn)

        def at(u, z, d, a0=a0, b0=b0, a1=a1, b1=b1, L=L, inn=inn):
            k = (z - zf) / (CORNICE_Z - zf)
            p = (a0 + (a1 - a0) * k) + ((b0 + (b1 - b0) * k) - (a0 + (a1 - a0) * k)) * (u / L) + inn * d
            return [p[0], p[1], z]
        # east: the door of the yard (the city's model: 1.8 m wide, to 145.7); north: the stair turret stands there
        hole = [(L / 2, 1.8, 141.0, 145.6)] if mid > 330 else [] if 60 < mid < 85 else [(L / 2, 1.05, 143.4, 145.2)]
        pierced(vis, at, L, zf, CORNICE_Z - 0.25, hole, "ged_brick", 0.55)
    prism(vis, scaled(RING, 1.025), scaled(RING, 1.02), CORNICE_Z - 0.25, CORNICE_Z, "ged_brick", top="ged_brick")
    prism(vis, scaled(RING, 1.17), scaled(RING, 1.085), FOOT_Z, PLINTH_Z - 0.25, "ged_stone")
    prism(vis, scaled(RING, 1.085), scaled(RING, 1.03), PLINTH_Z - 0.25, PLINTH_Z, "ged_stone")
    turret_foot = np.array([(709.2, -38.5), (709.2, -36.0), (710.3, -34.4), (712.0, -34.1), (713.3, -35.2), (713.3, -38.5)])
    prism(vis, turret_foot, turret_foot, FOOT_Z, 139.2, "ged_stone", top="ged_stone")
    prism(vis, scaled(RING, 0.79), scaled(RING, 0.73), CORNICE_Z, DECK_Z - 0.1, "ged_dark")
    for z, k in ((CORNICE_Z + 0.02, 0.98), (151.3, 0.95)):      # floors, so that no storey is seen through
        poly(vis, [[*p, z] for p in scaled(RING, k)], "ged_dark", [0, 0, 1])
    # glass in the upper windows, just behind their reveals (the city's model: 0.5 m deep)
    for z0, z1, k in ((146.8, 149.0, 0.79), (151.4, 153.9, 0.765)):
        g = scaled(RING, k + 0.012)
        for i in range(8):
            a, b = g[i], g[(i + 1) % 8]
            m, h = (a + b) / 2, (b - a) / np.linalg.norm(b - a) * 0.6
            out = [*(m - CENTRE), 0]
            poly(vis, [[*(m - h), z0], [*(m + h), z0], [*(m + h), z1], [*(m - h), z1]], "ged_glass", out)
    # the boulders the tower's west foot stands on
    skirt = np.array([(701.2, -40.6), (699.8, -46.0), (700.0, -51.3), (704.2, -52.9), (712.0, -54.2), (715.0, -50.0), (709.0, -43.7)])
    c0 = skirt.mean(0)
    for m in (vis, col):
        prism(m, c0 + (skirt - c0) * 1.07, skirt, FOOT_Z, 139.45, "ged_stone", top="ged_stone")
    pole = CENTRE + (0.0, -2.5)
    vis.tube([*pole, DECK_Z], [*pole, DECK_Z + 11.0], 0.07, 0.04, "bt_white_steel", n=8)
    d = np.array([math.cos(0.6), math.sin(0.6)])                # the flag in a light south-west wind
    xs, up = np.linspace(0, 4.5, 10), DECK_Z + 10.9
    wave = 0.16 * np.sin(xs * 2.2) * (xs / 4.5)
    line = pole + xs[:, None] * d + wave[:, None] * np.array([-d[1], d[0]])
    for k, mat in enumerate(("ged_flag_yellow", "ged_flag_green", "ged_flag_red")):
        a, b = up - 0.9 * k, up - 0.9 * (k + 1)
        for i in range(len(xs) - 1):
            q = [[*line[i], a], [*line[i + 1], a], [*line[i + 1], b], [*line[i], b]]
            for side in (1, -1):
                poly(vis, q, mat, [-d[1] * side, d[0] * side, 0])
    prism(col, scaled(RING, 1.17), scaled(RING, 1.0), FOOT_Z, CORNICE_Z, "ged_stone")
    prism(col, scaled(RING, 1.0), scaled(RING, 0.88), CORNICE_Z, DECK_Z + 1.0, "ged_brick", top="ged_brick")
    prism(col, turret_foot, turret_foot, FOOT_Z, 150.2, "ged_stone", top="ged_stone")


def walls(vis, col, src):
    """The curtain walls round the hilltop and the ruined gate, their tops and widths as scanned."""
    for name, w in src["walls"].items():
        foot = np.asarray(w["foot"]) - 0.8
        for m in (vis, col):
            strip(m, w["line"], w["width"], w["top"], foot, "ged_stone", low=0.12)
    r = np.array(SOUTH_TOWER + SOUTH_TOWER[:1])
    for a, b in zip(r, r[1:]):
        for m in (vis, col):
            strip(m, [a, (a + b) / 2, b], 1.1, [142.35] * 3, [140.4] * 3, "ged_stone")
    for x, y, deg in BENCHES:
        z = src_ground(src, x, y)
        yaw = math.radians(deg)
        box(vis, (x, y), (2.3, 0.28), yaw, z + 0.36, z + 0.45, "ged_wood")
        for s in (-1.7, 1.7):
            box(vis, (x + s * math.cos(yaw), y + s * math.sin(yaw)), (0.07, 0.24), yaw, z - 0.2, z + 0.36, "ged_steel")
    south = src["walls"]["south"]                               # the yard's railing, inside the south wall
    p, t = np.array(south["line"]), np.array(south["top"])
    d = np.gradient(p, axis=0)
    side = np.column_stack((-d[:, 1], d[:, 0])) / np.linalg.norm(d, axis=1)[:, None]
    q = p + side * 1.35
    k = (p[:, 0] > 727) & (p[:, 0] < 797) & (t > 138)
    railing(vis, q[k], [src_ground(src, *v) for v in q[k]])


def src_ground(src, x, y):
    """The scan's bare ground (m), bilinear in the measured 1 m grid."""
    g = src["ground"]
    z = np.asarray(g["z"], np.float64) if not isinstance(g["z"], np.ndarray) else g["z"]
    g["z"] = z
    c, r = np.clip(x - g["x0"], 0, z.shape[1] - 1.001), np.clip(y - g["y0"], 0, z.shape[0] - 1.001)
    i, j = int(r), int(c)
    fr, fc = r - i, c - j
    return float((z[i, j] * (1 - fc) + z[i, j + 1] * fc) * (1 - fr) + (z[i + 1, j] * (1 - fc) + z[i + 1, j + 1] * fc) * fr)


# ---------------------------------------------------------------- the palace ruin
def palace(vis, col):
    solid = [np.array(r) for r, _z in PALACE]
    for w, (ring, top) in enumerate(PALACE):
        ring = np.array(ring)
        c = ring.mean(0)
        area = np.dot(ring[:, 0], np.roll(ring[:, 1], -1)) - np.dot(ring[:, 1], np.roll(ring[:, 0], -1))
        if area < 0:
            ring = ring[::-1]                                   # counter-clockwise: outside is on the right
        for a, b in zip(ring, np.roll(ring, -1, axis=0)):
            L = float(np.linalg.norm(b - a))
            if L < 0.05:
                continue
            u = (b - a) / L
            out = np.array([u[1], -u[0]])
            probe = (a + b) / 2 + out * 0.3
            z0 = PALACE_FOOT
            for k, q in enumerate(solid):                       # a neighbouring wall covers the lower part of this face
                if k != w and inside(q, probe):
                    z0 = max(z0, PALACE[k][1] - 0.05)
            if inside(np.array(PALACE_ROOF[0]), probe):
                z0 = max(z0, PALACE_ROOF[1] - 0.05)
            if z0 >= top - 0.06:
                continue

            def at(s, z, d, a=a, u=u, out=out):
                p = a + u * s - out * d
                return [p[0], p[1], z]
            outer = z0 == PALACE_FOOT
            stone = outer and (out[0] > 0.7 or out[1] < -0.7 or (out[1] > 0.7 and w == 0))
            holes = []
            for hw, x, y, wide, sill, high in PALACE_HOLES:
                s = float(np.dot(np.array([x, y]) - a, u))
                if hw != w or not wide < s < L - wide:
                    continue
                d = -float(np.dot(np.array([x, y]) - a, out))
                if outer and abs(d) < 0.6:                      # the outer face
                    holes.append((s, wide, sill, sill + high))
                elif not outer and d > 1.0:                     # the same hole on the inner face
                    holes.append((s, wide + 1.7, sill, sill + high + 0.85))
            corner = [min(math.dist(p, q) for q in PALACE_CORNERS) < 0.1 for p in (a, b)]
            bands = [v for v, k in (((0.0, 1.1, "ged_brick"), corner[0]), ((L - 1.1, L, "ged_brick"), corner[1])) if k and L > 2.5]
            bands = bands if stone else []
            if holes and outer and out[1] > 0.7:                # the north hole: right through to the sky
                pierced(vis, at, L, z0, top, holes, "ged_rubble", 0.8, edge="ged_brick", bands=bands, through=3.95, splay=0.85)
            elif holes and outer:
                pierced(vis, at, L, z0, top, holes, "ged_rubble", 1.2, edge="ged_brick", bands=bands)
            elif holes and out[1] < -0.7:
                pierced(vis, at, L, z0, top, holes, "ged_brick", 0.05, through=0.02)
            else:
                pierced(vis, at, L, z0, top, [], "ged_rubble" if stone else "ged_brick", 0.5, bands=bands)
        cap = c + (ring - c) * (1 + 0.25 / np.linalg.norm(ring - c, axis=1))[:, None]
        prism(vis, cap, cap, top, top + 0.14, "ged_cap", top="ged_cap")
        poly(vis, [[*p, top] for p in cap], "ged_cap", [0, 0, -1])
        prism(col, ring, ring, PALACE_FOOT, top, "ged_stone", top="ged_stone")
    ring, z = PALACE_ROOF
    fan(vis, ring, z, "ged_cap")
    fan(col, ring, z, "ged_stone")
    # the grey footing the walls stand on, to the east and south (panorama 52)
    foot = [(812.6, -0.6), (814.1, -6.0), (817.3, -21.2), (817.6, -28.0), (817.3, -37.9), (798.5, -38.2)]
    strip(vis, foot, 1.1, [133.9, 134.4, 135.2, 135.5, 136.6, 138.0], [129.5, 130, 131, 131.5, 132.5, 134.5], "ged_stone")


def inside(ring, p):
    x, y = p
    a, b = np.asarray(ring), np.roll(ring, -1, axis=0)
    k = (a[:, 1] > y) != (b[:, 1] > y)
    return bool(np.sum(x < (b[k, 0] - a[k, 0]) * (y - a[k, 1]) / (b[k, 1] - a[k, 1]) + a[k, 0]) % 2)


def fan(mesh, ring, z, mat):
    """A flat roof over an outline that bends in a little: triangles from its middle."""
    r = np.array(ring)
    c = r.mean(0)
    for a, b in zip(r, np.roll(r, -1, axis=0)):
        poly(mesh, [[*c, z], [*a, z], [*b, z]], mat, [0, 0, 1])


# ---------------------------------------------------------------- funicular, stairs, foot wall
def lift(vis, col, src):
    t = src["track"]
    p, z = np.array(t["line"]), np.array(t["top"])
    d = (p[-1] - p[0]) / np.linalg.norm(p[-1] - p[0])
    side = np.array([-d[1], d[0]])
    q = np.column_stack((p, z))
    up = lambda s, h: q + np.array([*(side * s), h])                                                # noqa: E731
    for s, w, h, mat in ((-0.95, 0.35, 0.55, "ged_slab"), (0.95, 0.35, 0.55, "ged_slab")):
        r = up(s, 0.0)
        for a, b in zip(r, r[1:]):
            beam(vis, a, b, w, h, mat)
        r = up(s * 0.68, 0.16)
        for a, b in zip(r, r[1:]):
            beam(vis, a, b, 0.07, 0.16, "ged_steel")
    s_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    for v in np.arange(0.6, s_[-1], 1.2):                       # ties
        m = np.array([np.interp(v, s_, q[:, k]) for k in range(3)])
        beam(vis, m + [*(side * -1.0), -0.12], m + [*(side * 1.0), -0.12], 0.18, 0.2, "ged_steel")
    for v in np.arange(4.0, s_[-1] - 2, 7.5):                   # piers down to the slope
        m = np.array([np.interp(v, s_, q[:, k]) for k in range(3)])
        box(vis, m[:2], (0.35, 1.1), math.atan2(d[1], d[0]), src_ground(src, *m[:2]) - 0.9, m[2] - 0.4, "ged_slab")
    r = up(-1.75, -0.05)                                        # the walkway's grating and rail, on the east
    for a, b in zip(r, r[1:]):
        beam(vis, a, b, 0.8, 0.08, "ged_steel")
    railing(vis, r[:, :2] - side * 0.4, r[:, 2], step=2.5)
    for m0, m1 in zip(q[:-1:4], q[4::4]):                       # its collision: one box per 8 m
        beam(col, m0, m1, 2.4, 1.2, "ged_slab")
    # the car, a third of the way up
    v = s_[-1] * 0.36
    m = np.array([np.interp(v, s_, q[:, k]) for k in range(3)])
    yaw = math.atan2(d[1], d[0])
    slope = (z[-1] - z[0]) / np.linalg.norm(p[-1] - p[0])
    box(vis, m[:2], (1.7, 1.05), yaw, m[2] + 0.2 - 1.7 * slope * 0.3, m[2] + 1.45, "ged_sheet")
    box(vis, m[:2], (1.62, 1.0), yaw, m[2] + 1.45, m[2] + 2.85, "ged_glass")
    box(vis, m[:2], (1.75, 1.08), yaw, m[2] + 2.85, m[2] + 3.0, "ged_sheet")
    # the upper station: a glass hall on posts under a pale roof that falls to the yard
    st = STATION
    c = st.mean(0)
    for k in (vis, col):
        prism(k, st, st, 128.0, YARD_Z + 0.02, "ged_slab", top="ged_slab")
    roof = c + (st - c) * 1.12
    zr = [139.0, 139.0, 138.55, 138.55]
    for o, up_ in ((0.0, 1), (-0.28, -1)):
        poly(vis, [[*a, b + o] for a, b in zip(roof, zr)], "ged_sheet", [0, 0, up_])
    for i in range(4):
        j = (i + 1) % 4
        o = [*((roof[i] + roof[j]) / 2 - c), 0]
        poly(vis, [[*roof[i], zr[i] - 0.28], [*roof[j], zr[j] - 0.28], [*roof[j], zr[j]], [*roof[i], zr[i]]], "ged_sheet", o)
        n = 4 if i % 2 else 2
        for k in range(n):
            a, b = st[i] + (st[j] - st[i]) * k / n, st[i] + (st[j] - st[i]) * (k + 1) / n
            za = zr[i] + (zr[j] - zr[i]) * k / n - 0.28
            box(vis, a, (0.07, 0.07), 0.0, YARD_Z, za, "ged_steel")
            if i != 2:                                          # (open to the yard)
                for s in (1, -1):
                    poly(vis, [[*a, YARD_Z + 0.1], [*b, YARD_Z + 0.1], [*b, zr[j] - 0.3], [*a, za]], "ged_glass", [v * s for v in o])
        if i != 2:
            strip(col, [st[i], (st[i] + st[j]) / 2, st[j]], 0.15, [138.5] * 3, [YARD_Z] * 3, "ged_slab")
    stairs(vis, col, src)
    foot_wall(vis, col, src)
    # the old cobbled way's railing on its outer side, and the one over the north slope
    for name, i0, i1, off in (("path_old", 9, 20, 1.75), ("path_main", 13, 18, -2.0)):
        a = np.array(src[name][i0:i1 + 1])
        g = np.gradient(a, axis=0)
        w = np.column_stack((-g[:, 1], g[:, 0])) / np.linalg.norm(g, axis=1)[:, None]
        a = a + w * off
        fine = np.vstack([a[k] + (a[k + 1] - a[k]) * np.linspace(0, 1, 5)[:-1, None] for k in range(len(a) - 1)] + [a[-1:]])
        railing(vis, fine, [src_ground(src, *v) for v in fine])


def stairs(vis, col, src):
    """The wooden stairs from the gate up to the yard: a tread every 17 cm of height, 1.8 m wide, with landings."""
    p, z = np.array(src["stairs"]["line"]), np.array(src["stairs"]["top"])
    half = 0.95
    for i in range(len(p) - 1):
        a, b = p[i], p[i + 1]
        L = float(np.linalg.norm(b - a))
        d = (b - a) / L
        s = np.array([-d[1], d[0]])
        e = min(half, L / 2 - 0.05)                             # the landings at both ends
        n = max(1, int(round((z[i + 1] - z[i]) / 0.17)))
        run = (L - 2 * e) / n
        at = lambda u, v: a + d * u + s * v                                                         # noqa: E731
        for k in range(n):
            u, h = e + run * k, z[i] + (z[i + 1] - z[i]) * (k + 1) / n
            ring = [at(u, -half), at(u + run + 0.03, -half), at(u + run + 0.03, half), at(u, half)]
            prism(vis, ring, ring, h - 0.06, h, "ged_wood", top="ged_wood")
        for v in (-half, half):
            beam(vis, [*at(e, v), z[i] + 0.05], [*at(L - e, v), z[i + 1] + 0.05], 0.08, 0.34, "ged_wood")
        box(vis, a, (half + 0.05, half + 0.05), math.atan2(d[1], d[0]), z[i] - 0.14, z[i], "ged_wood")
        for v in (-half, half):
            m = max(2, int(L / 1.6) + 1)
            u = np.linspace(e, L - e, m)
            q = np.column_stack((np.array([at(t, v) for t in u]), np.interp(u, [e, L - e], [z[i], z[i + 1]])))
            for w in q:
                beam(vis, w + (0, 0, 1.08), w + (0.001, 0, 1.08), 0.09, 1.3, "ged_wood")
                box(vis, w[:2], (0.045, 0.045), 0.0, min(src_ground(src, *w[:2]) - 0.4, w[2] - 0.4), w[2] + 1.05, "ged_wood")
            for h in (1.1, 0.7, 0.35):
                beam(vis, q[0] + (0, 0, h), q[-1] + (0, 0, h), 0.06, 0.1, "ged_wood")
        ramp = [[*at(e, -half), z[i]], [*at(L - e, -half), z[i + 1]], [*at(L - e, half), z[i + 1]], [*at(e, half), z[i]]]
        poly(col, ramp, "ged_wood", [0, 0, 1])
        box(col, a, (half, half), math.atan2(d[1], d[0]), z[i] - 0.3, z[i], "ged_wood")
    box(vis, p[-1], (half, half), 0.3, z[-1] - 0.14, z[-1], "ged_wood")


def foot_wall(vis, col, src):
    """The stone wall between the hill's east foot and the road along the Vilnele (panoramas 52 and 61)."""
    p = np.array(FOOT_WALL)
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    t = np.linspace(0, s[-1], int(s[-1] / 4))
    q = np.column_stack((np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])))
    top = np.array([np.clip(src_ground(src, *v) + 1.5, 94.0, FOOT_WALL_Z[1]) for v in q])
    for m in (vis, col):
        strip(m, q, 0.45, top, np.full(len(q), FOOT_WALL_Z[0]) - 0.4, "ged_stone", cap="ged_slab")


def build(tri, src):
    """{shape id: (drawn mesh, collision mesh)}"""
    names()
    out = {k: (vlm.Mesh(), vlm.Mesh()) for k in ("gediminas_hilltop", "gediminas_palace", "gediminas_lift")}
    tower(*out["gediminas_hilltop"], tri)
    walls(*out["gediminas_hilltop"], src)
    palace(*out["gediminas_palace"])
    lift(*out["gediminas_lift"], src)
    return out


# ---------------------------------------------------------------- installing
def _write(path, data):
    with open(path + ".tmp", "wb") as f:
        f.write(data)
    os.replace(path + ".tmp", path)


def _json(path, change):
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    change(d)
    _write(path, json.dumps(d, indent=2, ensure_ascii=False).encode("utf-8"))


def materials(d):
    base = "/levels/beamng_earth/art/shapes/vilnius_lod2/landmarks/"

    def entry(name, stage):
        d[name] = {"name": name, "mapTo": name, "class": "Material", "persistentId": "vilnius-lm-" + name, "version": 1.5,
                   "Stages": [{**stage, "useAnisotropic": True}, {}, {}, {}], "translucentBlendOp": "None"}
    for m in TILED:
        entry(m, {"baseColorMap": base + m + ".color.dds", "normalMap": base + m + ".normal.dds",
                  "roughnessMap": base + m + "_r.data.dds", "metallicFactor": 0.0})
    for m, (rgb, rough, metal) in PLAIN.items():
        entry(m, {"baseColorMap": base + "white.dds", "baseColorFactor": [*rgb, 1.0], "roughnessFactor": rough,
                  "metallicFactor": metal})


def is_photo_part(chunk, tri):
    """The chunk's triangles that belong to something built here."""
    t = np.asarray(tri)
    gone = is_tower(t) if chunk == "vilnius_chunk250__2_-1" else np.zeros(len(t), bool)
    for x0, y0, x1, y1 in PHOTO_PARTS[chunk]:
        gone |= ((t[:, :, 0] > x0) & (t[:, :, 0] < x1) & (t[:, :, 1] > y0) & (t[:, :, 1] < y1)).all(axis=1)
    return gone


def take_out_of_chunk(chunk, check):
    """The photo versions out of the installed chunk and out of the uncut one the shop rooms are cut from."""
    import cdae
    import vilnius_passthroughs as vpt
    note = os.path.join(UNCUT, chunk + ".json")
    paths = [os.path.join(LOD2, chunk + ".cdae")]
    d = None
    if os.path.isfile(note):
        with open(note, encoding="utf-8") as f:
            d = json.load(f)
        if d.get("whole"):
            paths.append(os.path.join(UNCUT, d["whole"]))
    for p in paths:
        P, N, UV, C, T, TM, mats = vpt.chunk_read(p)
        gone = is_photo_part(chunk, np.asarray(P)[np.asarray(T)])
        print("%s: %d of %d triangles are modelled now" % (os.path.basename(p), gone.sum(), len(T)))
        if check or not gone.any():
            continue
        T, TM = np.asarray(T)[~gone], np.asarray(TM)[~gone]
        used, T = np.unique(T, return_inverse=True)
        raw = cdae.encode(P[used].astype(np.float32), T.reshape(-1, 3).astype(np.int32), normals=N[used].astype(np.float32),
                          uvs=UV[used].astype(np.float32), material=mats, tri_materials=TM.astype(np.int32),
                          colors=None if C is None else C[used], close=False, split_drawn=len(used) > cdae.VERTS_MAX)
        out = os.path.splitext(p)[0] + ".cdae"
        if d is not None:
            if p == paths[0]:
                d["cut"] = hashlib.md5(raw).hexdigest()
            else:
                d["whole"] = os.path.basename(out)
        _write(out, raw)
    if d is not None and not check:
        _write(note, json.dumps(d).encode("utf-8"))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    tri = source()
    if len(tri) < 500:
        raise SystemExit("the city's tower was not found (%d triangles)" % len(tri))
    with open(MEASURED, encoding="utf-8") as f:
        src = json.load(f)
    shapes = build(tri, src)
    lm = os.path.join(LOD2, "landmarks")
    places = {}
    for name, (vis, col) in shapes.items():
        P, T, _M, _UV = vis.arrays()
        print("%s: %d triangles drawn, %d for collision, z %.1f to %.1f m"
              % (name, len(T), len(col.arrays()[1]), P[:, 2].min(), P[:, 2].max()))
        lo, hi = P[:, :2].min(0) - 5, P[:, :2].max(0) + 5
        places[name] = dict(origin_m=[round(float(v), 2) for v in lo], size_m=round(float((hi - lo).max()), 2))
        if not a.check:
            _write(os.path.join(lm, name + ".cdae"), vlm.encode_shape(vis, col))
    if not a.check:
        if not os.path.isfile(SOURCE):
            np.savez_compressed(SOURCE, tri=tri)
        write_textures(lm)
        _json(os.path.join(lm, "vilnius_landmark_models.materials.json"), materials)

        def manifest(d):
            have = {e["id"]: e for e in d["landmarks"]}
            at = next((i for i, e in enumerate(d["landmarks"]) if e["id"] == "gediminas_hilltop"), len(d["landmarks"]) - 1)
            for name, place in places.items():
                if name in have:
                    have[name].update(place, version=have[name].get("version", 1) + 1)
                else:
                    at += 1
                    d["landmarks"].insert(at, dict(id=name, file="landmarks/%s.cdae" % name, **place, collide=True, version=1))
        _json(os.path.join(LOD2, "landmarks_manifest.json"), manifest)
    for chunk in PHOTO_PARTS:
        take_out_of_chunk(chunk, a.check)


if __name__ == "__main__":
    main()
