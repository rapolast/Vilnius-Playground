"""build_lt_signs.py: the Vilnius KET sign plates and their mounts (Pass 3), one material (bne_lt_signs).

    python3 tools/build_lt_signs.py --shapes <mod .../art/shapes/beamngEarth/lt_signs> [--previews tmp/previews/lt_signs]
                                    [--only key,key]

Run tools/lt_signs_atlas.py first (it writes lt_signs_layout.json beside the shapes). The geometry is built here, then
loaded into headless Blender (pip bpy 5.3) for the normal check (bmesh's outward recalculation must agree with every
face: 0 inverted) and the Workbench previews; Blender 5.x has no Collada exporter, so the .dae files are written by
build_rail_crossing_props.write_dae (Z up, metres, base00 -> start01, two drawn levels, Colmesh only on posts, frames
and the cantilever: write_dae_nocol() passes an empty collision mesh for the plates and clamps, which writes none).

Conventions (as every other mod prop): FRONT toward -Y, Z up, metres.
  plates  bne_lts_<key>   the plate's centre at the origin, its back face on y = 0, its front at y = -0.015 (a
                          thin slab: front on its KET atlas cell, back and rim on one of three galvanised backs)
  posts   bne_lts_post_galv / _black   a 60 mm tube from z -0.40 to 3.00, axis at (0, +0.03): a plate at the origin
                          is strapped to its front
  frame   bne_lts_frame_100 / _160     two 70 mm posts for a 1.0 / 1.6 m board, axes at y +0.035
  arm     bne_lts_cantilever          a mast at the origin and an arm along +X; plates hang at x = 4.0, z = 5.3
  clamp   bne_lts_clamp / _clamp_s    a channel bar behind a plate and two straps round a pole whose axis is at
                                      y = +0.215 (Pass 1 trolley poles, r 0.17-0.19) / +0.13 (slim poles, r <= 0.1)
  finger  bne_lts_post_oldtown        the Old Town / central RAL 9004 fingerpost: collar, finial, axis at the origin
  blades  bne_lts_kw_<name>_r / _l    pointed blades, two-faced, the flat end at x = +-0.053 from a fingerpost's axis,
                                      the blade's centre line at the origin's height (z 0): rows set z and yaw
"""
import argparse
import hashlib
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_rail_crossing_props as rr      # noqa: E402  (Mesh, write_dae)
import lt_signs_catalog as C                # noqa: E402

MAT = "bne_lt_signs"
MAT_B = "bne_lt_signs_b"                     # atlas page B (round all-KET 2026-12-16): lt_signs_b_*.png / .dds
T = 0.015                                   # plate thickness (m)
LOD_PX = (64, 8)
POST_R, POST_Z0, POST_Z1 = 0.03, -0.40, 3.00
FRAME_R, FRAME_H = 0.035, 3.20
MAST_H, ARM_Z, ARM_L, ARM_HANG = 6.40, 5.90, 5.00, (4.0, 5.30)
CLAMP_POLE_R, CLAMP_POLE_Y = 0.185, 0.215      # Pass 1 lt_trolley_pole: r 0.190 at the ground, 0.170 at 2.35 m
CLAMP_S_R, CLAMP_S_Y = 0.10, 0.13               # slim street-light / utility poles
OLD_R, OLD_Z1 = 0.045, 3.05                     # the Old Town fingerpost (RAL 9004, collar + finial)
BLADE_X0 = OLD_R + 0.008                        # a blade's flat end, off the fingerpost's axis
TEX_DIR = "/levels/beamng_earth/art/shapes/beamngEarth/lt_signs"


def write_dae_nocol(path, name, lods, col=None):
    """write_dae with an optional collision mesh: col=None writes no Colmesh node at all (plates, clamps)."""
    rr.write_dae(path, name, lods, col if col is not None else rr.Mesh())


# ---------------------------------------------------------------- outlines (x right, z up), centred, w x h
def _rounded(poly, r, segs):
    """Round a convex polygon's corners (radius r, segs per corner)."""
    out = []
    n = len(poly)
    for i in range(n):
        p0, p1, p2 = np.array(poly[i - 1]), np.array(poly[i]), np.array(poly[(i + 1) % n])
        a, b = p0 - p1, p2 - p1
        a /= np.linalg.norm(a)
        b /= np.linalg.norm(b)
        half = math.acos(max(-1.0, min(1.0, float(a @ b)))) / 2
        d = r / math.tan(half)
        c = p1 + (a + b) / np.linalg.norm(a + b) * (r / math.sin(half))
        s, e = p1 + a * d, p1 + b * d
        a0, a1 = math.atan2(s[1] - c[1], s[0] - c[0]), math.atan2(e[1] - c[1], e[0] - c[0])
        while a1 - a0 > math.pi:
            a1 -= 2 * math.pi
        while a0 - a1 > math.pi:
            a1 += 2 * math.pi
        for k in range(segs + 1):
            t = a0 + (a1 - a0) * k / segs
            out.append((c[0] + r * math.cos(t), c[1] + r * math.sin(t)))
    return out


def outline(shape, w, h, lod):
    segs = 4 if lod == 0 else 1
    if shape == "circle":
        n = 40 if lod == 0 else 12
        pts = [(w / 2 * math.cos(2 * math.pi * i / n), h / 2 * math.sin(2 * math.pi * i / n)) for i in range(n)]
    elif shape == "oct":
        pts = [(w / 2 * math.cos(math.pi / 8 + math.pi / 4 * i), h / 2 * math.sin(math.pi / 8 + math.pi / 4 * i))
               for i in range(8)]
        pts = _rounded(pts, 0.012 * w, segs) if lod == 0 else pts
    elif shape == "tri":
        pts = _rounded([(-w / 2, -h / 2), (w / 2, -h / 2), (0, h / 2)], 0.06 * w, segs) if lod == 0 else \
            [(-w / 2, -h / 2), (w / 2, -h / 2), (0, h / 2)]
    elif shape == "tri_inv":
        pts = _rounded([(-w / 2, h / 2), (0, -h / 2), (w / 2, h / 2)], 0.06 * w, segs) if lod == 0 else \
            [(-w / 2, h / 2), (0, -h / 2), (w / 2, h / 2)]
    elif shape == "diamond":
        pts = [(0, -h / 2), (w / 2, 0), (0, h / 2), (-w / 2, 0)]
        pts = _rounded(pts, 0.03 * w, segs) if lod == 0 else pts
    else:  # rect
        pts = [(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)]
        pts = _rounded(pts, min(w, h) * 0.04, segs) if lod == 0 else pts
    # the rounding's and the ellipse's extents can fall short of w x h: rescale to the exact box
    xs, zs = [p[0] for p in pts], [p[1] for p in pts]
    sx, sz = w / (max(xs) - min(xs)), h / (max(zs) - min(zs))
    cx, cz = (max(xs) + min(xs)) / 2, (max(zs) + min(zs)) / 2
    pts = [((x - cx) * sx, (z - cz) * sz) for x, z in pts]
    # counter-clockwise seen from the front (-Y): x right, z up -> seen from -Y, ccw in (x, z)
    area = sum(pts[i - 1][0] * pts[i][1] - pts[i][0] * pts[i - 1][1] for i in range(len(pts)))
    return pts if area > 0 else pts[::-1]


def _uvmap(rect, w, h):
    u0, v0, u1, v1 = rect
    return lambda x, z: (u0 + (x / w + 0.5) * (u1 - u0), v0 + (z / h + 0.5) * (v1 - v0))


def plate_mesh(shape, w, h, face_uv, back_uv, lod, mat=MAT, mask=None):
    if shape == "mask":
        return mask_mesh(w, h, face_uv, back_uv, lod, mat, mask)
    m = rr.Mesh()
    pts = outline(shape, w, h, lod)
    fu, bu = _uvmap(face_uv, w, h), _uvmap(back_uv, w, h)
    # front at y = -T, facing -Y: (x, z) ccw seen from -Y means the 3D order (x, -T, z) gives normal -Y
    front = [(x, -T, z) for x, z in pts]
    m.face(mat, front[::-1], [fu(x, z) for x, z in pts][::-1]) if _normal(front)[1] > 0 else \
        m.face(mat, front, [fu(x, z) for x, z in pts])
    back = [(x, 0.0, z) for x, z in pts]
    # the back seen from +Y: mirror the drawing so the galvanised grain is not reversed (no lettering there)
    if _normal(back)[1] < 0:
        back = back[::-1]
    m.face(mat, back, [bu(-p[0], p[2]) for p in back])
    if lod == 0:
        n = len(pts)
        for i in range(n):
            (x0, z0), (x1, z1) = pts[i], pts[(i + 1) % n]
            q = [(x0, -T, z0), (x1, -T, z1), (x1, 0.0, z1), (x0, 0.0, z0)]
            nrm = _normal(q)
            mid = np.array([(x0 + x1) / 2, 0, (z0 + z1) / 2])
            if nrm @ mid < 0:
                q = q[::-1]
            m.face(mat, q, [_uv_center(back_uv)] * 4)
    return m


def mask_mesh(w, h, face_uv, back_uv, lod, mat, bands):
    """A cut-out plate (crossbucks, delineator strips): the drawing's alpha outline as convex trapezoids
    (lt_signs_atlas.mask_bands), front at y = -T, back at y = 0; LOD 1 keeps every second band."""
    m = rr.Mesh()
    fu, bu = _uvmap(face_uv, w, h), _uvmap(back_uv, w, h)
    bands = bands or [[-h / 2, h / 2, [[-w / 2, w / 2, -w / 2, w / 2]]]]
    if lod:                                       # merge band pairs (same trapezoid count) for the far LOD
        merged, i = [], 0
        while i < len(bands):
            a = bands[i]
            b = bands[i + 1] if i + 1 < len(bands) else None
            if b is not None and len(a[2]) == len(b[2]) and abs(a[0] - b[1]) < 1e-6:
                merged.append([b[0], a[1], [[ta[0], ta[1], tb[2], tb[3]] for ta, tb in zip(a[2], b[2])]])
                i += 2
            else:
                merged.append(a)
                i += 1
        bands = merged
    for z0, z1, traps in bands:
        for xa0, xa1, xb0, xb1 in traps:       # xa: at z1 (top), xb: at z0 (bottom)
            if max(xa1 - xa0, xb1 - xb0) < 1e-4:
                continue
            q = [(xb0, z0), (xb1, z0), (xa1, z1), (xa0, z1)]            # ccw seen from -Y in (x, z)
            front = [(x, -T, z) for x, z in q]
            if _normal(front)[1] > 0:
                front, q = front[::-1], q[::-1]
            m.face(mat, front, [fu(x, z) for x, z in q])
            back = [(x, 0.0, z) for x, z in q]
            if _normal(back)[1] < 0:
                back = back[::-1]
            m.face(mat, back, [bu(-p[0], p[2]) for p in back])
    return m


def _normal(pts):
    p = [np.asarray(q, float) for q in pts]
    n = np.cross(p[1] - p[0], p[2] - p[0])
    return n / max(np.linalg.norm(n), 1e-12)


def _uv_center(rect):
    return ((rect[0] + rect[2]) / 2, (rect[1] + rect[3]) / 2)


def tube(m, x, y, z0, z1, r, segs, uv, caps=True):
    """An upright tube with its UVs in a swatch cell (u round, v up)."""
    u0, v0, u1, v1 = uv
    ring = [(x + r * math.cos(2 * math.pi * i / segs), y + r * math.sin(2 * math.pi * i / segs)) for i in range(segs)]
    for i in range(segs):
        (ax, ay), (bx, by) = ring[i], ring[(i + 1) % segs]
        ua, ub = u0 + (u1 - u0) * i / segs, u0 + (u1 - u0) * (i + 1) / segs
        m.face(MAT, [(ax, ay, z0), (bx, by, z0), (bx, by, z1), (ax, ay, z1)], [(ua, v0), (ub, v0), (ub, v1), (ua, v1)])
    c = _uv_center(uv)
    if caps:
        m.face(MAT, [(px, py, z1) for px, py in ring], [c] * segs)
        m.face(MAT, [(px, py, z0) for px, py in reversed(ring)], [c] * segs)


def box(m, c, half, uv):
    """An axis-aligned box, every face on the swatch's centre (posts' rails, clamp bars)."""
    cx, cy, cz = c
    hx, hy, hz = half
    v = lambda sx, sy, sz: (cx + sx * hx, cy + sy * hy, cz + sz * hz)
    cc = _uv_center(uv)
    for a, b, d, e in (((-1, -1, -1), (-1, -1, 1), (-1, 1, 1), (-1, 1, -1)),
                       ((1, -1, -1), (1, 1, -1), (1, 1, 1), (1, -1, 1)),
                       ((-1, -1, -1), (1, -1, -1), (1, -1, 1), (-1, -1, 1)),
                       ((-1, 1, -1), (-1, 1, 1), (1, 1, 1), (1, 1, -1)),
                       ((-1, -1, -1), (-1, 1, -1), (1, 1, -1), (1, -1, -1)),
                       ((-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1))):
        m.face(MAT, [v(*a), v(*b), v(*d), v(*e)], [cc] * 4)


def colbox(c, half):
    m = rr.Mesh()
    box(m, c, half, (0, 0, 0, 0))
    return m


def blade_mesh(c, tip_cell, lod):
    """A right-pointing blade (tip toward +X), two-faced, centred on y = 0 and z = 0."""
    m = rr.Mesh()
    H, W, E, TP, TT = c["h_m"], c["w_m"], C.BLADE_END, C.BLADE_TIP, C.BLADE_T
    x0, x1 = BLADE_X0, BLADE_X0 + E
    x2, x3 = x1 + W, x1 + W + TP
    u0, v0, u1, v1 = c["uv"]
    tx, ty, tw, th = tip_cell["cell_px"]
    N = 4096.0
    tv = lambda z: 1 - (ty + th - 8 - (z / H + 0.5) * (th - 16)) / N
    te = lambda x: (tx + 8 + (x - x0) / E * 48) / N
    tt = lambda x: (tx + 64 + (x - x2) / TP * 186) / N
    bu_f = lambda x: u0 + (x - x1) / W * (u1 - u0)
    bu_b = lambda x: u1 - (x - x1) / W * (u1 - u0)
    bv = lambda z: v0 + (z / H + 0.5) * (v1 - v0)
    for y, sgn in ((-TT / 2, -1), (TT / 2, 1)):
        bu = bu_f if sgn < 0 else bu_b
        quads = [([(x0, -H / 2), (x1, -H / 2), (x1, H / 2), (x0, H / 2)], lambda x, z: (te(x), tv(z))),
                 ([(x1, -H / 2), (x2, -H / 2), (x2, H / 2), (x1, H / 2)], lambda x, z: (bu(x), bv(z))),
                 ([(x2, -H / 2), (x3, 0.0), (x2, H / 2)], lambda x, z: (tt(x), tv(z)))]
        for pts, uvf in quads:
            p3 = [(x, y, z) for x, z in pts]
            uv = [uvf(x, z) for x, z in pts]
            if (_normal(p3)[1] > 0) != (sgn > 0):
                p3, uv = p3[::-1], uv[::-1]
            m.face(MAT, p3, uv)
    if lod == 0:
        rim = ((tx + 60) / N, tv(0.0))
        ring = [(x0, -H / 2), (x2, -H / 2), (x3, 0.0), (x2, H / 2), (x0, H / 2)]
        for i in range(len(ring)):
            (xa, za), (xb, zb) = ring[i], ring[(i + 1) % len(ring)]
            q = [(xa, -TT / 2, za), (xb, -TT / 2, zb), (xb, TT / 2, zb), (xa, TT / 2, za)]
            mid = np.array([(xa + xb) / 2 - (x0 + x3) / 2, 0, (za + zb) / 2])
            if _normal(q) @ mid < 0:
                q = q[::-1]
            m.face(MAT, q, [rim] * 4)
    return m


def turned(m):
    """m turned 180 degrees about Z (a right blade becomes a left one, its back face now the front)."""
    t = rr.Mesh()
    t.p = [np.array([-q[0], -q[1], q[2]]) for q in m.p]
    t.n = [np.array([-q[0], -q[1], q[2]]) for q in m.n]
    t.uv = list(m.uv)
    t.tri = {k: list(v) for k, v in m.tri.items()}
    return t


def ball(m, cz, r, uv, segs=10, rings=6):
    c = _uv_center(uv)
    pts = lambda i, j: (r * math.sin(math.pi * j / rings) * math.cos(2 * math.pi * i / segs),
                        r * math.sin(math.pi * j / rings) * math.sin(2 * math.pi * i / segs),
                        cz + r * math.cos(math.pi * j / rings))
    for j in range(rings):
        for i in range(segs):
            q = [pts(i, j), pts(i, j + 1), pts(i + 1, j + 1), pts(i + 1, j)]
            if j == 0:
                q = [q[0], q[1], q[2]]
            elif j == rings - 1:
                q = [q[0], q[1], q[3]]
            mid = np.mean(np.array(q), 0) - np.array([0, 0, cz])
            if _normal(q) @ mid < 0:
                q = q[::-1]
            m.face(MAT, q, [c] * len(q))


def dome(m, cx, cy, z, r, squash, uv, segs, rings):
    """An upper hemisphere (flattened by squash) closing a tube's top at z."""
    c = _uv_center(uv)
    pt = lambda i, j: (cx + r * math.cos(math.pi / 2 * j / rings) * math.cos(2 * math.pi * i / segs),
                       cy + r * math.cos(math.pi / 2 * j / rings) * math.sin(2 * math.pi * i / segs),
                       z + squash * r * math.sin(math.pi / 2 * j / rings))
    for j in range(rings):
        for i in range(segs):
            q = [pt(i, j), pt(i + 1, j), pt(i + 1, j + 1), pt(i, j + 1)]
            if j == rings - 1:
                q = q[:3]
            m.face(MAT, q, [c] * len(q))


def cone(m, z0, z1, r0, r1, segs, uv):
    c = _uv_center(uv)
    for i in range(segs):
        a0, a1 = 2 * math.pi * i / segs, 2 * math.pi * (i + 1) / segs
        q = [(r0 * math.cos(a0), r0 * math.sin(a0), z0), (r0 * math.cos(a1), r0 * math.sin(a1), z0),
             (r1 * math.cos(a1), r1 * math.sin(a1), z1), (r1 * math.cos(a0), r1 * math.sin(a0), z1)]
        m.face(MAT, q, [c] * 4)


def strut(m, a, b, r, uv):
    """A square bar of half-width r from a to b."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    ln = np.linalg.norm(d)
    u = d / ln
    side = np.cross(u, [0, 0, 1]) if abs(u[2]) < 0.95 else np.cross(u, [1, 0, 0])
    side /= np.linalg.norm(side)
    k = len(m.uv)
    m.box(MAT, (a + b) / 2, (ln / 2, r, r), axes=np.array([u, side, np.cross(u, side)]))
    for i in range(k, len(m.uv)):
        m.uv[i] = _uv_center(uv)


TALL_Z1 = 4.40                                   # tall arterial posts
XTALL_Z1 = 5.20                                  # (2026-12-16) 4-plate posts: the lowest plate still >= 2.0 m
HEAVY = dict(mast=7.40, chord_lo=6.55, chord_hi=7.00, arm=7.5, hang=(3.5, 6.0), hang_z=6.0)
GANTRY = dict(span=11.0, h=7.2, lo=6.45, hi=7.10, depth=0.30, sign_y=-0.36, sign_z=6.2)


def heavy_mounts(L):
    out = {}
    for name, sw, z1 in (("post_tall_galv", "post_galv", TALL_Z1), ("post_tall_black", "post_black", TALL_Z1),
                         ("post_xtall_galv", "post_galv", XTALL_Z1), ("post_xtall_black", "post_black", XTALL_Z1)):
        uv = L[sw]["uv"]
        lods = []
        for px, segs in zip(LOD_PX, (12, 5)):
            m = rr.Mesh()
            tube(m, 0, 0.038, POST_Z0, z1, 0.038, segs, uv)
            tube(m, 0, 0.038, z1, z1 + 0.02, 0.042, segs, uv, caps=False)
            dome(m, 0, 0.038, z1 + 0.02, 0.042, 0.6, uv, segs, 3 if px == LOD_PX[0] else 1)
            lods.append((px, m))
        out["bne_lts_" + name] = (lods, colbox((0, 0.038, (POST_Z0 + z1) / 2), (0.04, 0.04, (z1 - POST_Z0) / 2)))
    uv = L["post_galv"]["uv"]
    H = HEAVY
    lods = []
    for px, segs in zip(LOD_PX, (16, 6)):
        m = rr.Mesh()
        box(m, (0, 0, -0.05), (0.32, 0.32, 0.05), uv)                    # base plate
        cone(m, -0.4, H["mast"], 0.17, 0.12, segs, uv)
        tube(m, 0, 0, H["mast"], H["mast"] + 0.02, 0.13, segs, uv)
        for z in (H["chord_lo"], H["chord_hi"]):
            strut(m, (0.1, 0, z), (H["arm"], 0, z), 0.045, uv)
        if px == LOD_PX[0]:
            n = 8
            for i in range(n):
                x0, x1 = 0.15 + (H["arm"] - 0.2) * i / n, 0.15 + (H["arm"] - 0.2) * (i + 1) / n
                za, zb = (H["chord_lo"], H["chord_hi"]) if i % 2 == 0 else (H["chord_hi"], H["chord_lo"])
                strut(m, (x0, 0, za), (x1, 0, zb), 0.02, uv)
            strut(m, (0.12, 0, H["chord_lo"] - 1.4), (2.2, 0, H["chord_lo"]), 0.035, uv)   # the knee brace
            for hx in H["hang"]:
                strut(m, (hx, -0.06, H["chord_lo"]), (hx, -0.06, H["hang_z"] - 0.5), 0.02, uv)
        lods.append((px, m))
    out["bne_lts_cantilever_heavy"] = (lods, colbox((0, 0, (H["mast"] - 0.4) / 2), (0.17, 0.17, (H["mast"] + 0.4) / 2)))
    G = GANTRY
    lods = []
    for px in LOD_PX:
        m = rr.Mesh()
        col = rr.Mesh()
        for x in (0.0, G["span"]):
            box(m, (x, 0, -0.05), (0.45, 0.45, 0.05), uv)
            for dy in (-G["depth"], G["depth"]):                       # two-leg upright
                strut(m, (x, dy, -0.3), (x, dy, G["h"]), 0.07, uv)
            if px == LOD_PX[0]:
                for k in range(7):
                    z0, z1 = k * G["h"] / 7, (k + 1) * G["h"] / 7
                    strut(m, (x, -G["depth"], z0), (x, G["depth"], z1), 0.025, uv)
            box(col, (x, 0, G["h"] / 2), (0.12, G["depth"] + 0.08, G["h"] / 2 + 0.3), (0, 0, 0, 0))
        for z in (G["lo"], G["hi"]):
            for dy in (-G["depth"], G["depth"]):
                strut(m, (0, dy, z), (G["span"], dy, z), 0.05, uv)
        if px == LOD_PX[0]:
            n = 14
            for i in range(n):
                x0, x1 = G["span"] * i / n, G["span"] * (i + 1) / n
                for dy in (-G["depth"], G["depth"]):
                    za, zb = (G["lo"], G["hi"]) if i % 2 == 0 else (G["hi"], G["lo"])
                    strut(m, (x0, dy, za), (x1, dy, zb), 0.02, uv)
                strut(m, (x1, -G["depth"], G["lo"]), (x1, G["depth"], G["lo"]), 0.018, uv)
        lods.append((px, m))
    out["bne_lts_gantry_portal"] = (lods, col)
    return out


def mounts(L):
    """name: ([(px, Mesh)], collision Mesh or None)"""
    out = {}
    for name, sw in (("post_galv", "post_galv"), ("post_black", "post_black")):
        uv = L[sw]["uv"]
        lods = []
        for px, segs in zip(LOD_PX, (12, 5)):
            m = rr.Mesh()
            tube(m, 0, POST_R, POST_Z0, POST_Z1, POST_R, segs, uv)
            # a domed cap (no bare pipe ends)
            tube(m, 0, POST_R, POST_Z1, POST_Z1 + 0.02, POST_R + 0.004, segs, uv, caps=False)
            dome(m, 0, POST_R, POST_Z1 + 0.02, POST_R + 0.004, 0.6, uv, segs, 3 if px == LOD_PX[0] else 1)
            lods.append((px, m))
        out["bne_lts_" + name] = (lods, colbox((0, POST_R, (POST_Z0 + POST_Z1) / 2),
                                               (POST_R, POST_R, (POST_Z1 - POST_Z0) / 2)))
    for wcm, w in ((100, 1.0), (160, 1.6)):
        uv = L["post_galv"]["uv"]
        lods = []
        xs = (-w / 2 + 0.08, w / 2 - 0.08)
        for px, segs in zip(LOD_PX, (12, 5)):
            m = rr.Mesh()
            for x in xs:
                tube(m, x, FRAME_R, POST_Z0, FRAME_H, FRAME_R, segs, uv)
            if px == LOD_PX[0]:
                for z in (2.15, 2.65):
                    box(m, (0, FRAME_R, z), (w / 2 - 0.08, 0.012, 0.02), uv)
            lods.append((px, m))
        col = rr.Mesh()
        for x in xs:
            box(col, (x, FRAME_R, (POST_Z0 + FRAME_H) / 2), (FRAME_R, FRAME_R, (FRAME_H - POST_Z0) / 2), (0, 0, 0, 0))
        out["bne_lts_frame_%d" % wcm] = (lods, col)
    uv = L["post_galv"]["uv"]
    lods = []
    for px, segs in zip(LOD_PX, (14, 6)):
        m = rr.Mesh()
        tube(m, 0, 0, POST_Z0, MAST_H, 0.10, segs, uv)
        # the arm: a square tube along +X with a diagonal tie
        box(m, (ARM_L / 2, 0, ARM_Z), (ARM_L / 2, 0.05, 0.05), uv)
        if px == LOD_PX[0]:
            box(m, (ARM_HANG[0], 0, (ARM_Z + ARM_HANG[1] + 0.35) / 2), (0.02, 0.02, (ARM_Z - ARM_HANG[1] - 0.35) / 2),
                uv)
            tie = rr.Mesh()
            a, b = np.array([0.1, 0, MAST_H - 0.1]), np.array([ARM_L * 0.55, 0, ARM_Z + 0.05])
            d = b - a
            ln = np.linalg.norm(d)
            ax = np.array([d / ln, [0, 1, 0], np.cross(d / ln, [0, 1, 0])])
            m.box(MAT, (a + b) / 2, (ln / 2, 0.02, 0.02), axes=ax)
            for i in range(len(m.uv) - 24, len(m.uv)):
                m.uv[i] = _uv_center(uv)
        lods.append((px, m))
    out["bne_lts_cantilever"] = (lods, colbox((0, 0, (POST_Z0 + MAST_H) / 2), (0.10, 0.10, (MAST_H - POST_Z0) / 2)))
    # the Old Town fingerpost: RAL 9004, a base collar and a ball finial (as the kit's bollards / black bins)
    uv = L["post_black"]["uv"]
    lods = []
    for px, segs in zip(LOD_PX, (14, 6)):
        m = rr.Mesh()
        tube(m, 0, 0, POST_Z0, OLD_Z1, OLD_R, segs, uv)
        tube(m, 0, 0, -0.05, 0.10, 0.078, segs, uv)
        cone(m, 0.10, 0.17, 0.078, OLD_R + 0.004, segs, uv)
        tube(m, 0, 0, OLD_Z1, OLD_Z1 + 0.03, OLD_R + 0.008, segs, uv)
        if px == LOD_PX[0]:
            tube(m, 0, 0, OLD_Z1 + 0.03, OLD_Z1 + 0.07, 0.022, segs, uv, caps=False)
            ball(m, OLD_Z1 + 0.115, 0.05, uv, segs, 6)
        lods.append((px, m))
    out["bne_lts_post_oldtown"] = (lods, colbox((0, 0, (POST_Z0 + OLD_Z1) / 2), (0.05, 0.05, (OLD_Z1 - POST_Z0) / 2)))
    uv = L["clamp_steel"]["uv"]
    for cname, pr, py in (("clamp", CLAMP_POLE_R, CLAMP_POLE_Y), ("clamp_s", CLAMP_S_R, CLAMP_S_Y)):
        out["bne_lts_" + cname] = (_clamp(uv, pr, py), None)
    return out


def _clamp(uv, pole_r, pole_y):
    lods = []
    for px, segs in zip(LOD_PX, (16, 8)):
        m = rr.Mesh()
        box(m, (0, 0.015, 0), (0.025, 0.015, 0.28), uv)
        for z in (-0.18, 0.18):
            # a strap: a thin open ring round the pole, behind the bar
            r0, r1 = pole_r, pole_r + 0.006
            for i in range(segs):
                a0, a1 = 2 * math.pi * i / segs, 2 * math.pi * (i + 1) / segs
                p = lambda r, a, zz: (r * math.cos(a), pole_y + r * math.sin(a), zz)
                zz0, zz1 = z - 0.015, z + 0.015
                c = _uv_center(uv)
                m.face(MAT, [p(r1, a0, zz0), p(r1, a1, zz0), p(r1, a1, zz1), p(r1, a0, zz1)], [c] * 4)
                m.face(MAT, [p(r0, a0, zz1), p(r0, a1, zz1), p(r0, a1, zz0), p(r0, a0, zz0)], [c] * 4)
                m.face(MAT, [p(r0, a0, zz1), p(r1, a0, zz1), p(r1, a1, zz1), p(r0, a1, zz1)], [c] * 4)
                m.face(MAT, [p(r0, a0, zz0), p(r0, a1, zz0), p(r1, a1, zz0), p(r1, a0, zz0)], [c] * 4)
        lods.append((px, m))
    return lods


def plates(L, only=None, mat=MAT):
    out = {}
    backs = ("back_clean", "back_clamp", "back_grime")
    for key, c in L.items():
        if c.get("role") == "aux" or (only and key not in only):
            continue
        if c.get("role") == "blade":
            tip = L["tip_" + C.BLADES[key][0]]
            r = [(px, blade_mesh(c, tip, i)) for i, px in enumerate(LOD_PX)]
            out["bne_lts_%s_r" % key] = (r, None)
            out["bne_lts_%s_l" % key] = ([(px, turned(mm)) for px, mm in r], None)
            continue
        h = int(hashlib.blake2b(key.encode(), digest_size=2).hexdigest(), 16)
        back = L["board_back" if c["role"] in ("board", "plaque") else backs[h % 3]]["uv"]
        lods = [(px, plate_mesh(c["shape"], c["w_m"], c["h_m"], c["uv"], back, i, mat, c.get("mask")))
                for i, px in enumerate(LOD_PX)]
        out["bne_lts_" + key] = (lods, None)
    return out


PIDS = {MAT: "4c1f3b0e-7a52-5d1e-9b7c-2f6d8e0a1b49", MAT_B: "6a2e9d47-1c3b-5f80-8e4d-93b1c7a2f5e0"}
PREFIXES = {MAT: "lt_signs", MAT_B: "lt_signs_b"}


def write_materials(out):
    """main.materials.json for both atlas pages; each map points at the .dds when it is there (mipmapped BC,
    scripts/vilnius_lt_signs_dds.py), else the .png."""
    mats = {}
    for mat, pre in PREFIXES.items():
        if mat == MAT_B and not os.path.exists(os.path.join(out, pre + "_albedo.png")) \
                and not os.path.exists(os.path.join(out, pre + "_albedo.dds")):
            continue

        def t(kind):
            f = "%s_%s" % (pre, kind)
            return TEX_DIR + "/" + (f + ".dds" if os.path.exists(os.path.join(out, f + ".dds")) else f + ".png")
        mats[mat] = {"name": mat, "mapTo": mat, "class": "Material", "version": 1.5, "persistentId": PIDS[mat],
                     "Stages": [{"baseColorMap": t("albedo"), "normalMap": t("normal"),
                                 "roughnessMap": t("roughness"), "metallicMap": t("metallic"),
                                 "baseColorFactor": [1, 1, 1, 1], "roughnessFactor": 1.0, "metallicFactor": 1.0,
                                 "useAnisotropic": True}, {}, {}, {}]}
    with open(os.path.join(out, "main.materials.json"), "w", encoding="utf-8") as fh:
        json.dump(mats, fh, indent=2)


GROUP_MAX_M = {"sign": 300, "signal_plate": 300, "sub": 200, "judu": 200, "board": 350, "plaque": 120, "blade": 150}
MOUNT_MAX_M = {"cantilever": 600, "cantilever_heavy": 600, "gantry_portal": 600, "post_black": 200, "post_galv": 200,
               "post_xtall_galv": 350, "post_xtall_black": 350}
TREES_START = "-- Vilnius KET street signs"


def trees_entries(manifest):
    """The trees.lua lts_* rows {name, height, max view m}, sorted by name, from lt_signs_manifest.json."""
    out = []
    for name in sorted(manifest):
        v = manifest[name]
        k = name[len("bne_lts_"):]
        if k in MOUNT_MAX_M or not k.startswith("k"):
            far = MOUNT_MAX_M.get(k, 350)
        else:
            far = GROUP_MAX_M.get(v["role"], 300)
            if v["role"] == "sign" and (v.get("w_m") or 0) > 1.2:
                far = 350                                    # wide boards (town names, chevron boards) a bit further
        out.append((k, v["height"], far))
    return out


def write_trees_block(trees, manifest):
    """Rewrite the entry list of the repo trees.lua's KET sign block (between 'for _, a in ipairs({' and '}) do');
    keeps the file's line endings. Returns the number of rows."""
    with open(trees, "rb") as fh:
        raw = fh.read().decode("utf-8")
    crlf = "\r\n" in raw
    text = raw.replace("\r\n", "\n")
    i = text.index(TREES_START)
    a = text.index("for _, a in ipairs({", i) + len("for _, a in ipairs({")
    b = text.index("}) do", a)
    rows = trees_entries(manifest)
    body = ",\n".join("    { '%s', %.3f, %d }" % r for r in rows)
    text = text[:a] + "\n" + body + " " + text[b:]
    with open(trees, "wb") as fh:
        fh.write((text.replace("\n", "\r\n") if crlf else text).encode("utf-8"))
    return len(rows)


# ---------------------------------------------------------------- Blender: normal check + previews
def bpy_check_and_preview(assets, shapes, previews, max_views=None):
    import bpy
    import bmesh
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "BLENDER_WORKBENCH"
    sc.display.shading.light = "STUDIO"
    sc.display.shading.color_type = "TEXTURE"
    sc.display.shading.show_backface_culling = True
    sc.render.resolution_x = sc.render.resolution_y = 384
    sc.render.film_transparent = False
    w = bpy.data.worlds.new("w")
    sc.world = w
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    cam.data.type = "ORTHO"
    sc.collection.objects.link(cam)
    sc.camera = cam
    img = bpy.data.images.load(os.path.join(shapes, "lt_signs_albedo.png"))
    mat = bpy.data.materials.new(MAT)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    tn = nt.nodes.new("ShaderNodeTexImage")
    tn.image = img
    nt.links.new(tn.outputs["Color"], bsdf.inputs["Base Color"])
    mat_b = mat
    if os.path.exists(os.path.join(shapes, "lt_signs_b_albedo.png")):      # page B plates preview with page B
        mat_b = bpy.data.materials.new(MAT_B)
        mat_b.use_nodes = True
        ntb = mat_b.node_tree
        tnb = ntb.nodes.new("ShaderNodeTexImage")
        tnb.image = bpy.data.images.load(os.path.join(shapes, "lt_signs_b_albedo.png"))
        ntb.links.new(tnb.outputs["Color"], ntb.nodes.get("Principled BSDF").inputs["Base Color"])
    report = {}
    iso = []
    for name, (lods, col) in assets.items():
        m = lods[0][1]
        me = bpy.data.meshes.new(name)
        verts = [tuple(map(float, p)) for p in m.p]
        faces = [t for t in [t for _v in m.tri.values() for t in _v]]
        me.from_pydata(verts, [], faces)
        uvl = me.uv_layers.new()
        for poly in me.polygons:
            for li in poly.loop_indices:
                uvl.data[li].uv = tuple(m.uv[me.loops[li].vertex_index])
        me.materials.append(mat_b if MAT_B in m.tri else mat)
        ob = bpy.data.objects.new(name, me)
        sc.collection.objects.link(ob)
        # inverted faces: our normals vs the outward direction from the part's centre (closed convex parts)
        bm = bmesh.new()
        bm.from_mesh(me)
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
        bm.normal_update()
        before = [f.normal.copy() for f in bm.faces]
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bm.normal_update()
        bad = sum(1 for f, n0 in zip(bm.faces, before) if f.normal.dot(n0) < 0)
        bm.free()
        report[name] = {"tris": len(faces), "winding_mismatch": bad}
        if previews:
            d = os.path.join(previews, name.replace("bne_lts_", ""))
            os.makedirs(d, exist_ok=True)
            P = np.array(verts)
            lo, hi = P.min(0), P.max(0)
            cx, cy_, cz = (lo + hi) / 2
            ext = float(np.linalg.norm(hi - lo)) * 1.08 + 0.05
            cam.data.ortho_scale = ext
            from mathutils import Euler, Vector
            views = {"front": (math.pi / 2, 0, 0), "back": (math.pi / 2, 0, math.pi),
                     "side": (math.pi / 2, 0, math.pi / 2), "iso_3_4": (math.radians(65), 0, math.radians(35))}
            centre = Vector((float(cx), float(cy_), float(cz)))
            for vn, rot in list(views.items())[:max_views or 4]:
                fwd = Euler(rot).to_matrix() @ Vector((0, 0, -1))
                cam.location, cam.rotation_euler = centre - fwd * 10, rot
                sc.render.filepath = os.path.join(d, vn + ".png")
                bpy.ops.render.render(write_still=True)
                if vn == "iso_3_4":
                    iso.append((name, sc.render.filepath))
        bpy.data.objects.remove(ob)
        bpy.data.meshes.remove(me)
    return report, iso


ASSEMBLY = [  # (shape, x, y, z, yaw deg): the mounting types as Step 3 will place them
    ("bne_lts_post_oldtown", -2.6, 0, 0, 0),
    ("bne_lts_kw_pilis_r", -2.6, 0, 2.85, 20), ("bne_lts_kw_katedra_l", -2.6, 0, 2.58, -15),
    ("bne_lts_kw_ausros_r", -2.6, 0, 2.31, -35), ("bne_lts_kw_uzupis_l", -2.6, 0, 2.04, 25),
    ("bne_lts_kw_bernardinu_r", -2.6, 0, 1.77, 5),
    ("bne_lts_post_black", -0.4, 0, 0, 0), ("bne_lts_kw_centras_r", -0.4, POST_R, 2.75, 0),
    ("bne_lts_kw_stotis_l", -0.4, POST_R, 2.48, 0), ("bne_lts_kp0", -0.4, 0, 2.15, 0),
    ("bne_lts_post_galv", 1.0, 0, 0, 0), ("bne_lts_k528", 1.0, 0, 2.35, 0), ("bne_lts_kjudu_raudona", 1.0, 0, 1.85, 0),
    ("bne_lts_k333", 1.0, 0, 1.35, 0),
    ("bne_lts_post_black", 2.3, 0, 0, 0), ("bne_lts_k533a", 2.3, 0, 2.35, 0), ("bne_lts_k534a", 2.3, 0.03, 2.35, 180),
    ("POLE", 3.8, 0.215, 0, 0), ("bne_lts_clamp", 3.8, 0, 2.35, 0), ("bne_lts_k329_50", 3.8, 0, 2.35, 0),
    ("bne_lts_clamp", 3.8, 0, 1.70, 0), ("bne_lts_k205", 3.8, 0, 1.70, 0),
    ("bne_lts_frame_160", 6.0, 0, 0, 0), ("bne_lts_kb_a1", 6.0, 0, 2.40, 0),
    ("WALL", 9.0, 0.6, 0, 0), ("bne_lts_kpe0", 8.3, 0.6 - 0.11, 2.6, 0), ("bne_lts_kp5", 9.7, 0.6 - 0.11, 2.6, 0),
]
ASSEMBLY_3 = [
    ("bne_lts_post_tall_galv", -3.0, 0, 0, 0), ("bne_lts_k533a", -3.0, 0, 3.85, 0), ("bne_lts_k534a", -3.0, 0.03, 3.85, 180),
    ("bne_lts_post_tall_black", -1.6, 0, 0, 0), ("bne_lts_k329_70", -1.6, 0, 3.90, 0), ("bne_lts_k325", -1.6, 0, 3.25, 0),
    ("POLE", 0.0, 0.215, 0, 0), ("bne_lts_clamp", 0.0, 0, 3.6, 0), ("bne_lts_k501", 0.0, 0, 3.6, 0),
    ("bne_lts_cantilever_heavy", 1.8, 0.3, 0, 0), ("bne_lts_k508", 1.8 + 3.5, 0.3 - 0.08, 6.0, 0),
    ("bne_lts_k533a", 1.8 + 6.0, 0.3 - 0.08, 6.0, 0),
    ("bne_lts_gantry_portal", 10.5, 1.0, 0, 0), ("bne_lts_kb_portal_a1", 10.5 + 2.6, 1.0 - 0.36, 6.2, 0),
    ("bne_lts_kb_portal_vakarinis", 10.5 + 6.5, 1.0 - 0.36, 6.2, 0), ("bne_lts_k329_110", 10.5 + 9.6, 1.0 - 0.36, 6.0, 0),
]
POLE_DAE_NPY = os.path.join(HERE, "_pole_pts.npy")    # optional: the real Pass 1 pole (points + tris .npy)


def assembly_preview(assets, shapes, path, layout=None, centre=(3.3, 0, 2.0), dist=16, res=(2000, 900)):
    """One Workbench render of every mounting type with plates on it (the Step 2 sign-off picture)."""
    import bpy
    from mathutils import Euler, Vector
    sc = bpy.context.scene
    mat = bpy.data.materials.get(MAT)
    sc.render.resolution_x, sc.render.resolution_y = 1800, 1000
    objs = []
    for name, x, y, z, yaw in (layout or ASSEMBLY):
        if name == "POLE":
            pts, tri = os.environ.get("BNE_LTS_POLE_PTS"), os.environ.get("BNE_LTS_POLE_TRIS")
            if pts and os.path.exists(pts):          # the real Pass 1 trolley pole mesh
                P, Tt = np.load(pts), np.load(tri)
                me = bpy.data.meshes.new("pole")
                me.from_pydata([tuple(map(float, q)) for q in P], [], [tuple(map(int, t)) for t in Tt])
                ob = bpy.data.objects.new("pole", me)
                ob.location = (x, y, 0)
                sc.collection.objects.link(ob)
            else:   # its profile: r 0.19 at the ground to 0.145 at 5.2 m
                bpy.ops.mesh.primitive_cone_add(radius1=0.19, radius2=0.145, depth=5.2, location=(x, y, 2.6))
                ob = bpy.context.active_object
            objs.append(ob)
            continue
        if name == "WALL":
            bpy.ops.mesh.primitive_cube_add(size=1, location=(x, y + 0.3, 2.0))
            ob = bpy.context.active_object
            ob.scale = (3.0, 0.4, 4.0)
            objs.append(ob)
            continue
        m = assets[name][0][0][1]
        me = bpy.data.meshes.new(name + "_asm")
        me.from_pydata([tuple(map(float, p)) for p in m.p], [], [t for _v in m.tri.values() for t in _v])
        uvl = me.uv_layers.new()
        for poly in me.polygons:
            for li in poly.loop_indices:
                uvl.data[li].uv = tuple(m.uv[me.loops[li].vertex_index])
        me.materials.append(mat)
        ob = bpy.data.objects.new(name + "_asm", me)
        ob.location = (x, y, z)
        ob.rotation_euler = (0, 0, math.radians(yaw))
        sc.collection.objects.link(ob)
        objs.append(ob)
    bpy.ops.mesh.primitive_plane_add(size=40, location=(5, 0, 0))
    objs.append(bpy.context.active_object)
    cam = sc.camera
    cam.data.type = "PERSP"
    cam.data.lens = 35
    sc.render.resolution_x, sc.render.resolution_y = res
    rot = (math.radians(82), 0, math.radians(-8))
    centre = Vector(centre)
    cam.rotation_euler = rot
    cam.location = centre - (Euler(rot).to_matrix() @ Vector((0, 0, -1))) * dist
    sc.render.filepath = path
    bpy.ops.render.render(write_still=True)
    for ob in objs:
        bpy.data.objects.remove(ob)


def contact_sheet(iso, path, cols=12):
    from PIL import Image, ImageDraw
    S = 192
    rows = (len(iso) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * S, rows * (S + 16)), (60, 60, 60))
    d = ImageDraw.Draw(sheet)
    for i, (name, p) in enumerate(iso):
        im = Image.open(p).convert("RGB").resize((S, S))
        x, y = (i % cols) * S, (i // cols) * (S + 16)
        sheet.paste(im, (x, y + 16))
        d.text((x + 3, y + 2), name.replace("bne_lts_", ""), fill=(255, 255, 255))
    sheet.save(path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--shapes", required=True)
    ap.add_argument("--previews")
    ap.add_argument("--only")
    ap.add_argument("--no-blender", action="store_true", help="skip the bpy check and previews")
    ap.add_argument("--trees", help="the repo trees.lua: rewrite its lts_* rows from the manifest")
    a = ap.parse_args(argv)
    with open(os.path.join(a.shapes, "lt_signs_layout.json"), encoding="utf-8") as fh:
        L = json.load(fh)["cells"]
    LB = {}
    pb = os.path.join(a.shapes, "lt_signs_b_layout.json")
    if os.path.exists(pb):                       # atlas page B: its plates use bne_lt_signs_b and page B's own backs
        with open(pb, encoding="utf-8") as fh:
            LB = json.load(fh)["cells"]
    only = set(a.only.split(",")) if a.only else None
    assets = plates(L, only)
    assets.update(plates(LB, only, MAT_B))
    if not only:
        assets.update(mounts(L))
        assets.update(heavy_mounts(L))
    manifest = {}
    for name, (lods, col) in assets.items():
        write_dae_nocol(os.path.join(a.shapes, name + ".dae"), name, lods, col)
        m0 = lods[0][1]
        p = np.array(m0.p)
        key = name.replace("bne_lts_", "")
        c = L.get(key) or LB.get(key) or L.get(key[:-2], {})
        manifest[name] = dict(height=round(float(p[:, 2].max()), 3), zmin=round(float(p[:, 2].min()), 3),
                              width=round(float(p[:, 0].max() - p[:, 0].min()), 3), collision=col is not None,
                              tris=[sum(len(t) for t in m.tri.values()) for _, m in lods],
                              shape=c.get("shape"), role=c.get("role", "mount"), code=c.get("code"),
                              w_m=c.get("w_m"), h_m=c.get("h_m"), page=c.get("page", "a"))
    write_materials(a.shapes)
    with open(os.path.join(a.shapes, "lt_signs_manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=1)
    print("[lt signs] %d shapes -> %s" % (len(assets), a.shapes))
    if a.trees and not only:
        print("[lt signs] trees.lua: %d lts_* rows -> %s" % (write_trees_block(a.trees, manifest), a.trees))
    if not a.no_blender:
        report, iso = bpy_check_and_preview(assets, a.shapes, a.previews)
        bad = {k: v for k, v in report.items() if v["winding_mismatch"]}
        with open(os.path.join(a.shapes, "lt_signs_bpy_check.json"), "w") as fh:
            json.dump(report, fh, indent=1)
        print("[lt signs] blender check: %d shapes, %d with inverted faces" % (len(report), len(bad)))
        if a.previews and iso:
            contact_sheet(iso, os.path.join(a.previews, "contact_sheet_iso_signs.png"))
        if a.previews and not only:
            assembly_preview(assets, a.shapes, os.path.join(a.previews, "mounting_assembly.png"))
            assembly_preview(assets, a.shapes, os.path.join(a.previews, "mounting_assembly_3.png"), ASSEMBLY_3,
                             centre=(7.5, 0, 3.6), dist=27, res=(2200, 1000))
        if bad:
            print("  inverted:", bad)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
