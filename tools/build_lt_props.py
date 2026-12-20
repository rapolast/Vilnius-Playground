"""build_lt_props.py: the Vilnius street furniture kit (round 48), generated headlessly with bpy (no Blender UI).

    python3 tools/build_lt_props.py --shapes <lt_props dir> --previews <tmp/previews/street_props> [--only name,...]

Needs `pip install bpy` (Blender 5.x as a module) and, for the Workbench previews, libegl1. Blender 5.x has no Collada
exporter: the geometry, UVs and previews are bpy's; the .dae is written by build_rail_crossing_props.write_dae (the same
writer as every other mod prop: Z up, metres, base00 -> start01, two drawn levels of detail and a Colmesh-1).

Every prop stands on the ground at its origin (z 0), its FRONT toward -Y (the rows' yaw turns it), metric. Bases and
posts run 0.10-0.25 m BELOW z 0 so nothing floats on a slope. One trim sheet (lt_props_trim.py), two materials:
bne_ltp_trim and bne_ltp_glass.
"""
import argparse
import json
import math
import os
import sys
import uuid

import bpy
import bmesh
from mathutils import Vector

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_rail_crossing_props as rr      # noqa: E402  (Mesh, write_dae)
import lt_props_trim as T                   # noqa: E402

TRIM, GLASS = "bne_ltp_trim", "bne_ltp_glass"
TEX_DIR = "/levels/beamng_earth/art/shapes/beamngEarth/lt_props"
LOD_PX = (64, 8)                            # the two drawn levels (as the ads: the nearer one is 64 px and up)


def sw(name):
    return ("sw", name)


def cl(name):
    return ("cell", name)


def D(side=None, top=None, bottom=None, front=None, back=None):
    """A per-face spec chooser by the face's direction."""
    base = side or sw("black9004")

    def pick(n):
        if abs(n.z) > 0.7:
            return (top if n.z > 0 else bottom) or base
        if front and n.y < -0.7:
            return front
        if back and n.y > 0.7:
            return back
        return base
    return pick


def box_vf(c, h, rotz=0.0):
    cx, cy, cz = c
    co, si = math.cos(rotz), math.sin(rotz)
    vs = []
    for sz in (-1, 1):
        for sy in (-1, 1):
            for sx in (-1, 1):
                x, y = sx * h[0], sy * h[1]
                vs.append((cx + x * co - y * si, cy + x * si + y * co, cz + sz * h[2]))
    # vertex index = (sz+1)/2*4 + (sy+1)/2*2 + (sx+1)/2
    f = {"-z": (0, 1, 3, 2), "+z": (4, 6, 7, 5), "-y": (0, 4, 5, 1), "+y": (2, 3, 7, 6), "-x": (0, 2, 6, 4), "+x": (1, 5, 7, 3)}
    return vs, f


def hull_vf(b, t):
    vs = list(b) + list(t)
    f = {"-z": (0, 3, 2, 1), "+z": (4, 5, 6, 7)}
    for i in range(4):
        j = (i + 1) % 4
        f[f"s{i}"] = (i, j, 4 + j, 4 + i)
    return vs, f


def cyl_vf(x, y, z0, z1, r0, r1, segs, caps=True, rot=0.0, axis="z"):
    vs, f = [], {}
    for z, r in ((z0, r0), (z1, r1)):
        for i in range(segs):
            a = rot + 2 * math.pi * i / segs
            u, w = x + r * math.cos(a), y + r * math.sin(a)
            vs.append((u, w, z))
    for i in range(segs):
        j = (i + 1) % segs
        f[f"s{i}"] = (i, j, segs + j, segs + i)
    if caps:
        f["-z"] = tuple(reversed(range(segs)))
        f["+z"] = tuple(range(segs, 2 * segs))
    return vs, f


class P:
    """One prop: a bmesh with shared verts per part, per-face UV specs, a glass material index, a collision mesh."""

    def __init__(self, name):
        self.name = name
        self.bm = bmesh.new()
        self.uvl = self.bm.loops.layers.uv.new("UVMap")
        self.pend = []
        self.col = rr.Mesh(4)
        self.collide = True

    # ---- parts
    def part(self, vs, faces, uv, mat=0, solid=True):
        bm = self.bm
        vv = [bm.verts.new(v) for v in vs]
        fs = []
        for key, idx in faces.items():
            try:
                fs.append(bm.faces.new([vv[i] for i in idx]))
            except ValueError:
                pass
        if solid:
            bmesh.ops.recalc_face_normals(bm, faces=fs)
        for f in fs:
            f.material_index = mat
        self.pend.append((fs, uv))

    def box(self, c, h, uv, rotz=0.0, skip=(), mat=0):
        vs, f = box_vf(c, h, rotz)
        for s in skip:
            f.pop(s, None)
        self.part(vs, f, uv, mat, solid=not skip)
        if skip:        # an open box: orient by hand (every face outward from the centre)
            self._outward(c)

    def hull(self, b, t, uv, mat=0):
        vs, f = hull_vf(b, t)
        self.part(vs, f, uv, mat)

    def cyl(self, x, y, z0, z1, r, segs, uv, r1=None, caps=True, rot=0.0):
        vs, f = cyl_vf(x, y, z0, z1, r, r if r1 is None else r1, segs, caps, rot)
        self.part(vs, f, uv)

    def cylx(self, y, z, x0, x1, r, segs, uv):
        """a cylinder along x (a wheel): built along z then turned."""
        vs, f = cyl_vf(0, 0, x0, x1, r, r, segs)
        vs = [(zz, y + xx, z + yy) for xx, yy, zz in vs]       # (x,y,z) -> axis to x
        self.part(vs, f, uv)

    def cyly(self, x, z, y0, y1, r, segs, uv, r1=None):
        """a cylinder along y (a hydrant's front outlet), from y0 to y1."""
        vs, f = cyl_vf(0, 0, y0, y1, r, r if r1 is None else r1, segs)
        vs = [(x + xx, zz, z + yy) for xx, yy, zz in vs]
        self.part(vs, f, uv)

    def bar(self, a, b, r, uv):
        """a square-section bar of half width r from point a to point b (a bracket's brace, a chain)."""
        a, b = Vector(a), Vector(b)
        d = (b - a).normalized()
        e1 = d.cross(Vector((0, 0, 1)) if abs(d.z) < 0.9 else Vector((1, 0, 0))).normalized() * r
        e2 = d.cross(e1).normalized() * r
        vs = []
        for c in (a, b):
            for s1, s2 in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                vs.append(tuple(c + e1 * s1 + e2 * s2))
        f = {"a": (0, 3, 2, 1), "b": (4, 5, 6, 7)}
        for i in range(4):
            j = (i + 1) % 4
            f[f"s{i}"] = (i, j, 4 + j, 4 + i)
        self.part(vs, f, uv)

    def quad(self, pts, uv, mat=0, both=False):
        """A flat face, counter-clockwise seen from its front."""
        for p in ((pts, list(reversed(pts))) if both else (pts,)):
            self.part(p, {"q": tuple(range(len(p)))}, uv, mat, solid=False)

    def hemi(self, x, y, z, r, segs, rings, uv):
        vs, f = [], {}
        for k in range(rings):
            phi = (math.pi / 2) * k / rings
            for i in range(segs):
                a = 2 * math.pi * i / segs
                vs.append((x + r * math.cos(phi) * math.cos(a), y + r * math.cos(phi) * math.sin(a), z + r * math.sin(phi)))
        vs.append((x, y, z + r))
        top = len(vs) - 1
        for k in range(rings - 1):
            for i in range(segs):
                j = (i + 1) % segs
                f[f"q{k}_{i}"] = (k * segs + i, k * segs + j, (k + 1) * segs + j, (k + 1) * segs + i)
        for i in range(segs):
            f[f"t{i}"] = ((rings - 1) * segs + i, (rings - 1) * segs + (i + 1) % segs, top)
        self.part(vs, f, uv, solid=False)
        # (a skirt below z gives it its closed base; faces ordered counter-clockwise from outside: check below)
        self._outward((x, y, z), faces=self.pend[-1][0])

    def _outward(self, c, faces=None):
        fs = faces if faces is not None else self.pend[-1][0]
        cv = Vector(c)
        for f in fs:
            f.normal_update()
            if f.normal.dot(f.calc_center_median() - cv) < 0:
                f.normal_flip()

    def rot(self, axis, deg):
        """turn the whole prop (rigid), then set it on the ground (lying props)"""
        a = math.radians(deg)
        c, s = math.cos(a), math.sin(a)
        for v in self.bm.verts:
            x, y, z = v.co
            if axis == "y":
                v.co = Vector((x * c + z * s, y, -x * s + z * c))
            else:
                v.co = Vector((x, y * c - z * s, y * s + z * c))
        lo = min(v.co.z for v in self.bm.verts)
        for v in self.bm.verts:
            v.co.z -= lo - 0.01

    # ---- collision (a Colmesh-1: minimal boxes)
    def cbox(self, c, h):
        self.col.box(TRIM, c, h)

    # ---- finish
    def finish(self):
        bm = self.bm
        for fs, uv in self.pend:
            for f in fs:
                if not f.is_valid:
                    continue
                f.normal_update()
                spec = uv(f.normal) if callable(uv) else uv
                _face_uv(f, spec, self.uvl)
        bmesh.ops.triangulate(bm, faces=bm.faces[:])
        return bm


def _face_uv(face, spec, uvl):
    kind = spec[0]
    if kind == "sw":
        u, v = T.swatch_uv(spec[1])
        for lp in face.loops:
            lp[uvl].uv = (u, v)
        return
    n = face.normal
    pts = [lp.vert.co for lp in face.loops]
    if abs(n.z) > 0.7:
        us = [p.x for p in pts]
        vs = [p.y * (1 if n.z > 0 else -1) for p in pts]
    else:
        r = Vector((0, 0, 1)).cross(n)
        r.z = 0
        r.normalize()
        us = [p.dot(r) for p in pts]
        vs = [p.z for p in pts]
    u0, v0, u1, v1 = T.cell_rect(spec[1])
    umin, umax, vmin, vmax = min(us), max(us), min(vs), max(vs)
    for lp, a, b in zip(face.loops, us, vs):
        fu = (a - umin) / (umax - umin) if umax - umin > 1e-6 else 0.5
        fv = (b - vmin) / (vmax - vmin) if vmax - vmin > 1e-6 else 0.5
        if len(spec) > 2 and spec[2] == "rot":
            fu, fv = fv, fu
        lp[uvl].uv = (u0 + fu * (u1 - u0), v0 + fv * (v1 - v0))


# ================= the props ====================================================================================
def eurobin(p, lod, colour, ajar=False):
    cell, swn = {"yellow": ("bin_ribs_yellow", "bin_yellow"), "blue": ("bin_ribs_blue", "bin_blue"),
                 "green": ("bin_ribs_green", "bin_green"), "grey": ("bin_ribs_grey", "bin_grey")}[colour]
    body = D(side=cl(cell), top=sw("dark"), bottom=sw("dark"))
    p.box((0, 0, 0.13), (0.58, 0.44, 0.06), sw("dark"))
    z0, z1 = 0.22, 1.12
    p.hull([(-.60, -.46, z0), (.60, -.46, z0), (.60, .46, z0), (-.60, .46, z0)],
           [(-.68, -.53, z1), (.68, -.53, z1), (.68, .53, z1), (-.68, .53, z1)], body)
    lb = [(-.70, -.55, z1), (.70, -.55, z1), (.70, .55, z1), (-.70, .55, z1)]
    lt = [(-.70, -.55, 1.18), (.70, -.55, 1.18), (.70, .55, 1.26), (-.70, .55, 1.26)]
    if ajar:                                    # the lid propped open ~20 deg about its back hinge (y .55, z 1.12)
        ph = math.radians(-20.0)

        def hinge(q):
            dy, dz = q[1] - .55, q[2] - 1.12
            return (q[0], .55 + dy * math.cos(ph) - dz * math.sin(ph), 1.12 + dy * math.sin(ph) + dz * math.cos(ph))
        lb, lt = [hinge(q) for q in lb], [hinge(q) for q in lt]
    p.hull(lb, lt, D(side=sw("lid_grey"), top=sw(swn)))
    seg = 8 if lod == 0 else 5
    for x in (-.60, .60):
        p.cylx(.40, .11, x - .04, x + .04, .11, seg, sw("rubber"))
    if lod == 0:
        p.box((0, .58, 1.2), (.45, .025, .025), sw("steel_dark"))
    p.cbox((0, 0, 0.7), (0.70, 0.56, 0.7))


def semi_ug(p, lod, colour):
    cell = {"yellow": "flap_yellow", "blue": "flap_blue", "green": "flap_green"}[colour]
    segs = 12 if lod == 0 else 8
    p.cyl(0, 0, -0.3, 0.95, 0.62, segs, D(side=cl("drum_ribbed"), top=sw("dark")), rot=math.pi / segs)
    p.cyl(0, 0, 0.95, 1.12, 0.62, segs, sw({"yellow": "bin_yellow", "blue": "bin_blue", "green": "bin_green"}[colour]), r1=0.45,
          caps=False, rot=math.pi / segs)
    p.cyl(0, 0, 1.12, 1.18, 0.46, segs, sw("steel_dark"), rot=math.pi / segs)
    p.quad([(-.21, -.545, .965), (.21, -.545, .965), (.17, -.40, 1.105), (-.17, -.40, 1.105)], cl(cell))
    p.quad([(-.15, -.606, .42), (.15, -.606, .42), (.15, -.606, .78), (-.15, -.606, .78)], cl(cell))
    p.cbox((0, 0, 0.6), (0.62, 0.62, 0.6))


def litter_aggregate(p, lod):
    s = 10 if lod == 0 else 6
    p.cyl(0, 0, -0.12, 0.85, 0.27, s, D(side=cl("aggregate"), top=sw("concrete")))
    p.cyl(0, 0, 0.84, 0.86, 0.21, s, sw("dark"))
    p.cyl(0, 0, 0.78, 0.84, 0.29, s, D(side=cl("concrete_weathered"), top=sw("concrete")))
    p.cbox((0, 0, 0.4), (0.29, 0.29, 0.5))


def litter_black(p, lod):
    s = 8 if lod == 0 else 5
    p.cyl(0, 0, -0.10, 0.06, 0.26, s, sw("black9004"))
    p.cyl(0, 0, 0.06, 0.78, 0.20, s, sw("dark"), caps=False)
    p.cyl(0, 0, 0.78, 0.86, 0.27, s, D(side=sw("black9004"), top=sw("dark")))
    n = 8 if lod == 0 else 4
    for i in range(n):
        a = 2 * math.pi * i / n
        p.box((0.235 * math.cos(a), 0.235 * math.sin(a), 0.42), (0.02, 0.012, 0.36), cl("black_wear"), rotz=a + math.pi / 2,
              skip=("-z", "+z", "+y") if lod else ("-z",))
    p.cbox((0, 0, 0.4), (0.27, 0.27, 0.5))


def salt_box(p, lod, colour):
    body, lidc = {"yellow": ("salt_body_y", "salt_lid"), "green": ("salt_body_g", "salt_lid_g"),
                  "grey": ("salt_body_d", "salt_lid_d")}[colour]
    p.box((0, 0, -0.03), (0.42, 0.28, 0.07), sw("dark"))
    p.box((0, 0, 0.27), (0.45, 0.30, 0.23), cl(body))
    p.hull([(-.47, -.32, .50), (.47, -.32, .50), (.47, .32, .50), (-.47, .32, .50)],
           [(-.47, -.32, .58), (.47, -.32, .58), (.47, .32, .72), (-.47, .32, .72)], D(side=cl(body), top=cl(lidc)))
    p.cbox((0, 0, 0.35), (0.47, 0.32, 0.37))


def shelter(p, lod, ad="ad_poster"):
    blk = sw("black9004")
    for x in (-1.75, 1.75):
        for y in (-0.62, 0.62):
            p.box((x, y, 1.2), (0.04, 0.04, 1.3), blk, skip=("-z",))
    p.hull([(-1.9, -.8, 2.50), (1.9, -.8, 2.50), (1.9, .8, 2.54), (-1.9, .8, 2.54)],
           [(-1.9, -.8, 2.57), (1.9, -.8, 2.57), (1.9, .8, 2.61), (-1.9, .8, 2.61)], D(side=blk, top=sw("steel_dark")))
    for z in (0.25, 2.44):
        p.box((0, 0.62, z), (1.75, 0.03, 0.04), blk)
    # back glass (left, right of the ad box) and the two end panes
    for x0, x1 in ((-1.72, -0.55), (0.55, 1.72)):
        p.quad([(x0, .62, .29), (x1, .62, .29), (x1, .62, 2.40), (x0, .62, 2.40)], sw("white"), mat=1, both=True)
    for x in (-1.75, 1.75):
        p.quad([(x, -.58, .29), (x, .58, .29), (x, .58, 2.40), (x, -.58, 2.40)], sw("white"), mat=1, both=True)
    p.box((0, 0.62, 1.35), (0.55, 0.07, 0.95), D(side=blk, front=cl(ad), back=cl(ad)))
    p.box((-0.95, 0.36, 0.48), (0.85, 0.20, 0.03), D(side=cl("timber_old"), top=cl("timber_new")))
    for x in (-1.6, -0.3):
        p.box((x, 0.36, 0.23), (0.03, 0.18, 0.23), blk, skip=("-z",))
    if lod == 0:
        p.box((-0.95, 0.54, 0.80), (0.85, 0.02, 0.13), cl("timber_new"))
    for pt in ((-1.75, -0.62), (1.75, -0.62), (-1.75, 0.62), (1.75, 0.62)):
        p.cbox((pt[0], pt[1], 1.2), (0.05, 0.05, 1.3))
    p.cbox((0, 0.62, 1.2), (1.75, 0.05, 1.2))
    p.cbox((0, 0, 2.55), (1.9, 0.8, 0.06))
    p.cbox((-0.95, 0.36, 0.3), (0.85, 0.2, 0.3))


def totem(p, lod):
    s = 8 if lod == 0 else 5
    p.cyl(0, 0, -0.12, 0.08, 0.23, s, sw("concrete"))
    p.cyl(0, 0, 0.0, 2.65, 0.04, s, cl("totem_pole"))
    p.box((0, 0, 2.42), (0.28, 0.018, 0.30), D(side=sw("steel_dark"), front=cl("totem_header"), back=cl("totem_header")))
    p.cbox((0, 0, 1.3), (0.07, 0.07, 1.3))


def cabinet(p, lod, front="cabinet_front"):
    p.box((0, 0, 0.0), (0.50, 0.28, 0.15), D(side=cl("concrete_weathered"), top=sw("concrete")))
    p.box((0, 0, 0.77), (0.45, 0.24, 0.62), D(side=cl("cabinet_side"), front=cl(front), top=sw("galv")))
    p.box((0, 0, 1.41), (0.47, 0.26, 0.025), sw("steel_dark"))
    p.cbox((0, 0, 0.7), (0.5, 0.28, 0.85))


def locker(p, lod, brand):
    cell = {"orange": "locker_a", "yellow": "locker_b", "red": "locker_c"}[brand]
    p.box((0, 0, -0.01), (1.22, 0.29, 0.07), sw("dark"))
    xs = [(-1.21, 1.21)]
    x = -1.21
    for w, c in ((0.62, "locker_screen"), (0.60, cell), (0.60, cell), (0.60, cell)):
        p.box((x + w / 2, 0, 1.05), (w / 2 - 0.004, 0.275, 0.98),
              D(side=cl("locker_side"), front=cl(c), top=sw("galv")))
        x += w
    p.cbox((0, 0, 1.05), (1.21, 0.28, 1.0))


def hemisphere(p, lod):
    s, r = (8, 3) if lod == 0 else (6, 2)
    p.cyl(0, 0, -0.14, 0.0, 0.25, s, sw("concrete_dark"), caps=False)
    p.hemi(0, 0, 0.0, 0.25, s, r, sw("concrete"))
    p.cbox((0, 0, 0.12), (0.25, 0.25, 0.26))


def bollard(p, lod):
    s = 8 if lod == 0 else 5
    p.cyl(0, 0, -0.20, 0.90, 0.05, s, sw("black9004"))
    p.cyl(0, 0, 0.62, 0.74, 0.052, s, sw("reflect"), caps=False)
    p.cbox((0, 0, 0.35), (0.06, 0.06, 0.55))


def delineator(p, lod, kind):
    cell = "band_rw" if kind == "rw" else "band_yb"
    p.cyl(0, 0, -0.03, 0.02, 0.10, 6, sw("rubber"))
    p.cyl(0, 0, 0.02, 0.78, 0.02, 6, cl(cell), caps=False)
    p.collide = False


def bench_soviet(p, lod):
    for x in (-0.70, 0.70):
        p.box((x, 0, 0.17), (0.07, 0.22, 0.27), D(side=cl("bench_concrete"), top=sw("concrete")))
        p.box((x, 0.25, 0.58), (0.05, 0.03, 0.26), cl("bench_concrete"))
    for y in (-0.19, 0.0, 0.19):
        p.box((0, y, 0.45), (0.95, 0.075, 0.02), D(side=cl("timber_old"), top=cl("timber_new")))
    for z in (0.62, 0.80):
        p.box((0, 0.29, z), (0.95, 0.015, 0.07), cl("timber_old"))
    p.cbox((0, 0, 0.4), (0.95, 0.25, 0.4))


def bench_modern(p, lod):
    blk = sw("black9004")
    for x in (-0.82, 0.82):
        p.box((x, 0, 0.03), (0.025, 0.25, 0.025), blk, skip=("-y", "+y"))
        p.box((x, -0.20, 0.24), (0.02, 0.02, 0.21), blk, skip=("-z",))
        p.box((x, 0.20, 0.44), (0.02, 0.02, 0.41), blk, skip=("-z",))
        p.box((x, 0.0, 0.46), (0.02, 0.24, 0.02), blk)
    for y in (-0.17, 0.0, 0.17):
        p.box((0, y, 0.485), (0.95, 0.065, 0.015), D(side=cl("timber_new"), top=cl("timber_new")))
    for z in (0.68, 0.82):
        p.box((0, 0.225, z), (0.95, 0.01, 0.055), cl("timber_new"))
    p.cbox((0, 0, 0.4), (0.95, 0.25, 0.4))


def scooter(p, lod, colour, tipped=False):
    swn = {"lime": "lime", "green": "scoot_green", "black": "scoot_black"}[colour]
    blk = sw("scoot_black")
    L = 0.48                                    # half the deck's length: ~1.05 m over the wheels
    p.box((0, 0, 0.12), (0.08, L, 0.02), D(side=blk, top=cl("scooter_deck")))
    p.hull([(-.02, -L + .02, .12), (.02, -L + .02, .12), (.02, -L + .06, .12), (-.02, -L + .06, .12)],
           [(-.02, -L + .09, 1.0), (.02, -L + .09, 1.0), (.02, -L + .13, 1.0), (-.02, -L + .13, 1.0)], sw(swn))
    p.box((0, -L + .11, 1.03), (0.20, 0.02, 0.02), blk)
    s = 6 if lod == 0 else 4
    p.cylx(-L - 0.01, 0.09, -0.02, 0.02, 0.09, s, sw("rubber"))
    p.cylx(L - 0.01, 0.09, -0.02, 0.02, 0.09, s, sw("rubber"))
    p.box((0, L - 0.01, 0.21), (0.05, 0.09, 0.02), sw(swn))
    p.collide = False
    if tipped:
        p.rot("y", 84.0)


def cone(p, lod, tipped=False):
    s = 8 if lod == 0 else 5
    p.box((0, 0, 0.015), (0.18, 0.18, 0.015), sw("rubber"))
    p.cyl(0, 0, 0.03, 0.70, 0.14, s, cl("band_rw"), r1=0.035, caps=False)
    p.collide = False
    if tipped:
        p.rot("x", 82.0)


def barrier(p, lod):
    p.hull([(-.62, -.21, 0.0), (.62, -.21, 0.0), (.62, .21, 0.0), (-.62, .21, 0.0)],
           [(-.58, -.14, 0.80), (.58, -.14, 0.80), (.58, .14, 0.80), (-.58, .14, 0.80)],
           D(side=cl("band_rw"), top=sw("red"), bottom=sw("red")))
    p.cbox((0, 0, 0.4), (0.62, 0.21, 0.4))


def guardrail(p, lod, kind):
    cell = "galv_brushed" if kind == "galv" else "black_wear"
    c = cl(cell)
    for x in (-0.95, 0.0, 0.95):
        p.box((x, 0, 0.45), (0.03, 0.03, 0.55), c, skip=("-z",))
    for z in (0.92, 0.55):
        p.box((0, 0, z), (1.0, 0.015, 0.03), c, skip=("-x", "+x"))
    for x in (-0.47, 0.47):
        p.box((x, 0, 0.73), (0.012, 0.012, 0.19), c, skip=("-z", "+z"))
    p.cbox((0, 0, 0.45), (1.0, 0.04, 0.55))


# ---- the Mapillary street props (2026-12-16; server/vilniusmly.py places them from the Mapillary point layer)
def hydrant(p, lod):
    """A red cast-iron pillar hydrant (~200 tris): flanged foot and bonnet, two side couplings and a front outlet with
    caps, a pentagonal operating nut on top. Front (the big outlet) toward local -Y: the rows turn it toward the road."""
    s = 8 if lod == 0 else 6
    red, cap = sw("hydrant_red"), sw("hydrant_cap")
    p.cyl(0, 0, -0.15, 0.04, 0.14, s, D(side=red, top=cap))                   # foot flange (sunk)
    p.cyl(0, 0, 0.04, 0.64, 0.095, s, red, caps=False)                          # barrel
    p.cyl(0, 0, 0.40, 0.44, 0.115, s, cap, caps=lod == 0)                       # the barrel's joint flange
    p.cyl(0, 0, 0.62, 0.67, 0.125, s, D(side=cap, top=red, bottom=cap))         # bonnet flange
    p.cyl(0, 0, 0.67, 0.77, 0.110, s, red, r1=0.055, caps=False)                # bonnet dome
    p.cyl(0, 0, 0.77, 0.815, 0.026, 5, sw("brass" if lod == 0 else "hydrant_cap"))   # operating nut (pentagon)
    c = 6 if lod == 0 else 4
    for sx in (-1, 1):                                                          # side hose couplings
        p.cylx(0.0, 0.50, sx * 0.09 if sx > 0 else -0.19, 0.19 if sx > 0 else -0.09, 0.040, c, red)
        if lod == 0:
            x0 = 0.19 if sx > 0 else -0.215
            p.cylx(0.0, 0.50, x0, x0 + 0.025, 0.050, 5, cap)                    # caps
    p.cyly(0.0, 0.47, -0.20, -0.08, 0.055, c, red)                              # front pumper outlet
    if lod == 0:
        p.cyly(0.0, 0.47, -0.225, -0.20, 0.064, 5, cap)
    p.cbox((0, 0, 0.40), (0.13, 0.13, 0.42))


def judu_meter(p, lod):
    """A slim blue / anthracite street parking pay station, 0.32 x 0.24 x 1.55 m: a solar panel on its sloped top, the
    screen, keypad and card slot on its front (local -Y: the rows turn it toward the sidewalk)."""
    an, blue = sw("anthracite"), sw("judu_blue")
    p.box((0, 0, -0.06), (0.17, 0.13, 0.10), D(side=sw("concrete_dark"), top=sw("concrete")))   # foot (sunk)
    p.box((0, 0, 0.71), (0.16, 0.12, 0.67), an)                                                    # body 0.04-1.38
    p.box((0, 0, 1.44), (0.162, 0.122, 0.06), blue)                                                # blue head 1.38-1.50
    p.hull([(-.16, -.12, 1.50), (.16, -.12, 1.50), (.16, .12, 1.50), (-.16, .12, 1.50)],
           [(-.16, -.12, 1.51), (.16, -.12, 1.51), (.16, .12, 1.55), (-.16, .12, 1.55)],
           D(side=blue, top=sw("solar")))                                                          # solar top
    p.quad([(-.125, -.1215, 0.62), (.125, -.1215, 0.62), (.125, -.1215, 1.49), (-.125, -.1215, 1.49)], cl("judu_screen"))
    if lod == 0:
        p.box((0, -0.135, 1.30), (0.13, 0.015, 0.012), an)                       # the screen's rain hood
        p.box((0, 0.122, 0.45), (0.10, 0.004, 0.25), sw("steel_dark"))           # service door at the back
    p.cbox((0, 0, 0.76), (0.16, 0.12, 0.79))


def lamp_banner(p, lod, cell):
    """A two-sided vertical lamp-post banner, 0.55 x 1.60 m at z 3.80-5.40, on an upper and a lower bracket from the
    post's axis (local origin = the post's axis; local +X away from it: the rows turn it to the sidewalk side).
    Overhead: no collision."""
    g = sw("galv")
    for z in (3.78, 5.42):
        p.box((0.345, 0, z), (0.345, 0.011, 0.011), g)                         # bracket arm (its root inside the post)
        if lod == 0:
            p.box((0.07, 0, z), (0.025, 0.035, 0.03), sw("steel_dark"))          # clamp on the post
            p.box((0.675, 0, z), (0.015, 0.015, 0.015), sw("steel_dark"))        # end knob
    p.quad([(0.10, -0.004, 3.80), (0.65, -0.004, 3.80), (0.65, -0.004, 5.40), (0.10, -0.004, 5.40)], cl(cell))
    p.quad([(0.65, 0.004, 3.80), (0.10, 0.004, 3.80), (0.10, 0.004, 5.40), (0.65, 0.004, 5.40)], cl(cell))
    if lod == 0:                                                                 # hems around the bracket arms
        for z in (3.80, 5.40):
            p.box((0.375, 0, z), (0.275, 0.009, 0.018), cl(cell))
    p.collide = False


def shop_sign_iron(p, lod):
    """An Old Town wrought-iron projecting sign: wall plate, arm with a brace, the plate hung on two short chains,
    z 2.90-3.40 (local origin = the wall, local +X out of the facade). Overhead: no collision."""
    ir = sw("iron")
    p.box((0.02, 0, 3.36), (0.02, 0.05, 0.20), ir)                              # wall plate
    p.box((0.46, 0, 3.52), (0.46, 0.012, 0.014), ir)                             # arm 0 .. 0.92
    p.bar((0.04, 0, 3.415), (0.34, 0, 3.505), 0.010, ir)                         # brace (above the plate)
    if lod == 0:
        for k in range(5):                                                       # a curl under the arm's end
            a0, a1 = math.pi * k / 5, math.pi * (k + 1) / 5
            p.bar((0.84 + 0.05 * math.cos(a0), 0, 3.46 + 0.05 * math.sin(a0)),
                  (0.84 + 0.05 * math.cos(a1), 0, 3.46 + 0.05 * math.sin(a1)), 0.007, ir)
        p.box((0.92, 0, 3.52), (0.018, 0.018, 0.018), sw("brass"))                # finial
    for x in (0.22, 0.70):
        p.bar((x, 0, 3.51), (x, 0, 3.40), 0.006, ir)                              # chains
    p.box((0.46, 0, 3.15), (0.30, 0.012, 0.25), D(side=ir, front=cl("sign_iron"), back=cl("sign_iron")))
    p.collide = False


def shop_sign_lit(p, lod):
    """A slim backlit projecting shop sign box (0.60 x 0.08 x 0.50 m at z 2.90-3.40) on two short arms (local origin =
    the wall, local +X out of the facade). Overhead: no collision."""
    an = sw("anthracite")
    p.box((0.02, 0, 3.15), (0.02, 0.06, 0.22), an)                               # wall plate
    for z in (2.98, 3.32):
        p.box((0.08, 0, z), (0.06, 0.012, 0.012), an)                            # arms 0 .. 0.14
    p.box((0.44, 0, 3.15), (0.30, 0.04, 0.25), D(side=an, front=cl("sign_lit"), back=cl("sign_lit")))
    p.collide = False


# ---- outdoor cafe terraces (2026-12-17, server/vilniuscafes.py). A set's local origin = the table's centre on the
# ground, its street side toward local -Y (the rows turn it away from the facade); the chairs face the table with a
# fixed per-chair yaw jitter (8-15 deg) so a row of sets does not look stamped. Collision: the table (one box) and the
# umbrella pole only, never the chair legs.
def _chair(p, cx, cy, face_deg, lod):
    """A bistro chair whose seat faces direction face_deg (toward the table): rattan seat and back, dark iron legs."""
    a = math.radians(face_deg)
    fx, fy = math.cos(a), math.sin(a)              # forward (toward the table)
    rx, ry = fy, -fx                               # right
    rot = math.atan2(ry, rx)
    iron, rat = sw("black9004"), sw("rattan")
    p.box((cx, cy, 0.45), (0.20, 0.20, 0.018), D(side=iron, top=rat, bottom=iron), rotz=rot)
    for sf in (1, -1):
        for sr in (1, -1):
            top = (cx + fx * sf * 0.18 + rx * sr * 0.18, cy + fy * sf * 0.18 + ry * sr * 0.18,
                   0.44 if sf > 0 else 0.88)
            foot = (cx + fx * sf * 0.21 + rx * sr * 0.21, cy + fy * sf * 0.21 + ry * sr * 0.21, -0.03)
            if lod == 0 or sf < 0:                  # (the far level keeps the two back legs only)
                p.bar(foot, top, 0.012, iron)
    p.box((cx - fx * 0.19, cy - fy * 0.19, 0.72), (0.19, 0.014, 0.12), D(side=rat), rotz=rot)


def _table(p, lod, top="wood"):
    s = 10 if lod == 0 else 6
    iron = sw("black9004")
    p.cyl(0, 0, -0.05, 0.03, 0.22, 8 if lod == 0 else 6, D(side=iron, top=iron))        # cast foot (sunk)
    p.cyl(0, 0, 0.03, 0.70, 0.032, 6 if lod == 0 else 4, iron, caps=False)              # column
    face = cl("timber_new") if top == "wood" else sw("marble")
    p.cyl(0, 0, 0.70, 0.73, 0.35, s, D(side=iron if top == "wood" else face, top=face, bottom=iron))
    p.cbox((0, 0, 0.36), (0.33, 0.33, 0.37))


# (x, y, facing deg) of each chair around a table at the origin; the jitter is baked: 8-15 deg off square
CHAIRS3 = ((-0.62, 0.05, -11.0), (0.60, -0.04, 180.0 + 9.0), (0.06, -0.63, 90.0 - 13.0))
CHAIRS2 = ((-0.61, -0.06, 12.0), (0.62, 0.05, 180.0 - 9.0))


def cafe_set(p, lod, chairs=3, top="wood", canvas=None):
    """A bistro table (0.72 m, 0.70 m top) and 2-3 chairs; with canvas a 2.45 m octagonal market umbrella through the
    table (2.2 m span, rim at 2.05 m, a 0.12 m valance: 1.93 m clear underneath)."""
    _table(p, lod, top)
    for x, y, f in (CHAIRS3 if chairs == 3 else CHAIRS2):
        _chair(p, x, y, f, lod)
    if lod == 0 and canvas is None:
        p.cyl(0.08, 0.06, 0.73, 0.82, 0.035, 6, D(side=sw("brass"), top=sw("brass")))   # a tea-light lantern
    if canvas is None:
        return
    cv, iron = sw(canvas), sw("black9004")
    p.cyl(0, 0, 0.73, 2.47, 0.022, 6 if lod == 0 else 4, sw("white"), caps=False)       # pole above the table
    n, r, z_rim, z_top = 8, 1.10, 2.05, 2.45
    rim = [(r * math.cos(math.pi * (i + 0.5) / 4), r * math.sin(math.pi * (i + 0.5) / 4), z_rim) for i in range(n)]
    for i in range(n):
        a, b = rim[i], rim[(i + 1) % n]
        p.quad([a, b, (0, 0, z_top)], cv)                                               # canvas, top
        p.quad([b, a, (0, 0, z_top - 0.07)], cv)                                        # canvas, underside
        if lod == 0:                                                                    # valance
            p.quad([(a[0], a[1], z_rim - 0.12), (b[0], b[1], z_rim - 0.12), b, a], cv, both=True)
    if lod == 0:
        p.cyl(0, 0, 2.45, 2.53, 0.03, 6, D(side=iron, top=iron))                        # finial
    p.cbox((0, 0, 1.6), (0.04, 0.04, 0.86))


def cafe_planter(p, lod):
    """A low timber planter divider, 1.2 x 0.35 x 0.65 m (long side along local X), dark steel feet, clipped box hedge."""
    p.box((0, 0, 0.30), (0.60, 0.175, 0.35), D(side=cl("timber_new"), top=sw("soil")))
    for x in (-0.55, 0.55):
        p.box((x, 0, 0.02), (0.04, 0.19, 0.07), sw("anthracite"))
    if lod == 0:
        for x, h in ((-0.36, 0.86), (0.0, 0.92), (0.36, 0.84)):
            p.hull([(x - 0.2, -0.14, 0.64), (x + 0.2, -0.14, 0.64), (x + 0.2, 0.14, 0.64), (x - 0.2, 0.14, 0.64)],
                   [(x - 0.13, -0.09, h), (x + 0.13, -0.09, h), (x + 0.13, 0.09, h), (x - 0.13, 0.09, h)],
                   sw("foliage"))
    else:
        p.box((0, 0, 0.76), (0.55, 0.13, 0.12), sw("foliage"))
    p.cbox((0, 0, 0.32), (0.60, 0.175, 0.34))


CAFE_CANVAS = ("cream", "green", "burgundy", "charcoal")


# name: (function, kwargs)
PROPS = {}
for _c in ("yellow", "blue", "green", "grey"):
    PROPS[f"eurobin_{_c}"] = (eurobin, {"colour": _c})
for _c in ("yellow", "blue", "green"):
    PROPS[f"semi_ug_{_c}"] = (semi_ug, {"colour": _c})
PROPS["litter_aggregate"] = (litter_aggregate, {})
PROPS["litter_black"] = (litter_black, {})
for _c in ("yellow", "green", "grey"):
    PROPS[f"salt_{_c}"] = (salt_box, {"colour": _c})
PROPS["shelter"] = (shelter, {})
for _s, _a in (("b", "ad_poster_b"), ("c", "ad_poster_c"), ("d", "ad_poster_d")):
    PROPS[f"shelter_{_s}"] = (shelter, {"ad": _a})
PROPS["totem"] = (totem, {})
PROPS["cabinet"] = (cabinet, {})
PROPS["cabinet_b"] = (cabinet, {"front": "cabinet_front_b"})
PROPS["cabinet_c"] = (cabinet, {"front": "cabinet_front_c"})
for _c in ("orange", "yellow", "red"):
    PROPS[f"locker_{_c}"] = (locker, {"brand": _c})
PROPS["hemisphere"] = (hemisphere, {})
PROPS["bollard"] = (bollard, {})
PROPS["delineator_rw"] = (delineator, {"kind": "rw"})
PROPS["delineator_yb"] = (delineator, {"kind": "yb"})
PROPS["bench_soviet"] = (bench_soviet, {})
PROPS["bench_modern"] = (bench_modern, {})
for _c in ("lime", "green", "black"):
    PROPS[f"scooter_{_c}"] = (scooter, {"colour": _c})
    PROPS[f"scooter_{_c}_tipped"] = (scooter, {"colour": _c, "tipped": True})
for _c in ("yellow", "blue", "green", "grey"):
    PROPS[f"eurobin_{_c}_ajar"] = (eurobin, {"colour": _c, "ajar": True})
PROPS["cone"] = (cone, {})
PROPS["cone_tipped"] = (cone, {"tipped": True})
PROPS["barrier"] = (barrier, {})
PROPS["guardrail_galv"] = (guardrail, {"kind": "galv"})
PROPS["guardrail_black"] = (guardrail, {"kind": "black"})
PROPS["hydrant"] = (hydrant, {})
PROPS["judu_meter"] = (judu_meter, {})
PROPS["lamp_banner"] = (lamp_banner, {"cell": "banner_flag"})
PROPS["lamp_banner_city"] = (lamp_banner, {"cell": "banner_city"})
PROPS["lamp_banner_event"] = (lamp_banner, {"cell": "banner_event"})
PROPS["shop_sign_iron"] = (shop_sign_iron, {})
PROPS["shop_sign_lit"] = (shop_sign_lit, {})
PROPS["cafe_set_open"] = (cafe_set, {"chairs": 3})
PROPS["cafe_set_open2"] = (cafe_set, {"chairs": 2, "top": "marble"})
for _c in CAFE_CANVAS:
    PROPS[f"cafe_set_umbrella_{_c}"] = (cafe_set, {"chairs": 3, "canvas": f"canvas_{_c}"})
PROPS["cafe_planter"] = (cafe_planter, {})
NOT_PLACED = {"guardrail_galv", "guardrail_black"}      # modelled only: Pass 2 owns the median railings


# ================= output ======================================================================================
def make(name, lod):
    fn, kw = PROPS[name]
    p = P(name)
    fn(p, lod, **kw)
    bm = p.finish()
    return p, bm


def to_rr(bm):
    m = rr.Mesh(4)
    uvl = bm.loops.layers.uv.active
    for f in bm.faces:
        k = len(m.p)
        for lp in f.loops:
            m.p.append(tuple(lp.vert.co))
            m.n.append(tuple(f.normal))
            m.uv.append(tuple(lp[uvl].uv))
        m.tri.setdefault(GLASS if f.material_index == 1 else TRIM, []).append((k, k + 1, k + 2))
    return m


def bbox(bm):
    xs = [v.co for v in bm.verts]
    lo = [min(c[i] for c in xs) for i in range(3)]
    hi = [max(c[i] for c in xs) for i in range(3)]
    return lo, hi


def write_materials(out):
    pid = lambda n: str(uuid.uuid5(uuid.NAMESPACE_URL, "beamng-earth/" + n))
    def t(f):           # (the .dds texconv made beside the .png when there is one: the game's live materials use those)
        dds = os.path.splitext(f)[0] + ".dds"
        return f"{TEX_DIR}/{dds if os.path.isfile(os.path.join(out, dds)) else f}"
    mats = {
        TRIM: {"name": TRIM, "mapTo": TRIM, "class": "Material", "version": 1.5, "persistentId": pid(TRIM),
               "Stages": [{"baseColorMap": t("lt_props_albedo.png"), "normalMap": t("lt_props_normal.png"),
                           "roughnessMap": t("lt_props_roughness.png"), "metallicMap": t("lt_props_metallic.png"),
                           "baseColorFactor": [1, 1, 1, 1], "roughnessFactor": 1.0, "metallicFactor": 1.0,
                           "useAnisotropic": True}, {}, {}, {}]},
        GLASS: {"name": GLASS, "mapTo": GLASS, "class": "Material", "version": 1.5, "persistentId": pid(GLASS),
                "translucent": True, "doubleSided": True,
                "Stages": [{"baseColorFactor": [0.55, 0.70, 0.76, 1.0], "opacityFactor": 0.22, "roughnessFactor": 0.06,
                            "metallicFactor": 0.0}, {}, {}, {}]},
    }
    with open(os.path.join(out, "main.materials.json"), "w", encoding="utf-8") as fh:
        json.dump(mats, fh, indent=2)


# ================= previews ====================================================================================
def setup_scene(albedo_png):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "BLENDER_WORKBENCH"
    sc.render.resolution_x = sc.render.resolution_y = 640
    sc.display.shading.light = "STUDIO"
    sc.display.shading.color_type = "TEXTURE"
    sc.display.shading.show_object_outline = False
    sc.display.shading.show_shadows = False
    sc.display.render_aa = "8"
    sc.render.film_transparent = False
    sc.view_settings.view_transform = "Standard"
    w = bpy.data.worlds.new("w")
    w.use_nodes = False
    w.color = (0.80, 0.82, 0.85)
    sc.world = w
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    cam.data.type = "ORTHO"
    sc.collection.objects.link(cam)
    sc.camera = cam
    img = bpy.data.images.load(albedo_png)
    img.colorspace_settings.name = "sRGB"
    mats = []
    for nm in (TRIM, GLASS):
        m = bpy.data.materials.new(nm)
        m.use_nodes = True
        nt = m.node_tree
        bsdf = nt.nodes.get("Principled BSDF")
        if nm == TRIM:
            tex = nt.nodes.new("ShaderNodeTexImage")
            tex.image = img
            tex.interpolation = "Linear"
            nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
            nt.nodes.active = tex
        else:
            gi = bpy.data.images.new("glass_prev", 4, 4, alpha=True)
            gi.pixels = [0.55, 0.75, 0.85, 0.35] * 16
            tex = nt.nodes.new("ShaderNodeTexImage")
            tex.image = gi
            nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
            nt.links.new(tex.outputs["Alpha"], bsdf.inputs["Alpha"])
            nt.nodes.active = tex
            m.diffuse_color = (0.55, 0.75, 0.85, 0.35)
            try:
                m.surface_render_method = "BLENDED"
            except Exception:
                pass
        mats.append(m)
    # ground
    gm = bpy.data.meshes.new("ground")
    gb = bmesh.new()
    bmesh.ops.create_grid(gb, x_segments=1, y_segments=1, size=6.0)
    gb.to_mesh(gm)
    gb.free()
    g = bpy.data.objects.new("ground", gm)
    gmat = bpy.data.materials.new("groundm")
    gmat.diffuse_color = (0.55, 0.55, 0.52, 1)
    gm.materials.append(gmat)
    g.location.z = -0.002
    sc.collection.objects.link(g)
    return sc, cam, mats


VIEWS = {"front": (0, -1, 0, False), "side": (1, 0, 0, False), "top": (0, 0, 1, True), "iso_3_4": (0.62, -0.72, 0.55, False)}


def render_views(sc, cam, mats, name, bm, outdir):
    from PIL import Image, ImageDraw
    me = bpy.data.meshes.new(name)
    bm2 = bm.copy()
    bm2.to_mesh(me)
    bm2.free()
    for m in mats:
        me.materials.append(m)
    me.polygons.foreach_set("use_smooth", [False] * len(me.polygons))
    ob = bpy.data.objects.new(name, me)
    sc.collection.objects.link(ob)
    lo, hi = bbox(bm)
    ctr = Vector([(lo[i] + hi[i]) / 2 for i in range(3)])
    size = max(hi[i] - lo[i] for i in range(3))
    # a sunk base shows under the ground plane: the ground is at -0.002
    os.makedirs(outdir, exist_ok=True)
    paths = []
    for vn, (dx, dy, dz, up) in VIEWS.items():
        d = Vector((dx, dy, dz)).normalized()
        cam.location = ctr + d * 20
        look = ctr - cam.location
        cam.rotation_euler = look.to_track_quat("-Z", "Y").to_euler()
        cam.data.ortho_scale = max(size * 1.35, 0.8) * (1.15 if vn == "iso_3_4" else 1.0)
        cam.data.clip_end = 100
        p = os.path.join(outdir, vn + ".png")
        sc.render.filepath = p
        bpy.ops.render.render(write_still=True)
        im = Image.open(p).convert("RGB")
        dr = ImageDraw.Draw(im)
        dims = f"{hi[0]-lo[0]:.2f} x {hi[1]-lo[1]:.2f} x {hi[2]:.2f} m (above ground)" if vn == "iso_3_4" else ""
        dr.rectangle([0, 0, 640, 22], fill=(20, 20, 20))
        dr.text((6, 5), f"{name}  {vn}  {dims}", fill=(255, 255, 0))
        im.save(p)
        paths.append(p)
    bpy.data.objects.remove(ob)
    bpy.data.meshes.remove(me)
    return paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", required=True)
    ap.add_argument("--previews", required=True)
    ap.add_argument("--only", default="")
    ap.add_argument("--no-previews", action="store_true")
    ap.add_argument("--keep-sheet", action="store_true",
                    help="keep the trim sheet in --shapes and only add the new swatches / cells (lt_props_trim.extend)")
    a = ap.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:])
    os.makedirs(a.shapes, exist_ok=True)
    if a.keep_sheet:
        T.extend(a.shapes)
    else:
        T.build(a.shapes)
    write_materials(a.shapes)
    names = [n for n in PROPS if not a.only or n in a.only.split(",")]
    sc = cam = mats = None
    if not a.no_previews:
        sc, cam, mats = setup_scene(os.path.join(a.shapes, "lt_props_albedo.png"))
    manifest = {}
    mpath = os.path.join(a.shapes, "props_manifest.json")
    if a.only and os.path.isfile(mpath):            # (--only: the other props' entries stay)
        with open(mpath, encoding="utf-8") as fh:
            manifest = json.load(fh)
    for n in names:
        p0, bm0 = make(n, 0)
        p1, bm1 = make(n, 1)
        m0, m1 = to_rr(bm0), to_rr(bm1)
        col = p0.col if p0.collide else rr.Mesh(4)
        dae = os.path.join(a.shapes, f"bne_ltp_{n}.dae")
        rr.write_dae(dae, f"bne_ltp_{n}", [(LOD_PX[0], m0), (LOD_PX[1], m1)], col)
        lo, hi = bbox(bm0)
        tris0 = sum(len(v) for v in m0.tri.values())
        manifest[n] = {"file": f"bne_ltp_{n}.dae", "tris_lod0": tris0, "tris_lod1": sum(len(v) for v in m1.tri.values()),
                       "collision": bool(p0.collide), "collision_boxes": len(col.tri.get(TRIM, [])) // 12,
                       "bbox_min": [round(v, 3) for v in lo], "bbox_max": [round(v, 3) for v in hi],
                       "height_m": round(hi[2], 3), "glass_tris": len(m0.tri.get(GLASS, [])),
                       "placed": n not in NOT_PLACED}
        if sc is not None:
            render_views(sc, cam, mats, n, bm0, os.path.join(a.previews, n))
        print(f"{n:20s} tris {tris0:4d}/{manifest[n]['tris_lod1']:4d}  h {hi[2]:.2f}  col {manifest[n]['collision_boxes']}")
    with open(mpath, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=1)


if __name__ == "__main__":
    main()
