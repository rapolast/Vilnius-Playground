"""Lithuanian trolleybus / street-light poles (2026-12-11, round 47, Rapolas's streetscape parity pass): writes
three Forest shapes into the mod (levels/beamng_earth/art/shapes/beamngEarth/lt_poles/):

  bne_lt_trolley_pole.dae        tapered weathered concrete pole, 10.4 m (vilniustrolley POLE_H), a galvanised clamp
                                 band where the span wire is fixed (7.0 m, vilniustrolley.SPAN_Z)
  bne_lt_trolley_pole_lamp.dae   the same with one curved galvanised luminaire arm over the road (+x)
  bne_lt_trolley_pole_lamp2.dae  two arms (+x and -x: a median pole)

Two detail levels (64 / 8 px) and a 6-sided collision mesh, Z up, metres, BeamNG's base00/start01 layout. Materials:
bne_lt_pole_concrete / bne_lt_pole_galv (lt_poles/main.materials.json, written here too) and the city lamps'
bne_lamp_head. LAMP_HEAD: the luminaire's underside (furniture.LAMP_HEADS uses the same numbers).
Run: python scripts/vilnius_lt_poles.py [--out <mod root>]   (default: the repo's mod/beamng_earth)
"""
import argparse
import json
import math
import os

import numpy as np

H = 10.4
R_BASE, R_TOP = 0.19, 0.10
BURY = 0.5
CLAMP_Z = (6.88, 7.12)
ARM_P = ((0.06, 8.15), (0.18, 9.45), (2.55, 9.62))      # (x, z) quadratic Bezier of the arm's axis
ARM_R = 0.045
HEAD = (0.70, 0.30, 0.13)                                # luminaire box: length (x), width, height
HEAD_X = ARM_P[2][0] + HEAD[0] / 2 - 0.08
HEAD_Z = ARM_P[2][1] - 0.02
LAMP_HEAD = (round(HEAD_X, 3), 0.0, round(HEAD_Z - HEAD[2] / 2, 3))
SHAPE_DIR = ("levels", "beamng_earth", "art", "shapes", "beamngEarth", "lt_poles")
MATERIALS = {
    "bne_lt_pole_concrete": {"name": "bne_lt_pole_concrete", "mapTo": "bne_lt_pole_concrete", "class": "Material",
                             "version": 1.5, "persistentId": "4f1d0f2a-7c11-5a8e-9b3e-1d2c3e4f5a61",
                             "Stages": [{"baseColorFactor": [0.47, 0.46, 0.43, 1.0], "metallicFactor": 0.0,
                                         "roughnessFactor": 0.92, "baseColorMap":
                                         "/levels/beamng_earth/art/shapes/beamngEarth/regional_poles/concrete_grain.dds"},
                                        {}, {}, {}], "doubleSided": False},
    "bne_lt_pole_galv": {"name": "bne_lt_pole_galv", "mapTo": "bne_lt_pole_galv", "class": "Material", "version": 1.5,
                         "persistentId": "4f1d0f2a-7c11-5a8e-9b3e-1d2c3e4f5a62",
                         "Stages": [{"baseColorFactor": [0.58, 0.60, 0.61, 1.0], "metallicFactor": 0.75,
                                     "roughnessFactor": 0.6, "baseColorMap":
                                     "/levels/beamng_earth/art/shapes/beamngEarth/bne_cat_galv_v3_b.color.dds"},
                                    {}, {}, {}], "doubleSided": False},
}


class Mesh:
    def __init__(self):
        self.parts = {}          # material -> (positions list, normals list, uvs list, tris list)

    def part(self, mat):
        return self.parts.setdefault(mat, ([], [], [], []))

    def ring_tube(self, mat, rings, sides, close_top=False, close_bottom=False):
        """rings: [(centre (3,), axis x (3,), axis y (3,), radius, v)] -> a tube through them."""
        P, N, U, T = self.part(mat)
        base = len(P)
        for c, ax, ay, r, v in rings:
            for k in range(sides + 1):
                a = 2 * math.pi * k / sides
                d = np.cos(a) * ax + np.sin(a) * ay
                P.append(c + r * d)
                N.append(d)
                U.append((k / sides * max(1.0, 2 * math.pi * r), v))
        w = sides + 1
        for i in range(len(rings) - 1):
            for k in range(sides):
                a, b = base + i * w + k, base + i * w + k + 1
                c_, d_ = a + w, b + w
                T += [(a, b, d_), (a, d_, c_)]
        for cap, idx in ((close_bottom, 0), (close_top, len(rings) - 1)):
            if not cap:
                continue
            c, ax, ay, r, v = rings[idx]
            nrm = np.cross(ax, ay) * (1 if idx else -1)
            ci = len(P)
            P.append(c.copy()); N.append(nrm); U.append((0.5, 0.5))
            first = len(P)
            for k in range(sides):
                a = 2 * math.pi * k / sides
                P.append(c + r * (np.cos(a) * ax + np.sin(a) * ay)); N.append(nrm)
                U.append((0.5 + 0.5 * math.cos(a), 0.5 + 0.5 * math.sin(a)))
            for k in range(sides):
                a, b = first + k, first + (k + 1) % sides
                T.append((ci, a, b) if idx else (ci, b, a))

    def box(self, mat, c, size):
        P, N, U, T = self.part(mat)
        hx, hy, hz = (s / 2 for s in size)
        for axis in range(3):
            for sgn in (-1, 1):
                n = np.zeros(3); n[axis] = sgn
                u_ax, v_ax = [a for a in range(3) if a != axis]
                base = len(P)
                for du, dv in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                    p = np.array(c, float)
                    p[axis] += sgn * (hx, hy, hz)[axis]
                    p[u_ax] += du * (hx, hy, hz)[u_ax]
                    p[v_ax] += dv * (hx, hy, hz)[v_ax]
                    P.append(p); N.append(n); U.append(((du + 1) / 2, (dv + 1) / 2))
                quad = [(base, base + 1, base + 2), (base, base + 2, base + 3)]
                # (outward winding: counter-clockwise seen from outside)
                e1 = P[base + 1] - P[base]; e2 = P[base + 2] - P[base]
                if np.dot(np.cross(e1, e2), n) < 0:
                    quad = [(a, c_, b) for a, b, c_ in quad]
                T += quad


Z = np.array([0.0, 0.0, 1.0])
X = np.array([1.0, 0.0, 0.0])
Y = np.array([0.0, 1.0, 0.0])


def column(m, sides):
    rings = []
    for z in (-BURY, 0.0, H * 0.5, H):
        r = R_BASE + (R_TOP - R_BASE) * max(0.0, z) / H
        rings.append((np.array([0, 0, z]), X, Y, r, z))
    m.ring_tube("bne_lt_pole_concrete", rings, sides, close_top=True)
    r = R_BASE + (R_TOP - R_BASE) * CLAMP_Z[0] / H + 0.02
    m.ring_tube("bne_lt_pole_galv", [(np.array([0, 0, z]), X, Y, r, z) for z in CLAMP_Z], sides,
                close_top=True, close_bottom=True)


def arm(m, sides, sgn, steps):
    (x0, z0), (x1, z1), (x2, z2) = ARM_P
    rings = []
    for i in range(steps + 1):
        t = i / steps
        x = (1 - t) ** 2 * x0 + 2 * (1 - t) * t * x1 + t * t * x2
        z = (1 - t) ** 2 * z0 + 2 * (1 - t) * t * z1 + t * t * z2
        dx = 2 * (1 - t) * (x1 - x0) + 2 * t * (x2 - x1)
        dz = 2 * (1 - t) * (z1 - z0) + 2 * t * (z2 - z1)
        tan = np.array([sgn * dx, 0.0, dz]); tan /= np.linalg.norm(tan)
        ay = Y
        ax = np.cross(ay, tan); ax /= np.linalg.norm(ax)
        rings.append((np.array([sgn * x, 0.0, z]), ax, ay, ARM_R, t * 3.0))
    m.ring_tube("bne_lt_pole_galv", rings, sides, close_top=True)
    m.box("bne_lamp_head", (sgn * HEAD_X, 0.0, HEAD_Z), HEAD)


def build(arms, detail):
    m = Mesh()
    sides = 16 if detail else 6
    column(m, sides)
    for sgn in arms:
        arm(m, 8 if detail else 4, sgn, 10 if detail else 4)
    return m


def colmesh():
    m = Mesh()
    rings = [(np.array([0, 0, z]), X, Y, R_BASE + (R_TOP - R_BASE) * max(0.0, z) / H, z) for z in (-BURY, H)]
    m.ring_tube("bne_lt_pole_concrete", rings, 6, close_top=True, close_bottom=True)
    return m


def _f(a):
    return " ".join(f"{v:.5g}" for v in np.asarray(a, float).ravel())


def geometry_xml(gid, mesh):
    P, N, U, tris_all = [], [], [], []
    tri_blocks = []
    for mat, (p, n, u, t) in mesh.parts.items():
        off = len(P)
        P += p; N += n; U += u
        tri_blocks.append((mat, [(a + off, b + off, c + off) for a, b, c in t]))
    src = f"""
    <geometry id="{gid}-mesh" name="{gid}">
      <mesh>
        <source id="{gid}-pos"><float_array id="{gid}-pos-a" count="{3 * len(P)}">{_f(P)}</float_array>
          <technique_common><accessor source="#{gid}-pos-a" count="{len(P)}" stride="3"><param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/></accessor></technique_common></source>
        <source id="{gid}-nrm"><float_array id="{gid}-nrm-a" count="{3 * len(N)}">{_f(N)}</float_array>
          <technique_common><accessor source="#{gid}-nrm-a" count="{len(N)}" stride="3"><param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/></accessor></technique_common></source>
        <source id="{gid}-uv"><float_array id="{gid}-uv-a" count="{2 * len(U)}">{_f(U)}</float_array>
          <technique_common><accessor source="#{gid}-uv-a" count="{len(U)}" stride="2"><param name="S" type="float"/><param name="T" type="float"/></accessor></technique_common></source>
        <vertices id="{gid}-vtx"><input semantic="POSITION" source="#{gid}-pos"/></vertices>"""
    for mat, tris in tri_blocks:
        idx = " ".join(f"{a} {a} {a} {b} {b} {b} {c} {c} {c}" for a, b, c in tris)
        src += f"""
        <triangles material="{mat}-material" count="{len(tris)}">
          <input semantic="VERTEX" source="#{gid}-vtx" offset="0"/><input semantic="NORMAL" source="#{gid}-nrm" offset="1"/>
          <input semantic="TEXCOORD" source="#{gid}-uv" offset="2" set="0"/>
          <p>{idx}</p></triangles>"""
    return src + "\n      </mesh>\n    </geometry>"


def node_xml(name, mats):
    binds = "".join(f'<instance_material symbol="{m}-material" target="#{m}-material"><bind_vertex_input semantic="Float2" '
                    f'input_semantic="TEXCOORD" input_set="0"/></instance_material>' for m in mats)
    return (f'<node id="{name}" name="{name}" type="NODE"><matrix sid="transform">1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1</matrix>'
            f'<instance_geometry url="#{name}-mesh" name="{name}"><bind_material><technique_common>{binds}'
            f'</technique_common></bind_material></instance_geometry></node>')


def dae(name, arms):
    hi, lo, col = build(arms, True), build(arms, False), colmesh()
    mats = sorted(set(hi.parts) | set(col.parts))
    effects = "".join(f'<effect id="{m}-effect"><profile_COMMON><technique sid="common"><lambert><diffuse><color sid="diffuse">'
                      f'0.6 0.6 0.6 1</color></diffuse></lambert></technique></profile_COMMON></effect>' for m in mats)
    materials = "".join(f'<material id="{m}-material" name="{m}"><instance_effect url="#{m}-effect"/></material>' for m in mats)
    geoms = (geometry_xml(f"Colmesh_{name}-1", col) + geometry_xml(f"{name}64", hi) + geometry_xml(f"{name}8", lo))
    ident = '<matrix sid="transform">1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1</matrix>'
    scene = (f'<node id="base00" name="base00" type="NODE">{ident}<node id="start01" name="start01" type="NODE">{ident}'
             + node_xml(f"{name}64", sorted(hi.parts)) + node_xml(f"{name}8", sorted(lo.parts))
             + node_xml(f"Colmesh_{name}-1", sorted(col.parts))
             + f'</node><node id="collision-1" name="collision-1" type="NODE">{ident}</node></node>')
    return f"""<?xml version="1.0" encoding="utf-8"?>
<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">
  <asset><contributor><authoring_tool>vilnius_lt_poles.py</authoring_tool></contributor>
    <created>2026-12-11T00:00:00</created><modified>2026-12-11T00:00:00</modified>
    <unit name="meter" meter="1"/><up_axis>Z_UP</up_axis></asset>
  <library_effects>{effects}</library_effects>
  <library_materials>{materials}</library_materials>
  <library_geometries>{geoms}
  </library_geometries>
  <library_visual_scenes><visual_scene id="Scene" name="Scene">{scene}</visual_scene></library_visual_scenes>
  <scene><instance_visual_scene url="#Scene"/></scene>
</COLLADA>
"""


SHAPES = {"bne_lt_trolley_pole": (), "bne_lt_trolley_pole_lamp": (1,), "bne_lt_trolley_pole_lamp2": (1, -1)}


def write(mod_root):
    d = os.path.join(mod_root, *SHAPE_DIR)
    os.makedirs(d, exist_ok=True)
    for name, arms in SHAPES.items():
        with open(os.path.join(d, name + ".dae"), "w", newline="\n") as f:
            f.write(dae(name, arms))
    with open(os.path.join(d, "main.materials.json"), "w", newline="\n") as f:
        json.dump(MATERIALS, f, indent=2)
    return d


if __name__ == "__main__":
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(here, "mod", "beamng_earth"), help="the mod root (has levels/)")
    a = ap.parse_args()
    print("wrote", write(a.out), "lamp head", LAMP_HEAD)
