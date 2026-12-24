#!/usr/bin/env python3
"""Build the Vilnius switchable traffic-light heads (round_lt_traffic_lights, Rapolas 2026-12-16).

Every head is a TSStatic spawned by navgraph.lua (core_trafficSignals colours it through the object's instance
colours), never a Forest item. The lit parts are the game's own lens mesh: the instanced_trafficlight triangles of
art/shapes/objects/s_trafficlight_boom_sn.dae copied with their positions, normals, vertex colours and UVs untouched
(only moved as a whole), under the stock material name `instanced_trafficlight` (its colorPaletteMap picks each lamp's
instance colour by UV, so the UVs must stay exactly as shipped). Everything else (pole, arm, housing, visors, the white
contrast screen, the white green-arrow plate) is new geometry with flat-colour materials of our own
(lt_traffic_lights/main.materials.json); no texture is needed.

Variants (local frame as the stock boom's after its node transform: pole axis at the origin, z up, the heads facing
-Y toward the drivers, an arm reaching -X over the lanes):

  lt_tl_pole_plain.dae          5.2 m galvanised mast, black 3-aspect head with deep visors (KET kerb head)
  lt_tl_pole_arrow.dae          the same + static white plate with a black rim and a green right arrow
                                (zalioji rodykle) to the right of the red lens
  lt_tl_cantilever_plain.dae    7.0 m mast + 5.75 m arm, the stock overhead head position, a kerb head on the mast
  lt_tl_cantilever_backplate.dae  the same with the white black-rimmed contrast screen (kontrastinis ekranas)
                                behind both heads

The kerb head's housing top is HEAD_TOP_Z (2.98 m); signs strapped to these masts start at SIGN_FLOOR_Z (3.35 m,
server/vilniustrafficlights.py) and must end below MAST_TOP_Z - 0.05.

Usage (the game's own content is read, nothing of it is shipped in the repo but these derived heads):
  python tools/build_lt_traffic_lights.py [--game-content K:\\...\\BeamNG.drive\\content] [--out DIR ...]
  python tools/build_lt_traffic_lights.py --check DIR      (verify the built .dae files only)
"""
from __future__ import annotations

import argparse
import json
import sys
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
MOD_ART_REL = Path("levels/beamng_earth/art/shapes/beamngEarth/lt_traffic_lights")
REPO_OUT = REPO_ROOT / "mod" / "beamng_earth" / MOD_ART_REL
GAME_CONTENT = Path(r"K:\SteamLibrary\steamapps\common\BeamNG.drive\content")
STOCK_MEMBER = "art/shapes/objects/s_trafficlight_boom_sn.dae"
NS = {"c": "http://www.collada.org/2005/11/COLLADASchema"}

LENS_MAT = "instanced_trafficlight"          # the stock material: never renamed
MAT_GALV = "lt_tlv_galv"
MAT_HOUSING = "lt_tlv_housing"
MAT_VISOR = "lt_tlv_visor"
MAT_WHITE = "lt_tlv_white"
MAT_RIM = "lt_tlv_rim"
MAT_ARROW = "lt_tlv_arrow"
MAT_BACK = "lt_tlv_plate_back"
OUR_MATS = [MAT_GALV, MAT_HOUSING, MAT_VISOR, MAT_WHITE, MAT_RIM, MAT_ARROW, MAT_BACK]

# the stock node transform (s_trafficlight_boom_sn_L250 / _L30): rotate -180 deg about z, then translate
STOCK_T = np.array([2.503078, -0.01547645, -0.004944919])
KERB_DZ = -0.95             # the kerb head lowered from 3.12-3.87 m to 2.17-2.92 m (Vilnius kerb heads)
STRAIGHT_R, STRAIGHT_TOP = 0.085, 5.20
CANT_R, CANT_TOP, ARM_Z, ARM_LEN, ARM_Y = 0.11, 7.00, 6.62, 5.75, -0.05
HOUSING_DEPTH = 0.23
VISOR_R, VISOR_LEN = 0.125, 0.20
HEAD_TOP_Z = 2.98           # (asserted by the build: the kerb housing's top)
SIGN_FLOOR_Z = 3.35
MAST_TOP_Z = STRAIGHT_TOP

# arm lengths besides the 5.75 m one (server/vilniustrafficlights.py ARMS_M, round_qa_dec23): lt_tl_cantilever_*_a<cm>
sys.path.insert(0, str(REPO_ROOT / "server"))
from vilniustrafficlights import ARM_HEAD_IN_M, ARMS_M, TWO_HEADS_M  # noqa: E402
LANE_M = 3.25               # the second head of a long arm: over the next lane
BASE_VARIANTS = ("lt_tl_pole_plain", "lt_tl_pole_arrow", "lt_tl_cantilever_plain", "lt_tl_cantilever_backplate")
VARIANTS = BASE_VARIANTS + tuple(f"{v}_a{round(m * 100)}" for m in ARMS_M[1:] for v in BASE_VARIANTS[2:])


# ---------------------------------------------------------------- stock lens
def _stock_dae_bytes(game_content: Path) -> bytes:
    with zipfile.ZipFile(game_content / "art_shapes.zip") as z:
        return z.read(STOCK_MEMBER)


def _lens(dae_bytes: bytes, lod: str):
    """The stock lens triangles of one LOD in the boom's local frame: dict pos (n,3), nrm (n,3), col (n,3), uv (n,2),
    n = 3 x triangles, split into 'kerb' and 'over' heads."""
    root = ET.fromstring(dae_bytes)
    geom = next(g for g in root.findall(".//c:library_geometries/c:geometry", NS) if g.get("id").endswith(lod))
    mesh = geom.find("c:mesh", NS)

    def src(sid):
        s = mesh.find(f".//c:source[@id='{sid}']", NS)
        acc = s.find(".//c:accessor", NS)
        return np.array(s.find("c:float_array", NS).text.split(), float).reshape(-1, int(acc.get("stride")))
    vs = mesh.find("c:vertices", NS)
    P = src(vs.find("c:input[@semantic='POSITION']", NS).get("source")[1:])
    tri = next(t for t in mesh.findall("c:triangles", NS) if t.get("material") == LENS_MAT)
    ins = tri.findall("c:input", NS)
    stride = max(int(i.get("offset")) for i in ins) + 1
    p = np.array(tri.find("c:p", NS).text.split(), int).reshape(-1, stride)
    got = {}
    for i in ins:
        sem, off = i.get("semantic"), int(i.get("offset"))
        got[sem] = (P if sem == "VERTEX" else src(i.get("source")[1:]))[p[:, off]]
    pos = got["VERTEX"] * np.array([-1.0, -1.0, 1.0]) + STOCK_T
    nrm = got["NORMAL"] * np.array([-1.0, -1.0, 1.0])
    out = {}
    cx = pos.reshape(-1, 3, 3).mean(1)[:, 0]
    for name, sel in (("kerb", cx > -2.0), ("over", cx <= -2.0)):
        s3 = np.repeat(sel, 3)
        out[name] = {"pos": pos[s3], "nrm": nrm[s3], "col": got["COLOR"][s3][:, :3], "uv": got["TEXCOORD"][s3][:, :2]}
    return out


def _lamps(head):
    """(x centre, front y, [(z centre, radius)] bottom to top) of a head's three lamps, from its front-facing lens faces."""
    P = head["pos"].reshape(-1, 3, 3)
    n = head["nrm"].reshape(-1, 3, 3).mean(1)
    front = P[n[:, 1] < -0.7]
    yf = float(front[:, :, 1].mean())
    xs = front[:, :, 0]
    xc = float((xs.min() + xs.max()) / 2)
    zc = front.mean(1)[:, 2]
    order = np.argsort(zc)
    groups, cur = [], [order[0]]
    for k in order[1:]:
        if zc[k] - zc[cur[-1]] > 0.06:
            groups.append(cur)
            cur = [k]
        else:
            cur.append(k)
    groups.append(cur)
    lamps = []
    for g in groups:
        zz = front[g][:, :, 2]
        if zz.max() - zz.min() < 0.12:          # (a sliver of a lamp's rim: belongs to the one below)
            continue
        lamps.append(((float(zz.min()) + float(zz.max())) / 2, (float(zz.max()) - float(zz.min())) / 2))
    # merge into exactly three lamps by spacing
    lamps.sort()
    while len(lamps) > 3:
        gaps = [lamps[i + 1][0] - lamps[i][0] for i in range(len(lamps) - 1)]
        i = int(np.argmin(gaps))
        a, b = lamps[i], lamps[i + 1]
        lo, hi = min(a[0] - a[1], b[0] - b[1]), max(a[0] + a[1], b[0] + b[1])
        lamps[i:i + 2] = [((lo + hi) / 2, (hi - lo) / 2)]
    assert len(lamps) == 3, f"expected 3 lamps, got {lamps}"
    return xc, yf, lamps


def _lens_from_built(folder: Path, lod: str):
    """_lens' two heads read back from a built lt_tl_cantilever_plain.dae (its lens block is the kerb head, moved, then
    the overhead one in the stock place): for a machine without the game's files. _kerb_head moves the kerb head to the
    same place whatever its start."""
    root = ET.parse(folder / "lt_tl_cantilever_plain.dae").getroot()
    geom = next(g for g in root.findall(".//c:library_geometries/c:geometry", NS) if g.get("id").endswith(lod))
    gid, mesh = geom.get("id"), geom.find("c:mesh", NS)

    def src(sid, k):
        s = mesh.find(f".//c:source[@id='{gid}-{sid}']", NS)
        return np.array(s.find("c:float_array", NS).text.split(), float).reshape(-1, k)
    tri = next(t for t in mesh.findall("c:triangles", NS) if t.get("material") == LENS_MAT)
    i = np.array(tri.find("c:p", NS).text.split(), int).reshape(-1, 4)[:, 0]
    P, N, C, U = (a[i] for a in (src("positions", 3), src("normals", 3), src("colors", 3), src("map1", 2)))
    cx = np.repeat(P.reshape(-1, 3, 3).mean(1)[:, 0], 3)
    out = {k: {"pos": P[s], "nrm": N[s], "col": C[s], "uv": U[s]} for k, s in (("kerb", cx > -2.0), ("over", cx <= -2.0))}
    out["kerb"]["pos"] = out["kerb"]["pos"] - np.array([0.0, 0.0, KERB_DZ])
    return out


def _moved(head, d):
    h = dict(head)
    h["pos"] = head["pos"] + np.asarray(d, float)
    return h


# ---------------------------------------------------------------- our geometry
class Parts:
    def __init__(self):
        self.by_mat = {}

    def tri(self, mat, a, b, c):
        """One triangle, counter-clockwise seen from its front, flat normal."""
        a, b, c = (np.asarray(v, float) for v in (a, b, c))
        n = np.cross(b - a, c - a)
        L = np.linalg.norm(n)
        if L < 1e-12:
            return
        n /= L
        self.by_mat.setdefault(mat, []).append((np.stack([a, b, c]), np.stack([n, n, n])))

    def quad(self, mat, a, b, c, d):
        self.tri(mat, a, b, c)
        self.tri(mat, a, c, d)

    def box(self, mat, x0, y0, z0, x1, y1, z1):
        v = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
             (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
        for f in ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)):
            self.quad(mat, *(v[i] for i in f))

    def cylinder(self, mat, p0, p1, r, seg=12, caps=True):
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        ax = p1 - p0
        ax /= np.linalg.norm(ax)
        t = np.cross(ax, [0, 0, 1.0]) if abs(ax[2]) < 0.9 else np.cross(ax, [1.0, 0, 0])
        t /= np.linalg.norm(t)
        b = np.cross(ax, t)
        ang = np.linspace(0, 2 * np.pi, seg + 1)[:-1]
        ring = [np.cos(a) * t + np.sin(a) * b for a in ang]
        for i in range(seg):
            j = (i + 1) % seg
            self.quad(mat, p0 + r * ring[i], p0 + r * ring[j], p1 + r * ring[j], p1 + r * ring[i])
        if caps:
            for i in range(seg):
                j = (i + 1) % seg
                self.tri(mat, p1, p1 + r * ring[i], p1 + r * ring[j])
                self.tri(mat, p0, p0 + r * ring[j], p0 + r * ring[i])

    def visor(self, mat, xc, yf, zc, r=VISOR_R, length=VISOR_LEN, seg=10):
        """An open hood over a lamp: the upper ~220 deg of a tube from the housing face (yf) out to yf - length,
        both sides drawn (MAT_VISOR is double sided)."""
        a0, a1 = np.radians(-20), np.radians(200)
        ang = np.linspace(a0, a1, seg + 1)
        for i in range(seg):
            p = [(xc + r * np.cos(a), zc + r * np.sin(a)) for a in (ang[i], ang[i + 1])]
            self.quad(mat, (p[0][0], yf, p[0][1]), (p[1][0], yf, p[1][1]),
                      (p[1][0], yf - length, p[1][1]), (p[0][0], yf - length, p[0][1]))

    def plate(self, mat_face, mat_rim, x0, z0, x1, z1, y, rim, mat_back=MAT_BACK):
        """A flat plate in the y plane facing -Y: rim band, face inside it, dark back at y + 0.004."""
        self.quad(mat_face, (x0 + rim, y, z0 + rim), (x1 - rim, y, z0 + rim), (x1 - rim, y, z1 - rim), (x0 + rim, y, z1 - rim))
        for a, b, c, d in (((x0, z0), (x1, z0), (x1 - rim, z0 + rim), (x0 + rim, z0 + rim)),
                           ((x1, z0), (x1, z1), (x1 - rim, z1 - rim), (x1 - rim, z0 + rim)),
                           ((x1, z1), (x0, z1), (x0 + rim, z1 - rim), (x1 - rim, z1 - rim)),
                           ((x0, z1), (x0, z0), (x0 + rim, z0 + rim), (x0 + rim, z1 - rim))):
            self.quad(mat_rim, (a[0], y, a[1]), (b[0], y, b[1]), (c[0], y, c[1]), (d[0], y, d[1]))
        yb = y + 0.004
        self.quad(mat_back, (x0, yb, z0), (x0, yb, z1), (x1, yb, z1), (x1, yb, z0))

    def arrow_right(self, mat, xc, zc, size, y):
        """A green arrow pointing +X (the driver's right) in the y plane, facing -Y."""
        s = size
        shaft = [(-0.42 * s, -0.09 * s), (0.08 * s, -0.09 * s), (0.08 * s, 0.09 * s), (-0.42 * s, 0.09 * s)]
        self.quad(mat, *[(xc + u, y, zc + v) for u, v in shaft])
        head = [(0.02 * s, -0.27 * s), (0.44 * s, 0.0), (0.02 * s, 0.27 * s)]
        self.tri(mat, *[(xc + u, y, zc + v) for u, v in head])


def _head(parts, lens, backplate=False, arrow=False, hanger_to=None):
    """Housing + visors (+ screen / arrow plate) around a lens set; returns the housing's (x0, x1, z0, z1)."""
    xc, yf, lamps = _lamps(lens)
    zb = lamps[0][0] - lamps[0][1] - 0.075
    zt = lamps[2][0] + lamps[2][1] + 0.06
    hw = 0.17
    x0, x1 = xc - hw, xc + hw
    face = yf + 0.008                       # the housing's front just behind the lens faces
    parts.box(MAT_HOUSING, x0, face, zb, x1, face + HOUSING_DEPTH, zt)
    for zc, _r in lamps:
        parts.visor(MAT_VISOR, xc, face, zc)
    if backplate:
        mx, mz, rim = 0.16, 0.15, 0.035
        parts.plate(MAT_WHITE, MAT_RIM, x0 - mx, zb - mz, x1 + mx, zt + mz, face + 0.06, rim)
    if arrow:                               # beside the RED (top) lens, on the driver's right (+X)
        zr = lamps[2][0]
        s = 0.32
        px0 = x1 + 0.025
        parts.plate(MAT_WHITE, MAT_RIM, px0, zr - s / 2, px0 + s, zr + s / 2, face - 0.004, 0.016)
        parts.arrow_right(MAT_ARROW, px0 + s / 2, zr, s * 0.78, face - 0.008)
        parts.box(MAT_HOUSING, x1 - 0.01, face + 0.02, zr - 0.04, px0 + 0.02, face + 0.06, zr + 0.04)   # bracket
    if hanger_to is not None:
        parts.box(MAT_GALV, xc - 0.03, face + 0.08, zt, xc + 0.03, face + 0.14, hanger_to)
    return x0, x1, zb, zt


def _kerb_head(parts, kerb, pole_r, **kw):
    """The kerb head moved onto a mast of radius pole_r (its housing's back on the mast's front) and lowered."""
    xc, yf, _ = _lamps(kerb)
    dy = (-(pole_r + 0.005) - HOUSING_DEPTH - 0.008) - yf
    lens = _moved(kerb, (-xc, dy, KERB_DZ))
    x0, x1, zb, zt = _head(parts, lens, **kw)
    yback = -(pole_r + 0.005)
    for z in (zb + 0.12, zt - 0.12):        # two clamp brackets to the mast
        parts.box(MAT_GALV, -0.05, yback, z - 0.03, 0.05, 0.0, z + 0.03)
    return lens, zt


def build_variant(name, kerb, over):
    parts = Parts()
    lenses = []
    cant = name.startswith("lt_tl_cantilever")
    r, top = (CANT_R, CANT_TOP) if cant else (STRAIGHT_R, STRAIGHT_TOP)
    parts.cylinder(MAT_GALV, (0, 0, -0.30), (0, 0, top), r, seg=14)
    parts.cylinder(MAT_GALV, (0, 0, top), (0, 0, top + 0.04), r * 1.15, seg=14)     # cap
    parts.box(MAT_GALV, -0.17, -0.17, -0.02, 0.17, 0.17, 0.03)                     # base flange
    name, _, cm = name.partition("_a") if cant else (name, "", "")
    arm = int(cm) / 100.0 if cm else ARM_LEN
    backplate = name.endswith("_backplate")
    lens, zt = _kerb_head(parts, kerb, r, backplate=backplate, arrow=name == "lt_tl_pole_arrow")
    assert abs(zt - HEAD_TOP_Z) < 0.04, f"kerb head top {zt:.3f} != {HEAD_TOP_Z}"
    lenses.append(lens)
    if cant:
        parts.cylinder(MAT_GALV, (0.0, ARM_Y, ARM_Z), (-arm, ARM_Y, ARM_Z), 0.065 if arm < 8 else 0.08, seg=10)
        rod = 2.3 * min(1.6, arm / ARM_LEN)
        parts.cylinder(MAT_GALV, (0.0, ARM_Y, ARM_Z - 0.95), (-rod, ARM_Y, ARM_Z - 0.05), 0.03, seg=8)   # tie rod
        xo = _lamps(over)[0]
        spots = [xo] if not cm else [-(arm - ARM_HEAD_IN_M)] + ([-(arm - ARM_HEAD_IN_M - LANE_M)] if arm >= TWO_HEADS_M
                                                                else [])
        for x in spots:
            lens = _moved(over, (x - xo, 0.0, 0.0))
            _head(parts, lens, backplate=backplate, hanger_to=ARM_Z - 0.04)
            lenses.append(lens)
    return parts, lenses


# ---------------------------------------------------------------- writer
def _fmt(a):
    return " ".join(f"{v:.6g}" for v in np.asarray(a, float).ravel())


def write_dae(path: Path, name: str, lods):
    """lods: [(size, parts, lenses)]. One geometry per LOD, the lens triangles under the stock material symbol."""
    g_xml, n_xml = [], []
    mats_used = set()
    for size, parts, lenses in lods:
        gid = f"geom-{name}_L{size}"
        P, N, C, U, tris = [], [], [], [], []
        base = 0
        blocks = []
        L = {k: np.concatenate([ln[k] for ln in lenses]) for k in ("pos", "nrm", "col", "uv")}
        blocks.append((LENS_MAT, L["pos"], L["nrm"], L["col"], L["uv"]))
        for mat in OUR_MATS:
            if mat not in parts.by_mat:
                continue
            pos = np.concatenate([t[0] for t in parts.by_mat[mat]])
            nrm = np.concatenate([t[1] for t in parts.by_mat[mat]])
            blocks.append((mat, pos, nrm, np.ones((len(pos), 3)), np.full((len(pos), 2), 0.5)))
        for mat, pos, nrm, col, uv in blocks:
            n = len(pos)
            P.append(pos), N.append(nrm), C.append(col), U.append(uv)
            idx = np.arange(base, base + n)
            tris.append((mat, n // 3, idx))
            base += n
            mats_used.add(mat)
        P, N, C, U = (np.concatenate(x) for x in (P, N, C, U))
        tri_xml = []
        for mat, count, idx in tris:
            p = np.repeat(idx[:, None], 4, 1).ravel()
            tri_xml.append(
                f'<triangles material="{mat}" count="{count}">'
                f'<input semantic="VERTEX" source="#{gid}-vertices" offset="0"/>'
                f'<input semantic="NORMAL" source="#{gid}-normals" offset="1"/>'
                f'<input semantic="COLOR" source="#{gid}-colors" offset="2" set="0"/>'
                f'<input semantic="TEXCOORD" source="#{gid}-map1" offset="3" set="0"/>'
                f'<p>{" ".join(map(str, p))}</p></triangles>')

        def source(sid, arr, params):
            arr = np.asarray(arr, float)
            k = arr.shape[1]
            prm = "".join(f'<param name="{p}" type="float"/>' for p in params)
            return (f'<source id="{gid}-{sid}"><float_array id="{gid}-{sid}-array" count="{arr.size}">{_fmt(arr)}'
                    f'</float_array><technique_common><accessor source="#{gid}-{sid}-array" count="{len(arr)}" '
                    f'stride="{k}">{prm}</accessor></technique_common></source>')
        g_xml.append(
            f'<geometry id="{gid}" name="{name}_L{size}"><mesh>'
            + source("positions", P, "XYZ") + source("normals", N, "XYZ") + source("colors", C, "RGB")
            + source("map1", U, "ST")
            + f'<vertices id="{gid}-vertices"><input semantic="POSITION" source="#{gid}-positions"/></vertices>'
            + "".join(tri_xml) + "</mesh></geometry>")
        binds = "".join(f'<instance_material symbol="{m}" target="#{m}-material"/>' for m in [b[0] for b in blocks])
        n_xml.append(f'<node id="{name}_L{size}" name="{name}_L{size}"><instance_geometry url="#{gid}">'
                     f'<bind_material><technique_common>{binds}</technique_common></bind_material>'
                     f'</instance_geometry></node>')
    eff = "".join(f'<effect id="{m}"><profile_COMMON><technique sid="common"><phong><diffuse><color>1 1 1 1</color>'
                  f'</diffuse></phong></technique></profile_COMMON></effect>' for m in sorted(mats_used))
    mat = "".join(f'<material id="{m}-material" name="{m}"><instance_effect url="#{m}"/></material>'
                  for m in sorted(mats_used))
    text = ('<?xml version="1.0" encoding="utf-8"?>\n'
            '<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">'
            '<asset><contributor><authoring_tool>BeamNG.Earth Vilnius build_lt_traffic_lights.py</authoring_tool>'
            '</contributor><unit name="meter" meter="1"/><up_axis>Z_UP</up_axis></asset>'
            f'<library_effects>{eff}</library_effects><library_materials>{mat}</library_materials>'
            f'<library_geometries>{"".join(g_xml)}</library_geometries>'
            '<library_visual_scenes><visual_scene id="Scene" name="Scene">'
            f'<node id="base00" name="base00"><node id="start01" name="start01">{"".join(n_xml)}</node></node>'
            '<node id="nulldetail1" name="nulldetail1"/>'
            '</visual_scene></library_visual_scenes><scene><instance_visual_scene url="#Scene"/></scene></COLLADA>\n')
    path.write_text(text, encoding="utf-8")


def materials():
    def m(name, pid, col, rough, metal, ground="METAL", double=False):
        return {"name": name, "mapTo": name, "class": "Material", "persistentId": pid, "version": 1.5,
                "groundmodelName": ground,
                "Stages": [{"baseColorFactor": col, "roughnessFactor": rough, "metallicFactor": metal}, {}, {}, {}],
                "doubleSided": double}
    return {
        MAT_GALV: m(MAT_GALV, "4b1f6a30-6c2e-5d41-9e7a-2f0c1d5b7a01", [0.56, 0.58, 0.59, 1.0], 0.42, 0.75),
        MAT_HOUSING: m(MAT_HOUSING, "4b1f6a30-6c2e-5d41-9e7a-2f0c1d5b7a02", [0.025, 0.027, 0.03, 1.0], 0.55, 0.05),
        MAT_VISOR: m(MAT_VISOR, "4b1f6a30-6c2e-5d41-9e7a-2f0c1d5b7a03", [0.02, 0.022, 0.025, 1.0], 0.6, 0.05, double=True),
        MAT_WHITE: m(MAT_WHITE, "4b1f6a30-6c2e-5d41-9e7a-2f0c1d5b7a04", [0.86, 0.87, 0.88, 1.0], 0.32, 0.0),
        MAT_RIM: m(MAT_RIM, "4b1f6a30-6c2e-5d41-9e7a-2f0c1d5b7a05", [0.02, 0.02, 0.022, 1.0], 0.5, 0.0),
        MAT_ARROW: m(MAT_ARROW, "4b1f6a30-6c2e-5d41-9e7a-2f0c1d5b7a06", [0.0, 0.42, 0.2, 1.0], 0.4, 0.0),
        MAT_BACK: m(MAT_BACK, "4b1f6a30-6c2e-5d41-9e7a-2f0c1d5b7a07", [0.16, 0.17, 0.18, 1.0], 0.5, 0.3),
    }


# ---------------------------------------------------------------- check
def check(out_dir: Path, stock_bytes: bytes | None = None) -> list[str]:
    """Problems of the built heads ([] = all good): each variant's lens triangles bound to the stock
    instanced_trafficlight material, its UVs non-degenerate and (given the stock file) identical to the stock lens UVs."""
    problems = []
    stock_uv = None
    if stock_bytes is not None:
        st = _lens(stock_bytes, "_L250")
        stock_uv = np.concatenate([st["kerb"]["uv"], st["over"]["uv"], st["over"]["uv"]])
    for v in VARIANTS:
        p = out_dir / f"{v}.dae"
        if not p.is_file():
            problems.append(f"{v}: missing")
            continue
        root = ET.parse(p).getroot()
        for g in root.findall(".//c:library_geometries/c:geometry", NS):
            mesh = g.find("c:mesh", NS)
            tri = [t for t in mesh.findall("c:triangles", NS) if t.get("material") == LENS_MAT]
            if len(tri) != 1:
                problems.append(f"{v} {g.get('id')}: {len(tri)} {LENS_MAT} blocks")
                continue
            uvsrc = mesh.find(f".//c:source[@id='{g.get('id')}-map1']", NS)
            U = np.array(uvsrc.find("c:float_array", NS).text.split(), float).reshape(-1, 2)
            idx = np.array(tri[0].find("c:p", NS).text.split(), int).reshape(-1, 4)[:, 3]
            uv = U[idx]
            if np.ptp(uv[:, 0]) < 0.1 or np.ptp(uv[:, 1]) < 0.3:
                problems.append(f"{v} {g.get('id')}: degenerate lens UVs u[{uv[:, 0].min():.3f},{uv[:, 0].max():.3f}]")
            if stock_uv is not None and g.get("id").endswith("_L250"):
                n = len(uv)
                ref = stock_uv[:n] if n <= len(stock_uv) else None
                if ref is None or not np.allclose(uv, ref, atol=1e-5):
                    problems.append(f"{v}: lens UVs differ from the stock lens UVs")
        binds = {b.get("symbol") for b in root.iter(f"{{{NS['c']}}}instance_material")}
        if LENS_MAT not in binds:
            problems.append(f"{v}: no {LENS_MAT} binding")
    return problems


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--game-content", default=str(GAME_CONTENT))
    ap.add_argument("--out", action="append", help="output folder (repeatable; default the repo mod folder)")
    ap.add_argument("--from-built", help="take the lens mesh from the built heads in this folder instead of the game")
    ap.add_argument("--check", help="only check the .dae files in this folder")
    a = ap.parse_args(argv)
    stock = None if a.from_built else _stock_dae_bytes(Path(a.game_content))
    if a.check:
        probs = check(Path(a.check), stock)
        print("\n".join(probs) if probs else f"OK: {len(VARIANTS)} variants, instanced_trafficlight bound, stock lens UVs intact")
        return 1 if probs else 0
    l250, l30 = ([_lens_from_built(Path(a.from_built), k) for k in ("_L250", "_L30")] if a.from_built else
                 [_lens(stock, k) for k in ("_L250", "_L30")])
    outs = [Path(o) for o in (a.out or [str(REPO_OUT)])]
    report = {}
    for v in VARIANTS:
        lods = []
        for size, lens in ((250, l250), (30, l30)):
            parts, lenses = build_variant(v, lens["kerb"], lens["over"])
            lods.append((size, parts, lenses))
        for o in outs:
            o.mkdir(parents=True, exist_ok=True)
            write_dae(o / f"{v}.dae", v, lods)
        report[v] = {"lens_tris_L250": int(sum(len(x["pos"]) for x in lods[0][2]) // 3),
                     "other_tris_L250": int(sum(len(t) for t in lods[0][1].by_mat.values()))}
    for o in outs:
        p = o / "main.materials.json"
        cur = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}
        cur.update(materials())
        p.write_text(json.dumps(cur, indent=2) + "\n", encoding="utf-8")
        probs = check(o, stock)
        if probs:
            print("\n".join(probs))
            return 1
    print(json.dumps({"head_top_z": HEAD_TOP_Z, "sign_floor_z": SIGN_FLOOR_Z, "variants": report}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
