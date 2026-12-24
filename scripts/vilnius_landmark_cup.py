"""CUP (Vilniaus centrine universaline parduotuve, Upes g. 9), its multi-storey garage, the sunken tunnel ramp and the
surroundings (Rapolas, 2026-12-11).

Built like Baltasis tiltas (vilnius_landmark_models.py: same Mesh builder, materials, .cdae output with real Colmesh
collision, loader vilniuslod2.lua), as three shapes so each stays under the 8,192 drawn-triangle chunk budget:
  cup_building   the stepped CUP block: lower retail podium (shop fronts, tenant sign band), 3rd-floor terrace with
                 railings and dark awnings, burgundy band + corner cladding, cream panel upper volume (ribbon
                 windows, dark green glass stair recesses), roof with tar / gravel / HVAC, the white barrel-vault canopy,
                 the louvered stair tower with red trim, red CUP + 8-24 signs
  cup_garage     the multi-storey garage (vilnius_cup_garage.py, 2026-12-22): four driveable decks (floors 2 to 5, the
                 roof is parking too), the curved two-way ramp, the entry ramp from Upes g., the front wing over the
                 tunnel mouth, screens and signs
  cup_site       front surface lot (bays, islands, crossings, bike racks), the two-way tunnel under the garage, the
                 sunken concrete trench ramp walls with rails, upper-street parking bays, the west stepped lawn terraces with
                 stairs, the Konstitucijos pr. plaza apron

Frame (a, b): metres in the CUP block's own axes, from the Pastatai_3D footprints (min-area rectangle at 45.5 deg):
a runs from the river side (south-west, Upes g.) to the plaza side (north-east, Konstitucijos pr.), b along the
building from the garage end (south-east) to the Baltasis tiltas end (north-west). Heights are absolute, as the chunks.

    python scripts\\vilnius_landmark_cup.py --check      (through vilnius_landmark_models.py --id cup_building ...)
"""
import json
import math
import os
import struct
import sys
import zlib

import numpy as np

import vilnius_cup_textures as cuptex
import vilnius_cup_garage as cupgarage
import vilnius_landmark_models as vlm
from vilnius_landmark_models import Mesh, Frame, ORIGIN_LAT, ORIGIN_LON, R_EARTH

S0, T0, ANG = 357.6, 591.9, 45.5          # frame origin on the (S,T) axes of the 45.5 deg rectangle (grid metres)

# ---------------------------------------------------------------- layout (a, b metres; z absolute)
CUP_A0, CUP_A1, CUP_B0, CUP_B1 = 0.0, 53.3, 59.5, 137.4       # Pastatai rectangle of bld_348565 + bld_328041
UA0, UA1, UB0, UB1 = 9.5, 53.3, 63.0, 134.0                    # upper volume
Z_G = 97.0                 # Upes g. level at the front
Z_TER_A, Z_TER_B = 107.0, 106.6        # terrace deck (3rd floor, = Konstitucijos plaza level) and its lower step
Z_BAND0, Z_BAND1 = 107.0, 108.8        # burgundy band
Z_ROOF, Z_PAR = 120.0, 120.9           # roof deck, parapet top (Pastatai roof 120.1-123 and the 126.8 crown)
TERR_B_SPLIT = 92.0                    # terrace tier A for b >= 92

TRENCH = dict(a0=120.5, a1=182.0)                                 # sunken ramp to the plaza streets (vilnius_cup_garage.py)
LOT = (-41.0, -2.5, 28.5, 138.0)                                # front lot (a0, a1, b0, b1); south of it, between the
LOT_SOUTH = (-41.0, -6.6, 6.0, 28.5)                             # streets, the way to the garage ramp and the tunnel
LOT_PAINT_B0 = 28.0                                              # bays / islands start here (the ramp + tunnel exit lie below)
TERRACES = (8.0, 38.0, 146.0, 206.0)                             # west stepped lawn (a0, a1, b0, b1)

CUP_MATERIALS = {
    #  name                 sRGB              rough  metal
    "cup_cream":          ((0.90, 0.85, 0.74), 0.52, 0.0),
    "cup_cream_seam":     ((0.78, 0.73, 0.62), 0.58, 0.0),
    "cup_sign_band":      ((0.94, 0.91, 0.84), 0.55, 0.0),
    "cup_burgundy":       ((0.62, 0.14, 0.19), 0.55, 0.0),
    "cup_glass_dark":     ((0.20, 0.26, 0.29), 0.08, 0.25),
    "cup_glass_green":    ((0.13, 0.36, 0.27), 0.08, 0.25),
    "cup_glass_shop":     ((0.27, 0.36, 0.40), 0.07, 0.20),
    "cup_frame":          ((0.23, 0.24, 0.25), 0.45, 0.60),
    "cup_red":            ((0.88, 0.10, 0.10), 0.45, 0.0),
    "cup_white":          ((0.94, 0.94, 0.92), 0.50, 0.0),
    "cup_vault":          ((0.95, 0.96, 0.97), 0.30, 0.10),
    "cup_tar":            ((0.40, 0.40, 0.41), 0.92, 0.0),
    "cup_gravel":         ((0.55, 0.54, 0.51), 0.95, 0.0),
    "cup_hvac":           ((0.74, 0.76, 0.78), 0.50, 0.40),
    "cup_louver":         ((0.25, 0.26, 0.27), 0.50, 0.50),
    "cup_concrete":       ((0.68, 0.67, 0.64), 0.85, 0.0),
    "cup_concrete_old":   ((0.54, 0.53, 0.50), 0.90, 0.0),
    "cup_asphalt":        ((0.47, 0.47, 0.48), 0.90, 0.0),
    "cup_line_white":     ((0.93, 0.93, 0.90), 0.65, 0.0),
    "cup_line_yellow":    ((0.95, 0.78, 0.12), 0.60, 0.0),
    "cup_yellow":         ((0.96, 0.80, 0.10), 0.55, 0.0),
    "cup_blue":           ((0.10, 0.32, 0.78), 0.45, 0.0),
    "cup_mesh":           ((0.80, 0.82, 0.84), 0.35, 0.85),
    "cup_grass":          ((0.36, 0.56, 0.23), 0.95, 0.0),
    "cup_paving":         ((0.64, 0.62, 0.58), 0.85, 0.0),
    "cup_galv":           ((0.72, 0.74, 0.76), 0.35, 0.80),
    "cup_light":          ((0.98, 0.95, 0.85), 0.50, 0.0),
    "cup_interior":       ((0.52, 0.47, 0.40), 0.80, 0.0),
}
DARK_OK = {"cup_burgundy", "cup_glass_dark", "cup_glass_green", "cup_glass_shop", "cup_frame", "cup_red", "cup_blue",
           "cup_tar", "cup_louver"}
DARK_MIN = 0.045            # designed dark colours (burgundy, glass, frames): not shadow-sampled, floor at this lum.

MATERIAL_EXTRA = {
    "cup_mesh": {"root": {"alphaTest": True, "alphaRef": 120, "doubleSided": True}, "map": "cup_perf.dds"},
    "cup_asphalt": {"root": {"groundmodelName": "ASPHALT"}, "map": "cup_asphalt.dds"},
    "cup_concrete": {"root": {"groundmodelName": "CONCRETE"}, "map": "cup_concrete.dds"},
    "cup_concrete_old": {"root": {"groundmodelName": "CONCRETE"}, "map": "cup_concrete.dds"},
    "cup_line_white": {"root": {"zBias": 2}, "map": "white.dds"},
    "cup_vault": {"root": {"translucent": True, "translucentBlendOp": "LerpAlpha", "doubleSided": True},
                  "stage": {"baseColorFactor": [0.95, 0.96, 0.97, 0.5]}},
    "cup_light": {"stage": {"emissiveFactor": [1.0, 0.93, 0.75]}},
}


def write_asphalt_png(path):
    """Seamless 256x256 weathered Vilnius asphalt albedo (encoded to mipmapped BC1 DDS by builder)."""
    from PIL import Image
    rng = np.random.default_rng(202604)
    n = 256
    base = np.full((n, n, 3), [114.0, 115.0, 118.0], dtype=np.float32)
    fine = rng.normal(0.0, 9.5, (n, n, 1)).astype(np.float32)
    coarse = rng.normal(0.0, 6.0, (n // 8, n // 8, 1)).astype(np.float32)
    coarse = np.repeat(np.repeat(coarse, 8, axis=0), 8, axis=1)
    img = np.clip(base + fine + coarse, 55, 175).astype(np.uint8)
    Image.fromarray(img, "RGB").save(path)


def write_concrete_png(path):
    """Seamless 256x256 precast concrete albedo with subtle panel seams (encoded to mipmapped BC1 DDS)."""
    from PIL import Image
    rng = np.random.default_rng(202605)
    n = 256
    base = np.full((n, n, 3), [168.0, 166.0, 160.0], dtype=np.float32)
    grain = rng.normal(0.0, 5.5, (n, n, 1)).astype(np.float32)
    img = np.clip(base + grain, 115, 215).astype(np.uint8)
    img[0:2, :, :] = (img[0:2, :, :] * 0.82).astype(np.uint8)
    img[:, 0:2, :] = (img[:, 0:2, :] * 0.82).astype(np.uint8)
    Image.fromarray(img, "RGB").save(path)


def write_perf_png(path):
    """64x64 RGBA: round holes every 16 px (4 per metre of the metre UVs), alpha 0 inside them (alpha tested)."""
    N = 64
    raw = b""
    for y in range(N):
        row = bytearray([0])
        for x in range(N):
            cx, cy = (x % 16) - 7.5, (y % 16) - 7.5
            hole = cx * cx + cy * cy < 5.4 ** 2
            row += bytes((205, 208, 212, 0 if hole else 255))
        raw += bytes(row)

    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", N, N, 8, 6, 0, 0, 0))
                + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


TEXTURES = {
    "cup_perf.png": write_perf_png,
    "cup_asphalt.png": write_asphalt_png,
    "cup_concrete.png": write_concrete_png,
}


def register():
    for k, v in CUP_MATERIALS.items():
        if k not in vlm.MATERIALS:
            vlm.MATERIALS[k] = v
            vlm.MAT_NAMES.append(k)
    cuptex.register()
    vlm.MATERIAL_EXTRA.update(MATERIAL_EXTRA)
    vlm.TEXTURES.update(TEXTURES)


# ---------------------------------------------------------------- frame + ground
class CFrame(Frame):
    """(a, b, z) -> grid metres; a to the north-east, b to the north-west."""

    def __init__(self):
        r = math.radians(ANG)
        self.u = np.array([math.cos(r), math.sin(r)])
        self.n = np.array([-self.u[1], self.u[0]])
        self.o = S0 * self.u + T0 * self.n
        self.length = 0.0


def _gz(F, ground):
    def gz(a, b):
        if ground is None:                      # (no DTM: a plausible slope, so --check still runs)
            t = min(1.0, max(0.0, (a - 14.0) / 36.0))
            return 97.0 + 9.5 * t * t * (3 - 2 * t)
        v = ground(*F.xy(a, b))
        return float(v) if np.isfinite(v) else 97.0
    return gz


def out3(F, na, nb, nz=0.0):
    v = F.u * na + F.n * nb
    return [float(v[0]), float(v[1]), nz]


def vq(m, F, p0, p1, z0, z1, mat, out_ab, z0b=None, z1b=None):
    """A vertical quad over the (a, b) segment p0-p1, z0..z1 (z0b / z1b: the far end's), facing out_ab."""
    z0b = z0 if z0b is None else z0b
    z1b = z1 if z1b is None else z1b
    m.quad(F.p(p0[0], p0[1], z0), F.p(p1[0], p1[1], z0b), F.p(p1[0], p1[1], z1b), F.p(p0[0], p0[1], z1), mat,
           out=out3(F, *out_ab))


def bx(m, F, a0, a1, b0, b1, z0, z1, mat, top=True, bottom=False):
    m.box(F.xy([a0, a1, a1, a0], [b0, b0, b1, b1]), z0, z1, mat, top=top, bottom=bottom)


def hq(m, F, a0, a1, b0, b1, z, mat, up=True):
    m.poly([F.p(a0, b0, z), F.p(a1, b0, z), F.p(a1, b1, z), F.p(a0, b1, z)], mat, out=[0, 0, 1 if up else -1])


def clip_rect(poly, a0, a1, b0, b1):
    """Sutherland-Hodgman: convex polygon [(a, b)...] cut to a rectangle."""
    def clip(pts, inside, inter):
        out = []
        for i in range(len(pts)):
            p, q = pts[i], pts[(i + 1) % len(pts)]
            ip, iq = inside(p), inside(q)
            if ip:
                out.append(p)
            if ip != iq:
                out.append(inter(p, q))
        return out
    P = list(poly)
    for ax, lim, sgn in ((0, a0, 1), (0, a1, -1), (1, b0, 1), (1, b1, -1)):
        if not P:
            break

        def inside(p, ax=ax, lim=lim, sgn=sgn):
            return (p[ax] - lim) * sgn >= -1e-9

        def inter(p, q, ax=ax, lim=lim):
            t = (lim - p[ax]) / (q[ax] - p[ax])
            return (p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1]))
        P = clip(P, inside, inter)
    # drop repeated and collinear points (they would fan into zero-area collision triangles)
    out = []
    for p in P:
        if not out or math.hypot(p[0] - out[-1][0], p[1] - out[-1][1]) > 1e-6:
            out.append(p)
    if len(out) > 1 and math.hypot(out[0][0] - out[-1][0], out[0][1] - out[-1][1]) <= 1e-6:
        out.pop()
    k = 0
    while k < len(out) and len(out) >= 3:
        p, q, r = out[k - 1], out[k], out[(k + 1) % len(out)]
        if abs((q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])) < 1e-7:
            out.pop(k)
        else:
            k += 1
    return out


def poly_area(P):
    return 0.5 * sum(P[i][0] * P[(i + 1) % len(P)][1] - P[(i + 1) % len(P)][0] * P[i][1] for i in range(len(P)))


def round_rect(a0, a1, b0, b1, R, n=8):
    """Rectangle with its two a0 corners rounded (radius R): CCW in (a, b)."""
    P = [(a1, b0), (a1, b1), (a0 + R, b1)]
    for k in range(1, n + 1):
        t = math.pi / 2 + k * (math.pi / 2) / n
        P.append((a0 + R + R * math.cos(t), b1 - R + R * math.sin(t)))
    for k in range(1, n + 1):
        t = math.pi + k * (math.pi / 2) / n
        P.append((a0 + R + R * math.cos(t), b0 + R + R * math.sin(t)))
    return P


# ---------------------------------------------------------------- lettering (block letters / seven-segment digits)
def finish_textures(mid, vis):
    """After the checks: surfaces split and UVs laid for the game's textures (vilnius_cup_textures)."""
    return cuptex.apply(vis, CFrame(), terrace_z=Z_TER_B - 1.0 if mid == "cup_building" else None)


_GLYPHS = {}


def _glyph(ch):
    """A letter's outline and triangles, 1 high (cup_glyphs.json: Liberation Sans Bold, "sC" "sU" "sP" its serif)."""
    if not _GLYPHS:
        import json
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "cup_glyphs.json"), encoding="utf-8") as f:
            _GLYPHS.update(json.load(f))
    return _GLYPHS[ch]


def text_width(s, h, gap=0.16, serif=False):
    return h * (sum(_glyph("s" + c if serif else c)["w"] for c in s) + gap * (len(s) - 1))


def text(m, F, o_ab, right, nrm, z_base, h, s, depth, mat, gap=0.16, serif=False, glyphs=None):
    """Raised letters starting at o_ab, running along `right` (unit, in a/b), standing out along `nrm`."""
    cu = 0.0
    o, right, nrm = np.asarray(o_ab, float), np.asarray(right, float), np.asarray(nrm, float)
    out3 = np.array([*(F.u * nrm[0] + F.n * nrm[1]), 0.0])

    def pt(x, y, d):
        q = o + right * (cu + x * h) + nrm * d
        return F.p(q[0], q[1], z_base + y * h)
    for g in (glyphs or ["s" + c if serif else c for c in s]):
        G = _glyph(g)
        for t in G["tris"]:
            m.poly([pt(x, y, depth) for x, y in t], mat, out=out3)
        for x0, y0, x1, y1 in G["edges"] if depth > 0.03 else ():
            e = right * (y1 - y0)
            m.quad(pt(x0, y0, 0), pt(x1, y1, 0), pt(x1, y1, depth), pt(x0, y0, depth), mat,
                   out=[*(F.u * e[0] + F.n * e[1]), -(x1 - x0)])
        cu += (G["w"] + gap) * h
    return cu - gap * h


# ---------------------------------------------------------------- shared set-up
def _setup(ground):
    register()
    F = CFrame()
    return F, cupgarage.game_ground(F, _gz(F, ground))


def _tube(m, F, a0, b0, z0, a1, b1, z1, r, mat, n=4):
    m.tube([*F.xy(a0, b0), z0], [*F.xy(a1, b1), z1], r, r, mat, n=n)


def rail_line(m, F, p0, p1, z_of, h, mat="cup_frame", post_gap=2.0, r=0.035, rails=(1.0, 0.55)):
    """Posts + rails along an (a, b) segment; z_of(a, b) = the walking surface."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    L = float(np.hypot(*(p1 - p0)))
    k = max(1, int(round(L / post_gap)))
    pts = [p0 + (p1 - p0) * i / k for i in range(k + 1)]
    for q in pts:
        z = z_of(*q)
        m.tube([*F.xy(*q), z], [*F.xy(*q), z + h], r, r, mat, n=3)
    for fr in rails:
        for q0, q1 in zip(pts[:-1], pts[1:]):
            m.tube([*F.xy(*q0), z_of(*q0) + h * fr], [*F.xy(*q1), z_of(*q1) + h * fr], r * 0.7, r * 0.7, mat, n=3)


# ================================================================= CUP building
def _face(vis, F, p0, p1, out, z_lo, z_hi, floors, recesses=(), seam=2.4, win=(1.0, 2.8), pier=0.9, name=""):
    """One upper facade: cream panel wall with seams, dark ribbon windows per floor, dark green glass full-height recesses."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    L = float(np.hypot(*(p1 - p0)))
    d = (p1 - p0) / L
    on = np.asarray(out, float)

    def P(s, off=0.0):
        q = p0 + d * s + on * off
        return (float(q[0]), float(q[1]))
    spans, s0 = [], 0.0
    for (r0, r1) in sorted(recesses):
        spans.append((s0, r0))
        s0 = r1
    spans.append((s0, L))
    fh = (z_hi - 0.9 - z_lo) / floors            # (parapet 0.9 m above the last floor)
    for (x0, x1) in spans:
        if x1 - x0 < 0.2:
            continue
        vq(vis, F, P(x0), P(x1), z_lo, z_hi, "cup_cream", out)
        for s in np.arange(x0 + seam, x1 - 0.3, seam):              # panel seams
            vq(vis, F, P(s - 0.02, 0.02), P(s + 0.02, 0.02), z_lo, z_hi, "cup_cream_seam", out)
        for f in range(floors):
            zf = z_lo + f * fh
            vq(vis, F, P(x0, 0.02), P(x1, 0.02), zf - 0.02, zf + 0.02, "cup_cream_seam", out)
            if x1 - x0 > 2 * pier + 0.8:
                zw0, zw1 = zf + win[0], zf + win[1]
                vq(vis, F, P(x0 + pier - 0.06, 0.03), P(x1 - pier + 0.06, 0.03), zw0 - 0.06, zw1 + 0.06, "cup_frame", out)
                vq(vis, F, P(x0 + pier, 0.05), P(x1 - pier, 0.05), zw0, zw1, "cup_glass_dark", out)
    for (r0, r1) in recesses:                                       # stair / atrium recess, 1.2 m deep, full height
        dep = 1.2
        vq(vis, F, P(r0, -dep), P(r1, -dep), z_lo, z_hi - 0.9, "cup_glass_green", out)
        vq(vis, F, P(r0, -dep + 0.04), P(r1, -dep + 0.04), z_lo, z_lo + 0.12, "cup_frame", out)
        for f in range(floors + 1):
            zf = min(z_lo + f * fh, z_hi - 0.9)
            vq(vis, F, P(r0, -dep + 0.04), P(r1, -dep + 0.04), zf - 0.06, zf + 0.06, "cup_frame", out)
        nm = (-d[0], -d[1])
        for s, o2 in ((r0, d), (r1, -d)):
            vq(vis, F, P(s), P(s, -dep), z_lo, z_hi, "cup_cream", (float(o2[0]), float(o2[1])))
        for k in range(1, int((r1 - r0) / 1.5)):
            s = r0 + k * 1.5
            vq(vis, F, P(s - 0.04, -dep + 0.05), P(s + 0.04, -dep + 0.05), z_lo, z_hi - 0.9, "cup_frame", out)
        vq(vis, F, P(r0, 0.0), P(r1, 0.0), z_hi - 0.9, z_hi, "cup_cream", out)      # parapet closes over the recess


def _awning(vis, F, a_wall, b0, b1, z_wall, z_out, depth, mat="cup_frame"):
    """A sloped dark canopy from the wall (a_wall, z_wall) out to a_wall - depth at z_out (towards the river)."""
    a_out = a_wall - depth
    vis.quad(F.p(a_wall, b0, z_wall), F.p(a_wall, b1, z_wall), F.p(a_out, b1, z_out), F.p(a_out, b0, z_out), mat,
             out=[0, 0, 1])
    vis.quad(F.p(a_wall, b0, z_wall), F.p(a_wall, b1, z_wall), F.p(a_out, b1, z_out), F.p(a_out, b0, z_out), mat,
             out=[0, 0, -1])
    vq(vis, F, (a_out, b0), (a_out, b1), z_out - 0.3, z_out, mat, (-1, 0))
    for b in (b0, b1):
        vis.poly([F.p(a_wall, b, z_wall), F.p(a_out, b, z_out), F.p(a_out, b, z_out - 0.3)], mat,
                 out=[*F.n * (1 if b == b1 else -1), 0])
        _tube(vis, F, a_out + 0.1, b, z_out - 0.3, a_out + 0.1, b, z_out - 2.5, 0.04, "cup_frame", n=3)


def build_cup_building(ground=None):
    F, gz = _setup(ground)
    vis, col = Mesh(), Mesh()
    info = dict(frame=F, kind="cup")
    b0, b1 = CUP_B0, CUP_B1
    rng = np.random.RandomState(7)

    # ---- podium, south-west (Upes g.) elevation: shop fronts under a tenant sign band
    zp = 96.4
    vq(vis, F, (0, b0), (0, b1), zp, 97.45, "cup_concrete", (-1, 0))
    corner_w = 8.0
    for (c0, c1) in ((b0, b0 + corner_w), (b1 - corner_w, b1)):                # maroon cladding on the corner walls
        vq(vis, F, (0, c0), (0, c1), 97.45, 100.9, "cup_burgundy", (-1, 0))        # (cream above, as on the photos)
        for s in np.arange(c0 + 2.0, c1, 2.0):
            vq(vis, F, (-0.02, s - 0.02), (-0.02, s + 0.02), 97.45, 100.9, "cup_frame", (-1, 0))
    nb = 15
    bw = (b1 - b0 - 2 * corner_w) / nb
    for i in range(nb):
        s0, s1 = b0 + corner_w + i * bw, b0 + corner_w + (i + 1) * bw
        vq(vis, F, (-0.03, s0 + 0.07), (-0.03, s1 - 0.07), 97.45, 100.9, "cup_glass_shop", (-1, 0))
        vq(vis, F, (-0.05, s0 - 0.07), (-0.05, s0 + 0.07), 97.45, 100.95, "cup_frame", (-1, 0))
        vq(vis, F, (-0.05, s0), (-0.05, s1), 100.85, 101.0, "cup_frame", (-1, 0))
        vq(vis, F, (-0.05, s0 + 0.5), (-0.05, s0 + 0.62), 97.45, 100.9, "cup_frame", (-1, 0))
        # tenant sign (dark / white / maroon plates on the cream band)
        sm = ("cup_frame", "cup_white", "cup_burgundy", "cup_blue")[int(rng.randint(0, 4))]
        vq(vis, F, (-0.06, s0 + 0.35), (-0.06, s1 - 0.35), 101.2, 102.2, sm, (-1, 0))
    vq(vis, F, (0, b0), (0, b1), 100.9, 102.5, "cup_sign_band", (-1, 0))
    # the shop floors behind the glass (the heightfield's hill must not show through): back wall, floor, ceiling + lights
    c0_, c1_ = b0 + corner_w, b1 - corner_w
    vq(vis, F, (3.0, c0_), (3.0, c1_), 97.45, 100.9, "cup_interior", (-1, 0))
    hq(vis, F, 0.0, 3.0, c0_, c1_, 97.45, "cup_paving")
    hq(vis, F, 0.0, 3.0, c0_, c1_, 100.9, "cup_interior", up=False)
    for s_ in np.arange(c0_ + 2.0, c1_ - 1.0, 4.0):
        hq(vis, F, 1.0, 1.25, s_, s_ + 2.5, 100.89, "cup_light", up=False)
    for s_ in (c0_, c1_):
        vq(vis, F, (0.0, s_), (3.0, s_), 97.45, 100.9, "cup_interior", (0, 1 if s_ == c0_ else -1))
    for tier, (t0, t1, ztop) in enumerate(((b0, TERR_B_SPLIT, Z_TER_B), (TERR_B_SPLIT, b1, Z_TER_A))):
        vq(vis, F, (0, t0), (0, t1), 102.5, ztop, "cup_cream", (-1, 0))
        for s in np.arange(t0 + 2.4, t1 - 0.3, 2.4):
            vq(vis, F, (-0.02, s - 0.02), (-0.02, s + 0.02), 102.5, ztop, "cup_cream_seam", (-1, 0))
    # coping + terrace decks (3rd floor), stepped
    for (t0, t1, z) in ((b0, TERR_B_SPLIT, Z_TER_B), (TERR_B_SPLIT, b1, Z_TER_A)):
        hq(vis, F, 0.0, UA0, t0, t1, z, "cup_paving")
        hq(vis, F, -0.15, 0.0, t0, t1, z, "cup_concrete")
    vq(vis, F, (0, TERR_B_SPLIT), (UA0, TERR_B_SPLIT), Z_TER_B, Z_TER_A, "cup_cream", (0, -1))      # the step between tiers
    vq(vis, F, (UA0, UB0), (UA0, TERR_B_SPLIT), Z_TER_B, Z_BAND0, "cup_cream", (-1, 0))               # upper volume's foot over tier B
    for s_ in np.arange(UB0 + 2.4, TERR_B_SPLIT - 0.3, 2.4):
        vq(vis, F, (UA0 - 0.02, s_ - 0.02), (UA0 - 0.02, s_ + 0.02), Z_TER_B, Z_BAND0, "cup_cream_seam", (-1, 0))
    vq(vis, F, (UA0, UB0), (0.0, UB0), Z_TER_B, Z_TER_B + 0.001, "cup_cream", (0, -1)) if False else None
    rail_line(vis, F, (0.1, b0 + corner_w), (0.1, TERR_B_SPLIT), lambda a, b: Z_TER_B, 1.1)
    rail_line(vis, F, (0.1, TERR_B_SPLIT), (0.1, b1 - corner_w), lambda a, b: Z_TER_A, 1.1)
    for aw_b in ((97.0, 105.0), (108.5, 117.0), (121.0, 129.0)):
        _awning(vis, F, UA0, aw_b[0], aw_b[1], Z_TER_A + 2.9, Z_TER_A + 2.2, 4.6)
    _awning(vis, F, UA0, 70.0, 80.0, Z_TER_B + 2.9, Z_TER_B + 2.2, 4.6)
    # ground-floor outdoor cafe enclosures (glass boxes with dark flat roofs, on the front lot)
    for (c0, c1) in ((74.0, 83.0), (98.0, 108.0), (118.0, 126.0)):
        ae = -5.2
        zt = 100.0
        for (p, q, o) in (((ae, c0), (ae, c1), (-1, 0)), ((ae, c0), (0, c0), (0, -1)), ((ae, c1), (0, c1), (0, 1))):
            vq(vis, F, p, q, 97.1, zt, "cup_glass_shop", o)
            pf, qf = [(x[0] + 0.02 * o[0], x[1] + 0.02 * o[1]) for x in (p, q)]          # the frame stands off the glass
            vq(vis, F, pf, qf, zt - 0.12, zt, "cup_frame", o)
            vq(vis, F, pf, qf, 97.1, 97.4, "cup_frame", o)
            kk = max(1, int(np.hypot(q[0] - p[0], q[1] - p[1]) / 2.2))
            for k in range(kk + 1):
                t = k / kk
                s = (p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t)
                _tube(vis, F, s[0], s[1], 97.1, s[0], s[1], zt, 0.04, "cup_frame", n=3)
        bx(vis, F, ae - 0.25, 0.0, c0 - 0.25, c1 + 0.25, zt, zt + 0.22, "cup_frame")
        bx(col, F, ae, 0.0, c0, c1, 96.6, zt + 0.22, "cup_frame")

    # ---- upper volume: burgundy band + cream panels
    for (p0, p1, o) in (((UA0, UB0), (UA0, UB1), (-1, 0)), ((UA0, UB1), (UA1, UB1), (0, 1)),
                        ((UA1, UB1), (UA1, UB0), (1, 0)), ((UA1, UB0), (UA0, UB0), (0, -1))):
        e = 0.3
        q0 = (p0[0] + o[0] * e, p0[1] + o[1] * e)
        q1 = (p1[0] + o[0] * e, p1[1] + o[1] * e)
        vq(vis, F, q0, q1, Z_BAND0, Z_BAND1, "cup_burgundy", o)
        vq(vis, F, q0, q1, Z_BAND1, Z_BAND1 + 0.001, "cup_burgundy", o)
        top = [F.p(*p0, Z_BAND1), F.p(*p1, Z_BAND1), F.p(*q1, Z_BAND1), F.p(*q0, Z_BAND1)]
        vis.poly(top, "cup_burgundy", out=[0, 0, 1])
    _face(vis, F, (UA0, UB0), (UA0, UB1), (-1, 0), Z_BAND1, Z_PAR, 3, recesses=[(9.0, 13.5), (36.0, 40.5), (61.0, 65.5)])
    _face(vis, F, (UA0, UB1), (UA1, UB1), (0, 1), Z_BAND1, Z_PAR, 3, recesses=[(17.0, 22.0)])
    _face(vis, F, (UA1, UB1), (UA1, UB0), (1, 0), Z_BAND1, Z_PAR, 3, recesses=[(28.0, 36.0), (52.0, 56.0)])
    _face(vis, F, (UA1, UB0), (UA0, UB0), (0, -1), Z_BAND1, Z_PAR, 3, recesses=[(12.0, 16.0)])
    # the podium's end walls (b0 and b1 faces, down to the sloping ground)
    for (b, o) in ((b1, 1), (b0, -1)):
        pts = [(a, gz(a, b)) for a in np.arange(CUP_A0, CUP_A1 + 0.1, 3.0)]
        for (aa, za), (ab_, zb) in zip(pts[:-1], pts[1:]):
            top = Z_TER_A
            if za + 0.4 >= top and zb + 0.4 >= top:
                continue
            foot = min(za, zb) - 0.6
            if aa < 14.0 and foot < 100.9:                                     # maroon to the top of the shop fronts
                vq(vis, F, (aa, b), (ab_, b), foot, 100.9, "cup_burgundy", (0, o))
                foot = 100.9
            vq(vis, F, (aa, b), (ab_, b), foot, top, "cup_cream", (0, o))
    # lower step wall above podium for b<92 (upper volume rises from 104.4)
    # north-east face foot (plaza side): upper volume stands on the plaza at ~106.2
    vq(vis, F, (UA1, UB0), (UA1, UB1), 105.2, Z_BAND0, "cup_concrete_old", (1, 0))
    # north (plaza) entrance: glass portal with a flat canopy, flush with the plaza
    ae = UA1
    vq(vis, F, (ae + 0.08, 96.0), (ae + 0.08, 104.0), Z_TER_A, Z_TER_A + 3.4, "cup_glass_shop", (1, 0))
    for s in np.arange(96.0, 104.01, 2.0):
        vq(vis, F, (ae + 0.10, s - 0.05), (ae + 0.10, s + 0.05), Z_TER_A, Z_TER_A + 3.4, "cup_frame", (1, 0))
    bx(vis, F, ae, ae + 3.0, 95.0, 105.0, Z_TER_A + 3.4, Z_TER_A + 3.7, "cup_burgundy")

    # ---- roof deck, parapet, gravel, HVAC
    vis.poly([F.p(UA0 + 0.4, UB0 + 0.4, Z_ROOF), F.p(UA1 - 0.4, UB0 + 0.4, Z_ROOF), F.p(UA1 - 0.4, UB1 - 0.4, Z_ROOF),
              F.p(UA0 + 0.4, UB1 - 0.4, Z_ROOF)], "cup_tar", out=[0, 0, 1])
    for (g0, g1, h0, h1) in ((12.0, 28.0, 70.0, 82.0), (14.0, 50.0, 112.0, 130.0), (46.0, 52.0, 78.0, 108.0)):
        hq(vis, F, g0, g1, h0, h1, Z_ROOF + 0.012, "cup_gravel")
    for (a0, a1, c0, c1) in ((UA0, UA0 + 0.4, UB0, UB1), (UA1 - 0.4, UA1, UB0, UB1), (UA0, UA1, UB0, UB0 + 0.4),
                             (UA0, UA1, UB1 - 0.4, UB1)):
        bx(vis, F, a0, a1, c0, c1, Z_ROOF, Z_PAR + 0.05, "cup_cream")
    hvac = [(14, 60, 70.0, 5.0, 1.3), (20, 24, 66.5, 2.4, 1.5), (30, 36, 66.0, 3.0, 1.4), (14, 18, 118.0, 2.6, 1.5),
            (24, 26, 122.0, 3.4, 1.8), (34, 38, 118.0, 2.4, 1.4), (46, 50, 126.0, 3.2, 1.6), (47, 50, 90.0, 2.6, 1.4)]
    for (a_, _x, b_, w_, h_) in hvac:
        a_, b_ = float(a_), float(b_)
        if b_ > 100 and a_ < 12:
            continue
        bx(vis, F, a_, a_ + w_, b_, b_ + w_ * 0.6, Z_ROOF, Z_ROOF + h_, "cup_hvac")
        bx(col, F, a_, a_ + w_, b_, b_ + w_ * 0.6, Z_ROOF, Z_ROOF + h_, "cup_hvac")

    # ---- the white barrel-vault canopy over the 6th-floor terrace (axis along a, span across b)
    va0, va1, vb0, vb1 = 14.0, 44.0, 84.0, 108.0
    spring, crown = 121.0, 126.0
    half = (vb1 - vb0) / 2
    Rv = (half ** 2 + (crown - spring) ** 2) / (2 * (crown - spring))
    cb = (vb0 + vb1) / 2
    th0 = math.asin(half / Rv)
    nseg = 14
    angs = np.linspace(-th0, th0, nseg + 1)
    prof = [(cb + Rv * math.sin(t), crown - Rv + Rv * math.cos(t)) for t in angs]
    ribs = np.linspace(va0, va1, 7)
    for (ba, za) in ((vb0, Z_ROOF), (vb1, Z_ROOF)):                  # kerb walls the vault springs from
        bx(vis, F, va0, va1, ba - 0.2, ba + 0.2, Z_ROOF, spring, "cup_white")
    for i in range(len(ribs) - 1):
        for k in range(nseg):
            (b_p, z_p), (b_q, z_q) = prof[k], prof[k + 1]
            vis.quad(F.p(ribs[i], b_p, z_p), F.p(ribs[i + 1], b_p, z_p), F.p(ribs[i + 1], b_q, z_q),
                     F.p(ribs[i], b_q, z_q), "cup_vault", out=[0, 0, 1])
    for a_r in ribs:
        for k in range(nseg):
            (b_p, z_p), (b_q, z_q) = prof[k], prof[k + 1]
            vis.tube([*F.xy(a_r, b_p), z_p], [*F.xy(a_r, b_q), z_q], 0.09, 0.09, "cup_white", n=4)
    for a_g, o in ((va0, -1), (va1, 1)):                              # end gables (translucent)
        pts = [F.p(a_g, b_p, z_p) for (b_p, z_p) in prof] + [F.p(a_g, prof[-1][0], spring), F.p(a_g, prof[0][0], spring)]
        vis.poly(pts, "cup_vault", out=[*(F.u * o), 0])
    vis.box(F.xy([va0, va1, va1, va0], [vb0 - 0.4, vb0 - 0.4, vb1 + 0.4, vb1 + 0.4]), Z_ROOF, Z_ROOF + 0.05,
            "cup_paving", top=True)
    # ---- louvered stair / mechanical tower with red roof trim, by the garage corner
    ta0, ta1, tb0, tb1, tz = 38.0, 52.0, UB0 + 0.4, UB0 + 11.5, 124.6
    bx(vis, F, ta0, ta1, tb0, tb1, Z_ROOF, tz, "cup_louver", top=False)
    bx(col, F, ta0, ta1, tb0, tb1, Z_ROOF, tz, "cup_louver")
    for (p0, p1, o) in (((ta0, tb0), (ta1, tb0), (0, -1)), ((ta0, tb0), (ta0, tb1), (-1, 0)),
                        ((ta0, tb1), (ta1, tb1), (0, 1)), ((ta1, tb0), (ta1, tb1), (1, 0))):
        for z in np.arange(Z_ROOF + 0.5, tz - 0.3, 0.45):
            e = 0.06
            q0 = (p0[0] + o[0] * e, p0[1] + o[1] * e)
            q1 = (p1[0] + o[0] * e, p1[1] + o[1] * e)
            vq(vis, F, q0, q1, z, z + 0.16, "cup_slat", o)
    bx(vis, F, ta0 - 0.35, ta1 + 0.35, tb0 - 0.35, tb1 + 0.35, tz, tz + 0.4, "cup_red")

    # ---- signs: red CUP letters on the south-west upper facade, small 0-24 beside, a second CUP on the north-west end
    hL = 3.2
    wC = text_width("CUP", hL, serif=True)
    text(vis, F, (UA0 - 0.35, 94.0 - wC / 2 + wC), (0, -1), (-1, 0), 115.8, hL, "CUP", 0.45, "cup_red", serif=True)
    text(vis, F, (UA0 - 0.35, 112.0 + 4.6), (0, -1), (-1, 0), 117.2, 1.3, "8-24", 0.25, "cup_red")
    text(vis, F, (28.0 + wC / 2, UB1 + 0.35), (-1, 0), (0, 1), 115.8, hL, "CUP", 0.45, "cup_red", serif=True)
    info.update(podium_sw=(0.0, b0, b1), upper=(UA0, UA1, UB0, UB1), vault=(va0, va1, vb0, vb1, spring, crown),
                tower=(ta0, ta1, tb0, tb1, tz))
    # ---- collision: the block as a few convex boxes (no collision on railings, awnings, signs)
    bx(col, F, CUP_A0, CUP_A1, CUP_B0, CUP_B1, 96.0, Z_TER_B, "cup_cream")
    bx(col, F, CUP_A0, UA0, TERR_B_SPLIT, CUP_B1, Z_TER_B - 0.5, Z_TER_A, "cup_cream")
    bx(col, F, UA0, UA1, UB0, UB1, Z_TER_B - 0.5, Z_PAR, "cup_cream")
    return vis, col, info


# ================================================================= garage
def build_cup_garage(ground=None):
    F, gz = _setup(ground)
    vis, col = Mesh(), Mesh()
    return vis, col, cupgarage.build_garage(F, gz, vis, col)


# ================================================================= site: lot, trench, terraces
def _patch(vis, col, F, gz, box, mat, off=0.05, step=2.0, edge_drop=0.06, collide=False):
    """A ground-following paved patch: grid over box (a0, a1, b0, b1), z = DTM + off, the border ring lowered so there is no lip."""
    a0, a1, b0, b1 = box
    A = np.linspace(a0, a1, max(2, int(round((a1 - a0) / step)) + 1))
    B = np.linspace(b0, b1, max(2, int(round((b1 - b0) / step)) + 1))
    Z = np.array([[gz(a, b) + off for b in B] for a in A])
    Z = 0.5 * Z + 0.125 * (np.roll(Z, 1, 0) + np.roll(Z, -1, 0) + np.roll(Z, 1, 1) + np.roll(Z, -1, 1))   # light smooth
    Z[0, :] -= edge_drop
    Z[-1, :] -= edge_drop
    Z[:, 0] -= edge_drop
    Z[:, -1] -= edge_drop
    for i in range(len(A) - 1):
        for j in range(len(B) - 1):
            q = [F.p(A[i], B[j], Z[i, j]), F.p(A[i + 1], B[j], Z[i + 1, j]), F.p(A[i + 1], B[j + 1], Z[i + 1, j + 1]),
                 F.p(A[i], B[j + 1], Z[i, j + 1])]
            vis.poly(q, mat, out=[0, 0, 1])
            if collide:
                col.poly(q, mat, out=[0, 0, 1])
    return A, B, Z


def _lot(vis, col, F, gz, box, step=3.0, off=0.03):
    """A paved lot over uneven ground: every node lies `off` over the highest ground within half a cell, the outer edge
    on the ground (5 mm: no lip to Upes g. or the pavements)."""
    a0, a1, b0, b1 = box
    A = np.linspace(a0, a1, int(round((a1 - a0) / step)) + 1)
    D = np.linspace(b0, b1, int(round((b1 - b0) / step)) + 1)
    r = np.linspace(-step / 2, step / 2, 5)
    Z = np.array([[max(gz(min(max(a + x, a0), a1), min(max(b + y, b0), b1)) for x in r for y in r) + off for b in D] for a in A])
    for i, a in enumerate(A):
        for j, b in enumerate(D):
            if i in (0, len(A) - 1) or j in (0, len(D) - 1):
                Z[i, j] = gz(a, b) + 0.005
    for i in range(len(A) - 1):
        for j in range(len(D) - 1):
            q = [F.p(A[i], D[j], Z[i, j]), F.p(A[i + 1], D[j], Z[i + 1, j]), F.p(A[i + 1], D[j + 1], Z[i + 1, j + 1]),
                 F.p(A[i], D[j + 1], Z[i, j + 1])]
            for m in (vis, col):
                m.poly([q[0], q[1], q[2]], "cup_asphalt", out=[0, 0, 1])
                m.poly([q[0], q[2], q[3]], "cup_asphalt", out=[0, 0, 1])
    return A, D, Z


def _paint(vis, F, gz, a0, a1, b0, b1, mat, off=0.075):
    """A painted quad following the ground (corner heights from the DTM)."""
    z = lambda a, b: gz(a, b) + off     # noqa: E731
    vis.poly([F.p(a0, b0, z(a0, b0)), F.p(a1, b0, z(a1, b0)), F.p(a1, b1, z(a1, b1)), F.p(a0, b1, z(a0, b1))], mat,
             out=[0, 0, 1])


def build_cup_site(ground=None):
    F, gz = _setup(ground)
    vis, col = Mesh(), Mesh()
    info = dict(frame=F, kind="cup")
    # ---- front surface lot: 3 cm over the highest ground of each cell (no grass, no terrain through it), flush edges
    la0, la1, lb0, lb1 = LOT
    info["lot"] = [_lot(vis, col, F, gz, LOT), _lot(vis, col, F, gz, LOT_SOUTH)]
    rows = [(-38.7, -33.5), (-26.5, -21.3), (-21.3, -16.1), (-9.9, -4.7)]          # bay rows (a0, a1) either side of the aisles
    bay = 2.5
    for (r0, r1) in rows:
        for b_ in np.arange(LOT_PAINT_B0, lb1 - 2.0 + 1e-6, bay):
            _paint(vis, F, gz, r0, r1, b_ - 0.05, b_ + 0.05, "cup_line_white")
        # stop line along the row's back
    for a_ in (-33.5, -26.5, -16.1, -9.9, -21.3):
        _paint(vis, F, gz, a_ - 0.05, a_ + 0.05, LOT_PAINT_B0, lb1 - 2.0, "cup_line_white")
    # centre arrows: dashed aisle axes
    for a_ in (-30.0, -13.0):
        for b_ in np.arange(LOT_PAINT_B0 + 2.0, lb1 - 6.0, 6.0):
            _paint(vis, F, gz, a_ - 0.07, a_ + 0.07, b_, b_ + 2.0, "cup_line_white")
    # concrete kerb islands at the row ends (every row end, both ends) with a little planting
    for (r0, r1) in rows:
        for (c0, c1) in ((LOT_PAINT_B0 - 1.8, LOT_PAINT_B0 - 0.3), (lb1 - 1.8, lb1 - 0.3)):
            z = max(gz(a, b) for a in (r0, r1) for b in (c0, c1))
            bx(vis, F, r0 + 0.2, r1 - 0.2, c0, c1, z - 0.3, z + 0.16, "cup_concrete")
            bx(col, F, r0 + 0.2, r1 - 0.2, c0, c1, z - 0.3, z + 0.16, "cup_concrete")
            hq(vis, F, r0 + 0.4, r1 - 0.4, c0 + 0.15, c1 - 0.15, z + 0.17, "cup_grass")
    # pedestrian crossings (zebra) at both ends of the lot, across the aisles
    for bc in (LOT_PAINT_B0 + 8.0, lb1 - 20.0):
        for a_ in np.arange(la0 + 2.0, la1 - 2.0, 1.0):
            _paint(vis, F, gz, a_ - 0.25, a_ + 0.25, bc - 1.5, bc + 1.5, "cup_line_white")
    # pavement along the podium front and the garage front (kerb-side walk, between the lot and the shop fronts)
    _patch(vis, col, F, gz, (-2.5, -0.1, 59.0, 138.0), "cup_paving", off=0.07, step=3.0, collide=True)
    _patch(vis, col, F, gz, (-2.5, -0.1, 28.8, 59.0), "cup_paving", off=0.07, step=3.0, collide=True)
    # bike / scooter racks near the podium (inverted-U hoops)
    for (b_c, n_) in ((70.0, 6), (112.0, 8), (130.0, 5)):
        for k in range(n_):
            b_ = b_c + k * 0.9
            a_ = -3.6
            z = gz(a_, b_)
            pts = [(a_, b_, z + 0.01), (a_, b_, z + 0.8), (a_ - 0.6, b_, z + 0.8), (a_ - 0.6, b_, z + 0.01)]
            for p, q in zip(pts[:-1], pts[1:]):
                vis.tube([*F.xy(p[0], p[1]), p[2]], [*F.xy(q[0], q[1]), q[2]], 0.025, 0.025, "cup_galv", n=3)
    ta0, ta1 = TRENCH["a0"], TRENCH["a1"]
    # the two-way tunnel under the garage (floor, walls, ceiling, both portals) and the sunken
    # ramp up to the plaza streets, the neighbours' collision walls
    cupgarage.add_tunnel(vis, col, F, gz, info)
    info["neighbour_walls"] = cupgarage.add_neighbour_walls(col, F)
    # upper-level street parking along both outer edges of the trench: painted bays on asphalt patches
    for (pb0, pb1) in ((13.0, 18.6), (32.2, 37.8)):
        _patch(vis, col, F, gz, (ta0 + 4.0, ta1 - 6.0, pb0, pb1), "cup_asphalt", off=0.04, step=3.0)
        for a_ in np.arange(ta0 + 8.0, ta1 - 6.0, 5.5):
            _paint(vis, F, gz, a_ - 0.05, a_ + 0.05, pb0 + 0.4, pb1 - 0.4, "cup_line_white", off=0.06)
        _paint(vis, F, gz, ta0 + 6.0, ta1 - 8.0, (pb0 + pb1) / 2 - 0.05 + (2.3 if pb0 < 20 else -2.3),
               (pb0 + pb1) / 2 + 0.05 + (2.3 if pb0 < 20 else -2.3), "cup_line_white", off=0.06)
    # ---- Konstitucijos pr. plaza apron along the plaza-side entrances (paving with a few planters)
    pa0, pa1, pb0_, pb1_ = CUP_A1 + 0.3, CUP_A1 + 9.5, 84.0, 120.0
    _patch(vis, col, F, gz, (pa0, pa1, pb0_, pb1_), "cup_paving", off=0.05, step=3.0, collide=True)
    for b_ in (86.0, 118.0):
        z = gz(pa0 + 4.5, b_)
        bx(vis, F, pa0 + 3.0, pa0 + 6.0, b_ - 1.0, b_ + 1.0, z - 0.2, z + 0.6, "cup_concrete")
        bx(col, F, pa0 + 3.0, pa0 + 6.0, b_ - 1.0, b_ + 1.0, z - 0.2, z + 0.6, "cup_concrete")
        hq(vis, F, pa0 + 3.15, pa0 + 5.85, b_ - 0.85, b_ + 0.85, z + 0.61, "cup_grass")
    # ---- west stepped lawn: grass terraces retained by light concrete walls, straight stairs climbing to the plaza edge
    ta_0, ta_1, tb_0, tb_1 = TERRACES
    ntier = 5
    edges_a = np.linspace(ta_0, ta_1, ntier + 1)
    stair_b = (172.0, 175.4)
    stair_b2 = (150.0, 153.4)
    tiers = []
    for k in range(ntier):
        ak0, ak1 = edges_a[k], edges_a[k + 1]
        zs_k = [gz(a, b) for a in np.linspace(ak0, ak1, 4) for b in np.linspace(tb_0, tb_1, 8)]
        ztop = float(np.percentile(zs_k, 90)) + 0.15
        zbot = float(min(zs_k)) - 0.4
        tiers.append((ak0, ak1, ztop, zbot))
    for k, (ak0, ak1, ztop, zbot) in enumerate(tiers):
        bx(vis, F, ak0, ak1, tb_0, tb_1, zbot, ztop, "cup_concrete", top=False)
        for sb_ in (stair_b, stair_b2):                       # stair gaps in the grass top are just painted treads
            pass
        hq(vis, F, ak0 + 0.35, ak1, tb_0, tb_1, ztop, "cup_grass")
        col.poly([F.p(ak0 + 0.35, tb_0, ztop), F.p(ak1, tb_0, ztop), F.p(ak1, tb_1, ztop), F.p(ak0 + 0.35, tb_1, ztop)],
                 "cup_grass", out=[0, 0, 1])
        hq(vis, F, ak0, ak0 + 0.35, tb_0, tb_1, ztop, "cup_concrete")                  # wall coping
        vq(vis, F, (ak0, tb_0), (ak0, tb_1), zbot, ztop, "cup_concrete", (-1, 0))
        col.quad(F.p(ak0, tb_0, zbot), F.p(ak0, tb_1, zbot), F.p(ak0, tb_1, ztop), F.p(ak0, tb_0, ztop), "cup_concrete",
                 out=out3(F, -1, 0))
    info["terrace_tiers"] = tiers
    for (sb0, sb1) in (stair_b, stair_b2):
        z_lo = tiers[0][2] - 0.55
        z_hi = tiers[-1][2]
        a_lo, a_hi = ta_0 - 6.0, ta_1
        nst = int(round((z_hi - z_lo) / 0.16))
        run = (a_hi - a_lo) / nst
        for k in range(nst):
            za = z_lo + (k + 1) * (z_hi - z_lo) / nst
            aa = a_lo + k * run
            bx(vis, F, aa, aa + run, sb0, sb1, za - (z_hi - z_lo) / nst - 0.05, za + 0.012, "cup_concrete", top=True)
        # side balustrade rails
        for sbb in (sb0, sb1):
            vis.tube([*F.xy(a_lo, sbb), z_lo + 1.0], [*F.xy(a_hi, sbb), z_hi + 1.0], 0.03, 0.03, "cup_galv", n=3)
        # collision ramp over the treads (smooth, same rise)
        col.quad(F.p(a_lo, sb0, z_lo), F.p(a_hi, sb0, z_hi), F.p(a_hi, sb1, z_hi), F.p(a_lo, sb1, z_lo), "cup_concrete",
                 out=[0, 0, 1])
        info.setdefault("stairs", []).append(dict(b=(sb0, sb1), steps=nst, rise=(z_hi - z_lo) / nst, run=run))
    return vis, col, info


# ================================================================= checks
def check_cup(vis, col, info, ground=None, roads=None):
    F = info["frame"]
    gz = cupgarage.game_ground(F, _gz(F, ground))
    lines, ok = [], True

    def need(c, msg):
        nonlocal ok
        ok = ok and bool(c)
        lines.append(("PASS " if c else "FAIL ") + msg)
    _P, T, M, _ = vis.arrays()
    Pc, Tc, _Mc, _ = col.arrays()
    need(len(T) <= vlm.TRI_BUDGET, f"drawn triangles {len(T)} <= {vlm.TRI_BUDGET}")
    need(len(Tc) <= 4500, f"collision triangles {len(Tc)} <= 4500")
    for name, (rgb, _r, _m) in CUP_MATERIALS.items():
        lum = 0.2126 * vlm.lin(rgb[0]) + 0.7152 * vlm.lin(rgb[1]) + 0.0722 * vlm.lin(rgb[2])
        if name in DARK_OK:
            need(lum >= DARK_MIN, f"{name} (designed dark colour) luminance {lum:.2f} >= {DARK_MIN}")
        else:
            need(lum >= 0.18, f"{name} albedo luminance {lum:.2f} >= 0.18")
    cream = CUP_MATERIALS["cup_cream"][1:]
    need(0.45 <= CUP_MATERIALS["cup_cream"][1] <= 0.6 and 0.45 <= CUP_MATERIALS["cup_cream_seam"][1] <= 0.6,
         "cream panel roughness 0.45-0.6 (matte-satin)")
    need(CUP_MATERIALS["cup_tar"][1] >= 0.85 and CUP_MATERIALS["cup_gravel"][1] >= 0.85, "roof tar / gravel roughness >= 0.85")
    # collision triangles that are drivable stay +Z: every collider with a normal that is not vertical is a wall
    if len(Tc):
        v1, v2, v3 = Pc[Tc[:, 0]], Pc[Tc[:, 1]], Pc[Tc[:, 2]]
        n = np.cross(v2 - v1, v3 - v1)
        ln = np.linalg.norm(n, axis=1)
        need((ln > 1e-9).all(), "no degenerate collision triangles")
        nz = n[:, 2] / np.maximum(ln, 1e-12)
        flatish = np.abs(nz) > 0.2
        lines.append(f"INFO collision: {int((nz > 0.9).sum())} up-facing, {int((nz < -0.2).sum())} down-facing "
                     f"(walls / lintels), {int((~flatish).sum())} walls")
    kind = info.get("kind")
    if "ring_grade" in info:
        need(info["entry_grade"] <= 0.13, f"entry ramp steepest {100 * info['entry_grade']:.1f} % <= 13 %")
        need(info["ring_grade"] <= 0.12, f"curved ramp steepest {100 * info['ring_grade']:.1f} % <= 12 %")
        z = info["levels"]
        need(min(z[n + 1] - cupgarage.SLAB - z[n] for n in (2, 3, 4)) >= 3.0, "3 m clear between the floors")
        P = info["routes"]["entry"]
        under = [p for p in P if p[0] < cupgarage.WA0 - 2.0 and gz(p[0], p[1]) > p[2] + 0.005]
        need(not under, "entry ramp over the ground up to the terrain cut" + (f" (first {under[0]})" if under else ""))
    if "tunnel" in info:
        P = info["tunnel"]
        g = np.abs(np.diff(P[:, 2]) / np.diff(P[:, 0])).max()
        need(g <= 0.06, f"tunnel floor steepest {100 * g:.1f} % <= 6 %")
        top = max(p[2] for p in P if p[0] <= cupgarage.A1) + cupgarage.T_H
        need(top <= cupgarage.Z[2] - cupgarage.SLAB, f"tunnel ceiling {top:.2f} under floor 2's slab")
        need(info["neighbour_walls"] > 200, "neighbour buildings' collision walls kept")
    if "trench" in info:
        P = info["trench"]
        g = np.abs(np.diff(P[:, 2]) / np.diff(P[:, 0])).max()
        need(g < 0.11, f"sunken ramp steepest {100 * g:.1f} % < 11 %")
    if "terrace_tiers" in info:
        t = info["terrace_tiers"]
        need(all(t[i][2] <= t[i + 1][2] + 0.01 for i in range(len(t) - 1)), "west terraces step up monotonically")
        sr = [s["rise"] for s in info.get("stairs", [])]
        need(all(r_ <= 0.19 for r_ in sr), f"stair risers {max(sr):.3f} m <= 0.19")
    return ok, lines


# ================================================================= road rules + chunk hiding
def _ab_to_lonlat(F, a, b):
    x, y = F.xy(a, b)
    lat = ORIGIN_LAT + math.degrees(y / R_EARTH)
    lon = ORIGIN_LON + math.degrees(x / (R_EARTH * math.cos(math.radians(ORIGIN_LAT))))
    return lon, lat


def _bbox(F, a0, a1, b0, b1):
    pts = [_ab_to_lonlat(F, a, b) for a in (a0, a1) for b in (b0, b1)]
    return [round(min(p[0] for p in pts), 6), round(min(p[1] for p in pts), 6), round(max(p[0] for p in pts), 6),
            round(max(p[1] for p in pts), 6)]


def road_rules():
    """Unnamed map ways wholly inside the CUP site that the shapes replace: the front lot's parking aisles, the garage's
    ramp loop (is_tunnel, 2.1 m), the footways / steps on the west lawn terraces. (the mapped tunnel ramp, Upes g. and
    anything that leaves the boxes are kept.)"""
    F = CFrame()
    return [
        dict(landmark="cup_site", name="", classes=["service"], bridge_only=False, bbox=_bbox(F, -46.0, 0.5, 8.0, 168.0)),
        dict(landmark="cup_garage", name="", classes=["service"], bridge_only=False, bbox=_bbox(F, -17.5, 50.0, 4.0, 52.0)),
        dict(landmark="cup_terraces", name="", classes=["footway", "steps", "path", "pedestrian"], bridge_only=False,
             bbox=_bbox(F, TERRACES[0] - 3.0, TERRACES[1] + 6.0, TERRACES[2] - 3.0, TERRACES[3] + 3.0)),
    ]


def write_road_rules(path, check=False, log=print):
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except OSError:
        data = {"_note": "Map ways a hand-built landmark model replaces (server/vilniuslandmarks.py).", "drop": []}
    keep = [r for r in data.get("drop", []) if not str(r.get("landmark", "")).startswith("cup_")]
    new = road_rules()
    log(f"[landmark cup] road rules: {len(new)} rule(s) for the site (file {'unchanged (check)' if check else path})")
    if check:
        return new
    data["drop"] = keep + new
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2)
    os.replace(tmp, path)
    return new


HIDE_CUP = dict(shapes=("vilnius_chunk_-1_1.dae", os.path.join("skyline", "vilnius_skyline_-1_1.dae")),
                s=(-8.0, 60.0), tr=(-3.0, 142.0), z=(88.0, 130.0), frame="cup")
