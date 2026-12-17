"""Hand-made looks for Vilnius landmarks that the photomesh bake cannot texture.

The TV tower (Pastatai_3D bld_227447, 326.5 m) is too tall and thin for the city photomesh: the chunk bake routes it
to the plain fallback materials, so in game it wears the Soviet 12-floor panel-block facade and a dark flat roof.
This script gives it its own texture, painted from known facts and reference photos (no copyrighted photo pixels):
  grey concrete shaft, light saucer underside, two glazed tiers of the "Paukščių takas" deck (165 m),
  red ring on the pod roof, and the red / white striped steel spike up to 326.5 m.

What it does (idempotent, keeps a backup of every file it changes):
  1. writes <LOD2_OUT>\\textures\\landmarks\\tvtower_albedo.png and <LOD2_OUT>\\vilnius_landmarks.materials.json
  2. patches the shapes that hold the tower (500 m chunk vilnius_chunk_-9_-1.dae and skyline\\vilnius_skyline_-9_-1.dae):
     the tower's triangles (all three corners within the landmark radius) move into a new <triangles> block with the
     material vilnius_tvtower and cylindrical UVs (u = angle round the axis, v = height).
vilnius_batch_pipeline.py runs it after each finished chunk and vilnius_skyline.py after writing the skyline, so
re-bakes keep the look; run it by hand once for shapes made before this script existed.

PLAIN_LOOKS (further down) are buildings the photomesh shows wrongly, e.g. Arterija (bld_324606, glass, newer than the
flight): their triangles in the 500 m chunk move from the baked photo atlas to their own painted materials
(Arterija: vilnius_arterija_glass PBR glass + vilnius_roof_flat_dark; 2026-12-16, was the generic glass curtain).

    python scripts\\vilnius_landmarks.py            (textures + patch)
    python scripts\\vilnius_landmarks.py --id arterija   (one landmark only)
    python scripts\\vilnius_landmarks.py --check    (report only)
    python scripts\\vilnius_landmarks.py --lod2-dir <dir> --backup-dir <dir>
Backups of patched shapes: _backup_before_claude_fixes\\round20_tvtower\\<time>\\ (manual runs only).
"""
import argparse
import json
import math
import os
import shutil
import struct
import sys
import time
import zlib
import xml.etree.ElementTree as ET

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

try:
    import vilnius_classifier as vc  # noqa: E402
    ORIGIN_LAT, ORIGIN_LON = vc.ORIGIN_LAT, vc.ORIGIN_LON
except Exception:  # pragma: no cover
    ORIGIN_LAT, ORIGIN_LON = 54.687157, 25.279652

NS = "http://www.collada.org/2005/11/COLLADASchema"
ET.register_namespace("", NS)
ET.register_namespace("xsi", "http://www.w3.org/2001/XMLSchema-instance")
Q = "{%s}" % NS
VERSION = 1
LOD2_REL = os.path.join("levels", "beamng_earth", "art", "shapes", "vilnius_lod2")
MATERIALS_FILE = "vilnius_landmarks.materials.json"


def _xy(lat, lon):
    x = math.radians(lon - ORIGIN_LON) * 6378137.0 * math.cos(math.radians(ORIGIN_LAT))
    y = math.radians(lat - ORIGIN_LAT) * 6378137.0
    return x, y


# ---------------------------------------------------------------- the TV tower texture
TV_TOTAL_H = 326.5     # ground to spike tip (the mesh top)
TV_TEX_W, TV_TEX_H = 512, 4096
TV_U_REPEAT = 6        # texture tiles round the axis


def _hex(c):
    c = c.lstrip("#")
    return np.array([int(c[i:i + 2], 16) for i in (0, 2, 4)], np.float32)


# bands by height above ground (m), bottom up. Pod heights read from the Pastatai_3D mesh (widest at 170.5 m),
# spike stripes measured on a reference photo (fractions of the 136 m spike).
SPIKE0 = 190.5
SPIKE_L = TV_TOTAL_H - SPIKE0


def _spike(f0, f1):
    return SPIKE0 + f0 * SPIKE_L, SPIKE0 + f1 * SPIKE_L


TV_BANDS = [
    (0.0, 1.2, "plinth", "#5f6163"),
    (1.2, 14.5, "base", "#9a9c9d"),
    (14.5, 162.5, "shaft", "#8f9295"),
    (162.5, 170.0, "underside", "#c4c7ca"),
    (170.0, 171.5, "rim", "#e6e8ea"),
    (171.5, 174.0, "glass", "#2a3440"),
    (174.0, 174.6, "rim", "#dfe2e4"),
    (174.6, 177.4, "glass", "#2a3440"),
    (177.4, 178.4, "rim", "#e6e8ea"),
    (178.4, 181.0, "roof", "#b8bbbe"),
    (181.0, 183.2, "red", "#b02a2a"),
    (183.2, SPIKE0, "neck", "#a3a6a9"),
    (*_spike(0.00, 0.08), "red", "#b3282b"),
    (*_spike(0.08, 0.27), "white", "#e9e9e6"),
    (*_spike(0.27, 0.45), "red", "#b3282b"),
    (*_spike(0.45, 0.50), "white", "#e9e9e6"),
    (*_spike(0.50, 0.96), "lattice", "#c9cccf"),
    (*_spike(0.96, 1.00), "red", "#b3282b"),
]


def tv_texture(seed=7):
    """RGB uint8 (TV_TEX_H, TV_TEX_W); row 0 = the spike tip (image top = v 1)."""
    rng = np.random.default_rng(seed)
    H, W = TV_TEX_H, TV_TEX_W
    h = (H - 1 - np.arange(H) + 0.5) / H * TV_TOTAL_H          # height of each row
    img = np.zeros((H, W, 3), np.float32)
    x = np.arange(W)
    for z0, z1, kind, col in TV_BANDS:
        r0 = int(np.clip(np.floor(H - z1 / TV_TOTAL_H * H), 0, H))
        r1 = int(np.clip(np.ceil(H - z0 / TV_TOTAL_H * H), 0, H))
        if r1 <= r0:
            continue
        n = r1 - r0
        c = _hex(col)
        band = np.broadcast_to(c, (n, W, 3)).copy()
        hh = h[r0:r1][:, None]
        if kind in ("shaft", "base", "neck", "underside", "roof"):
            # cast concrete: soft vertical streaks + faint lift lines every 1.2 m
            streak = rng.normal(0, 1, W)
            streak = np.convolve(streak, np.ones(9) / 9, mode="same") * 5.0
            lift = (np.abs(((hh + 0.0) % 1.2) - 0.6) > 0.56) * -7.0
            grime = np.clip((40.0 - (hh - z0)) / 40.0, 0, 1) * -6.0 if kind == "shaft" else 0.0
            band += streak[None, :, None] + lift[..., None] + (grime if np.isscalar(grime) else grime[..., None])
            band += rng.normal(0, 2.2, (n, W, 1))
            if kind == "underside":       # radial panel joints of the saucer
                band[:, (x % 32) < 2] -= 18
            if kind == "base":            # door / window band of the entrance building
                win = (hh > 3.0) & (hh < 6.5)
                band[np.broadcast_to(win, (n, W)) & ((x % 24) >= 3)[None, :]] = _hex("#3a4049")
        elif kind == "glass":
            # dark glass, a little sky reflection at the top of each tier, silver mullions every ~1.4 m
            t = (hh - z0) / max(z1 - z0, 1e-3)
            band += (t ** 3 * 38.0)[..., None] * np.array([0.8, 0.95, 1.1], np.float32)
            band[:, (x % 9) < 1] = _hex("#a9b0b6")
        elif kind == "lattice":
            # steel lattice with antenna panels: light grey with darker cross bracing
            pitch = 14
            diag = ((x[None, :] + (hh * 8).astype(int)) % pitch < 2) | ((x[None, :] - (hh * 8).astype(int)) % pitch < 2)
            band[diag] -= 55
            ring = (np.abs((hh % 4.0) - 2.0) > 1.85)
            band[np.broadcast_to(ring, (n, W))] -= 40
        elif kind in ("red", "white"):
            band += rng.normal(0, 2.0, (n, W, 1))
            ring = (np.abs((hh % 3.0) - 1.5) > 1.42)       # flange rings of the spike sections
            band[np.broadcast_to(ring, (n, W))] *= 0.82
        img[r0:r1] = band
    return np.clip(img, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- Europa complex facades
# Europa complex (Konstitucijos pr. 7A, 2004): Europa Tower (Pastatai_3D bld_303029, its metadata year 2014 is wrong)
# and the Europa shopping centre / offices round it. Painted textures, no photo pixels: the photomesh is used only for
# heights and the order of the zones, never for colour (its baked shadows turned the podium black, its baked sky
# turned the tower flat cyan). Zones, each its own material:
#   podium   light stone, storefront glass strip, orange (#DD7029) cladding fascia        vilnius_europa_mall
#   tower    dark blue-grey glass panes in bright aluminium mullions + floor spandrels     vilnius_europa_facade
#   core     grey granite lift spine (flat full-height faces) + its slab above the roof     vilnius_europa_core
#            (reference photos: the core slab rises above the round glass; orange per-floor stripes on the lower
#            ~16 floors, flush dark glass above, slim railing at the glass top)
#   roofs    matte dark flat roof                                                          vilnius_roof_flat_dark
# Heights from the Pastatai_3D mesh: tower ground 0, main roof 110.0 m, crown to 126 m. Floors 3.5 m (tower) and
# 3.9 m (mall), metre-true UVs; the tower and crown use cylindrical UVs round the tower's axis (floor bands stay level
# round the curve, a whole number of mullion bays round the circumference, so no seam).
# Opaque cladding is kept at >= 0.18 linear luminance (facade_albedo_check); only the glass panes are darker.
EU_TEX_W, EU_TEX_H = 512, 4096
EU_U_M = 12.0          # metres of wall per texture width: eight 1.5 m glass modules
EU_TOTAL_H = 110.0     # tower texture: ground to the main roof
EU_FLOOR_M = 3.5
EUM_TOTAL_H = 30.0     # mall / office texture
EUM_FLOOR_M = 3.9
EUC_V_M = 3.5          # core stone texture: metres of height per repeat
CORE = "#7c7a77"       # medium-grey granite of the core / spine
ALU = "#c4cbd1"        # aluminium mullions / spandrels
ORANGE = "#dd7029"     # Europa's orange cladding
STONE = "#cbc5ba"
EU_MID_M = 64.4       # lower accented floors end here (16 floors over the podium), flush glass above
EU_BANDS = [           # tower curved glass (its own podium storeys where it meets the mall)
    (0.0, 0.6, "stone", "#a9a39a"),
    (0.6, 5.4, "shop", "#4f606c"),
    (5.4, 6.6, "fascia", ORANGE),
    (6.6, 8.4, "stone", STONE),
    (8.4, EU_MID_M, "banded", "#2c3640"),     # dark windows, dark-grey spandrel, orange stripe per floor
    (EU_MID_M, 109.6, "flush", "#26313b"),    # flush dark reflective glass, tight thin grid
    (109.6, EU_TOTAL_H, "railing", "#26313b"),  # slim perimeter railing against the glass
]
EUM_BANDS = [          # mall / offices
    (0.0, 0.6, "stone", "#a9a39a"),
    (0.6, 5.2, "shop", "#4f606c"),
    (5.2, 6.4, "fascia", ORANGE),
    (6.4, 28.8, "cladding", "#d6d0c5"),
    (28.8, 29.4, "fascia", ORANGE),
    (29.4, EUM_TOTAL_H, "parapet", ALU),
]


def _paint(bands, total_h, floor_m, seed, H=EU_TEX_H, W=EU_TEX_W, u_m=EU_U_M):
    """RGB uint8 (H, W); row 0 = top (v 1). u covers u_m metres, v covers total_h metres."""
    rng = np.random.default_rng(seed)
    h = (H - 1 - np.arange(H) + 0.5) / H * total_h
    xm = (np.arange(W) + 0.5) / W * u_m
    img = np.zeros((H, W, 3), np.float32)
    for z0, z1, kind, col in bands:
        r0 = int(np.clip(np.floor(H - z1 / total_h * H), 0, H))
        r1 = int(np.clip(np.ceil(H - z0 / total_h * H), 0, H))
        if r1 <= r0:
            continue
        n = r1 - r0
        hh = h[r0:r1][:, None]
        hx = np.broadcast_to
        band = hx(_hex(col), (n, W, 3)).copy()
        if kind == "stone":
            band += rng.normal(0, 2.5, (n, W, 1))
            band[hx((xm % 1.2) < 0.012, (n, W))] -= 22                       # 1.2 m slab joints
            band[hx(np.abs(((hh - z0) % 0.6) - 0.3) > 0.29, (n, W))] -= 18
        elif kind == "shop":                                                  # storefront glazing
            t = (hh - z0) / (z1 - z0)
            band += (t ** 2 * 26.0)[..., None] * np.array([0.85, 0.95, 1.1], np.float32)
            band[hx(np.abs((xm % 3.0) - 1.5) > 1.43, (n, W))] = _hex(ALU)
            band[hx(np.abs(hh - (z0 + 2.9)) < 0.07, (n, W))] = _hex(ALU)
            band[hx((hh - z0) < 0.12, (n, W))] = _hex(ALU)
        elif kind == "fascia":                                                # painted composite panels
            band += rng.normal(0, 1.5, (n, W, 1))
            band[hx((xm % 3.0) < 0.02, (n, W))] -= 30
        elif kind == "curtain":
            f = (hh - z0) % floor_m
            t = f / floor_m
            band += (t ** 2 * 22.0)[..., None] * np.array([0.8, 0.95, 1.15], np.float32)   # sky in the upper pane
            band += rng.normal(0, 1.2, (n, W, 1))
            band[hx(f < 1.0, (n, W))] = _hex(ALU)                            # spandrel over the slab
            band[hx(np.abs(f - 0.5) < 0.03, (n, W))] -= 35                   # spandrel panel joint
            band[hx(np.abs((xm % 1.5) - 0.75) > 0.69, (n, W))] = _hex(ALU)   # 12 cm mullions
            band[hx(np.abs((xm % 1.5) - 0.75) > 0.735, (n, W))] -= 30        # mullion shadow line
        elif kind == "cladding":                                              # light panels + ribbon windows
            f = (hh - z0) % floor_m
            band += rng.normal(0, 2.0, (n, W, 1))
            win = (f > 1.0) & (f < 2.9)
            glass = hx(win, (n, W)) & hx((xm % 12.0) < 10.4, (n, W))
            band[glass] = _hex("#4f606c") + (((f - 1.0) / 1.9) ** 2 * 20.0)[..., None].repeat(W, 1)[glass]
            band[hx(win & (np.abs(f - 1.0) < 0.06), (n, W)) | hx(win & (np.abs(f - 2.9) < 0.06), (n, W))] = _hex(ALU)
            band[hx(win, (n, W)) & hx(np.abs((xm % 1.3) - 0.65) > 0.61, (n, W)) & glass] = _hex(ALU)
            band[hx((xm % 12.0) >= 10.4, (n, W))] = _hex(ORANGE)               # orange accent pier per 12 m
            band[hx(np.abs(f) < 0.02, (n, W))] -= 25                          # panel joint at each floor
        elif kind == "banded":
            f = (hh - z0) % floor_m
            t = f / floor_m
            band += (t ** 2 * 20.0)[..., None] * np.array([0.8, 0.95, 1.15], np.float32)
            band += rng.normal(0, 1.2, (n, W, 1))
            band[hx(f < 1.1, (n, W))] = _hex("#4b5157")                     # dark-grey spandrel
            band[hx(f < 0.32, (n, W))] = _hex(ORANGE)                        # orange stripe round the curve
            band[hx(np.abs((xm % 1.5) - 0.75) > 0.72, (n, W)) & hx(f >= 1.1, (n, W))] = _hex("#9aa2a9")
            band[hx(np.abs((xm % 3.0) - 1.5) > 1.38, (n, W)) & hx(f >= 1.1, (n, W))] = _hex("#cfc6b4")  # beige posts
        elif kind == "flush":
            f = (hh - z0) % floor_m
            band += ((f / floor_m) ** 2 * 26.0)[..., None] * np.array([0.8, 0.95, 1.15], np.float32)
            band += rng.normal(0, 1.0, (n, W, 1))
            band[hx(np.abs(f - floor_m / 2) > floor_m / 2 - 0.04, (n, W))] = _hex("#8c959d")   # thin transom
            band[hx(np.abs((xm % 1.0) - 0.5) > 0.48, (n, W))] = _hex("#8c959d")                 # thin mullions
        elif kind == "railing":
            band[hx(np.abs((xm % 0.15) - 0.075) > 0.06, (n, W))] = _hex("#b9c0c6")            # balusters
            band[hx((hh - z0) > (z1 - z0) - 0.08, (n, W))] = _hex("#c4cbd1")                    # handrail
        elif kind == "parapet":
            band += rng.normal(0, 1.0, (n, W, 1))
        img[r0:r1] = band
    return np.clip(img, 0, 255).astype(np.uint8)


def europa_texture(seed=11):
    return _paint(EU_BANDS, EU_TOTAL_H, EU_FLOOR_M, seed)


def europa_mall_texture(seed=12):
    return _paint(EUM_BANDS, EUM_TOTAL_H, EUM_FLOOR_M, seed)


def europa_crown_texture(seed=13):
    """The tower's stone core / lift spine (also its slab above the main roof): medium-grey granite in 0.5 m courses,
    1.0 m slabs, a column of narrow slit windows per 6 m (512 x 256: EU_U_M wide, EUC_V_M = 3.5 m tall, tiles)."""
    rng = np.random.default_rng(seed)
    H, W = 256, EU_TEX_W
    h = (H - 1 - np.arange(H) + 0.5) / H * EUC_V_M
    xm = (np.arange(W) + 0.5) / W * EU_U_M
    img = np.broadcast_to(_hex(CORE), (H, W, 3)).copy()
    img += rng.normal(0, 3.0, (H, W, 1))
    course = np.floor(h / 0.5).astype(int)[:, None]
    img += ((np.sin(course * 12.9898 + np.floor(xm / 1.0)[None, :] * 78.233) * 43758.5) % 1.0 - 0.5)[..., None] * 10
    img[np.broadcast_to((h % 0.5)[:, None] < 0.012, (H, W))] -= 25
    img[np.broadcast_to(((xm + 0.5 * (course % 2)) % 1.0) < 0.01, (H, W))] -= 20
    slit = (np.abs((xm % 6.0) - 3.0) < 0.3)[None, :] & ((h % EUC_V_M) > 1.0)[:, None] & ((h % EUC_V_M) < 2.6)[:, None]
    img[slit] = _hex("#2a3138")
    return np.clip(img, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- Arterija facade
# Arterija / Artery (Konstitucijos pr. 18B, Studio Libeskind, 2022): an all-glass tower, 84 m in Pastatai_3D. 2026-12-16:
# its own reflective architectural glass instead of the generic vilnius_wall_glass_curtain trim (or the photo atlas a
# re-bake puts back): dark blue-green tinted panes, thin dark mullions and floor transoms, a storefront base, glossy
# (roughness 0.05) and part metallic so the level's global sky cubemap reads as reflections. No photo pixels.
ART_TOTAL_H = 84.0     # ground to the main roof (Pastatai_3D z range of bld_324606)
ART_FLOOR_M = 3.6
ART_U_M = 12.0         # eight 1.5 m modules per texture width
ART_GLASS = "#22333b"
ART_BANDS = [
    (0.0, 0.5, "stone", "#5d6063"),
    (0.5, 5.2, "shop", "#3d4e58"),
    (5.2, ART_TOTAL_H - 0.6, "flush", ART_GLASS),
    (ART_TOTAL_H - 0.6, ART_TOTAL_H, "railing", ART_GLASS),
]


def arterija_texture(seed=21):
    return _paint(ART_BANDS, ART_TOTAL_H, ART_FLOOR_M, seed, W=512, H=2048, u_m=ART_U_M)


def _lin_lum(rgb):
    c = np.asarray(rgb, np.float64) / 255.0
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return c @ [0.2126, 0.7152, 0.0722]


def facade_albedo_check():
    """{band: linear luminance} of every opaque (non-glass) band; all must be >= 0.18."""
    out = {}
    for name, bands in (("tower", EU_BANDS), ("mall", EUM_BANDS)):
        for z0, z1, kind, col in bands:
            if kind not in ("shop", "curtain", "banded", "flush", "railing"):   # glass
                out[f"{name}:{kind}@{z0:g}"] = float(_lin_lum(_hex(col)))
    out["core:granite"] = float(_lin_lum(_hex(CORE)))
    out["alu"] = float(_lin_lum(_hex(ALU)))
    return out

def write_png(path, rgb):
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[r].tobytes() for r in range(h))

    def chunk(tag, data):
        c = tag + data
        return struct.pack(">I", len(data)) + c + struct.pack(">I", zlib.crc32(c) & 0xFFFFFFFF)

    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
    png += chunk(b"tEXt", b"Comment\x00bne_landmark_v%d" % VERSION)
    png += chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(png)
    os.replace(tmp, path)


LANDMARKS = [
    {
        "id": "tvtower",
        "bld": "bld_227447",
        "lat": 54.6871567, "lon": 25.2147164,     # Pastatai_3D centroid
        "radius_m": 25.0,                          # base podium is ~21.5 m; nearest other building ~80 m
        "min_top_m": 300.0,                        # only patch if the selection really is the tower
        "material": "vilnius_tvtower",
        "texture": "textures/landmarks/tvtower_albedo.png",
        "total_h": TV_TOTAL_H,
        "u_repeat": TV_U_REPEAT,
        "make": tv_texture,
        "cells": [(-9, -1)],                       # 500 m grid cell(s) of the centroid
    },
]


def material_entry(lm):
    return {
        "name": lm["material"], "mapTo": lm["material"], "class": "Material",
        "persistentId": "vilnius-" + lm["material"], "version": 1.5,
        "Stages": [{
            "baseColorMap": "/levels/beamng_earth/art/shapes/vilnius_lod2/" + lm["texture"],
            "roughnessFactor": 0.75, "metallicFactor": 0.0, "useAnisotropic": True,
        }, {}, {}, {}],
        "translucentBlendOp": "None",
    }


# ---------------------------------------------------------------- DAE patch
def _floats(el):
    return np.array(el.text.split(), np.float64) if el is not None and el.text and el.text.strip() else np.zeros(0)


def _fmt(a, nd=5):
    return " ".join(f"{v:.{nd}f}".rstrip("0").rstrip(".") if v != int(v) else str(int(v)) for v in a.ravel())


def _source_array(mesh, sid):
    for s in mesh.findall(Q + "source"):
        if s.get("id") == sid:
            fa = s.find(Q + "float_array")
            acc = s.find(f"{Q}technique_common/{Q}accessor")
            stride = int(acc.get("stride", "1"))
            return _floats(fa).reshape(-1, stride)
    raise KeyError(sid)


def _positions(mesh):
    v = mesh.find(Q + "vertices")
    src = [i for i in v.findall(Q + "input") if i.get("semantic") == "POSITION"][0].get("source").lstrip("#")
    return v.get("id"), _source_array(mesh, src)


def _add_source(mesh, sid, data, params):
    s = ET.Element(Q + "source", {"id": sid})
    fa = ET.SubElement(s, Q + "float_array", {"id": sid + "-array", "count": str(data.size)})
    fa.text = _fmt(data)
    tc = ET.SubElement(s, Q + "technique_common")
    acc = ET.SubElement(tc, Q + "accessor", {"source": "#" + sid + "-array", "count": str(len(data)),
                                              "stride": str(len(params))})
    for p in params:
        ET.SubElement(acc, Q + "param", {"name": p, "type": "float"})
    # sources must come before <vertices>
    kids = list(mesh)
    idx = kids.index(mesh.find(Q + "vertices"))
    mesh.insert(idx, s)


def _cyl_uv(P, cx, cy, ztop, lm):
    """Per-corner UVs for triangles P (n,3,3); unwraps the angle seam per triangle."""
    ang = np.arctan2(P[..., 1] - cy, P[..., 0] - cx) / (2 * math.pi)       # -0.5..0.5
    r = np.hypot(P[..., 0] - cx, P[..., 1] - cy)
    # corners on the axis (cap centres): take the triangle's mean angle
    on_axis = r < 0.05
    ref = ang[:, :1]
    d = ang - ref
    ang = ang - np.round(d)                                               # same turn as corner 0
    if on_axis.any():
        mean = np.where(on_axis, np.nan, ang)
        m = np.nanmean(np.where(np.isnan(mean).all(1, keepdims=True), 0, mean), axis=1, keepdims=True)
        ang = np.where(on_axis, m, ang)
    u = ang * lm["u_repeat"]
    h = lm["total_h"] - (ztop - P[..., 2])
    v = np.clip(h / lm["total_h"], 0.0005, 0.9995)
    return np.stack([u, v], -1)


def patch_dae(path, lm, backup_dir=None, check=False):
    """Returns (status, n_tris)."""
    tree = ET.parse(path)
    root = tree.getroot()
    mat_id = lm["material"] + "-material"
    if any(m.get("id") == mat_id for m in root.iter(Q + "material")):
        return "already", 0
    cx, cy = _xy(lm["lat"], lm["lon"])
    R2 = lm["radius_m"] ** 2
    plan = []                     # (geometry, mesh, triangles element, keep mask, sel triangle corner info)
    ztop = -1e9
    zbot = 1e9
    for geom in root.iter(Q + "geometry"):
        mesh = geom.find(Q + "mesh")
        if mesh is None or mesh.find(Q + "vertices") is None:
            continue
        vid, P = _positions(mesh)
        for tri in mesh.findall(Q + "triangles"):
            inputs = tri.findall(Q + "input")
            stride = max(int(i.get("offset", "0")) for i in inputs) + 1
            pe = tri.find(Q + "p")
            p = np.array(pe.text.split(), np.int64).reshape(-1, 3, stride)
            voff = [int(i.get("offset", "0")) for i in inputs if i.get("semantic") == "VERTEX"][0]
            vi = p[:, :, voff]
            pts = P[vi]
            inside = (((pts[..., 0] - cx) ** 2 + (pts[..., 1] - cy) ** 2) <= R2).all(1)
            if not inside.any():
                continue
            ztop = max(ztop, pts[inside][..., 2].max())
            zbot = min(zbot, pts[inside][..., 2].min())
            plan.append((geom, mesh, tri, inputs, p, voff, inside, P))
    if not plan:
        return "no-tower", 0
    if ztop - zbot < lm["min_top_m"]:
        return f"too-low ({ztop - zbot:.0f} m)", 0
    n_total = int(sum(x[6].sum() for x in plan))
    if check:
        return "would-patch", n_total
    if backup_dir:
        os.makedirs(backup_dir, exist_ok=True)
        dst = os.path.join(backup_dir, os.path.basename(path))
        if not os.path.exists(dst):
            shutil.copy2(path, dst)

    # library entries
    lib_fx = root.find(Q + "library_effects")
    if lib_fx is None:
        lib_fx = ET.SubElement(root, Q + "library_effects")
    fx = ET.SubElement(lib_fx, Q + "effect", {"id": lm["material"] + "-effect"})
    tech = ET.SubElement(ET.SubElement(fx, Q + "profile_COMMON"), Q + "technique", {"sid": "common"})
    lam = ET.SubElement(tech, Q + "lambert")
    ET.SubElement(ET.SubElement(lam, Q + "diffuse"), Q + "color", {"sid": "diffuse"}).text = "0.8 0.8 0.8 1"
    lib_mat = root.find(Q + "library_materials")
    m = ET.SubElement(lib_mat, Q + "material", {"id": mat_id, "name": lm["material"]})
    ET.SubElement(m, Q + "instance_effect", {"url": "#" + lm["material"] + "-effect"})

    done_meshes = {}
    for geom, mesh, tri, inputs, p, voff, inside, P in plan:
        gid = geom.get("id")
        sel = p[inside]
        keep = p[~inside]
        # normals of the selected corners
        nrm_in = [i for i in inputs if i.get("semantic") == "NORMAL"]
        if nrm_in:
            N = _source_array(mesh, nrm_in[0].get("source").lstrip("#"))
            nn = N[sel[:, :, int(nrm_in[0].get("offset", "0"))]].reshape(-1, 3)
        else:
            nn = np.tile([0.0, 0.0, 1.0], (sel.shape[0] * 3, 1))
        pts = P[sel[:, :, voff]]
        uv = _cyl_uv(pts, cx, cy, ztop, lm).reshape(-1, 2)
        d = done_meshes.setdefault(gid, {"n": [], "uv": [], "v": []})
        d["n"].append(nn)
        d["uv"].append(uv)
        d["v"].append(sel[:, :, voff].reshape(-1))
        d["mesh"] = mesh
        d["vid"] = mesh.find(Q + "vertices").get("id")
        d["first_tri"] = d.get("first_tri", tri)
        if len(keep):
            tri.find(Q + "p").text = " ".join(map(str, keep.ravel()))
            tri.set("count", str(len(keep)))
        else:
            mesh.remove(tri)
            d.setdefault("emptied", []).append(tri.get("material"))

    for gid, d in done_meshes.items():
        mesh = d["mesh"]
        nn = np.concatenate(d["n"])
        uv = np.concatenate(d["uv"])
        vv = np.concatenate(d["v"])
        k = len(vv)
        base = f"{gid}-{lm['id']}"
        _add_source(mesh, base + "-n", nn, ["X", "Y", "Z"])
        _add_source(mesh, base + "-t", uv, ["S", "T"])
        _add_source(mesh, base + "-c", np.ones((k, 4)), ["R", "G", "B", "A"])
        t = ET.Element(Q + "triangles", {"material": mat_id, "count": str(k // 3)})
        ET.SubElement(t, Q + "input", {"semantic": "VERTEX", "source": "#" + d["vid"], "offset": "0"})
        ET.SubElement(t, Q + "input", {"semantic": "NORMAL", "source": "#" + base + "-n", "offset": "1"})
        ET.SubElement(t, Q + "input", {"semantic": "TEXCOORD", "source": "#" + base + "-t", "offset": "2", "set": "0"})
        ET.SubElement(t, Q + "input", {"semantic": "COLOR", "source": "#" + base + "-c", "offset": "3", "set": "0"})
        idx = np.arange(k)
        ET.SubElement(t, Q + "p").text = " ".join(map(str, np.stack([vv, idx, idx, idx], 1).ravel()))
        mesh.append(t)
        # bind the material on every node that instances this geometry
        for ig in root.iter(Q + "instance_geometry"):
            if ig.get("url") != "#" + gid:
                continue
            bm = ig.find(Q + "bind_material")
            if bm is None:
                bm = ET.SubElement(ig, Q + "bind_material")
            tc = bm.find(Q + "technique_common")
            if tc is None:
                tc = ET.SubElement(bm, Q + "technique_common")
            im = ET.SubElement(tc, Q + "instance_material", {"symbol": mat_id, "target": "#" + mat_id})
            ET.SubElement(im, Q + "bind_vertex_input", {"semantic": "UVMap", "input_semantic": "TEXCOORD",
                                                       "input_set": "0"})
            for emptied in d.get("emptied", []):
                for old in list(tc.findall(Q + "instance_material")):
                    if old.get("symbol") == emptied:
                        tc.remove(old)
    # drop library materials no triangles use any more
    used = {t.get("material") for t in root.iter(Q + "triangles")}
    for mm in list(lib_mat.findall(Q + "material")):
        if mm.get("id") not in used:
            lib_mat.remove(mm)
    tmp = path + ".tmp"
    tree.write(tmp, encoding="utf-8", xml_declaration=True)
    os.replace(tmp, path)
    return "patched", n_total


def write_materials(lod2_dir):
    path = os.path.join(lod2_dir, MATERIALS_FILE)
    data = {}
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    for lm in LANDMARKS:
        data[lm["material"]] = material_entry(lm)
    for pl in PLAIN_LOOKS:
        if pl.get("facade"):
            fc = pl["facade"]
            for mat, d in ((pl["wall_mat"], fc), (fc.get("crown", {}).get("mat"), fc.get("crown"))):
                if not mat:
                    continue
                e = material_entry({"material": mat, "texture": d["texture"]})
                e["Stages"][0].update(roughnessFactor=d.get("rough", 0.45), metallicFactor=d.get("metal", 0.15))
                data[mat] = e
    for e in data.values():   # textures converted to .dds (the .cdae compile refuses .png albedo): point at those
        st0 = (e.get("Stages") or [{}])[0]
        m = st0.get("baseColorMap", "")
        if m.lower().endswith(".png"):
            dds = os.path.join(lod2_dir, m.split("/vilnius_lod2/", 1)[-1].replace("/", os.sep))[:-4] + ".dds"
            if os.path.isfile(dds):
                st0["baseColorMap"] = m[:-4] + ".dds"
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)
    return path


def shapes_for(lod2_dir, lm):
    out = []
    for cx, cy in lm["cells"]:
        for rel in (f"vilnius_chunk_{cx}_{cy}.dae", os.path.join("skyline", f"vilnius_skyline_{cx}_{cy}.dae")):
            p = os.path.join(lod2_dir, rel)
            if os.path.isfile(p):
                out.append(p)
    return out


# ---------------------------------------------------------------- plain looks
# Buildings the photomesh shows wrongly (built after the flight, or glass the photogrammetry could not rebuild): their
# faces leave the chunk's baked photo atlas for the plain materials an un-photographed building wears, as the far
# skyline shape already shows them.
#   Arterija / Artery (Konstitucijos pr. 18B, 2022, all glass but the roof): the photomesh only has its lower floors, so
#   the bake left the upper tower as dark flat slabs.
PLAIN_LOOKS = [
    {
        "id": "arterija",
        "bld": "bld_324606",
        "min_top_m": 70.0,                         # only patch if the selection really is the tower (84 m)
        # 2026-12-16: own PBR glass (arterija_texture) instead of vilnius_wall_glass_curtain
        "wall_mat": "vilnius_arterija_glass",
        "roof_mat": "vilnius_roof_flat_dark",
        "tint": (1.0, 1.0, 1.0),
        "cells": [(-1, 1)],
        "facade": {"texture": "textures/landmarks/arterija_glass.png", "make": arterija_texture,
                   "total_h": ART_TOTAL_H, "u_m": ART_U_M, "rough": 0.05, "metal": 0.3},
    },
    {
        # Europa tower: own banded facade (see europa_texture) instead of the photo atlas / generic glass
        "id": "europa", "group": "europa",
        "bld": "bld_303029",
        "min_top_m": 100.0,                        # the tower is 126 m; its 96 m neighbour bld_317456 is not it
        "wall_mat": "vilnius_europa_facade",
        "roof_mat": "vilnius_roof_flat_dark",
        "tint": (1.0, 1.0, 1.0),
        "cells": [(-1, 2)],
        "facade": {"texture": "textures/landmarks/europa_facade.png", "make": europa_texture,
                   "total_h": EU_TOTAL_H, "u_m": EU_U_M, "uv": "cyl", "rough": 0.08, "metal": 0.15,
                   "crown": {"from_m": EU_TOTAL_H - 0.5, "mat": "vilnius_europa_core",
                             "texture": "textures/landmarks/europa_core.png", "make": europa_crown_texture,
                             "v_m": EUC_V_M, "rough": 0.68, "metal": 0.0,
                             # the flat full-height faces of the LoD2 shell are the stone lift spine
                             "spine_deg": 121.0, "spine_tol_deg": 12.0, "spine_min_h": 60.0}},
    },
    {
        "id": "europa_337634", "group": "europa",             # shopping centre, west + south wing
        "bld": "bld_337634",
        "min_top_m": 15.0,
        "wall_mat": "vilnius_europa_mall",
        "roof_mat": "vilnius_roof_flat_dark",
        "tint": (1.0, 1.0, 1.0),
        "cells": [(-1, 1), (-1, 2)],
        "facade": {"texture": "textures/landmarks/europa_mall.png", "make": europa_mall_texture,
                   "total_h": EUM_TOTAL_H, "u_m": EU_U_M, "rough": 0.45, "metal": 0.15},
    },
    {
        "id": "europa_339099", "group": "europa",             # shopping centre, north-west wing
        "bld": "bld_339099",
        "min_top_m": 12.0,
        "wall_mat": "vilnius_europa_mall",
        "roof_mat": "vilnius_roof_flat_dark",
        "tint": (1.0, 1.0, 1.0),
        "cells": [(-1, 2)],
        "facade": {"texture": "textures/landmarks/europa_mall.png", "make": europa_mall_texture,
                   "total_h": EUM_TOTAL_H, "u_m": EU_U_M, "rough": 0.45, "metal": 0.15},
    },
    {
        "id": "europa_307025", "group": "europa",             # glazed link south-east of the tower
        "bld": "bld_307025",
        "min_top_m": 7.0,
        "wall_mat": "vilnius_europa_mall",
        "roof_mat": "vilnius_roof_flat_dark",
        "tint": (1.0, 1.0, 1.0),
        "cells": [(-1, 2)],
        "facade": {"texture": "textures/landmarks/europa_mall.png", "make": europa_mall_texture,
                   "total_h": EUM_TOTAL_H, "u_m": EU_U_M, "rough": 0.45, "metal": 0.15},
    },
    {
        "id": "europa_321347", "group": "europa",             # office block east of the tower
        "bld": "bld_321347",
        "min_top_m": 22.0,
        "wall_mat": "vilnius_europa_mall",
        "roof_mat": "vilnius_roof_flat_dark",
        "tint": (1.0, 1.0, 1.0),
        "cells": [(-1, 1), (-1, 2)],
        "facade": {"texture": "textures/landmarks/europa_mall.png", "make": europa_mall_texture,
                   "total_h": EUM_TOTAL_H, "u_m": EU_U_M, "rough": 0.45, "metal": 0.15},
    },
]
PLAIN_TOL_M = 0.25           # a chunk triangle is the building's when its corners lie this near the building's mesh
UV_HORIZ_SCALE_M = 6.0       # (process_vilnius_lod2 / vilnius_skyline: the trim sheets' UV scale)
FLOOR_HEIGHT_M = 2.9


def _dist_to_mesh(pts, tri):
    """Distance of each point (n, 3) to the nearest triangle of tri (m, 3, 3) (Ericson's closest point)."""
    out = np.full(len(pts), np.inf)
    for a, b, c in tri:
        ab, ac, ap = b - a, c - a, pts - a
        d1, d2 = ap @ ab, ap @ ac
        bp = pts - b
        d3, d4 = bp @ ab, bp @ ac
        cp = pts - c
        d5, d6 = cp @ ab, cp @ ac
        va, vb, vc_ = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
        den = va + vb + vc_
        den = np.where(np.abs(den) < 1e-12, 1.0, den)
        q = a + np.outer(vb / den, ab) + np.outer(vc_ / den, ac)                       # inside the face
        with np.errstate(divide="ignore", invalid="ignore"):
            t_ab = np.nan_to_num(d1 / (d1 - d3))
            t_ac = np.nan_to_num(d2 / (d2 - d6))
            t_bc = np.nan_to_num((d4 - d3) / ((d4 - d3) + (d5 - d6)))
        q = np.where(((va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0))[:, None], b + np.outer(t_bc, c - b), q)
        q = np.where(((vb <= 0) & (d2 >= 0) & (d6 <= 0))[:, None], a + np.outer(t_ac, ac), q)
        q = np.where(((vc_ <= 0) & (d1 >= 0) & (d3 <= 0))[:, None], a + np.outer(t_ab, ab), q)
        q = np.where(((d6 >= 0) & (d5 <= d6))[:, None], c, q)
        q = np.where(((d3 >= 0) & (d4 <= d3))[:, None], b, q)
        q = np.where(((d1 <= 0) & (d2 <= 0))[:, None], a, q)
        out = np.minimum(out, np.linalg.norm(pts - q, axis=1))
    return out


def _append_rows(mesh, sid, rows):
    """Appends rows to the <source> sid; returns the index of the first new row."""
    for s in mesh.findall(Q + "source"):
        if s.get("id") == sid:
            fa = s.find(Q + "float_array")
            acc = s.find(f"{Q}technique_common/{Q}accessor")
            stride = int(acc.get("stride", "1"))
            first = int(acc.get("count"))
            rows = np.asarray(rows, np.float64)[:, :stride]
            fa.text = (fa.text or "").rstrip() + " " + _fmt(rows)
            fa.set("count", str(int(fa.get("count")) + rows.size))
            acc.set("count", str(first + len(rows)))
            return first
    raise KeyError(sid)


def building_mesh(bld):
    """(verts (n, 3), tris (m, 3)) of a Pastatai_3D building in the level's metres, or None."""
    import vilnius_paths as vp
    import vilnius_skyline as vs
    got = vs.load_meshes(os.path.join(vp.PASTATAI_DIR, "meshes"), {bld})
    return got.get(bld)


def patch_plain(path, pl, bmesh_, backup_dir=None, check=False):
    """Moves the building's triangles from the other (baked) materials to pl's plain wall / roof materials, with the
    plain materials' world UVs and tint. Returns (status, n_tris)."""
    V, T = bmesh_
    tree = ET.parse(path)
    root = tree.getroot()
    def _mats(o):
        c = (o.get("facade") or {}).get("crown")
        return {o["wall_mat"] + "-material"} | ({c["mat"] + "-material"} if c else set())
    targets = _mats(pl) | {pl["roof_mat"] + "-material"}
    # faces another look already took (walls shared by the Europa tower and the mall round it) stay with it
    taken = set().union(*(_mats(o) for o in PLAIN_LOOKS)) - targets
    lo, hi = V[:, :2].min(0) - 1.5, V[:, :2].max(0) + 1.5
    blocks = []
    ztop = -1e9
    for geom in root.iter(Q + "geometry"):
        mesh = geom.find(Q + "mesh")
        if mesh is None or mesh.find(Q + "vertices") is None:
            continue
        _, P = _positions(mesh)
        for tri in mesh.findall(Q + "triangles"):
            if tri.get("material") in taken:
                continue
            pe_ = tri.find(Q + "p")
            if pe_ is None or not (pe_.text or "").strip():      # empty block (count 0) left by an earlier patch
                continue
            inputs = tri.findall(Q + "input")
            stride = max(int(i.get("offset", "0")) for i in inputs) + 1
            p = np.array(tri.find(Q + "p").text.split(), np.int64).reshape(-1, 3, stride)
            off = {i.get("semantic"): int(i.get("offset", "0")) for i in inputs}
            pts = P[p[:, :, off["VERTEX"]]]
            near = ((pts[..., :2] >= lo) & (pts[..., :2] <= hi)).all((1, 2))
            if not near.any():
                continue
            ztop = max(ztop, pts[near][..., 2].max())
            blocks.append((geom, mesh, tri, inputs, p, off, pts, near))
    if not blocks:
        return "no-building", 0
    # the chunk seats the building on the LiDAR ground and drops its lowest ring (the skirt): shift the mesh to the
    # shape's top, and test corners under the shifted base at the base's height
    # The building's bbox can hold a taller neighbour (a mall wrapped round a tower), whose top is then the shape's
    # top: also try each distinct roof height in the bbox and the lowest corner, and keep the shift that matches most.
    tops = np.unique(np.round(np.concatenate([b[6][b[7]][..., 2].max(1) for b in blocks]), 1))[::-1][:12]
    zmin = min(b[6][b[7]][..., 2].min() for b in blocks)
    cands = [ztop - V[:, 2].max()] + [float(t) - V[:, 2].max() for t in tops] + [zmin - V[:, 2].min()]
    sample = np.concatenate([b[6][b[7]] for b in blocks])          # score shifts on <= 400 triangles
    if len(sample) > 400:
        sample = sample[np.random.default_rng(0).choice(len(sample), 400, replace=False)]
    best = None
    for dz in dict.fromkeys(round(c, 2) for c in cands):
        S = V.copy()
        S[:, 2] += dz
        q = sample.reshape(-1, 3)      # unclamped: a clamp would let the floor face match anything under it
        hits = int((_dist_to_mesh(q, S[T]) <= PLAIN_TOL_M).reshape(-1, 3).all(1).sum())
        if best is None or hits > best[0]:
            best = (hits, dz)
    S = V.copy()
    S[:, 2] += best[1]
    zbase = S[:, 2].min()
    surf = S[T]
    plan, n_total, n_done = [], 0, 0
    zlo, zhi = 1e9, -1e9
    for geom, mesh, tri, inputs, p, off, pts, near in blocks:
        q = pts[near].reshape(-1, 3).copy()
        q[:, 2] = np.maximum(q[:, 2], zbase)
        on = np.zeros(len(p), bool)
        on[near] = (_dist_to_mesh(q, surf) <= PLAIN_TOL_M).reshape(-1, 3).all(1)
        if not on.any():
            continue
        zlo, zhi = min(zlo, pts[on][..., 2].min()), max(zhi, pts[on][..., 2].max())
        if tri.get("material") in targets:
            n_done += int(on.sum())
        else:
            n_total += int(on.sum())
            plan.append((geom, mesh, tri, inputs, p, off, pts, on))
    if zhi - zlo < pl["min_top_m"]:
        return (f"too-low ({zhi - zlo:.0f} m)" if zhi > zlo else "no-building"), 0
    if not plan:
        return "already", n_done
    if check:
        return "would-patch", n_total
    if backup_dir:
        os.makedirs(backup_dir, exist_ok=True)
        dst = os.path.join(backup_dir, os.path.basename(path))
        if not os.path.exists(dst):
            shutil.copy2(path, dst)
    lib_fx = root.find(Q + "library_effects")
    lib_mat = root.find(Q + "library_materials")
    for geom, mesh, tri, inputs, p, off, pts, on in plan:
        sel, sp = p[on], pts[on]
        src = {i.get("semantic"): i.get("source").lstrip("#") for i in inputs}
        n = np.cross(sp[:, 1] - sp[:, 0], sp[:, 2] - sp[:, 0])
        ln = np.linalg.norm(n, axis=1)
        n = n / np.maximum(ln, 1e-9)[:, None]
        roof = n[:, 2] > 0.3
        along_x = (np.abs(n[:, 1]) >= np.abs(n[:, 0]))[:, None]
        fc = pl.get("facade")
        crown = np.zeros(len(sp), bool)
        if fc:   # own texture: u in metres / u_m, v = height above the seated base / total height
            if fc.get("uv") == "cyl":
                # cylindrical round the building's axis: a whole number of u repeats round the circumference
                cxy = S[:, :2].mean(0)
                rad = float(np.linalg.norm(S[:, :2] - cxy, axis=1).mean())
                reps = max(1, round(2 * math.pi * rad / fc["u_m"]))
                ang = np.arctan2(sp[..., 1] - cxy[1], sp[..., 0] - cxy[0])
                ang = np.where((ang.max(1, keepdims=True) - ang) > math.pi, ang + 2 * math.pi, ang)
                u = ang / (2 * math.pi) * reps
            else:
                # along each face's own horizontal direction (no stretch on angled or gently curved walls; neighbouring
                # faces of a curve have nearly the same direction, so the mullions stay nearly in step)
                tng = np.stack([-n[:, 1], n[:, 0]], -1)
                tng /= np.maximum(np.linalg.norm(tng, axis=1, keepdims=True), 1e-9)
                tng *= np.where((tng[:, :1] + 1e-6 * tng[:, 1:]) < 0, -1.0, 1.0)
                u = np.einsum("tkc,tc->tk", sp[..., :2], tng) / fc["u_m"]
            hgt = sp[..., 2] - zbase
            wall_uv = np.stack([u, np.clip(hgt / fc["total_h"], 0.0, 1.0)], -1)
            cr = fc.get("crown")
            if cr:   # wall faces above the main roof: louvres, v in metres (tiles), never stretched windows
                crown = (~roof) & (hgt.min(1) >= cr["from_m"])
                if "spine_deg" in cr:
                    deg = np.degrees(np.arctan2(n[:, 1], n[:, 0]))
                    dev = np.abs((deg - cr["spine_deg"] + 180.0) % 360.0 - 180.0)
                    crown |= (~roof) & (dev <= cr["spine_tol_deg"]) & (np.ptp(hgt, 1) >= cr["spine_min_h"])
                # flat stone: u along each face (not round the axis), v in metres (tiles)
                tng = np.stack([-n[:, 1], n[:, 0]], -1)
                tng /= np.maximum(np.linalg.norm(tng, axis=1, keepdims=True), 1e-9)
                uf = np.einsum("tkc,tc->tk", sp[..., :2], tng) / fc["u_m"]
                wall_uv = np.where(crown[:, None, None], np.stack([uf, hgt / cr["v_m"]], -1), wall_uv)
        else:
            wall_uv = np.stack([np.where(along_x, sp[..., 0], sp[..., 1]) / UV_HORIZ_SCALE_M,
                                sp[..., 2] / FLOOR_HEIGHT_M], -1)
        uv = np.where(roof[:, None, None], sp[..., :2] / UV_HORIZ_SCALE_M, wall_uv).reshape(-1, 2)
        k = len(uv)
        if "TEXCOORD" in off:
            sel[:, :, off["TEXCOORD"]] = (_append_rows(mesh, src["TEXCOORD"], uv) + np.arange(k)).reshape(-1, 3)
        if "COLOR" in off:
            first = _append_rows(mesh, src["COLOR"], np.tile(list(pl["tint"]) + [1.0], (1, 1)))
            sel[:, :, off["COLOR"]] = first
        zone = np.where(roof, 1, np.where(crown, 2, 0))
        crown_mat = ((fc or {}).get("crown") or {}).get("mat")
        for z, mname in ((0, pl["wall_mat"]), (1, pl["roof_mat"]), (2, crown_mat)):
            part = sel[zone == z]
            if not len(part):
                continue
            mat_id = mname + "-material"
            same = [t for t in mesh.findall(Q + "triangles") if t.get("material") == mat_id and t is not tri
                    and [(i.get("semantic"), i.get("source"), i.get("offset")) for i in t.findall(Q + "input")]
                    == [(i.get("semantic"), i.get("source"), i.get("offset")) for i in inputs]]
            if same:
                t = same[0]
                pe = t.find(Q + "p")
                pe.text = (pe.text or "").rstrip() + " " + " ".join(map(str, part.ravel()))
                t.set("count", str(int(t.get("count")) + len(part)))
                continue
            t = ET.Element(Q + "triangles", {"material": mat_id, "count": str(len(part))})
            for i in inputs:
                ET.SubElement(t, Q + "input", dict(i.attrib))
            ET.SubElement(t, Q + "p").text = " ".join(map(str, part.ravel()))
            mesh.append(t)
            if not any(m.get("id") == mat_id for m in lib_mat.findall(Q + "material")):
                fx = ET.SubElement(lib_fx, Q + "effect", {"id": mname + "-effect"})
                tech = ET.SubElement(ET.SubElement(fx, Q + "profile_COMMON"), Q + "technique", {"sid": "common"})
                lam = ET.SubElement(tech, Q + "lambert")
                ET.SubElement(ET.SubElement(lam, Q + "diffuse"), Q + "color", {"sid": "diffuse"}).text = "0.8 0.8 0.8 1"
                m = ET.SubElement(lib_mat, Q + "material", {"id": mat_id, "name": mname})
                ET.SubElement(m, Q + "instance_effect", {"url": "#" + mname + "-effect"})
            for ig in root.iter(Q + "instance_geometry"):
                if ig.get("url") != "#" + geom.get("id"):
                    continue
                bm = ig.find(Q + "bind_material")
                if bm is None:
                    bm = ET.SubElement(ig, Q + "bind_material")
                tc = bm.find(Q + "technique_common")
                if tc is None:
                    tc = ET.SubElement(bm, Q + "technique_common")
                if not any(im.get("symbol") == mat_id for im in tc.findall(Q + "instance_material")):
                    im = ET.SubElement(tc, Q + "instance_material", {"symbol": mat_id, "target": "#" + mat_id})
                    ET.SubElement(im, Q + "bind_vertex_input", {"semantic": "UVMap", "input_semantic": "TEXCOORD",
                                                               "input_set": "0"})
        keep = p[~on]
        if len(keep):
            tri.find(Q + "p").text = " ".join(map(str, keep.ravel()))
            tri.set("count", str(len(keep)))
        else:
            mesh.remove(tri)
    tmp = path + ".tmp"
    tree.write(tmp, encoding="utf-8", xml_declaration=True)
    os.replace(tmp, path)
    return "patched", n_total


def patch_compiled(dae_path, pl, backup_dir=None, check=False, log=print):
    """The chunk was compiled to .cdae and its .dae moved to _archive_vilnius_lod2_dae: patch the archived .dae in a
    scratch folder, re-compile it with compile_vilnius_lod2_cdae and put the .cdae back (old one backed up). The
    patched .dae replaces the archived one so later compiles keep the look."""
    import tempfile
    import compile_vilnius_lod2_cdae as cc
    name = os.path.basename(dae_path)
    lod2_dir = os.path.dirname(dae_path)
    arch = os.path.join(cc.ARCHIVE_DIR, name)
    if not os.path.isfile(arch):
        log(f"[landmarks] {pl['id']}: {name[:-4]}.cdae has no archived .dae ({arch}); cannot patch, skipped")
        return "no-source", 0
    bm = building_mesh(pl["bld"])
    if bm is None:
        return "no-building", 0
    with tempfile.TemporaryDirectory() as tmp:
        work = os.path.join(tmp, name)
        shutil.copy2(arch, work)
        st, n = patch_plain(work, pl, bm, check=check)
        if st != "patched":
            return st, n
        for fn in os.listdir(lod2_dir):
            if fn.lower().endswith(".materials.json"):
                shutil.copy2(os.path.join(lod2_dir, fn), tmp)
        old = (cc.LOD2_DIR, cc.BNG_TEMP, cc.ARCHIVE_DIR)
        cc.LOD2_DIR, cc.BNG_TEMP, cc.ARCHIVE_DIR = tmp, os.path.join(tmp, "-"), os.path.join(tmp, "-")
        try:
            rel, stats = cc.compile_one(name, cc.load_materials_map(), archive_dae=False, clear_temp=False)
        finally:
            cc.LOD2_DIR, cc.BNG_TEMP, cc.ARCHIVE_DIR = old
        dst = dae_path[:-4] + ".cdae"
        if backup_dir:
            os.makedirs(backup_dir, exist_ok=True)
            for src_ in (dst, arch):
                b_ = os.path.join(backup_dir, os.path.basename(src_))
                if not os.path.exists(b_):
                    shutil.copy2(src_, b_)
        shutil.copy2(os.path.join(tmp, rel), dst + ".tmp")
        os.replace(dst + ".tmp", dst)
        shutil.copy2(work, arch + ".tmp")
        os.replace(arch + ".tmp", arch)
    log(f"[landmarks] {pl['id']}: {name[:-4]}.cdae re-compiled ({stats['tris_cdae']} tris, parity ok)")
    return "patched", n


def apply_plain(lod2_dir, backup_dir=None, check=False, only=None, ids=None, log=print):
    res = []
    for pl in PLAIN_LOOKS:
        if ids and pl["id"] not in ids and pl.get("group") not in ids:
            continue
        cdae_jobs = []
        for cx, cy in pl["cells"]:   # chunks compiled to binary .cdae (compile_vilnius_lod2_cdae.py) have no .dae
            d = os.path.join(lod2_dir, f"vilnius_chunk_{cx}_{cy}.dae")
            if not os.path.isfile(d) and os.path.isfile(d[:-4] + ".cdae") and not only:
                cdae_jobs.append(d)
        for d in cdae_jobs:
            st, n = patch_compiled(d, pl, backup_dir=backup_dir, check=check, log=log)
            res.append((d[:-4] + ".cdae", st, n))
        paths = [os.path.join(lod2_dir, f"vilnius_chunk_{cx}_{cy}.dae") for cx, cy in pl["cells"]]
        paths = [p for p in paths if os.path.isfile(p)
                 and (not only or os.path.normcase(os.path.abspath(p)) in only)]
        if not paths:
            continue
        fc = pl.get("facade")
        if fc and not check:
            for d in (fc, fc.get("crown")):
                if not d:
                    continue
                tex = os.path.join(lod2_dir, d["texture"].replace("/", os.sep))
                if not os.path.isfile(tex) or os.path.getmtime(tex) < os.path.getmtime(__file__):
                    write_png(tex, d["make"]())
                    log(f"[landmarks] texture {tex}")
            write_materials(lod2_dir)
        bm = building_mesh(pl["bld"])
        if bm is None:
            log(f"[landmarks] {pl['id']}: {pl['bld']} is not in the Pastatai_3D meshes, skipped")
            continue
        for p in paths:
            st, n = patch_plain(p, pl, bm, backup_dir=backup_dir, check=check)
            log(f"[landmarks] {pl['id']}: {os.path.relpath(p, lod2_dir)} -> {st} ({n} tris)")
            res.append((p, st, n))
    return res


def apply_all(lod2_dir, backup_dir=None, check=False, only=None, log=print, ids=None):
    """only: restrict the DAE patch to these paths (normcase'd absolute; the pipeline passes the chunk it just
    wrote). With only set and none of them a landmark shape, nothing is done (no texture writes).
    ids: restrict to these landmark / plain-look ids."""
    plain = apply_plain(lod2_dir, backup_dir=backup_dir, check=check, only=only, ids=ids, log=log)
    if not ids:
        try:                # (hand-built landmark models: the baked blocks under them hidden again after a re-bake)
            import vilnius_landmark_models as vlm
            if only is None or any(os.path.basename(p) in [os.path.basename(x) for h in vlm.HIDE.values()
                                                           for x in h["shapes"]] for p in only):
                vlm.hide_in_chunks(lod2_dir, backup_dir=backup_dir, check=check, log=log)
        except Exception as e:      # pragma: no cover
            log(f"[landmarks] landmark models: {type(e).__name__}: {e}")
    return plain + _apply_landmarks(lod2_dir, backup_dir, check, only, log, ids)


def _apply_landmarks(lod2_dir, backup_dir, check, only, log, ids):
    jobs = []
    for lm in LANDMARKS:
        if ids and lm["id"] not in ids:
            continue
        for p in shapes_for(lod2_dir, lm):
            if only and os.path.normcase(os.path.abspath(p)) not in only:
                continue
            jobs.append((lm, p))
    if (only or ids) and not jobs:
        return []
    if not check:
        for lm in LANDMARKS:
            tex = os.path.join(lod2_dir, lm["texture"].replace("/", os.sep))
            if only and os.path.isfile(tex):
                continue
            write_png(tex, lm["make"]())
            log(f"[landmarks] texture {tex}")
        mp = write_materials(lod2_dir)
        if not only:
            log(f"[landmarks] materials {mp}")
    res = []
    for lm, p in jobs:
        st, n = patch_dae(p, lm, backup_dir=backup_dir, check=check)
        log(f"[landmarks] {lm['id']}: {os.path.relpath(p, lod2_dir)} -> {st} ({n} tris)")
        res.append((p, st, n))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lod2-dir", default="")
    ap.add_argument("--backup-dir", default="")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--id", action="append", default=[], help="only this landmark (tvtower, arterija, europa = the whole complex); repeatable")
    a = ap.parse_args()
    import vilnius_paths as vp
    lod2 = a.lod2_dir or vp.LOD2_OUT
    if not os.path.isdir(lod2):
        sys.exit(f"vilnius_lod2 folder not found ({lod2!r}); pass --lod2-dir")
    bk = a.backup_dir or os.path.join(vp.ROOT, "_backup_before_claude_fixes", "round20_tvtower",
                                      time.strftime("%Y%m%d_%H%M%S"))
    apply_all(lod2, backup_dir=bk, check=a.check, ids=set(a.id) or None)


if __name__ == "__main__":
    main()
