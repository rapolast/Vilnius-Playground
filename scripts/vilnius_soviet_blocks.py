"""Vilnius Soviet-type apartment blocks (daugiabuciai): low-poly generated shapes with a shared trim sheet.

The user, 2026-12-10 ("Overhaul Soviet apartment block generator"): Soviet panel slabs and point towers of any year, never
the Old Town or buildings that are not Soviet blocks, drawn from their real footprints (Pastatai_3D) and real colours
(the photo bake), with per-flat loggia variety, a basement skirt on slopes, 3 detail levels and a box collision. Phase 1
measurements (two reference models): 2.80 m floors, 3.2 m bays, 1.0 m socle on slabs, 3.0 m ground storey + 3 m attic on
towers, 0.55 m parapet, 0.8 m balconies on early slabs, recessed loggias ~1.2 m on later ones.

Offline tool, like vilnius_landmark_models.py: writes .cdae shapes + one trim sheet into <vilnius_lod2>/soviet/, entries
into landmarks_manifest.json (the loader's landmark list), two materials into main.materials.json, and takes the
buildings' old photo shells out of the baked chunks (copies kept). No server code: no road tile is rebuilt.

  python scripts/vilnius_soviet_blocks.py --x0 -3750 --y0 3500 --size 500 --out <dir>     (build + report only)
  python scripts/vilnius_soviet_blocks.py --x0 -3750 --y0 3500 --size 500 --install       (into the game mod)
  python scripts/vilnius_soviet_blocks.py --uninstall                                     (back to the photo shells)

Generic: no place, coordinate or id in the rules; the slice box is an argument."""
import argparse
import colorsys
import csv
import hashlib
import json
import math
import os
import shutil
import sys
import xml.etree.ElementTree as ET

import numpy as np


def _cross(a, b):
    """z of the 2-D cross product (also for arrays of vectors)."""
    a, b = np.asarray(a), np.asarray(b)
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(SCRIPT_DIR)
for p in (SCRIPT_DIR, os.path.join(REPO, "server")):
    if p not in sys.path:
        sys.path.insert(0, p)

VERSION = 1
SUBDIR = "soviet"
ID_PREFIX = "soviet_"
NS = "http://www.collada.org/2005/11/COLLADASchema"
Q = "{%s}" % NS

# ---------------------------------------------------------------- what counts as a Soviet block (generic rules)
MIN_WALL_M = 13.5           # 5 storeys and up (the user: "minimum size of those buildings is 5 storeys")
MIN_ROOF_M2 = 150.0
MIN_RECT = 0.70             # footprint area / minimum rectangle
SLAB_DEPTH_M = (9.0, 22.0)  # a section's depth, loggia steps included
TOWER_MIN_H = 40.0
TOWER_MAX_SIDE_M = 34.0
GLASS_MAX_LUM = 0.16        # a photo colour this dark and blue is a glass facade, not a panel block

# ---------------------------------------------------------------- measured proportions (Phase 1)
FLOOR_M = 2.80
BAY_M = 3.2
PARAPET_M = 0.55
SKIRT_M = 3.5               # under the lower of the base and the lowest ground
SERIES = {
    #       socle, section length, loggia pattern, balconies, lift rooms from storeys
    "s1": dict(name="early 1-464 / 1605", socle=1.0, section=17.0, loggia=None, balcony=True, lift=99),
    "s2": dict(name="mid 1-464-LI", socle=1.0, section=18.0, loggia=2, balcony=False, lift=8),
    "s3": dict(name="late 120V", socle=0.8, section=24.0, loggia=3, balcony=False, lift=8),
    "s4": dict(name="point tower", socle=3.0, section=99.0, loggia=4, balcony=False, lift=1),
}
TOWER_ATTIC_M = 3.0
LOGGIA_D = 1.2
BALC_D, BALC_W = 0.8, 3.0
STAIR_OFF = 0.45            # the stair core's front stands this far proud of the wall
CANOPY_W, CANOPY_D, CANOPY_T, CANOPY_Z = 2.4, 1.3, 0.15, 2.45
DOOR_TOL_M = 0.25           # ground this far over the door sill = a buried door
STEPS_MAX_M = 1.2           # more than this under the sill = warn (a ramp or stair would be needed)
LOD_PX = (300, 60)
OPEN_LOGGIA_MAX_STOREY = 4  # open loggias get real depth up to this storey; higher ones are drawn flat (same tile)          # detail sizes: full mesh from 300 px, shell from 60 px, box below
TRI_BUDGET = {"s4": 2000, "slab": 3600}

# ---------------------------------------------------------------- the trim sheet (4096 x 4096, 128 px per metre)
W = 4096
PXM = 128
SB = int(round(FLOOR_M * PXM))          # 358: one storey
BANDS = {   # name: (row0, row1) image rows (top = 0)
    "unren_win": (0, SB), "unren_plain": (SB, 2 * SB), "ren_win": (2 * SB, 3 * SB), "ren_plain": (3 * SB, 4 * SB),
    "skirt": (4 * SB, 4 * SB + 384), "attic": (4 * SB + 384, 4 * SB + 640),
}
TILE_ROW0 = 4 * SB + 640                # 2072
TILE_W, TILE_H = 409, SB                # 3.2 m x 2.8 m
TRIM_ROW = (TILE_ROW0 + 5 * TILE_H, W)  # 3862..4096: concrete trim (canopies, steps, slabs)
TILES = {  # name: (row, col)
    **{f"win_u{i}": (0, i) for i in range(10)},
    **{f"win_r{i}": (1, i) for i in range(10)},
    "log_open": (2, 0), "log_wood": (2, 1), "log_pvc": (2, 2), "log_dark": (2, 3), "log_clutter": (2, 4),
    "log_ren": (2, 5), "log_ren_open": (2, 6), "stair_u": (2, 7), "stair_r": (2, 8), "logback_u": (2, 9),
    "door_u": (3, 0), "door_r": (3, 1), "gwin_0": (3, 2), "gwin_1": (3, 3), "gwin_2": (3, 4), "shop": (3, 5),
    "blank_u": (3, 6), "blank_r": (3, 7), "logback_r": (3, 8), "balc_rail": (3, 9),
    "tower_win": (4, 0), "tower_log": (4, 1), "tower_log_r": (4, 2),
    "log_planks": (4, 3), "log_metal": (4, 4), "addr_plate": (4, 5), "dish": (4, 6),
}
LOGGIA_STATES_U = (("log_open", 0.20), ("log_wood", 0.12), ("log_pvc", 0.28), ("log_dark", 0.10),
                   ("log_clutter", 0.10), ("log_planks", 0.12), ("log_metal", 0.08))
MAT_FACADE, MAT_ROOF = "vilnius_soviet_facade", "vilnius_soviet_roof"
MATS = [MAT_FACADE, MAT_ROOF]
ROOF_TILE_M = 8.0


def h01(*parts):
    """A deterministic number in [0, 1) from the parts (sha1, the same on every machine)."""
    d = hashlib.sha1(("|".join(str(p) for p in parts)).encode()).digest()
    return int.from_bytes(d[:8], "big") / 2.0 ** 64


def tile_uv(name):
    r, c = TILES[name]
    x0, y0 = c * TILE_W, TILE_ROW0 + r * TILE_H
    inset = 2
    return ((x0 + inset) / W, 1.0 - (y0 + TILE_H - inset) / W, (x0 + TILE_W - inset) / W, 1.0 - (y0 + inset) / W)


def band_v(name, inset=2):
    r0, r1 = BANDS[name] if name in BANDS else TRIM_ROW
    return 1.0 - (r1 - inset) / W, 1.0 - (r0 + inset) / W


# ---------------------------------------------------------------- texture painting
def _wrap_blur(a, r, axis_wrap=(True, True)):
    """Box blur of radius r with wrap-around (tileable), along both axes."""
    out = a.astype(np.float64)
    for ax in (0, 1):
        if r <= 0:
            continue
        acc = np.zeros_like(out)
        for k in range(-r, r + 1):
            acc += np.roll(out, k, axis=ax)
        out = acc / (2 * r + 1)
    return out


def _noise(rng, h, w, scales):
    n = np.zeros((h, w))
    for r, amp in scales:
        n += amp * _wrap_blur(rng.standard_normal((h, w)), r)
    return n


def _concrete(rng, h, w, base, plaster=False):
    n = _noise(rng, h, w, [(0, 0.035 if not plaster else 0.012), (3, 0.05), (24, 0.08 if not plaster else 0.03)])
    img = np.clip(base + n, 0, 1)
    if not plaster:
        speck = rng.random((h, w)) < 0.01
        img[speck] *= 0.82
    return img


def _rect(img, hgt, x0, y0, x1, y1, col, hval=None):
    x0, y0, x1, y1 = int(x0), int(y0), int(x1), int(y1)
    img[y0:y1, x0:x1] = col
    if hval is not None:
        hgt[y0:y1, x0:x1] = hval


def _interior(img, rng, x0, y0, x1, y1, balcony=False):
    """A painted room (or glazed balcony) seen through glass: back wall, then things standing / hanging in it."""
    h, w = y1 - y0, x1 - x0
    wall = np.array([0.55, 0.50, 0.42]) + 0.25 * (rng.random(3) - 0.3)
    if rng.random() < 0.5:
        wall = np.clip(wall, 0.2, 0.9)
    t = np.linspace(0.75, 1.0, h)[:, None, None]
    img[y0:y1, x0:x1] = np.clip(wall, 0, 1) * t * (0.85 if balcony else 0.7)
    floor = int(h * 0.82)
    img[y0 + floor:y1, x0:x1] *= 0.6
    n = int(rng.integers(1, 4))
    for _ in range(n):
        k = int(rng.integers(0, 9 if balcony else 7))
        cx = int(x0 + w * (0.1 + 0.8 * rng.random()))
        if k == 0:    # laundry: coloured pieces on a line
            ly = y0 + int(h * 0.15)
            for j in range(int(rng.integers(2, 5))):
                c = rng.random(3) * 0.7 + 0.2
                xx = int(x0 + w * (0.08 + 0.2 * j)) % max(x1 - 8, 1)
                xx = max(x0 + 2, min(xx, x1 - 12))
                img[ly:ly + int(h * 0.35), xx:xx + 9] = c
        elif k == 1:  # plant on a sill
            r = max(5, int(0.08 * h))
            yy, xx = np.ogrid[y0:y1, x0:x1]
            m = (xx - cx) ** 2 + (yy - (y0 + floor - r)) ** 2 < r * r
            img[y0:y1, x0:x1][m] = (0.18, 0.40 + 0.2 * rng.random(), 0.15)
        elif k == 2:  # lamp with warm glow
            yy, xx = np.ogrid[y0:y1, x0:x1]
            m = (xx - cx) ** 2 + (yy - (y0 + int(h * 0.3))) ** 2 < (0.18 * h) ** 2
            img[y0:y1, x0:x1][m] = img[y0:y1, x0:x1][m] * 0.3 + np.array([1.0, 0.82, 0.5]) * 0.7
        elif k == 3:  # TV glow
            img[y0 + int(h * 0.45):y0 + floor, cx - 8:cx + 8] = (0.45, 0.60, 0.85)
        elif k == 4:  # shelf / wardrobe
            bw = max(6, int(0.18 * w))
            img[y0 + int(h * 0.2):y0 + floor, max(x0, cx - bw):min(x1, cx + bw)] = (0.32, 0.22, 0.14)
        elif k == 5:  # person silhouette
            img[y0 + int(h * 0.42):y0 + floor, cx - 5:cx + 5] = (0.12, 0.11, 0.12)
            yy, xx = np.ogrid[y0:y1, x0:x1]
            m = (xx - cx) ** 2 + (yy - (y0 + int(h * 0.36))) ** 2 < (0.07 * h) ** 2
            img[y0:y1, x0:x1][m] = (0.14, 0.12, 0.12)
        elif k == 6:  # picture on the wall
            img[y0 + int(h * 0.25):y0 + int(h * 0.5), cx - 9:cx + 9] = rng.random(3) * 0.6 + 0.3
        elif k == 7:  # boxes stacked (balcony storage)
            bh = int(h * 0.3)
            img[y0 + floor - bh:y0 + floor, max(x0, cx - 12):min(x1, cx + 12)] = (0.50, 0.38, 0.24)
            img[y0 + floor - 2 * bh:y0 + floor - bh, max(x0, cx - 8):min(x1, cx + 8)] = (0.42, 0.32, 0.20)
        else:         # bicycle: two wheels
            r = max(6, int(0.18 * h))
            yy, xx = np.ogrid[y0:y1, x0:x1]
            for dx in (-r - 2, r + 2):
                d = np.sqrt((xx - (cx + dx)) ** 2 + (yy - (y0 + floor - r)) ** 2)
                m = (d < r) & (d > r - 2)
                img[y0:y1, x0:x1][m] = (0.10, 0.10, 0.10)
    reg = img[y0:y1, x0:x1]                  # soft focus: a room behind glass is never crisp
    reg[:] = _wrap_blur(reg, 2)
    lum = reg.mean(2, keepdims=True)
    reg[:] = lum * 0.6 + reg * 0.4
    return img


def _window(img, hgt, rng, x0, y0, w, h, frame, kind, renovated):
    """A window: frame, glass (dark, sky gradient), curtains / blinds / warm light by kind."""
    fw = max(4, int(0.06 * PXM))
    _rect(img, hgt, x0 - 3, y0 + h, x0 + w + 3, y0 + h + 7, (0.80, 0.80, 0.78), 0.4)        # sill
    _rect(img, hgt, x0, y0, x0 + w, y0 + h, frame, 0.0)
    gx0, gy0, gx1, gy1 = x0 + fw, y0 + fw, x0 + w - fw, y0 + h - fw
    gh, gw = gy1 - gy0, gx1 - gx0
    t = np.linspace(0, 1, gh)[:, None]
    glass = np.stack([0.20 + 0.18 * (1 - t), 0.24 + 0.18 * (1 - t), 0.28 + 0.18 * (1 - t)], -1) * np.ones((1, gw, 1))
    if kind == 1:       # light curtains
        glass = glass * 0.4 + np.array([0.78, 0.76, 0.70]) * 0.6 * (0.9 + 0.1 * np.sin(np.arange(gw) / 3.0))[None, :, None]
    elif kind == 2:     # blinds
        stripes = (np.arange(gh) // 5 % 2)[:, None, None]
        glass = np.where(stripes, np.array([0.85, 0.84, 0.80]), np.array([0.62, 0.62, 0.60])) * np.ones((1, gw, 1))
    elif kind == 3:     # warm interior
        glass = glass * 0.6 + np.array([0.45, 0.32, 0.18]) * 0.4
    elif kind >= 5:     # a painted home: lit or dim room with things in it
        room = np.ones((gh, gw, 3)) * 0.1
        _interior(room, rng, 0, 0, gw, gh)
        lit = kind in (6, 8)
        glass = room * (1.0 if lit else 0.5) + glass * (0.2 if lit else 0.4)
        if kind == 9:   # curtain half drawn
            cc = np.array([0.55, 0.62, 0.70]) + 0.2 * (rng.random(3) - 0.5)
            glass[:, : gw // 3] = glass[:, : gw // 3] * 0.2 + cc * 0.8
        glass = np.clip(glass, 0, 1)
    elif kind == 4:     # half curtains, coloured
        c = np.array([0.72, 0.68, 0.60]) + 0.08 * (rng.random(3) - 0.5)          # beige / off-white
        glass[: gh // 2] = glass[: gh // 2] * 0.3 + c * 0.7
    sky = np.array([0.58, 0.68, 0.80])                 # a faint sky reflection over every pane
    glass = glass * 0.84 + sky * 0.16 * (1 - 0.6 * t)[..., None]
    img[gy0:gy1, gx0:gx1] = np.clip(glass, 0, 1)
    hgt[gy0:gy1, gx0:gx1] = -2.5
    mx = gx0 + gw // 2 if not renovated or kind % 2 else gx0 + gw // 3
    _rect(img, hgt, mx - 2, gy0, mx + 2, gy1, frame, -0.5)                                 # mullion
    if kind in (0, 3):
        _rect(img, hgt, gx0, gy0 + gh // 3 - 2, gx1, gy0 + gh // 3 + 2, frame, -0.5)       # transom


FRAMES_U = [(0.92, 0.92, 0.90), (0.36, 0.25, 0.17), (0.92, 0.92, 0.90), (0.55, 0.42, 0.30), (0.30, 0.30, 0.30)]


def _bay_x(w, off=0):
    """Pixel x of each 3.2 m bay start along a tileable strip w px long (w = 32 m: exactly 10 bays)."""
    n = int(round(w / (BAY_M * PXM)))
    return [int(round(off + i * w / n)) for i in range(n)]


def _storey_strip(rng, h, w, renovated, windows):
    """One storey (2.8 m) of wall, w px long (tileable along it): panels, joints, sill streaks, windows every 3.2 m."""
    base = 0.90 if renovated else 0.84
    img = np.repeat(_concrete(rng, h, w, base, plaster=renovated)[..., None], 3, -1)
    img *= np.array([1.0, 0.995, 0.975]) if not renovated else np.array([1.0, 0.99, 0.97])
    hgt = np.zeros((h, w))
    if not renovated:
        for x in _bay_x(w):                                             # vertical panel joints
            _rect(img, hgt, x, 0, x + 4, h, (0.52, 0.52, 0.50), -1.0)
        _rect(img, hgt, 0, h - 5, w, h, (0.55, 0.55, 0.53), -1.0)       # storey joint
    else:
        _rect(img, hgt, 0, h - 2, w, h, (0.80, 0.80, 0.78), -0.3)
    if windows:
        ww, wh = int(1.45 * PXM), int(1.45 * PXM)
        sill = int(0.85 * PXM)
        for i, x in enumerate(_bay_x(w)):
            x0 = x + (int(BAY_M * PXM) - ww) // 2
            y0 = h - sill - wh
            kind = int(rng.integers(0, 10))
            frame = (0.93, 0.93, 0.91) if renovated else FRAMES_U[int(rng.integers(0, len(FRAMES_U)))]
            _window(img, hgt, rng, x0, y0, ww, wh, frame, kind, renovated)
            if not renovated:                                            # rain streak under the sill
                sl = slice(y0 + wh + 7, h - 5)
                fade = np.linspace(0.9, 1.0, sl.stop - sl.start)[:, None, None]
                img[sl, x0 + 6: x0 + ww - 6] *= fade
    return img, hgt


def _cell(rng, kind, renovated, tower=False):
    """One 3.2 x 2.8 m facade cell (TILE_W x TILE_H)."""
    h, w = TILE_H, TILE_W
    base = 0.90 if renovated else 0.84
    img = np.repeat(_concrete(rng, h, w, base, plaster=renovated)[..., None], 3, -1)
    hgt = np.zeros((h, w))
    joint = (0.80, 0.80, 0.78) if renovated else (0.52, 0.52, 0.50)
    if not renovated:
        _rect(img, hgt, 0, 0, 3, h, joint, -1)
        _rect(img, hgt, w - 3, 0, w, h, joint, -1)
        _rect(img, hgt, 0, h - 4, w, h, joint, -1)
    sill = int(0.85 * PXM)
    if kind.startswith("win") or kind == "tower_win":
        ww = int((1.35 if tower or kind == "tower_win" else 1.45) * PXM)
        wh = int(1.45 * PXM)
        frame = (0.93, 0.93, 0.91) if renovated else FRAMES_U[int(rng.integers(0, len(FRAMES_U)))]
        k = int(rng.integers(0, 10))
        _window(img, hgt, rng, (w - ww) // 2, h - sill - wh, ww, wh, frame, k, renovated)
    elif kind.startswith("log") and not kind.startswith("logback") and kind not in ("log_planks", "log_metal"):
        # the loggia front: a parapet (0 .. 1.05 m) and above it glazing / an opening, the slab edge on top
        par = int(1.05 * PXM)
        _rect(img, hgt, 0, h - 14, w, h, (0.70, 0.70, 0.68), -0.5)                         # slab edge
        top = 0
        if kind in ("log_open", "log_clutter", "log_ren_open"):
            _rect(img, hgt, 6, top + 12, w - 6, h - par, (0.16, 0.16, 0.17), -4.0)          # dark recess
            if kind == "log_clutter":
                cx, cy = int(w * (0.25 + 0.5 * rng.random())), int(h * 0.35)
                yy, xx = np.ogrid[:h, :w]
                dish = (xx - cx) ** 2 + (yy - cy) ** 2 < (0.3 * PXM) ** 2
                img[dish] = (0.88, 0.88, 0.86)
                _rect(img, hgt, 10, top + 14, w - 10, top + 40, (0.55, 0.20, 0.15), -2.0)   # faded awning
            rail = (0.32, 0.30, 0.28) if kind != "log_ren_open" else (0.80, 0.80, 0.80)
            for x in range(10, w - 10, 14):
                _rect(img, hgt, x, h - par - 4, x + 3, h - par + 6, rail, 0.2)
        else:
            col = {"log_wood": (0.40, 0.27, 0.16), "log_pvc": (0.93, 0.93, 0.91), "log_dark": (0.18, 0.18, 0.19),
                   "log_ren": (0.92, 0.92, 0.92)}[kind]
            n = 4 if kind != "log_wood" else 5
            gx0, gx1, gy0, gy1 = 6, w - 6, top + 10, h - par
            _rect(img, hgt, gx0, gy0, gx1, gy1, col, 0.0)
            seg = (gx1 - gx0) / n
            for i in range(n):
                a, b = int(gx0 + i * seg + 5), int(gx0 + (i + 1) * seg - 5)
                ya, yb = gy0 + 5, gy1 - 5
                if kind == "log_dark":
                    _interior(img, rng, a, ya, b, yb, balcony=True)
                    img[ya:yb, a:b] *= 0.55
                else:                     # see-through: the balcony's contents behind a faint reflection
                    _interior(img, rng, a, ya, b, yb, balcony=True)
                    tt = np.linspace(0, 1, yb - ya)[:, None, None]
                    sky = np.array([0.55, 0.65, 0.78])
                    img[ya:yb, a:b] = img[ya:yb, a:b] * 0.78 + sky * 0.22 * (1 - 0.5 * tt)
                    for d in range(0, b - a, 17):      # diagonal glint
                        for yy in range(ya, yb, 2):
                            xx = a + d + (yb - yy) // 3
                            if a <= xx < b - 2:
                                img[yy, xx:xx + 2] = np.clip(img[yy, xx:xx + 2] + 0.12, 0, 1)
                hgt[ya:yb, a:b] = -1.5
        if kind in ("log_ren", "log_ren_open"):
            img[h - par: h - 14] = np.clip(img[h - par: h - 14] * 1.02, 0, 1)
    elif kind.startswith("logback"):
        _rect(img, hgt, 0, 0, w, h, (0.62, 0.62, 0.60) if not renovated else (0.80, 0.80, 0.78), -1.0)
        ww, wh = int(1.2 * PXM), int(1.45 * PXM)
        _window(img, hgt, rng, int(0.12 * w), h - sill - wh, ww, wh, (0.92, 0.92, 0.90), 1, renovated)
        dw, dh = int(0.75 * PXM), int(2.1 * PXM)
        _window(img, hgt, rng, int(0.62 * w), h - dh - 6, dw, dh, (0.92, 0.92, 0.90), 0, renovated)
    elif kind.startswith("stair"):
        sw, sh = int(1.1 * PXM), int(1.0 * PXM)
        _window(img, hgt, rng, (w - sw) // 2, int(0.55 * PXM), sw, sh, (0.80, 0.80, 0.78), 0, renovated)
    elif kind.startswith("door"):
        dw, dh = int(1.5 * PXM), int(2.2 * PXM)
        x0 = (w - dw) // 2
        _rect(img, hgt, x0, h - dh, x0 + dw, h, (0.17, 0.17, 0.18) if not renovated else (0.30, 0.22, 0.16), -1.5)
        _rect(img, hgt, x0 + 8, h - dh + 8, x0 + dw - 8, h - dh + int(0.9 * PXM), (0.30, 0.34, 0.38), -2.0)
        _rect(img, hgt, x0 + dw - 26, h - int(1.15 * PXM), x0 + dw - 12, h - int(1.0 * PXM), (0.6, 0.6, 0.6), 0)
    elif kind.startswith("gwin"):
        ww, wh = int(1.2 * PXM), int(1.1 * PXM)
        x0, y0 = (w - ww) // 2, h - int(1.0 * PXM) - wh
        _window(img, hgt, rng, x0, y0, ww, wh, (0.85, 0.85, 0.83), 0, renovated)
        if kind != "gwin_2":
            for x in range(x0, x0 + ww, 16):
                _rect(img, hgt, x, y0, x + 3, y0 + wh, (0.25, 0.25, 0.25), 0.3)
    elif kind == "shop":
        _window(img, hgt, rng, 10, h - int(2.4 * PXM), w - 20, int(2.2 * PXM), (0.85, 0.85, 0.83), 1, renovated)
    elif kind == "balc_rail":
        img[:] = (0.58, 0.57, 0.54)
        for x in range(0, w, 12):
            _rect(img, hgt, x, h - int(1.0 * PXM), x + 3, h, (0.30, 0.30, 0.30), 0)
        _rect(img, hgt, 0, h - int(1.0 * PXM), w, h - int(1.0 * PXM) + 6, (0.30, 0.30, 0.30), 0)
        _rect(img, hgt, 0, h - 40, w, h, (0.62, 0.60, 0.56), 0)
    elif kind == "log_planks":      # a balcony closed in with weathered wooden boards
        for x in range(4, w - 4, 17):
            tone = 0.30 + 0.16 * rng.random()
            _rect(img, hgt, x, 8, x + 15, h - 10, (tone * 1.15, tone * 0.85, tone * 0.55), -1.0)
            _rect(img, hgt, x + 15, 8, x + 17, h - 10, (0.08, 0.07, 0.06), -3.0)
        _rect(img, hgt, 4, int(h * 0.30), w - 4, int(h * 0.30) + 5, (0.25, 0.18, 0.12), 0.5)
        _rect(img, hgt, 4, int(h * 0.70), w - 4, int(h * 0.70) + 5, (0.25, 0.18, 0.12), 0.5)
        _window(img, hgt, rng, int(w * 0.55), int(h * 0.12), int(0.7 * PXM), int(0.7 * PXM), (0.30, 0.22, 0.15), 6, False)
        _rect(img, hgt, 0, h - 14, w, h, (0.70, 0.70, 0.68), -0.5)
    elif kind == "log_metal":       # corrugated sheet cladding, patched and rusting
        base = np.array([0.52, 0.55, 0.52]) if rng.random() < 0.5 else np.array([0.45, 0.30, 0.25])
        for x in range(4, w - 4):
            img[8:h - 10, x] = base * (0.85 + 0.15 * np.sin(x / 2.2))
        for _ in range(7):
            px, py = int(rng.integers(8, w - 60)), int(rng.integers(12, h - 60))
            img[py:py + int(rng.integers(20, 50)), px:px + int(rng.integers(20, 60))] *= (0.8 + 0.4 * rng.random())
        _rect(img, hgt, 4, h - 20, w - 4, h - 10, (0.30, 0.20, 0.14), 0)
        _rect(img, hgt, 0, h - 14, w, h, (0.70, 0.70, 0.68), -0.5)
    elif kind == "addr_plate":
        img[:] = (0.0, 0.0, 0.0)
        _rect(img, hgt, 40, 110, 370, 250, (0.92, 0.92, 0.9), 0.5)
        _rect(img, hgt, 48, 118, 362, 242, (0.10, 0.22, 0.50), 0)
        for j, x in enumerate(range(80, 330, 60)):
            if rng.random() < 0.85:
                _rect(img, hgt, x, 140, x + 36, 220, (0.93, 0.93, 0.9), 0.3)
                _rect(img, hgt, x + 10, 152, x + 26, 208, (0.10, 0.22, 0.50), 0.3)
    elif kind == "dish":
        img[:] = (0.92, 0.92, 0.9)
        yy, xx = np.ogrid[:h, :w]
        img[(xx - w // 2) ** 2 + (yy - h // 2) ** 2 < 900] = (0.62, 0.62, 0.60)
    elif kind.startswith("tower_log"):
        return _cell(rng, "log_pvc" if kind == "tower_log" else "log_ren", renovated)
    return img, hgt


def paint_sheet(seed=45):
    """(albedo uint8 [W, W, 3], normal uint8 [W, W, 3]) of the trim sheet, deterministic."""
    rng = np.random.default_rng(seed)
    alb = np.zeros((W, W, 3))
    hgt = np.zeros((W, W))
    for name, ren, win in (("unren_win", False, True), ("unren_plain", False, False), ("ren_win", True, True),
                           ("ren_plain", True, False)):
        r0, r1 = BANDS[name]
        a, hh = _storey_strip(rng, r1 - r0, W, ren, win)
        alb[r0:r1], hgt[r0:r1] = a, hh
    r0, r1 = BANDS["skirt"]                    # dark aggregate basement with vent grilles every 3.2 m
    a = _concrete(rng, r1 - r0, W, 0.46)
    alb[r0:r1] = np.repeat(a[..., None], 3, -1) * np.array([1.0, 0.98, 0.95])
    for x in _bay_x(W, int(0.9 * PXM)):
        y0 = r0 + int(0.35 * PXM)
        _rect(alb, hgt, x, y0, x + int(0.5 * PXM), y0 + int(0.25 * PXM), (0.10, 0.10, 0.10), -2.0)
        for k in range(x, x + int(0.5 * PXM), 7):
            _rect(alb, hgt, k, y0, k + 2, y0 + int(0.25 * PXM), (0.35, 0.35, 0.33), 0)
    _rect(alb, hgt, 0, r0, W, r0 + 6, (0.62, 0.62, 0.60), 0.5)                  # socle drip edge
    r0, r1 = BANDS["attic"]
    a = _concrete(rng, r1 - r0, W, 0.86)
    alb[r0:r1] = np.repeat(a[..., None], 3, -1)
    _rect(alb, hgt, 0, r0, W, r0 + 18, (0.72, 0.74, 0.75), 0.6)                  # metal coping
    for x in _bay_x(W):
        _rect(alb, hgt, x, r0 + 18, x + 4, r1, (0.55, 0.55, 0.53), -1.0)
    for i in range(0, W, 3):                                                     # streaks from the coping
        if rng.random() < 0.08:
            L = int(rng.integers(20, r1 - r0 - 18))
            alb[r0 + 18: r0 + 18 + L, i: i + 3] *= 0.90
    r0, r1 = TRIM_ROW
    alb[r0:r1] = np.repeat(_concrete(rng, r1 - r0, W, 0.74)[..., None], 3, -1)
    for name, (r, c) in TILES.items():
        ren = name.endswith("_r") or "_r" in name[4:6] or name in ("log_ren", "log_ren_open", "tower_log_r", "logback_r")
        if name.startswith("win_r"):
            ren = True
        a, hh = _cell(np.random.default_rng(seed * 1000 + r * 10 + c), name, ren, tower=name.startswith("tower"))
        y0, x0 = TILE_ROW0 + r * TILE_H, c * TILE_W
        alb[y0:y0 + TILE_H, x0:x0 + TILE_W] = a
        hgt[y0:y0 + TILE_H, x0:x0 + TILE_W] = hh
    alb8 = np.clip(alb * 255 + 0.5, 0, 255).astype(np.uint8)
    # tangent-space normal from the height map (x right, y up)
    hs = _wrap_blur(hgt, 1)
    gx = (np.roll(hs, -1, 1) - np.roll(hs, 1, 1)) * 0.5
    gy = (np.roll(hs, -1, 0) - np.roll(hs, 1, 0)) * 0.5
    n = np.stack([-gx * 0.6, gy * 0.6, np.ones_like(hs)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    nrm8 = np.clip((n * 0.5 + 0.5) * 255 + 0.5, 0, 255).astype(np.uint8)
    return alb8, nrm8


def paint_roof(seed=46, size=1024):
    """Tileable flat roof (ROOF_TILE_M square): dark membrane, lighter patched seams, gravel."""
    rng = np.random.default_rng(seed)
    m = 0.40 + _noise(rng, size, size, [(0, 0.03), (6, 0.04), (40, 0.06)])
    img = np.stack([m, m * 1.03, m * 0.98], -1)
    step = size // 8
    for k in range(0, size, step):
        img[k:k + 3] = np.clip(img[k:k + 3] * 1.25, 0, 1)
    patches = _wrap_blur((rng.random((size, size)) < 0.0004).astype(float), 18) > 0.02
    img[patches] *= 1.18
    return np.clip(img * 255 + 0.5, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- geometry helpers
def area2(r):
    r = np.asarray(r)
    return float(np.sum(r[:, 0] * np.roll(r[:, 1], -1) - np.roll(r[:, 0], -1) * r[:, 1]))


def simplify_ring(ring, eps=0.30, min_edge=0.6):
    """Douglas-Peucker on a closed ring, then collinear and short edges merged; counter-clockwise."""
    r = np.asarray(ring, np.float64)
    if np.allclose(r[0], r[-1]):
        r = r[:-1]
    if area2(r) < 0:
        r = r[::-1]

    def dp(pts):
        if len(pts) < 3:
            return pts
        a, b = pts[0], pts[-1]
        ab = b - a
        L = np.hypot(*ab) or 1e-9
        d = np.abs(_cross(ab, pts - a)) / L
        i = int(np.argmax(d))
        if d[i] > eps:
            return np.vstack([dp(pts[: i + 1])[:-1], dp(pts[i:])])
        return np.vstack([a, b])
    far = int(np.argmax(np.hypot(*(r - r[0]).T)))
    loop = np.vstack([r, r[:1]])
    s = np.vstack([dp(loop[: far + 1])[:-1], dp(loop[far:])[:-1]])
    changed = True
    while changed and len(s) > 4:
        changed = False
        for i in range(len(s)):
            a, b, c = s[i - 1], s[i], s[(i + 1) % len(s)]
            e1, e2 = b - a, c - b
            l1, l2 = np.hypot(*e1), np.hypot(*e2)
            turn = abs(_cross(e1, e2)) / max(l1 * l2, 1e-9)
            if l1 < min_edge or turn < 0.05:
                s = np.delete(s, i, 0)
                changed = True
                break
    if area2(s) < 0:
        s = s[::-1]
    return s


def ear_clip(r):
    """Triangles (index triples) of a simple counter-clockwise polygon."""
    idx = list(range(len(r)))
    out = []
    guard = 0
    while len(idx) > 3 and guard < 10000:
        guard += 1
        n = len(idx)
        for k in range(n):
            i0, i1, i2 = idx[k - 1], idx[k], idx[(k + 1) % n]
            a, b, c = r[i0], r[i1], r[i2]
            if _cross(b - a, c - b) <= 1e-12:
                continue
            ok = True
            for j in idx:
                if j in (i0, i1, i2):
                    continue
                p = r[j]
                if (_cross(b - a, p - a) >= 0 and _cross(c - b, p - b) >= 0 and _cross(a - c, p - c) >= 0):
                    ok = False
                    break
            if ok:
                out.append((i0, i1, i2))
                idx.pop(k)
                break
        else:
            out.append((idx[0], idx[1], idx[2]))      # (degenerate: give up gracefully)
            idx.pop(1)
    if len(idx) == 3:
        out.append(tuple(idx))
    return out


def inset_ring(r, d):
    """Each vertex moved d inward (mitre, capped)."""
    n = len(r)
    out = np.zeros_like(r)
    for i in range(n):
        a, b, c = r[i - 1], r[i], r[(i + 1) % n]
        e1 = (b - a) / (np.hypot(*(b - a)) or 1)
        e2 = (c - b) / (np.hypot(*(c - b)) or 1)
        n1, n2 = np.array([-e1[1], e1[0]]), np.array([-e2[1], e2[0]])       # inward (left of a CCW edge)
        m = n1 + n2
        ml = np.hypot(*m)
        if ml < 1e-6:
            out[i] = b + n1 * d
            continue
        m /= ml
        cosh = max(0.35, float(np.dot(m, n1)))
        out[i] = b + m * d / cosh
    return out


def point_in_poly(p, r):
    x, y = p
    inside = False
    for i in range(len(r)):
        (x1, y1), (x2, y2) = r[i - 1], r[i]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1 + 1e-12) + x1:
            inside = not inside
    return inside


class Mesh:
    """Triangles with uv, vertex colour and material, each quad its own corners (flat shading)."""

    def __init__(self):
        self.P, self.T, self.UV, self.C, self.M = [], [], [], [], []
        self.n = 0

    def ntris(self):
        return sum(len(t) for t in self.T)

    def add(self, pts, tris, uv, col, mat):
        pts = np.asarray(pts, np.float64)
        self.P.append(pts)
        self.T.append(np.asarray(tris, np.int64) + self.n)
        self.UV.append(np.asarray(uv, np.float64))
        c = np.asarray(col, np.float64)
        self.C.append(np.repeat(c[None], len(pts), 0) if c.ndim == 1 else c)
        self.M.append(np.full(len(tris), MATS.index(mat), np.int64))
        self.n += len(pts)

    def quad(self, a, b, c, d, uv4, col, mat=MAT_FACADE):
        """Corners counter-clockwise seen from outside: a bottom-left, b bottom-right, c top-right, d top-left."""
        self.add([a, b, c, d], [(0, 1, 2), (0, 2, 3)], uv4, col, mat)

    def arrays(self):
        if not self.P:
            return None
        P = np.vstack(self.P)
        C = np.clip(np.vstack(self.C) * 255 + 0.5, 0, 255).astype(np.uint8)
        C = np.c_[C, np.full(len(C), 255, np.uint8)]
        return dict(positions=P, tris=np.vstack(self.T), uvs=np.vstack(self.UV), colors=C,
                    tri_materials=np.concatenate(self.M))


def uv_rect(u0, v0, u1, v1):
    return [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]


def wall_quad(m, a, b, z0, z1, uv4, col, mat=MAT_FACADE, off=0.0):
    """A vertical quad over edge a->b (outward = right of a->b), pushed off along the normal."""
    d = b - a
    L = np.hypot(*d) or 1
    nrm = np.array([d[1], -d[0]]) / L
    a2, b2 = a + nrm * off, b + nrm * off
    m.quad([*a2, z0], [*b2, z0], [*b2, z1], [*a2, z1], uv4, col, mat)


def strip_quad(m, a, b, z0, z1, band, col, u_start=0.0, off=0.0):
    """A wall quad textured with a full-width band (tiles along the edge at 128 px per metre)."""
    L = float(np.hypot(*(b - a)))
    v0, v1 = band_v(band)
    u0 = u_start * PXM / W
    u1 = (u_start + L) * PXM / W
    wall_quad(m, a, b, z0, z1, uv_rect(u0, v0, u1, v1), col, off=off)


def box(m, ring2, z0, z1, uvband, col, roof_top=True):
    r = np.asarray(ring2, np.float64)
    if area2(r) < 0:
        r = r[::-1]
    u = 0.0
    for i in range(len(r)):
        a, b = r[i], r[(i + 1) % len(r)]
        strip_quad(m, a, b, z0, z1, uvband, col, u_start=u)
        u += float(np.hypot(*(b - a)))
    if roof_top:
        roof_cap(m, r, z1, col)


def roof_cap(m, r, z, col):
    tris = ear_clip(r)
    P = np.c_[r, np.full(len(r), z)]
    uv = r / ROOF_TILE_M
    m.add(P, tris, uv, col, MAT_ROOF)


def rect_box(rc, z0, z1):
    """Prism corners (rect 4 x 2)."""
    return np.asarray(rc, np.float64), z0, z1


# ---------------------------------------------------------------- data in
def load_candidates(x0, y0, size, log=print):
    import vilnius_classifier as vc
    import vilnius_look_rules as lr
    import vilnius_paths as vp
    import vilnius_skyline as vs
    meta = {}
    mp = os.path.join(vp.PASTATAI_DIR, "metadata.json")
    if os.path.isfile(mp):
        with open(mp, encoding="utf-8") as f:
            meta = json.load(f)
    want = []
    for bid, m in meta.items():
        x, y = vc.latlon_to_local_m(float(m["lat"]), float(m["lon"]))
        if x0 <= x < x0 + size and y0 <= y < y0 + size:
            want.append(bid)
    meshes = vs.load_meshes(os.path.join(vp.PASTATAI_DIR, "meshes"), want)
    out = []
    for bid in sorted(meshes):
        V, T = meshes[bid]
        m = meta.get(bid, {})
        met = lr.metrics(V, T)
        lat, lon = float(m.get("lat", 0)), float(m.get("lon", 0))
        ring = lr.base_ring(V, T)
        rect = lr.rect_ring(V[:, :2])
        out.append(dict(bid=bid, V=V, T=T, met=met, lat=lat, lon=lon, year=m.get("statybos_metai"),
                        district=vc.classify_district(lat, lon), ring=ring, rect=rect))
    log(f"[soviet] {len(out)} Pastatai buildings in the slice")
    return out


def classify(b, colour=None):
    """(series or None, why): the generic Soviet-block test, then the series by storeys, depth, year."""
    met = b["met"]
    H = float(met["H"])
    rc = b["rect"]
    e = np.hypot(*np.diff(np.vstack([rc, rc[:1]]), axis=0).T)
    depth, length = float(min(e[0], e[1])), float(max(e[0], e[1]))
    b["depth"], b["length"] = depth, length
    if b["district"] == "senamiestis":
        return None, "old town"
    if met.get("pitched"):
        return None, "pitched roof"
    if H < MIN_WALL_M:
        return None, "under 5 storeys"
    if float(met["A"]) < MIN_ROOF_M2:
        return None, "small"
    if float(met["R"]) < MIN_RECT:
        return None, "not rectangular"
    if colour is not None:
        r, g, bl = colour
        lum = 0.2126 * r + 0.7152 * g + 0.0722 * bl
        if lum < GLASS_MAX_LUM and bl > r:
            return None, "glass facade"
    tower = H >= TOWER_MIN_H and length <= TOWER_MAX_SIDE_M
    if not tower and not (SLAB_DEPTH_M[0] <= depth <= SLAB_DEPTH_M[1]):
        return None, "not slab-shaped"
    if tower:
        return "s4", "tower"
    floors = round((H - 1.5) / FLOOR_M)
    y = b.get("year")
    if y and y <= 1967 and floors <= 5 and depth <= 13.0:
        return "s1", "year+storeys"
    if y and y <= 1977 and depth <= 13.0:
        return "s2", "year+depth"
    if not y and depth <= 12.5 and floors <= 5:
        return "s1", "geometry"
    if not y and depth <= 12.5:
        return "s2", "geometry"
    return "s3", "depth/year"


# ---------------------------------------------------------------- chunk data (colours, seat, hiding)
def _read_dae(path):
    tree = ET.parse(path)
    out = []
    for mesh in tree.getroot().iter(Q + "mesh"):
        srcs = {s.get("id"): np.array(s.find(Q + "float_array").text.split(), np.float64) for s in mesh.findall(Q + "source")}
        vin = mesh.find(Q + "vertices").find(Q + "input").get("source")[1:]
        P = srcs[vin].reshape(-1, 3)
        for tri in mesh.findall(Q + "triangles"):
            ins = tri.findall(Q + "input")
            st = max(int(i.get("offset")) for i in ins) + 1
            off = {i.get("semantic"): (int(i.get("offset")), i.get("source")[1:]) for i in ins}
            idx = np.array(tri.find(Q + "p").text.split(), np.int64).reshape(-1, 3, st)
            uv = None
            if "TEXCOORD" in off:
                o, sid = off["TEXCOORD"]
                uv = srcs[sid].reshape(-1, 2)[idx[:, :, o]]
            out.append(dict(mat=tri.get("material"), pts=P[idx[:, :, off["VERTEX"][0]]], uv=uv))
    return tree, out


def chunk_files(lod2_dir, lo, hi):
    """Chunk shapes whose 500 m / 250 m square meets the box lo..hi (manifest)."""
    with open(os.path.join(lod2_dir, "chunks_manifest.json"), encoding="utf-8") as f:
        man = json.load(f)
    out = []
    for c in man.get("chunks", []):
        ox, oy = c["origin_m"]
        s = float(c.get("chunk_size_m", 500))
        if ox <= hi[0] and ox + s >= lo[0] and oy <= hi[1] and oy + s >= lo[1]:
            out.append(c["file"])
    return out


def _atlas(lod2_dir, mat, cache):
    name = mat.replace("-material", "")
    if name not in cache:
        p = os.path.join(lod2_dir, "textures", "baked", name + ".color.png")
        if os.path.isfile(p):
            from PIL import Image
            cache[name] = np.asarray(Image.open(p).convert("RGB"), np.float64) / 255.0
        else:
            cache[name] = None
    return cache[name]


def building_tris(chunks, ring, z_lo, z_hi, pad=0.35):
    """[(chunk index, block index, mask)] of chunk triangles with every corner inside ring (+pad) and in z_lo..z_hi."""
    big = inset_ring(ring, -pad)
    lo, hi = big.min(0), big.max(0)
    hits = []
    for ci, (_tree, blocks) in enumerate(chunks):
        for bi, blk in enumerate(blocks):
            pts = blk["pts"]
            near = ((pts[..., :2] >= lo) & (pts[..., :2] <= hi)).all((1, 2)) & (pts[..., 2] >= z_lo).all(1) \
                & (pts[..., 2] <= z_hi).all(1)
            if not near.any():
                continue
            ids = np.where(near)[0]
            keep = np.zeros(len(pts), bool)
            for t in ids:
                if all(point_in_poly(p[:2], big) for p in pts[t]):
                    keep[t] = True
            if keep.any():
                hits.append((ci, bi, keep))
    return hits


def sample_colours(chunks, hits, lod2_dir, cache):
    """(wall rgb, roof rgb, chunk z top, chunk z bottom) from the building's baked triangles."""
    import vilnius_look_rules as lr
    walls, roofs, zs = [], [], []
    rng = np.random.default_rng(7)
    for ci, bi, keep in hits:
        blk = chunks[ci][1][bi]
        pts, uv = blk["pts"][keep], (blk["uv"][keep] if blk["uv"] is not None else None)
        zs.append(pts[..., 2].ravel())
        at = _atlas(lod2_dir, blk["mat"] or "", cache) if blk["mat"] and "baked" in blk["mat"] else None
        if at is None or uv is None:
            continue
        n = np.cross(pts[:, 1] - pts[:, 0], pts[:, 2] - pts[:, 0])
        nl = np.linalg.norm(n, axis=1) + 1e-12
        nz = n[:, 2] / nl
        h, w = at.shape[:2]
        for k in range(len(pts)):
            for _ in range(6):
                a, bb = rng.random(2)
                if a + bb > 1:
                    a, bb = 1 - a, 1 - bb
                t = uv[k, 0] + a * (uv[k, 1] - uv[k, 0]) + bb * (uv[k, 2] - uv[k, 0])
                x = int(np.clip(t[0] % 1.0 * w, 0, w - 1))
                y = int(np.clip((1 - t[1] % 1.0) * h, 0, h - 1))
                c = at[y, x]
                (walls if abs(nz[k]) < 0.3 else roofs if nz[k] > 0.9 else []).append(c)
    hexw = lr.median_colour(np.asarray(walls)) if len(walls) >= 12 else None
    hexr = lr.median_colour(np.asarray(roofs)) if len(roofs) >= 12 else None
    z = np.concatenate(zs) if zs else np.zeros(0)

    def rgb(hx):
        return None if hx is None else tuple(int(hx[i:i + 2], 16) / 255.0 for i in (1, 3, 5))
    return rgb(hexw), rgb(hexr), (float(z.max()) if len(z) else None), (float(z.min()) if len(z) else None), len(walls)


def hide_tris(chunks, hits_all):
    """Takes the hit triangles out of the chunk trees in memory; returns the number cut per chunk index."""
    cut = {}
    merged = {}
    for ci, bi, keep in hits_all:       # (several buildings can share a block: one mask per block)
        m = merged.setdefault((ci, bi), np.zeros(len(keep), bool))
        m |= keep
    for (ci, bi), keep in merged.items():
        tree = chunks[ci][0]
        blocks_xml = [t for mesh in tree.getroot().iter(Q + "mesh") for t in mesh.findall(Q + "triangles")]
        tri = blocks_xml[bi]
        ins = tri.findall(Q + "input")
        st = max(int(i.get("offset")) for i in ins) + 1
        pe = tri.find(Q + "p")
        idx = np.array(pe.text.split(), np.int64).reshape(-1, 3, st)
        if len(idx) != len(keep):
            continue
        rest = idx[~keep]
        pe.text = " ".join(map(str, rest.reshape(-1).tolist()))
        tri.set("count", str(len(rest)))
        cut[ci] = cut.get(ci, 0) + int(keep.sum())
    return cut


# ---------------------------------------------------------------- the generator
def _tint(rgb, ref=0.86):
    """Vertex colour that turns the sheet's neutral wall (lum ~ref) into the real colour."""
    return np.clip(np.asarray(rgb, np.float64) / ref, 0, 1)


def renovated_from(rgb, bid):
    """Insulated plaster (warm / saturated or clean bright) vs raw concrete, from the real colour; seed only breaks ties."""
    if rgb is None:
        return h01(bid, "ren") < 0.30, "seed"
    hh, s, v = colorsys.rgb_to_hsv(*rgb)
    if s >= 0.13 or (s >= 0.07 and v >= 0.78):
        return True, "colour"
    if s <= 0.06:
        return False, "colour"
    return h01(bid, "ren") < 0.30, "colour+seed"


def build(b, series, wall_rgb, roof_rgb, ground, z_shift, report):
    """(lod0 Mesh, lod1 Mesh, lod2 Mesh, collision (P, T), info) for one building."""
    S = SERIES[series]
    bid = b["bid"]
    V = b["V"]
    zb = float(V[:, 2].min()) + z_shift
    top = float(V[:, 2].max()) + z_shift
    ring = b["ring"] if b["ring"] is not None and len(b["ring"]) >= 4 else b["rect"]
    ring = simplify_ring(ring)
    rect = np.asarray(b["rect"], np.float64)
    if area2(rect) < 0:
        rect = rect[::-1]
    ren, ren_why = renovated_from(wall_rgb, bid)
    wall_rgb = wall_rgb or ((0.80, 0.80, 0.78) if not ren else (0.86, 0.82, 0.74))
    roof_rgb = roof_rgb or (0.42, 0.44, 0.42)
    tint = _tint(wall_rgb)
    tint_glass = 0.5 * tint + 0.5
    roof_tint = np.clip(np.asarray(roof_rgb) / 0.42, 0, 1)
    tower = series == "s4"
    socle = S["socle"]
    attic = TOWER_ATTIC_M if tower else 0.0
    body = top - zb - socle - PARAPET_M - attic
    n = max(1, int(round(body / FLOOR_M)))
    fh = body / n
    z_res0 = zb + socle
    z_res1 = z_res0 + n * fh
    z_roof = top - PARAPET_M
    # ground at the corners (DTM), the base where none
    gz = []
    for p in ring:
        g = ground(float(p[0]), float(p[1])) if ground else float("nan")
        gz.append(g if np.isfinite(g) and g > -1000 else zb)
    gz = np.asarray(gz)
    z_skirt = min(zb, float(gz.min())) - SKIRT_M
    # edge roles: the long axis from the minimum rectangle, front = entrance side (seeded per building)
    e0 = rect[1] - rect[0]
    e1 = rect[2] - rect[1]
    u = e0 / np.hypot(*e0) if np.hypot(*e0) >= np.hypot(*e1) else e1 / np.hypot(*e1)
    nf = np.array([u[1], -u[0]])
    side = (ring - ring.mean(0)) @ nf
    g_pos = float(np.mean(gz[side > 0])) if (side > 0).any() else zb
    g_neg = float(np.mean(gz[side < 0])) if (side < 0).any() else zb
    if abs(g_pos - g_neg) > 0.3:
        if g_neg < g_pos:
            nf = -nf
    elif h01(bid, "front") < 0.5:
        nf = -nf
    proj = ring @ u
    umin, umax = float(proj.min()), float(proj.max())
    L = umax - umin
    nsec = 1 if tower else max(1, int(round(L / S["section"])))
    sec_c = [umin + L * (k + 0.5) / nsec for k in range(nsec)]
    m0, m1, m2 = Mesh(), Mesh(), Mesh()
    win_band = "ren_win" if ren else "unren_win"
    plain_band = "ren_plain" if ren else "unren_plain"
    entrances = []
    door_z = {}
    plates = []
    stats = dict(open_loggias=0, glazed_loggias=0, balconies=0)
    cells = []      # (edge, a, b, role, nb)
    for i in range(len(ring)):
        a, bb = ring[i], ring[(i + 1) % len(ring)]
        d = bb - a
        l = float(np.hypot(*d))
        nrm = np.array([d[1], -d[0]]) / max(l, 1e-9)
        dot = float(nrm @ nf)
        role = "front" if dot > 0.7 and l >= 4.5 else "back" if dot < -0.7 and l >= 4.5 else "side"
        cells.append((i, a, bb, role, l))
    # stair bays: on front edges, the bay nearest each section centre
    stair = set()
    for c in sec_c:
        best = None
        for i, a, bb, role, l in cells:
            if role != "front" or l < 2.4:
                continue
            nb = max(1, int(round(l / BAY_M)))
            for k in range(nb):
                p = a + (bb - a) * (k + 0.5) / nb
                dd = abs(float(p @ u) - c)
                if best is None or dd < best[0]:
                    best = (dd, i, k, p)
        if best:
            stair.add((best[1], best[2]))
            entrances.append((best[3], (best[1], best[2])))
    rng_key = bid
    u_run = 0.0
    for i, a, bb, role, l in cells:
        d = (bb - a) / max(l, 1e-9)
        # skirt + socle (all LODs share the band)
        for mm in (m0, m1):
            v0, v1 = band_v("skirt")
            v_top = v1
            v_3m = v0
            # top 3 m of the skirt band from the socle top down; anything deeper on the band's last rows
            zt = z_res0
            zm = max(z_skirt, zt - 3.0)
            uu0, uu1 = u_run * PXM / W, (u_run + l) * PXM / W
            wall_quad(mm, a, bb, zm, zt, uv_rect(uu0, v_3m, uu1, v_top), tint * 0.9 + 0.1)
            if zm > z_skirt + 0.01:
                wall_quad(mm, a, bb, z_skirt, zm, uv_rect(uu0, v_3m, uu1, v_3m + 4 / W), tint * 0.9 + 0.1)
        # attic + parapet band (towers: 3 m attic; slabs: the parapet only)
        for mm in (m0, m1):
            strip_quad(mm, a, bb, z_res1, top, "attic", tint, u_start=u_run)
        # LOD1: one quad per storey with the window strip (or plain on short / side walls)
        band1 = win_band if l >= 2.4 else plain_band
        for f in range(n):
            strip_quad(m1, a, bb, z_res0 + f * fh, z_res0 + (f + 1) * fh, band1, tint, u_start=u_run)
        # LOD0: cells
        if l < 2.4:
            for f in range(n):
                strip_quad(m0, a, bb, z_res0 + f * fh, z_res0 + (f + 1) * fh, plain_band, tint, u_start=u_run)
            u_run += l
            continue
        nb = max(1, int(round(l / BAY_M)))
        for k in range(nb):
            pa, pb = a + d * l * k / nb, a + d * l * (k + 1) / nb
            is_stair = (i, k) in stair
            loggia_col = False
            if role == "back" and S["loggia"] and not tower:
                pat = S["loggia"]
                loggia_col = (k % pat) != (pat // 2) if pat == 3 else (k % 2 == 0)
            if tower and role != "front":
                loggia_col = (k == 0 or k == nb - 1) and nb >= 3      # corner loggia stacks
            for f in range(n):
                z0, z1 = z_res0 + f * fh, z_res0 + (f + 1) * fh
                if is_stair:
                    if f == 0:
                        pm = 0.5 * (pa + pb)
                        gd = ground(float(pm[0]), float(pm[1])) if ground else float("nan")
                        zd = min(max(zb, gd if np.isfinite(gd) and gd > -1000 else zb), z1 - 2.4)
                        door_z[(i, k)] = zd
                        if zd > zb + 0.05:
                            wall_quad(m0, pa, pb, zb, zd, uv_rect(*tile_uv("blank_r" if ren else "blank_u")), tint,
                                      off=STAIR_OFF)
                        wall_quad(m0, pa, pb, zd, z1, uv_rect(*_door_uv(ren, z1 - zd)), tint, off=STAIR_OFF)
                        nn = np.array([d[1], -d[0]])
                        su = uv_rect(*tile_uv("blank_r" if ren else "blank_u"))
                        wall_quad(m0, pa, pa + nn * STAIR_OFF, zb, z_res1, su, tint * 0.9)
                        wall_quad(m0, pb + nn * STAIR_OFF, pb, zb, z_res1, su, tint * 0.9)
                        plates.append((0.5 * (pa + pb) - d * 0.9 + nn * (STAIR_OFF + 0.02), zd + 2.55, d))
                    else:
                        t = tile_uv("stair_r" if ren else "stair_u")
                        wall_quad(m0, pa, pb, z0 - 0.5 * fh, z1 - 0.5 * fh if f < n - 1 else z1, uv_rect(*t), tint,
                                  off=STAIR_OFF)
                    continue
                if tower and f == 0:
                    pass
                if loggia_col and (f >= 1 or tower):
                    state = _loggia_state(bid, i, k, f, ren)
                    t = tile_uv(state)
                    if state in ("log_open", "log_clutter", "log_ren_open") and f <= OPEN_LOGGIA_MAX_STOREY:
                        _open_loggia(m0, pa, pb, z0, z1, t, tint, ren)
                        stats["open_loggias"] += 1
                    else:
                        wall_quad(m0, pa, pb, z0, z1, uv_rect(*t), tint_glass)
                        stats["glazed_loggias"] += 1
                    if f >= 1 and h01(bid, i, k, f, "dish") < 0.10 and m0.ntris() < TRI_BUDGET["s4" if tower else "slab"] - 40:
                        pm = 0.5 * (pa + pb)
                        nn = np.array([d[1], -d[0]])
                        _dish(m0, np.array([*(pm + nn * 0.2), z0 + 1.15]), nn, d)
                    continue
                if f == 0 and not tower and role == "front":
                    name = "gwin_%d" % int(h01(bid, i, k, "g") * 3)
                else:
                    name = ("tower_win" if tower else ("win_r%d" if ren else "win_u%d") % int(h01(bid, i, k, f, "w") * 10))
                wall_quad(m0, pa, pb, z0, z1, uv_rect(*tile_uv(name)), tint)
                if f >= 1 and role != "side" and h01(bid, i, k, f, "ac") < 0.035 and m0.ntris() < TRI_BUDGET["s4" if tower else "slab"] - 40:
                    pm = 0.5 * (pa + pb)
                    nn = np.array([d[1], -d[0]])
                    ac = [pm - d * 0.35, pm + d * 0.35, pm + d * 0.35 + nn * 0.4, pm - d * 0.35 + nn * 0.4]
                    box(m0, ac, z0 + 0.25, z0 + 0.7, "trim", (0.95, 0.95, 0.93), roof_top=True)
                if S["balcony"] and role in ("front", "back") and f >= 1 and k % 2 == 1:
                    _balcony(m0, pa, pb, z0, tint)
                    stats["balconies"] += 1
        if role == "back" and l >= 6.0 and S["loggia"] and not tower:
            for f in range(1, n):
                if m0.ntris() < TRI_BUDGET["slab"] - 260:
                    _nosing(m0, a, bb, z_res0 + f * fh, tint * 0.95)
        u_run += l
    # tower ground storey: socle 3 m drawn as ground-storey cells instead of skirt band? (kept: skirt band + door)
    # entrances: canopies + steps, door checks
    warnings = []
    for p, key in entrances:
        g = ground(float(p[0]), float(p[1])) if ground else float("nan")
        g = g if np.isfinite(g) and g > -1000 else zb
        zs = door_z.get(key, zb)
        if g > zs + DOOR_TOL_M:
            warnings.append(f"buried door: ground {g - zs:+.2f} m over the sill")
        drop = zs - g
        nd = _nearest_edge_normal(ring, p)
        c = p + nd * (CANOPY_D / 2.0 + STAIR_OFF)
        tdir = np.array([-nd[1], nd[0]])
        cr = [c - tdir * CANOPY_W / 2 - nd * CANOPY_D / 2, c + tdir * CANOPY_W / 2 - nd * CANOPY_D / 2,
              c + tdir * CANOPY_W / 2 + nd * CANOPY_D / 2, c - tdir * CANOPY_W / 2 + nd * CANOPY_D / 2]
        box(m0, cr, zs + CANOPY_Z, zs + CANOPY_Z + CANOPY_T, "trim", tint, roof_top=True)
        if drop > 0.12:
            sc = p + nd * (0.6 + STAIR_OFF)
            sr = [sc - tdir * 0.9 - nd * 0.6, sc + tdir * 0.9 - nd * 0.6, sc + tdir * 0.9 + nd * 0.6,
                  sc - tdir * 0.9 + nd * 0.6]
            box(m0, sr, g - 0.3, zs, "trim", tint, roof_top=True)
            if drop > STEPS_MAX_M:
                warnings.append(f"high entrance: {drop:.2f} m of steps")
    for pc, zp, dd in plates:                      # house-number plate over each entrance
        nn = np.array([dd[1], -dd[0]])
        a1, b1 = pc - dd * 0.25, pc + dd * 0.25
        wall_quad(m0, a1, b1, zp, zp + 0.32, uv_rect(*_plate_uv()), (1, 1, 1))
    cen2 = ring.mean(0)                            # two drainpipes down the corners
    for q in sorted({int(h01(bid, "pipe", j) * len(ring)) for j in range(2)}):
        v = ring[q]
        dv = v - cen2
        dv = dv / (np.hypot(*dv) or 1.0)
        pc = v + dv * 0.1
        pr = [pc + np.array(o) for o in ((-0.07, -0.07), (0.07, -0.07), (0.07, 0.07), (-0.07, 0.07))]
        box(m0, pr, z_skirt + 3.2, z_roof, "trim", (0.34, 0.34, 0.33), roof_top=False)
    for j, g in enumerate(gz):
        if g < z_skirt + 0.2:
            warnings.append(f"floating corner {j}: ground {g - z_skirt:+.2f} m under the skirt bottom")
    # roof: cap, parapet inner wall + coping (LOD0), cap only (LOD1)
    inner = inset_ring(ring, 0.25)
    roof_cap(m0, inner, z_roof, roof_tint)
    roof_cap(m1, ring, z_roof, roof_tint)
    v0, v1 = band_v("attic")
    for i in range(len(ring)):
        a, bb = inner[(i + 1) % len(ring)], inner[i]          # facing inward
        wall_quad(m0, a, bb, z_roof, top, uv_rect(0, v0, np.hypot(*(bb - a)) * PXM / W, v0 + 0.5 * PXM / W), tint)
        o0, o1, i0, i1 = ring[i], ring[(i + 1) % len(ring)], inner[i], inner[(i + 1) % len(ring)]
        tv0, tv1 = band_v("attic")
        m0.quad([*o0, top], [*o1, top], [*i1, top], [*i0, top], uv_rect(0, tv1 - 8 / W, 0.01, tv1), tint)
    # roof structures: lift machine rooms per section (from S['lift'] storeys), vent stacks
    if n >= S["lift"] or tower:
        for kk, c in enumerate(sec_c if not tower else [umin + L * 0.35, umin + L * 0.65]):
            w2, d2, hh = (2.2, 1.6, 2.3) if not tower else (2.5, 2.0, 1.8)
            # place on the ring's mid-depth line at u = c
            w_axis = np.array([-u[1], u[0]])
            cen_w = float(np.median(ring @ w_axis))
            cen = u * c + w_axis * cen_w
            if not point_in_poly(cen, inner):
                continue
            rr = [cen - u * w2 - w_axis * d2, cen + u * w2 - w_axis * d2, cen + u * w2 + w_axis * d2,
                  cen - u * w2 + w_axis * d2]
            for mm in (m0, m1):
                box(mm, rr, z_roof, z_roof + hh, "attic", tint)
    # extra roof clutter: each candidate spot is drawn on a 1-in-2 chance (seeded), while the budget allows
    w_axis = np.array([-u[1], u[0]])
    cen_w = float(np.median(ring @ w_axis))
    wspan = float(np.ptp(ring @ w_axis)) * 0.5 - 1.2
    budget0 = TRI_BUDGET["s4" if tower else "slab"]
    ncand = 4 + int(L / 6.0)
    for j in range(ncand):
        if h01(bid, "rc", j) >= 0.5 or m0.ntris() > budget0 - 24:
            continue
        pu = umin + 1.5 + (L - 3.0) * h01(bid, "rcu", j)
        pw = cen_w + wspan * (2 * h01(bid, "rcw", j) - 1) * 0.8
        cen = u * pu + w_axis * pw
        hx, hy, hz = 0.5 + 1.1 * h01(bid, "rx", j), 0.4 + 0.9 * h01(bid, "ry", j), 0.7 + 1.5 * h01(bid, "rz", j)
        rr = [cen + u * sx * hx + w_axis * sy * hy for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        if not all(point_in_poly(p, inner) for p in rr):
            continue
        if h01(bid, "rk", j) < 0.3:              # a TV mast instead of a box
            pr = [cen + np.array(o) for o in ((-0.05, -0.05), (0.05, -0.05), (0.05, 0.05), (-0.05, 0.05))]
            box(m0, pr, z_roof, z_roof + 2.5 + 2.0 * h01(bid, "rh", j), "trim", (0.4, 0.4, 0.4))
            continue
        box(m0, rr, z_roof, z_roof + hz, "attic" if h01(bid, "rb", j) < 0.6 else "trim", tint)
    for kk, c in enumerate(sec_c):
        w_axis = np.array([-u[1], u[0]])
        cen = u * (c + 4.0) + w_axis * float(np.median(ring @ w_axis)) + w_axis * 2.0
        if point_in_poly(cen, inner):
            rr = [cen + np.array(q) for q in ((-0.35, -0.35), (0.35, -0.35), (0.35, 0.35), (-0.35, 0.35))]
            box(m0, rr, z_roof, z_roof + 1.3, "trim", tint)
    # LOD2: the minimum rectangle as a box, plain band, flat top
    u2 = 0.0
    for i in range(4):
        a, bb = rect[i], rect[(i + 1) % 4]
        L2 = float(np.hypot(*(bb - a)))
        strip_quad(m2, a, bb, z_skirt, top, plain_band, tint, u_start=u2)
        u2 += L2
    roof_cap(m2, rect, top, roof_tint)
    # collision: the simplified ring as a prism from the skirt bottom to the parapet top
    cP = np.vstack([np.c_[ring, np.full(len(ring), z_skirt)], np.c_[ring, np.full(len(ring), top)]])
    k = len(ring)
    cT = []
    for i in range(k):
        j = (i + 1) % k
        cT += [(i, j, k + j), (i, k + j, k + i)]
    for t in ear_clip(ring):
        cT.append((k + t[0], k + t[1], k + t[2]))
        cT.append((t[2], t[1], t[0]))
    budget = TRI_BUDGET["s4" if tower else "slab"]
    info = dict(bid=bid, series=series, series_name=S["name"], storeys=n, floor_m=round(fh, 3), socle=socle,
                zb=round(zb, 2), top=round(top, 2), skirt_bottom=round(z_skirt, 2), ground_range=round(float(np.ptp(gz)), 2),
                renovated=ren, renovated_by=ren_why, wall_hex=_hex(wall_rgb), roof_hex=_hex(roof_rgb),
                ring_pts=len(ring), sections=nsec, entrances=len(entrances), tris=[m0.ntris(), m1.ntris(), m2.ntris()],
                budget=budget, over_budget=m0.ntris() > budget, warnings=warnings, **stats)
    return m0, m1, m2, (cP, np.asarray(cT, np.int64)), info


def _nosing(m, a, b, z, col):
    """A slab edge standing 0.1 m proud of the wall over edge a->b at height z (front, top and underside)."""
    d = b - a
    L = float(np.hypot(*d)) or 1.0
    n = np.array([d[1], -d[0]]) / L
    a2, b2 = a + n * 0.1, b + n * 0.1
    v0, v1 = band_v("trim")
    uv = uv_rect(0.0, v0, min(L * PXM / W, 0.9), v0 + 0.2 * PXM / W)
    m.quad([*a2, z - 0.1], [*b2, z - 0.1], [*b2, z + 0.1], [*a2, z + 0.1], uv, col)
    m.quad([*a2, z + 0.1], [*b2, z + 0.1], [*b, z + 0.1], [*a, z + 0.1], uv, col)
    m.quad([*b2, z - 0.1], [*a2, z - 0.1], [*a, z - 0.1], [*b, z - 0.1], uv, col)


def _dish(m, c, n2, da):
    """A satellite dish at xyz c, facing outward (n2) and 25 degrees up: a six-sided disc on a short arm."""
    up = np.array([0.0, 0.0, 1.0])
    nrm = np.array([n2[0] * math.cos(0.43), n2[1] * math.cos(0.43), math.sin(0.43)])
    e1 = np.array([da[0], da[1], 0.0])
    e2 = np.cross(nrm, e1)
    pts = [c]
    for i in range(6):
        ang = i * math.pi / 3
        pts.append(c + 0.42 * (math.cos(ang) * e1 + math.sin(ang) * e2))
    u0, v0, u1, v1 = tile_uv("dish")
    ctr = ((u0 + u1) / 2, (v0 + v1) / 2)
    tris = [(0, 1 + i, 1 + (i + 1) % 6) for i in range(6)]
    m.add(np.array(pts), tris, [ctr] * 7, (1.0, 1.0, 1.0), MAT_FACADE)
    m.add([c - nrm * 0.0, c - nrm * 0.25 - up * 0.1, c - nrm * 0.25 + up * 0.05],
          [(0, 1, 2)], [ctr] * 3, (0.5, 0.5, 0.5), MAT_FACADE)


def _plate_uv():
    u0, v0, u1, v1 = tile_uv("addr_plate")
    # the plate is drawn in the middle band of its tile (rows 110..250 of 358, columns 40..370 of 409)
    tw, th = u1 - u0, v1 - v0
    return (u0 + tw * 40 / 409, v1 - th * 250 / 358, u0 + tw * 370 / 409, v1 - th * 110 / 358)


def _hex(c):
    return "#%02x%02x%02x" % tuple(int(round(255 * x)) for x in c)


def _door_uv(ren, h):
    """Door tile stretched over the socle + ground storey."""
    return tile_uv("door_r" if ren else "door_u")


def _loggia_state(bid, i, k, f, ren):
    if ren:
        return "log_ren" if h01(bid, "renlog") < 0.7 else "log_ren_open"
    x = h01(bid, i, k, f, "log")
    acc = 0.0
    for name, w in LOGGIA_STATES_U:
        acc += w
        if x < acc:
            return name
    return LOGGIA_STATES_U[-1][0]


def _open_loggia(m, pa, pb, z0, z1, t, tint, ren):
    """A recessed loggia: back wall (window + door), sides, ceiling, floor, and the front parapet."""
    d = pb - pa
    L = np.hypot(*d)
    nrm = np.array([d[1], -d[0]]) / L
    ia, ib = pa - nrm * LOGGIA_D, pb - nrm * LOGGIA_D
    side = 0.12
    da = d / L
    ia2, ib2 = ia + da * side, ib - da * side
    pa2, pb2 = pa + da * side, pb - da * side
    back = tile_uv("logback_r" if ren else "logback_u")
    wall_quad(m, ia2, ib2, z0, z1, uv_rect(*back), tint)
    v0, v1 = band_v("trim")
    pv = uv_rect(0.0, v0, 0.02, v0 + 0.3 * PXM / W)
    wall_quad(m, ib2, pb2, z0, z1, pv, tint * 0.8)      # right side (faces left, inward)
    wall_quad(m, pa2, ia2, z0, z1, pv, tint * 0.8)
    m.quad([*pa2, z1 - 0.01], [*ia2, z1 - 0.01], [*ib2, z1 - 0.01], [*pb2, z1 - 0.01], pv, tint * 0.7)   # ceiling
    m.quad([*pa2, z0 + 0.01], [*pb2, z0 + 0.01], [*ib2, z0 + 0.01], [*ia2, z0 + 0.01], pv, tint * 0.85)  # floor
    # the front: parapet part of the tile (0 .. 1.05 m) + the slab edge band on top
    u0, vv0, u1, vv1 = t
    vp = vv0 + (vv1 - vv0) * (1.05 / FLOOR_M)
    wall_quad(m, pa, pb, z0, z0 + 1.05, uv_rect(u0, vv0, u1, vp), tint)
    wall_quad(m, pb2, pa2, z0, z0 + 1.05, pv, tint * 0.9)                          # parapet back face


def _balcony(m, pa, pb, z0, tint):
    d = pb - pa
    L = np.hypot(*d)
    da = d / L
    nrm = np.array([d[1], -d[0]]) / L
    c = 0.5 * (pa + pb)
    w = min(BALC_W, L - 0.2) / 2
    a, b = c - da * w, c + da * w
    a2, b2 = a + nrm * BALC_D, b + nrm * BALC_D
    box(m, [a, b, b2, a2], z0 - 0.15, z0, "trim", tint, roof_top=True)
    t = tile_uv("balc_rail")
    u0, v0, u1, v1 = t
    vr = v0 + (v1 - v0) * (1.05 / FLOOR_M)
    wall_quad(m, a2, b2, z0, z0 + 1.0, uv_rect(u0, v0, u1, vr), (1, 1, 1), off=0.0)
    wall_quad(m, b2, a2, z0, z0 + 1.0, uv_rect(u0, v0, u1, vr), (1, 1, 1), off=0.02)


def _nearest_edge_normal(ring, p):
    best = None
    for i in range(len(ring)):
        a, b = ring[i], ring[(i + 1) % len(ring)]
        d = b - a
        L = np.hypot(*d) or 1
        t = np.clip(np.dot(p - a, d) / L ** 2, 0, 1)
        q = a + d * t
        dd = np.hypot(*(p - q))
        if best is None or dd < best[0]:
            best = (dd, np.array([d[1], -d[0]]) / L)
    return best[1]


# ---------------------------------------------------------------- output
def encode(m0, m1, m2):
    import cdae
    a0, a1, a2 = m0.arrays(), m1.arrays(), m2.arrays()
    lods = [(LOD_PX[0], a1), (LOD_PX[1], a2)]
    return cdae.encode(a0["positions"], a0["tris"], uvs=a0["uvs"], colors=a0["colors"], material=MATS,
                       tri_materials=a0["tri_materials"], object_name="soviet", lods=lods, packed=False)


def encode_collision(parts):
    import cdae
    P = np.vstack([p for p, _ in parts])
    T, base = [], 0
    for p, t in parts:
        T.append(t + base)
        base += len(p)
    return cdae.encode(P, np.vstack(T), material=MATS, tri_materials=np.zeros(sum(len(t) for t in T), np.int64),
                       collision_only=True, packed=False)


def material_entries(base_vfs):
    tex = base_vfs + "/" + SUBDIR
    return {
        MAT_FACADE: {"name": MAT_FACADE, "mapTo": MAT_FACADE, "class": "Material", "persistentId": "vilnius-" + MAT_FACADE,
                     "version": 1.5, "Stages": [{"baseColorMap": tex + "/soviet_trim.color.dds",
                                                 "normalMap": tex + "/soviet_trim.normal.dds",
                                                 "roughnessFactor": 0.88, "metallicFactor": 0.0, "vertColor": True,
                                                 "useAnisotropic": True}, {}, {}, {}]},
        MAT_ROOF: {"name": MAT_ROOF, "mapTo": MAT_ROOF, "class": "Material", "persistentId": "vilnius-" + MAT_ROOF,
                   "version": 1.5, "Stages": [{"baseColorMap": tex + "/soviet_roof.color.dds", "roughnessFactor": 0.93,
                                               "metallicFactor": 0.0, "vertColor": True, "useAnisotropic": True},
                                              {}, {}, {}]},
    }


def write_obj(path, m, tex_rel="soviet_trim.color.png"):
    """Preview OBJ (+ .mtl) of one mesh, for renders."""
    a = m.arrays()
    with open(path, "w") as f:
        f.write(f"mtllib {os.path.basename(os.path.splitext(path)[0])}.mtl\n")
        for p, c in zip(a["positions"], a["colors"]):
            f.write(f"v {p[0]:.3f} {p[1]:.3f} {p[2]:.3f} {c[0] / 255:.3f} {c[1] / 255:.3f} {c[2] / 255:.3f}\n")
        for t in a["uvs"]:
            f.write(f"vt {t[0]:.5f} {t[1]:.5f}\n")
        cur = None
        for t, mi in zip(a["tris"], a["tri_materials"]):
            if mi != cur:
                f.write(f"usemtl {MATS[mi]}\n")
                cur = mi
            f.write("f " + " ".join(f"{i + 1}/{i + 1}" for i in t) + "\n")
    with open(os.path.splitext(path)[0] + ".mtl", "w") as f:
        f.write(f"newmtl {MAT_FACADE}\nKd 1 1 1\nmap_Kd {tex_rel}\n")
        f.write(f"newmtl {MAT_ROOF}\nKd 1 1 1\nmap_Kd soviet_roof.color.png\n")


def run(a, log=print):
    import vilnius_paths as vp
    from PIL import Image
    try:
        import vilnius_landmark_models as vlm
        ground = vlm.ground_fn()
    except Exception as ex:  # noqa: BLE001
        log(f"[soviet] no DTM ({ex!r}): ground = building base")
        ground = None
    lod2 = a.lod2_dir or vp.LOD2_OUT
    out = a.out or os.path.join(lod2, SUBDIR)
    os.makedirs(out, exist_ok=True)
    blds = load_candidates(a.x0, a.y0, a.size, log)
    lo = np.array([a.x0, a.y0]) - 50
    hi = lo + a.size + 100
    files = chunk_files(lod2, lo, hi)
    chunks = [_read_dae(os.path.join(lod2, f)) for f in files]
    log(f"[soviet] chunks: {files}")
    cache = {}
    results, shapes, colls, hits_all, skipped = [], [], [], [], {}
    for b in blds:
        ring0 = b["ring"] if b["ring"] is not None else b["rect"]
        ring0 = np.asarray(ring0, np.float64)
        if area2(ring0) < 0:
            ring0 = ring0[::-1]
        V = b["V"]
        hits = building_tris(chunks, ring0, float(V[:, 2].min()) - 40, float(V[:, 2].max()) + 40)
        wall, roof, ztop, zbot, nsamp = sample_colours(chunks, hits, lod2, cache)
        series, why = classify(b, wall)
        if series is None:
            skipped[why] = skipped.get(why, 0) + 1
            continue
        z_shift = (ztop - float(V[:, 2].max())) if ztop is not None else 0.0
        m0, m1, m2, col, info = build(b, series, wall, roof, ground, z_shift, None)
        info.update(why=why, year=b["year"], colour_samples=nsamp, chunk_tris_hidden=int(sum(k.sum() for _, _, k in hits)),
                    depth=round(b["depth"], 1), length=round(b["length"], 1))
        results.append(info)
        shapes.append((b["bid"], m0, m1, m2))
        colls.append(col)
        hits_all.extend(hits)
    log(f"[soviet] {len(results)} Soviet blocks, skipped: {skipped}")
    # textures
    alb, nrm = paint_sheet()
    roof = paint_roof()
    Image.fromarray(alb).save(os.path.join(out, "soviet_trim.color.png"))
    Image.fromarray(nrm).save(os.path.join(out, "soviet_trim.normal.png"))
    Image.fromarray(roof).save(os.path.join(out, "soviet_roof.color.png"))
    try:
        import imagery
        imagery.write_dds(os.path.join(out, "soviet_trim.color.dds"), alb, srgb=True)
        imagery.write_dds(os.path.join(out, "soviet_trim.normal.dds"), nrm)
        imagery.write_dds(os.path.join(out, "soviet_roof.color.dds"), roof, srgb=True)
    except Exception as ex:  # noqa: BLE001
        log(f"[soviet] DDS not written ({ex!r})")
    entries = []
    for (bid, m0, m1, m2), info in zip(shapes, results):
        data = encode(m0, m1, m2)
        fn = f"{ID_PREFIX}{bid}.cdae"
        with open(os.path.join(out, fn + ".tmp"), "wb") as f:
            f.write(data)
        os.replace(os.path.join(out, fn + ".tmp"), os.path.join(out, fn))
        if a.obj:
            write_obj(os.path.join(out, f"{ID_PREFIX}{bid}.obj"), m0)
            write_obj(os.path.join(out, f"{ID_PREFIX}{bid}_lod1.obj"), m1)
            write_obj(os.path.join(out, f"{ID_PREFIX}{bid}_lod2.obj"), m2)
        P = m0.arrays()["positions"]
        lo2, hi2 = P[:, :2].min(0) - 5, P[:, :2].max(0) + 5
        entries.append({"id": ID_PREFIX + bid, "file": f"{SUBDIR}/{fn}", "origin_m": [round(float(lo2[0]), 2), round(float(lo2[1]), 2)],
                        "size_m": round(float(max(hi2 - lo2)), 2), "collide": False, "version": VERSION})
        info["bytes"] = len(data)
    if colls:
        cfn = f"{ID_PREFIX}collision_{int(a.x0)}_{int(a.y0)}.cdae"
        data = encode_collision(colls)
        with open(os.path.join(out, cfn), "wb") as f:
            f.write(data)
        entries.append({"id": ID_PREFIX + f"collision_{int(a.x0)}_{int(a.y0)}", "file": f"{SUBDIR}/{cfn}",
                        "origin_m": [float(a.x0) - 20, float(a.y0) - 20], "size_m": float(a.size) + 40, "collide": True,
                        "version": VERSION})
    rep = dict(slice=[a.x0, a.y0, a.size], chunks=files, blocks=results, skipped=skipped, entries=entries,
               materials=MATS, lod_px=LOD_PX, sheet=dict(size=W, px_per_m=PXM, bands=BANDS, tiles=len(TILES)))
    with open(os.path.join(out, "soviet_report.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=1)
    if a.install:
        install(a, lod2, out, entries, chunks, files, hits_all, log)
    return rep


def install(a, lod2, out, entries, chunks, files, hits_all, log=print):
    base_vfs = "/levels/beamng_earth/art/shapes/vilnius_lod2"
    bk = a.backup_dir or os.path.join(os.path.dirname(REPO), "_backup_before_claude_fixes", "round45_soviet")
    os.makedirs(bk, exist_ok=True)
    # 1. materials into main.materials.json (the bake merges into the same file, so they stay)
    mp = os.path.join(lod2, "main.materials.json")
    if not os.path.exists(os.path.join(bk, "main.materials.json")):
        shutil.copy2(mp, os.path.join(bk, "main.materials.json"))
    with open(mp, encoding="utf-8") as f:
        mats = json.load(f)
    mats.update(material_entries(base_vfs))
    with open(mp + ".tmp", "w", encoding="utf-8") as f:
        json.dump(mats, f, indent=2)
    os.replace(mp + ".tmp", mp)
    # 2. manifest entries (the landmark loader)
    man_p = os.path.join(lod2, "landmarks_manifest.json")
    if os.path.isfile(man_p):
        if not os.path.exists(os.path.join(bk, "landmarks_manifest.json")):
            shutil.copy2(man_p, os.path.join(bk, "landmarks_manifest.json"))
        with open(man_p, encoding="utf-8") as f:
            man = json.load(f)
    else:
        man = {"version": 1, "load_radius_m": 1500, "landmarks": []}
    keep = [e for e in man.get("landmarks", []) if not str(e.get("id", "")).startswith(ID_PREFIX)]
    man["landmarks"] = keep + entries
    with open(man_p + ".tmp", "w", encoding="utf-8") as f:
        json.dump(man, f, indent=2)
    os.replace(man_p + ".tmp", man_p)
    # 3. the old photo shells out of the chunks (copies first)
    cut = hide_tris(chunks, hits_all)
    for ci, ncut in cut.items():
        path = os.path.join(lod2, files[ci])
        b = os.path.join(bk, os.path.basename(path))
        if not os.path.exists(b):
            shutil.copy2(path, b)
        ET.register_namespace("", NS)
        chunks[ci][0].write(path + ".tmp", xml_declaration=True, encoding="utf-8")
        os.replace(path + ".tmp", path)
        log(f"[soviet] {files[ci]}: {ncut} photo-shell triangles hidden")
    log(f"[soviet] installed {len(entries)} shapes; backups in {bk}")


def uninstall(a, log=print):
    import vilnius_paths as vp
    lod2 = a.lod2_dir or vp.LOD2_OUT
    bk = a.backup_dir or os.path.join(os.path.dirname(REPO), "_backup_before_claude_fixes", "round45_soviet")
    for fn in os.listdir(bk):
        if fn.endswith(".dae") or fn in ("landmarks_manifest.json", "main.materials.json"):
            shutil.copy2(os.path.join(bk, fn), os.path.join(lod2, fn))
            log(f"[soviet] restored {fn}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--x0", type=float, default=None)
    ap.add_argument("--y0", type=float, default=None)
    ap.add_argument("--size", type=float, default=500.0)
    ap.add_argument("--lod2-dir", default=None)
    ap.add_argument("--out", default=None, help="write here instead of <vilnius_lod2>/soviet (no install)")
    ap.add_argument("--obj", action="store_true", help="also write preview .obj files")
    ap.add_argument("--install", action="store_true")
    ap.add_argument("--uninstall", action="store_true")
    ap.add_argument("--backup-dir", default=None)
    a = ap.parse_args(argv)
    if a.uninstall:
        uninstall(a)
        return 0
    if a.x0 is None or a.y0 is None:
        ap.error("--x0 and --y0 (the slice's south-west corner, grid metres)")
    rep = run(a)
    for r in rep["blocks"]:
        print(f"{r['bid']:12s} {r['series']} {r['storeys']:2d} fl  tris {r['tris']}  ren={r['renovated']} {r['wall_hex']}"
              f"  warn={len(r['warnings'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
