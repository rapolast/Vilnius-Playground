"""Night window mask (emissive map, <mat>_e.png) for one baked Vilnius LoD2 chunk atlas.

Written 2026-12-16 for the night lights of the baked photomesh chunks: bake_vilnius_lod2_textures.py hands over the
chunk's baked wall triangles (atlas UVs plus each corner's place on its facade: metres along the wall and above the
building's ground) and each building's class; this paints lit windows into the atlas's own UV layout, so the map
lines up with the baked photo texture texel for texel. The game's vilniuslod2.lua ramps the materials' emissiveFactor
from 0 by day to full at night.

Classes (from vilnius_classifier's archetype and the building's height; Pastatai_3D has no use type):
  0 office      business_curtain: cool-neutral 4500 K horizontal bay strips, ~35 % of the strips lit
  1 residential soviet panels, other blocks >= 12 m: warm 2700 K flats, ~30 % lit, cool-white stairwell columns
  2 low-rise    Old Town and the rest: warm 3000 K shopfronts on the ground floor, sparse 2700 K windows above
  3 mixed       other blocks >= 12 m (Gedimino pr., Naujamiestis): the low-rise shopfronts, flats as residential above

Every choice is a hash of (building, facade, floor, bay): the same windows light up on every re-bake.

Run (venv python, numpy + Pillow):
    python vilnius_night_mask.py <tris.json> <out.png> <size>
"""
import json
import sys

import numpy as np
from PIL import Image

# Colour temperatures as sRGB (blackbody, normalised to the red channel)
K2700 = (1.00, 0.66, 0.34)
K3000 = (1.00, 0.71, 0.42)
K3500 = (1.00, 0.78, 0.54)
K4500 = (1.00, 0.86, 0.73)
K5000 = (1.00, 0.89, 0.81)

OFFICE, RESIDENTIAL, LOWRISE, MIXED = 0, 1, 2, 3

# Office: floor height, curtain-wall module, modules per lit strip, share of strips lit
OF_FH, OF_BW, OF_GROUP, OF_LIT = 3.7, 1.5, 4, 0.35
# Residential: floor height, window bay, share of flats lit, share of bays that are a stairwell column
RS_FH, RS_BW, RS_LIT, RS_STAIR = 2.8, 3.0, 0.30, 0.10
# Low-rise: shopfront band (m above ground), shop bay, share lit; upper floors start, height, bay, share lit
LR_SHOP_Z0, LR_SHOP_Z1, LR_SHOP_BW, LR_SHOP_LIT = 0.5, 3.0, 4.0, 0.50
LR_UP_Z0, LR_UP_FH, LR_UP_BW, LR_UP_LIT = 3.6, 3.2, 2.8, 0.15
PARAPET_M = 0.9          # no windows this close under the building's top


def _hash(*parts):
    """Deterministic uint32 hash of integer arrays (broadcast), -> float in [0, 1)."""
    h = np.uint32(0x9E3779B9)
    with np.errstate(over="ignore"):
        for k, p in enumerate(parts):
            v = np.asarray(p).astype(np.int64).astype(np.uint32)
            h = h ^ (v * np.uint32(0x85EBCA6B + 0x1000193 * k))
            h = (h ^ (h >> np.uint32(13))) * np.uint32(0xC2B2AE35)
            h = h ^ (h >> np.uint32(16))
    return (h & np.uint32(0xFFFFFF)).astype(np.float64) / float(1 << 24)


def _box(f, lo, hi):
    return (f >= lo) & (f <= hi)


def emission(cls, seed, fac, s, h, top_h):
    """Per-sample emitted sRGB (n x 3) for facade coordinates s (m along the wall), h (m above ground)."""
    n = s.shape[0]
    out = np.zeros((n, 3), dtype=np.float64)
    ok = (h > 0.3) & (h < top_h - PARAPET_M)

    def put(mask, colour, level):
        idx = mask & ok
        if np.any(idx):
            out[idx] = np.asarray(colour)[None, :] * level[idx][:, None]

    # -- offices: horizontal strips of curtain-wall modules
    m = cls == OFFICE
    if np.any(m):
        fl = np.floor(h / OF_FH)
        fy = h / OF_FH - fl
        bay = np.floor(s / OF_BW)
        fx = s / OF_BW - bay
        grp = np.floor(bay / OF_GROUP)
        lit_share = np.where(fl == 0, 0.6, OF_LIT)                      # (lobbies: mostly lit)
        lit = _hash(seed, fac, fl, grp, 1) < lit_share
        pane = _box(fy, 0.12, 0.88) & _box(fx, 0.06, 0.94)
        level = 0.65 + 0.35 * _hash(seed, fac, fl, grp, 2)
        put(m & lit & pane, K4500, level)

    # -- residential blocks: scattered flats and stairwell columns (mixed blocks: flats from the first floor up)
    m = (cls == RESIDENTIAL) | ((cls == MIXED) & (h > LR_UP_Z0))
    if np.any(m):
        fl = np.floor(h / RS_FH)
        fy = h / RS_FH - fl
        bay = np.floor(s / RS_BW)
        fx = s / RS_BW - bay
        stair_side = (_hash(seed, fac, 7) < 0.6) & (cls == RESIDENTIAL)  # (stairwells face the entrance side)
        stair = stair_side & (_hash(seed, fac, bay, 8) < RS_STAIR)
        # stairwell: a narrow window on every landing (half a floor up), lit almost all the way: a vertical strip
        fy2 = (h / RS_FH + 0.5) % 1.0
        st_pane = _box(fx, 0.38, 0.62) & _box(fy2, 0.12, 0.88)
        st_lit = _hash(seed, fac, bay, fl, 9) < 0.85
        put(m & stair & st_pane & st_lit, K5000, 0.70 + 0.2 * _hash(seed, fac, bay, fl, 10))
        # flats
        pane = _box(fx, 0.22, 0.78) & _box(fy, 0.32, 0.82)
        r = _hash(seed, fac, fl, bay, 3)
        lit = r < RS_LIT
        level = 0.55 + 0.45 * _hash(seed, fac, fl, bay, 4)
        cooler = _hash(seed, fac, fl, bay, 5) < 0.18                     # (a few: brighter LED / TV light)
        put(m & ~stair & pane & lit & ~cooler, K2700, level)
        put(m & ~stair & pane & lit & cooler, K3500, level)

    # -- low-rise / Old Town: shopfronts below, a few lit rooms above (mixed blocks: the shopfronts)
    m = (cls == LOWRISE) | (cls == MIXED)
    if np.any(m):
        bay = np.floor(s / LR_SHOP_BW)
        fx = s / LR_SHOP_BW - bay
        shop = _box(h, LR_SHOP_Z0, LR_SHOP_Z1) & _box(fx, 0.08, 0.92)
        lit = _hash(seed, fac, bay, 6) < LR_SHOP_LIT
        level = 0.6 + 0.4 * _hash(seed, fac, bay, 11)
        put(m & shop & lit, K3000, level)
        m = cls == LOWRISE
        hu = h - LR_UP_Z0
        fl = np.floor(hu / LR_UP_FH)
        fy = hu / LR_UP_FH - fl
        bay = np.floor(s / LR_UP_BW)
        fx = s / LR_UP_BW - bay
        pane = (hu > 0) & _box(fx, 0.30, 0.70) & _box(fy, 0.25, 0.80)
        lit = _hash(seed, fac, fl, bay, 12) < LR_UP_LIT
        level = 0.5 + 0.4 * _hash(seed, fac, fl, bay, 13)
        put(m & pane & lit, K2700, level)
    return out


def rasterise(tris, blds, size):
    """Samples (pixel index, class, seed, facade, s, h, top) of every texel centre inside a wall triangle."""
    pix, cls, seed, fac, ss, hh, top = [], [], [], [], [], [], []
    for t in tris:
        b = blds[str(int(t[0]))]
        uv = np.array(t[1:7], dtype=np.float64).reshape(3, 2) * size
        sh = np.array(t[7:13], dtype=np.float64).reshape(3, 2)
        x0, y0 = np.floor(uv.min(axis=0)).astype(int)
        x1, y1 = np.ceil(uv.max(axis=0)).astype(int)
        x0, y0 = max(x0, 0), max(y0, 0)
        x1, y1 = min(x1, size - 1), min(y1, size - 1)
        if x1 < x0 or y1 < y0:
            continue
        xs, ys = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        xs, ys = xs.ravel(), ys.ravel()
        (ax, ay), (bx, by), (cx, cy) = uv
        den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(den) < 1e-12:
            continue
        w0 = ((by - cy) * (xs - cx) + (cx - bx) * (ys - cy)) / den
        w1 = ((cy - ay) * (xs - cx) + (ax - cx) * (ys - cy)) / den
        w2 = 1.0 - w0 - w1
        # (half a texel of slack: the island's edge texels get the light too, no dark seam under bilinear filtering)
        # (w_i * |den| / edge length = texels from the edge opposite corner i)
        ad = abs(den)
        l0 = max(np.hypot(bx - cx, by - cy), 1e-9)
        l1 = max(np.hypot(cx - ax, cy - ay), 1e-9)
        l2 = max(np.hypot(ax - bx, ay - by), 1e-9)
        inside = (w0 * ad / l0 >= -0.6) & (w1 * ad / l1 >= -0.6) & (w2 * ad / l2 >= -0.6)
        if not np.any(inside):
            continue
        w = np.stack([w0[inside], w1[inside], w2[inside]], axis=1)
        w = np.clip(w, 0.0, None)
        w /= w.sum(axis=1, keepdims=True)
        st = w @ sh
        n = st.shape[0]
        pix.append(ys[inside].astype(np.int64) * size + xs[inside].astype(np.int64))
        cls.append(np.full(n, b["c"], dtype=np.int64))
        seed.append(np.full(n, b["seed"], dtype=np.int64))
        fac.append(np.full(n, int(t[13]), dtype=np.int64))
        ss.append(st[:, 0])
        hh.append(st[:, 1])
        top.append(np.full(n, b["top"], dtype=np.float64))
    if not pix:
        return None
    cat = np.concatenate
    return cat(pix), cat(cls), cat(seed), cat(fac), cat(ss), cat(hh), cat(top)


def make_mask(tris_json, out_png, size):
    with open(tris_json, encoding="utf-8") as f:
        data = json.load(f)
    img = np.zeros((size * size, 3), dtype=np.float64)
    smp = rasterise(data["tris"], data["blds"], size)
    n_lit = 0
    if smp is not None:
        pix, cls, seed, fac, s, h, top = smp
        em = emission(cls, seed, fac, s, h, top)
        np.maximum.at(img, pix, em)          # (texels two triangles share: the brighter)
        n_lit = int(np.count_nonzero(img.max(axis=1) > 0))
    # atlas v runs up from the bottom (Blender), image rows down from the top
    arr = (np.clip(img, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8).reshape(size, size, 3)[::-1]
    Image.fromarray(arr, "RGB").save(out_png)
    return n_lit


if __name__ == "__main__":
    lit = make_mask(sys.argv[1], sys.argv[2], int(sys.argv[3]))
    print(f"[night] {sys.argv[2]}: {lit} lit texels", flush=True)
