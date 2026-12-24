#!/usr/bin/env python3
"""Curtain walls with real surface: colour, relief, gloss and metal maps for Europa and Artery.

They were flat colour pictures with one gloss value for glass, frames and stone alike, so the whole wall mirrored the
sky as one pale sheet (Rapolas, 2026-12-23: "that glass looks very bad"). Here every pane is its own piece of coated
glass: a slightly different tint, gloss and tilt, now and then a blind behind it, set back behind raised frames.

The walls are the band tables of vilnius_landmarks.py (metre-true: u covers u_m metres, v the whole height).
    python scripts/vilnius_glass_maps.py          writes textures/landmarks/*.dds and the materials' maps
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (HERE, os.path.join(ROOT, "server")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

GLASS_METAL = 0.8           # coated glass: about 15-20 % of the light mirrored in its own tint, little scattered
GLASS_ROUGH = (0.03, 0.12)  # pane by pane
PANE_TILT = 0.022           # rad, one sigma: what breaks a glass wall's reflection into panes
BLIND_SHARE = 0.10          # panes with a blind down
FRAME_M = 0.07              # the frames stand this far in front of the glass
ALU_LOOK = (0.38, 0.55)     # (roughness, metal) of painted aluminium
STONE_LOOK = (0.78, 0.0)
PANEL_LOOK = (0.45, 0.05)   # painted composite panels
SHOP_TINT, SHOP_METAL = "#59656d", 0.45     # clear glass: the room behind darkens it more than its coating mirrors
MAPS = {"normalMap": ".normal.dds", "roughnessMap": "_r.data.dds", "metallicMap": "_m.data.dds"}


def _hex(c):
    c = c.lstrip("#")
    return np.array([int(c[i:i + 2], 16) for i in (0, 2, 4)], np.float32)


def paint(bands, total_h, floor_m, seed, W=512, H=4096, u_m=12.0, alu="#c4cbd1", accent="#dd7029"):
    """(colour uint8 [H, W, 3], height m, roughness, metal, tilt [H, W, 2]) of a wall; row 0 is its top.
    bands: (z0, z1, kind, colour); a glass band's colour is its glass as mirrored light shows it."""
    rng = np.random.default_rng(seed)
    z = ((H - 1 - np.arange(H) + 0.5) / H * total_h)[:, None]
    x = ((np.arange(W) + 0.5) / W * u_m)[None, :]
    C = np.zeros((H, W, 3), np.float32)
    Z, R, M, T = np.zeros((H, W), np.float32), np.full((H, W), .5, np.float32), np.zeros((H, W), np.float32), np.zeros((H, W, 2), np.float32)

    def put(mask, colour, look, height=None):
        C[mask] = colour if isinstance(colour, np.ndarray) else _hex(colour)
        R[mask], M[mask] = look
        if height is not None:
            Z[mask] = height

    def near(v, at, half):
        return np.abs(v - at) < half

    def panes(where, colour, metal, col, row, f, tall, blinds=BLIND_SHARE):
        """Glass on where: col / row number the panes, f is the height within one of tall metres."""
        n_c, n_r = int(col.max()) + 1, int(row.max()) + 1
        shade = rng.normal(1.0, 0.10, (n_r, n_c)).clip(0.7, 1.25)
        gloss = rng.uniform(*GLASS_ROUGH, (n_r, n_c))
        tilt = rng.normal(0.0, PANE_TILT, (n_r, n_c, 2)).clip(-0.05, 0.05)
        down = np.where(rng.random((n_r, n_c)) < blinds, rng.uniform(0.15, 1.0, (n_r, n_c)), 0.0)
        r, c = np.broadcast_to(row, where.shape)[where], np.broadcast_to(col, where.shape)[where]
        fh = np.broadcast_to(f, where.shape)[where]
        blind = (down[r, c] > 0) & ((tall - fh) < down[r, c] * tall)
        C[where] = _hex(colour) * shade[r, c][:, None]
        C[where] = np.where(blind[:, None], 0.45 * C[where] + 0.55 * np.array([150, 150, 144]) * shade[r, c][:, None], C[where])
        R[where], M[where], Z[where] = gloss[r, c], np.where(blind, metal * 0.45, metal), 0.0
        T[where] = tilt[r, c]

    for z0, z1, kind, col in bands:
        on = (z >= z0) & (z < z1) & (x >= 0)
        f, floor = (z - z0) % floor_m, ((z - z0) // floor_m).clip(0).astype(int)
        if kind == "stone":
            put(on, col, STONE_LOOK, FRAME_M)
            joint = on & (((x % 1.2) < 0.03) | near((z - z0) % 0.6, 0.015, 0.02))
            C[joint] -= 22
            Z[joint] = FRAME_M - 0.012
        elif kind == "fascia":
            put(on, col, PANEL_LOOK, FRAME_M)
            joint = on & ((x % 3.0) < 0.03)
            C[joint] -= 30
            Z[joint] = FRAME_M - 0.015
        elif kind == "parapet":
            put(on, col, ALU_LOOK, FRAME_M)
        elif kind == "shop":
            panes(on, SHOP_TINT, SHOP_METAL, (x // 3.0).astype(int), (z > z0 + 2.9).astype(int), f, 2.9, 0.0)
            put(on & (near((x % 3.0), 0.0, 0.07) | near(x % 3.0, 3.0, 0.07) | near(z, z0 + 2.9, 0.07) | (z < z0 + 0.12)), alu, ALU_LOOK, FRAME_M)
        elif kind == "cladding":                    # light panels, a ribbon of windows per floor, an accent pier per 12 m
            put(on, col, PANEL_LOOK, FRAME_M)
            C[on & (f < 0.03)] -= 25
            win = on & (f > 1.0) & (f < 2.9) & ((x % 12.0) < 10.4)
            panes(win, "#6d7d88", GLASS_METAL, ((x % 12.0) // 1.3).astype(int), floor, f - 1.0, 1.9)
            put(win & (near(f, 1.0, 0.06) | near(f, 2.9, 0.06) | ((x % 1.3) < 0.04) | ((x % 1.3) > 1.26)), alu, ALU_LOOK, FRAME_M * 0.6)
            put(on & ((x % 12.0) >= 10.4), accent, PANEL_LOOK, FRAME_M * 1.5)
        elif kind == "banded":                      # a window band over a dark spandrel with the accent stripe
            panes(on, col, GLASS_METAL, (x // 1.5).astype(int), floor, f - 1.1, floor_m - 1.1)
            up = on & (f >= 1.1)
            put(up & (((x % 1.5) < 0.05) | ((x % 1.5) > 1.45)), "#9aa2a9", ALU_LOOK, FRAME_M * 0.7)
            put(up & (((x % 3.0) < 0.12) | ((x % 3.0) > 2.88)), "#cfc6b4", PANEL_LOOK, FRAME_M)
            put(on & (f < 1.1), "#4b5157", (0.35, 0.3), FRAME_M * 0.5)
            put(on & (f < 0.32), accent, PANEL_LOOK, FRAME_M * 1.4)
        elif kind == "flush":                       # smooth glass, thin joints
            panes(on, col, GLASS_METAL, (x // 1.0).astype(int) if u_m % 1.5 else (x // 1.5).astype(int), floor, f, floor_m)
            p = 1.0 if u_m % 1.5 else 1.5
            put(on & (((x % p) < 0.025) | ((x % p) > p - 0.025) | (f < 0.05)), "#59626a", ALU_LOOK, FRAME_M * 0.25)
            slab = on & (f >= 0.05) & (f < 0.75)    # the floor slab behind the glass: no room, no blind
            C[slab] = C[slab] * 0.35 + _hex(col) * 0.5
        elif kind == "railing":
            panes(on, col, GLASS_METAL, (x // 1.5).astype(int), floor * 0, f, z1 - z0, 0.0)
            put(on & (((x % 0.15) < 0.03) | (z > z1 - 0.08)), alu, ALU_LOOK, FRAME_M)
        else:
            raise ValueError("no such wall band: " + kind)
    grain = rng.normal(0, 1.5, (H, W, 1)).astype(np.float32) * (M < 0.4)[..., None]
    return np.clip(C + grain, 0, 255).astype(np.uint8), Z, R, M, T


def normal_map(Z, T, total_h, u_m):
    """uint8 normal map (DirectX: green down; the wall tiles in u) of the relief Z (m) and the panes' tilt T (rad)."""
    H, W = Z.shape
    dx = (np.roll(Z, -1, 1) - np.roll(Z, 1, 1)) / (2 * u_m / W)
    up = np.vstack([Z[:1], Z[:-1]])
    dn = np.vstack([Z[1:], Z[-1:]])
    dy = (up - dn) / (2 * total_h / H)
    n = np.dstack([-np.clip(dx, -1.2, 1.2) + T[..., 0], -np.clip(dy, -1.2, 1.2) + T[..., 1], np.ones_like(Z)])
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    n[..., 1] *= -1.0
    return np.rint((n * 0.5 + 0.5) * 255).astype(np.uint8)


def walls():
    """{texture stem: (paint arguments, total height, metres across)}"""
    import vilnius_landmarks as vl
    return {"europa_facade": ((vl.EU_BANDS, vl.EU_TOTAL_H, vl.EU_FLOOR_M, 11), vl.EU_TOTAL_H, vl.EU_U_M),
            "europa_mall": ((vl.EUM_BANDS, vl.EUM_TOTAL_H, vl.EUM_FLOOR_M, 12), vl.EUM_TOTAL_H, vl.EU_U_M),
            "arterija_glass": ((vl.ART_BANDS, vl.ART_TOTAL_H, vl.ART_FLOOR_M, 21), vl.ART_TOTAL_H, vl.ART_U_M)}


def add_maps(stage, lod2_dir):
    """Gives a material stage the maps that lie beside its colour texture; its factors then only pass them through."""
    stem = os.path.splitext(stage.get("baseColorMap", ""))[0]
    rel = stem.split("/vilnius_lod2/", 1)[-1]
    if not stem or not all(os.path.isfile(os.path.join(lod2_dir, *(rel + s).split("/"))) for s in MAPS.values()):
        return False
    stage.update({k: stem + s for k, s in MAPS.items()}, roughnessFactor=1.0, metallicFactor=1.0, normalMapStrength=1.0)
    return True


def main():
    import vilnius_landmarks as vl
    from vilnius_facades import _linear_dds
    lod2 = os.path.join(ROOT, "mod", "beamng_earth", vl.LOD2_REL)
    out = os.path.join(lod2, "textures", "landmarks")
    for stem, (args, total_h, u_m) in walls().items():
        C, Z, R, M, T = paint(*args, u_m=u_m)
        grey = lambda a: np.repeat(np.rint(a * 255).astype(np.uint8)[..., None], 3, 2)      # noqa: E731
        for name, img in ((stem + ".dds", C), (stem + MAPS["normalMap"], normal_map(Z, T, total_h, u_m)),
                          (stem + MAPS["roughnessMap"], grey(R)), (stem + MAPS["metallicMap"], grey(M))):
            p = os.path.join(out, name)
            with open(p + ".tmp", "wb") as f:
                f.write(_linear_dds(img))
            os.replace(p + ".tmp", p)
            print("wrote", name)
    p = os.path.join(lod2, vl.MATERIALS_FILE)
    with open(p, encoding="utf-8") as f:
        d = json.load(f)
    for m in d.values():
        if add_maps(m["Stages"][0], lod2):
            print("maps on", m["name"])
    with open(p + ".tmp", "w", encoding="utf-8") as f:
        json.dump(d, f, indent=2)
    os.replace(p + ".tmp", p)


if __name__ == "__main__":
    main()
