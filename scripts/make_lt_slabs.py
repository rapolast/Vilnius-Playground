"""The Lithuanian sidewalk's picture: grey concrete slabs 50 x 50 cm, rows shifted by half a slab, dark sandy joints
(from Rapolas's photo of a Vilnius sidewalk, 2026-12-23). One repeat is 2 m; painted here, no outside picture used.

    python scripts\\make_lt_slabs.py            writes eu_surfaces\\lt_slabs.color.dds and lt_kerb.color.dds, and their materials
"""
import json
import os
import sys
import uuid

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "server"))
DIR = os.path.join(REPO, "mod", "beamng_earth", "levels", "beamng_earth", "art", "shapes", "beamngEarth", "eu_surfaces")
VFS = "/levels/beamng_earth/art/shapes/beamngEarth/eu_surfaces/"
N, SLABS = 1024, 4                  # px a side, slabs a side (2 m)


def noise(rng, cells, n=N):
    """Smooth noise that repeats over the tile, mean 0, about -1..1."""
    g = rng.standard_normal((cells, cells)).astype(np.float32)
    g = np.pad(g, 2, mode="wrap")
    k = n // cells
    big = cv2.resize(g, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
    return big[2 * k:2 * k + n, 2 * k:2 * k + n] / 1.6


def picture(seed=7):
    rng = np.random.default_rng(seed)
    p = N // SLABS
    y, x = np.mgrid[0:N, 0:N]
    wob = noise(rng, 32) * 1.1                              # (joints are not ruler straight)
    col = x // p
    ys = (y + (col % 2) * (p // 2)) % N
    row = ys // p
    dx, dy = np.minimum(x % p, p - 1 - x % p), np.minimum(ys % p, p - 1 - ys % p)
    d = np.minimum(dx, dy) + wob
    tone = rng.normal(0, 3.0, (SLABS, SLABS))[row, col]     # (each slab a little lighter or darker)
    warm = rng.normal(0, .4, (SLABS, SLABS))[row, col]
    v = 151 + tone + 3.5 * noise(rng, 8) + 2.5 * noise(rng, 64)
    grain = rng.standard_normal((N, N)).astype(np.float32)
    grain = grain + 0.7 * cv2.GaussianBlur(np.pad(grain, 4, mode="wrap"), (0, 0), 1.2)[4:-4, 4:-4] * 3
    v = v + 3.2 * grain
    v -= 16 * np.clip(noise(rng, 128) - 1.05, 0, 1)         # (pits, small stains)
    v -= 9 * np.clip(1 - (d - 3) / 9, 0, 1)                 # (worn, dirty edges)
    joint = np.clip((4.0 - d) / 1.6, 0, 1)                  # (a joint ~ 12 mm)
    rgb = np.stack([v + 1.0 + warm, v + 0.6, v - 2.5 - warm], -1)
    earth = np.stack([np.full((N, N), c, np.float32) for c in (64, 61, 54)], -1)
    moss = np.clip(noise(rng, 16) - .4, 0, 1)[..., None]
    earth = earth * (1 - moss) + np.array([62, 70, 44]) * moss + 7 * grain[..., None]
    rgb = rgb * (1 - joint[..., None]) + earth * joint[..., None]
    return np.clip(rgb, 0, 255).astype(np.uint8)


def kerb(seed=11, n=512):
    """A grey concrete kerbstone, 1 m a repeat, laid out as the mod's kerb.color.dds (sidewalks.py's eight bands: 40 px
    of top, 24 px of face): that one is nearly black."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:n, 0:n]
    v = np.where(y % 64 < 40, 150.0, 132.0) + 4 * noise(rng, 8, n) + 3 * noise(rng, 64, n) + 5 * rng.standard_normal((n, n))
    v = np.where((x < 3) | (x >= n - 2), 72.0, v)
    return np.clip(np.stack([v + 1, v + .6, v - 2.5], -1), 0, 255).astype(np.uint8)


def main():
    import imagery
    rgb = picture()
    for name, img in (("lt_slabs", rgb), ("lt_kerb", kerb())):
        out = os.path.join(DIR, name + ".color.dds")
        with open(out + ".tmp", "wb") as f:
            f.write(imagery.encode_dds(img, srgb=True))
        os.replace(out + ".tmp", out)
    mp = os.path.join(DIR, "main.materials.json")
    with open(mp, encoding="utf-8") as f:
        mats = json.load(f)
    name = "bne_eu_walk_lt_slabs"
    m = json.loads(json.dumps(mats["bne_eu_walk_slabs"]))
    m.update(name=name, mapTo=name, persistentId=str(uuid.uuid5(uuid.NAMESPACE_URL, name)))
    m["Stages"][0]["baseColorMap"] = VFS + "lt_slabs.color.dds"
    mats[name] = m
    mats["bne_eu_curb"]["Stages"][0]["baseColorMap"] = VFS + "lt_kerb.color.dds"
    with open(mp + ".tmp", "w", encoding="utf-8") as f:
        json.dump(mats, f, indent=2)
    os.replace(mp + ".tmp", mp)
    print("wrote", DIR)
    return rgb


if __name__ == "__main__":
    main()
