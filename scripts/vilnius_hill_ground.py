#!/usr/bin/env python3
"""The top of Gediminas Hill, put back into the game's ground (2026-12-23).

The 2025 LiDAR ground (data/lithuania/terrarium) lost the edge of the castle yard: a gully up to 6 m deep beside the tower
and along the south curtain wall, and smaller holes under the palace ruin and the north wall. The city's own 2025 ground
model (DTM_2025_WGS, opencity.idvilnius.lt) has them whole, and its 2022 one agrees. scripts/vilnius_hill_ground.npz keeps
that ground for the hilltop: heights every 0.5 m and a weight, 1 inside the walls and to 5 m outside them, 0 from 8 m on.

The LiDAR tiles stay as they are: the corrected copies go to data/lithuania/terrarium_under_bridges, which server/dem.py
reads first. Run it after vilnius_under_bridges.py and vilnius_false_ground.py (they write the same tiles anew), with the
server closed; safe to repeat. The kept road surfaces lie on the old ground until scripts/vilnius_drop_skins.py forgets them.

  python scripts/vilnius_hill_ground.py --check      measure only, write nothing
  python scripts/vilnius_hill_ground.py              write the tiles
"""
import argparse
import io
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import vilnius_paths as vp  # noqa: E402

DATA = os.path.join(HERE, "vilnius_hill_ground.npz")
LIDAR = next((p for p in (os.path.join(d, "data", "lithuania", "terrarium") for d in (vp.ROOT, os.path.dirname(vp.EARTH_REPO)))
              if os.path.isdir(p)), os.path.join(vp.DATA_LT, "terrarium"))      # (the repo has a small data folder too)
OUT = LIDAR + "_under_bridges"
LON0, LAT0, RADIUS = 25.279652, 54.687157, 6378137.0     # (the grid of the city's models)
N, TOP, LOW = 512, 16, 13                                # px a side of a tile; the levels there are
UNIT = 256                                               # steps of a terrarium metre


def tile_path(root, z, x, y):
    return os.path.join(root, str(z), str(x), f"{y}.webp")


def decode(path):
    from PIL import Image
    a = np.asarray(Image.open(path).convert("RGB"), np.int64)
    return (a[..., 0] << 16) + (a[..., 1] << 8) + a[..., 2]          # (1/256 m over -32768 m)


def tile_of(gx, gy, z=TOP):
    n = 1 << z
    lon = LON0 + math.degrees(gx / (RADIUS * math.cos(math.radians(LAT0))))
    lat = math.radians(LAT0 + math.degrees(gy / RADIUS))
    return int((lon + 180.0) / 360.0 * n), int((1 - math.asinh(math.tan(lat)) / math.pi) / 2 * n)


def pixel_metres(x, y, z=TOP):
    """Grid metres of a tile's pixel centres: x of each column, y of each row."""
    n, px = 1 << z, (np.arange(N) + 0.5) / N
    lon = (x + px) / n * 360.0 - 180.0
    lat = np.degrees(np.arctan(np.sinh(math.pi * (1 - 2 * (y + px) / n))))
    return np.radians(lon - LON0) * RADIUS * math.cos(math.radians(LAT0)), np.radians(lat - LAT0) * RADIUS


def sample(grid, x0, y0, step, gx, gy):
    """A grid's value at columns gx and rows gy (bilinear), 0 outside it."""
    h, w = grid.shape
    c, r = (gx - x0) / step, (gy - y0) / step
    ci, ri = np.clip(np.floor(c).astype(int), 0, w - 2), np.clip(np.floor(r).astype(int), 0, h - 2)
    fc, fr = (c - ci)[None, :], (r - ri)[:, None]
    v = ((grid[ri][:, ci] * (1 - fc) + grid[ri][:, ci + 1] * fc) * (1 - fr)
         + (grid[ri + 1][:, ci] * (1 - fc) + grid[ri + 1][:, ci + 1] * fc) * fr)
    return np.where(((c >= 0) & (c <= w - 1))[None, :] & ((r >= 0) & (r <= h - 1))[:, None], v, 0.0)


def changes():
    """{(x, y) of the finest level: m to add to the LiDAR's ground per pixel}."""
    with np.load(DATA) as d:
        x0, y0, step, z, w = float(d["x0"]), float(d["y0"]), float(d["step"]), d["z"].astype(float), d["w"].astype(float)
    (xa, yb), (xb, ya) = tile_of(x0, y0), tile_of(x0 + step * z.shape[1], y0 + step * z.shape[0])
    out = {}
    for x in range(xa, xb + 1):
        for y in range(ya, yb + 1):
            gx, gy = pixel_metres(x, y)
            k = sample(w, x0, y0, step, gx, gy)
            if (k > 0).any():
                v = decode(tile_path(LIDAR, TOP, x, y)) / UNIT - 32768.0
                out[x, y] = np.where((k > 0) & (v > -1000), (sample(z, x0, y0, step, gx, gy) - v) * k, 0.0)
    return out


def encode(v):
    from PIL import Image
    rgb = np.stack([v >> 16, (v >> 8) & 255, v & 255], -1).astype(np.uint8)
    f = io.BytesIO()
    Image.fromarray(rgb, "RGB").save(f, "WEBP", lossless=True, quality=60, exact=True)
    if not (np.asarray(Image.open(io.BytesIO(f.getvalue())).convert("RGB")) == rgb).all():
        raise SystemExit("a tile does not read back as written")
    return f.getvalue()


def write(level):
    """The changed tiles of every level, each on its corrected copy where there is one; their (z, x, y)."""
    wrote = []
    for z in range(TOP, LOW - 1, -1):
        for (x, y), add in sorted(level.items()):
            lidar, copy = tile_path(LIDAR, z, x, y), tile_path(OUT, z, x, y)
            if not os.path.isfile(lidar):
                continue
            here = np.abs(add) > 0.5 / UNIT
            if not here.any():
                continue
            v = decode(copy if os.path.isfile(copy) else lidar)
            v[here] = (decode(lidar) + np.round(add * UNIT).astype(np.int64))[here]   # (a second run adds nothing)
            data = encode(v)
            os.makedirs(os.path.dirname(copy), exist_ok=True)
            with open(copy + ".tmp", "wb") as f:
                f.write(data)
            os.replace(copy + ".tmp", copy)
            wrote.append((z, x, y))
        up = {}
        for (x, y), add in level.items():
            a = up.setdefault((x // 2, y // 2), np.zeros((N, N)))
            h = N // 2
            a[(y % 2) * h:(y % 2) * h + h, (x % 2) * h:(x % 2) * h + h] = add.reshape(h, 2, h, 2).mean((1, 3))
        level = up
    return wrote


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="measure only, write nothing")
    a = ap.parse_args()
    add = changes()
    for (x, y), d in sorted(add.items()):
        gx, _gy = pixel_metres(x, y)
        m2 = (gx[1] - gx[0]) ** 2
        print(f"tile {TOP}/{x}/{y}: raised over 1 m {(d > 1).sum() * m2:.0f} m2 (up to {d.max():.1f} m), "
              f"lowered over 1 m {(d < -1).sum() * m2:.0f} m2 (up to {-d.min():.1f} m)")
    if not a.check:
        print("wrote", ", ".join("%d/%d/%d" % t for t in write(add)))


if __name__ == "__main__":
    main()
