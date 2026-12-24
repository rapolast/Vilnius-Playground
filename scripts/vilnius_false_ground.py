#!/usr/bin/env python3
"""False ground under buildings, taken out of the game's ground (2026-12-23, Halės turgus and Akropolis).

The 2025 LiDAR ground (data/lithuania/terrarium) holds some large flat roofs and yard decks as if they were ground: a
hill inside the building that comes out through its walls. The city's 2022 ground (DTM_2022_WGS, kept in
data/lithuania/dtm_2022/dtm22_*.npz: level 17 tiles, 1/50 m) has them right. Where our ground stands SEED_M or more over it
under a building, that hill goes, with its foot outside the walls. Ground is only ever taken away.

The LiDAR tiles stay as they are: corrected copies go to data/lithuania/terrarium_under_bridges, which server/dem.py reads
first (as scripts/vilnius_under_bridges.py's do: run that one first, this one adds to its tiles). The ground round the
hand-made models (landmarks) stays: they were fitted to it.

  python scripts/vilnius_false_ground.py --check      list the hills, write nothing
  python scripts/vilnius_false_ground.py              write the tiles
"""
import argparse
import csv
import glob
import io
import math
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, os.path.join(os.path.dirname(HERE), "server")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import vilnius_classifier as vc  # noqa: E402

SEED_M, LEAST_M2 = 1.5, 25.0     # a hill: this much over the 2022 ground under a building, on at least this much of it
FOOT_M, REACH_M = 0.15, 15.0     # it goes on to where it is less than FOOT_M high, at most REACH_M from the walls
DECK_M = 60.0                    # (its parts over SEED_M, a yard deck or a car park's roof: at most this far)
N = 512                          # px a side of our tiles; a level 16 one is four level 17 tiles of the city's
SQ = 500


def local_px(z, x, y):
    """Grid metres (vilnius_classifier) of a tile's pixel centres: a column's x, a row's y."""
    n = float(1 << z)
    lon = (x + (np.arange(N) + .5) / N) / n * 360.0 - 180.0
    lat = np.degrees(np.arctan(np.sinh(math.pi * (1 - 2 * (y + (np.arange(N) + .5) / N) / n))))
    return (np.radians(lon - vc.ORIGIN_LON) * 6378137.0 * math.cos(math.radians(vc.ORIGIN_LAT)),
            np.radians(lat - vc.ORIGIN_LAT) * 6378137.0)


def footprints(z, gx, gy):
    """True where a building of the city model stands (vilnius_chunk_footprints.npz)."""
    out = np.zeros((N, N), np.uint8)
    ix, iy = np.floor(gx).astype(int), np.floor(gy).astype(int)
    for i in np.unique(ix // SQ):
        for j in np.unique(iy // SQ):
            k = "%d_%d" % (i, j)
            if k not in z:
                continue
            g = np.unpackbits(z[k])[:SQ * SQ].reshape(SQ, SQ)
            c, r = np.flatnonzero(ix // SQ == i), np.flatnonzero(iy // SQ == j)
            out[np.ix_(r, c)] = g[np.ix_(iy[r] - j * SQ, ix[c] - i * SQ)]
    return out


def decode(p):
    from PIL import Image
    a = np.asarray(Image.open(p).convert("RGB"), np.int64)
    return (a[..., 0] << 16) + (a[..., 1] << 8) + a[..., 2]               # (1/256 m over -32768 m)


def fitted():
    """[(x0, y0, x1, y1)] of the hand-made models (landmarks_manifest.json): each was fitted to the ground as it is."""
    import json
    import vilnius_ground_floor as gf
    with open(os.path.join(gf.lod2_dir(), "landmarks_manifest.json"), encoding="utf-8") as f:
        ms = json.load(f)["landmarks"]
    return [(m["origin_m"][0] - 10, m["origin_m"][1] - 10, m["origin_m"][0] + m["size_m"] + 10, m["origin_m"][1] + m["size_m"] + 10)
            for m in ms if str(m.get("file", "")).startswith("landmarks/")]


def cuts(src, d22, foot, keep_out=()):
    """{(x, y) of level 16: m to take away per pixel} and a list of the hills."""
    out, hills = {}, []
    for x, y in sorted({(a // 2, b // 2) for a, b in d22}):
        p = os.path.join(src, "16", str(x), f"{y}.webp")
        if not os.path.isfile(p):
            continue
        ref = np.full((N, N), np.nan, np.float32)
        for a in (0, 1):
            for b in (0, 1):
                t = d22.get((2 * x + a, 2 * y + b))
                if t is not None:
                    ref[b * 256:b * 256 + 256, a * 256:a * 256 + 256] = np.where(t < 0, np.nan, t / 50.0)
        v = decode(p) / 256.0 - 32768.0
        d = np.where((v > -1000) & np.isfinite(ref), v - ref, 0.0)
        if not (d > SEED_M).any():
            continue
        gx, gy = local_px(16, x, y)
        m = gx[1] - gx[0]
        for x0, y0, x1, y1 in keep_out:
            d[np.ix_((gy > y0) & (gy < y1), (gx > x0) & (gx < x1))] = 0.0
        f = footprints(foot, gx, gy)
        far = cv2.distanceTransform(1 - f, cv2.DIST_L2, 5) * m
        near = (far <= REACH_M) | ((far <= DECK_M) & (cv2.dilate((d > SEED_M).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0))
        nl, lab = cv2.connectedComponents(((d > FOOT_M) & near).astype(np.uint8))
        _n, seeds = cv2.connectedComponents(((d > SEED_M) & (f > 0)).astype(np.uint8))
        size = np.bincount(seeds.ravel()) * m * m
        good = (seeds > 0) & (size[seeds] >= LEAST_M2)
        if not good.any():
            continue
        # only the hill itself: FOOT_M ground joined to it, not a whole block that differs by a little
        keep = np.zeros((N, N), np.uint8)
        for k in np.unique(lab[good]):
            if k:
                keep |= ((lab == k) & (cv2.distanceTransform(1 - ((lab == k) & (d > .5)).astype(np.uint8), cv2.DIST_L2, 5) * m <= 3)).astype(np.uint8)
        # (parts over .5 m that hang on a seed)
        _n, part = cv2.connectedComponents(keep)
        c = np.where((part > 0) & np.isin(part, np.unique(part[good])), d, 0.0)
        out[(x, y)] = np.maximum(c, 0).astype(np.float32)
        for k in np.unique(seeds[good]):
            r, q = np.nonzero(seeds == k)
            la, lo = vc.local_m_to_latlon(gx[int(np.median(q))], gy[int(np.median(r))])
            hills.append((round(float(la), 5), round(float(lo), 5), round(float(size[k])), round(float(np.percentile(d[seeds == k], 95)), 1)))
    return out, hills


def write(src, out, cut):
    from PIL import Image
    lv, wrote, level = 16, [], cut
    while lv >= 13:
        for (x, y), c in sorted(level.items()):
            p = os.path.join(out, str(lv), str(x), f"{y}.webp")
            q = os.path.join(src, str(lv), str(x), f"{y}.webp")
            if not os.path.isfile(q):
                continue
            v = decode(q)                                                 # (the LiDAR's: a second run cuts no deeper)
            low = v - np.round(c * 256).astype(np.int64) * (v > (32768 - 1000) * 256)
            if os.path.isfile(p):
                low = np.minimum(low, decode(p))
            rgb = np.stack([low >> 16, (low >> 8) & 255, low & 255], -1).astype(np.uint8)
            f = io.BytesIO()
            Image.fromarray(rgb, "RGB").save(f, "WEBP", lossless=True, quality=60, exact=True)
            if not (np.asarray(Image.open(io.BytesIO(f.getvalue())).convert("RGB")) == rgb).all():
                raise SystemExit(f"tile {lv}/{x}/{y} does not read back as written")
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p + ".tmp", "wb") as h:
                h.write(f.getvalue())
            os.replace(p + ".tmp", p)
            wrote.append((lv, x, y))
        up = {}
        for (x, y), c in level.items():
            a = up.setdefault((x // 2, y // 2), np.zeros((N, N), np.float32))
            h = c.reshape(256, 2, 256, 2).mean((1, 3))
            a[(y % 2) * 256:(y % 2) * 256 + 256, (x % 2) * 256:(x % 2) * 256 + 256] = h
        level, lv = up, lv - 1
    return wrote


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="list the hills, write nothing")
    ap.add_argument("--csv", help="the list of hills, as a file")
    ap.add_argument("--out", help="write the tiles here instead")
    a = ap.parse_args(argv)
    import vilnius_passthroughs as vpt
    src = vpt.terrarium_dir()
    data = os.path.dirname(src)
    d22 = {}
    for p in sorted(glob.glob(os.path.join(data, "dtm_2022", "dtm22_*.npz"))):
        with np.load(p) as z:
            t, v = z["t"], z["a"]
        d22.update({(int(i), int(j)): v[k] for k, (i, j) in enumerate(t)})
    with np.load(os.path.join(data, "city", "vilnius_chunk_footprints.npz")) as z:
        foot = {k: z[k] for k in z.files}
    cut, hills = cuts(src, d22, foot, fitted())
    hills.sort(key=lambda h: -h[2] * h[3])
    print(f"{len(hills)} hills under buildings in {len(cut)} tiles, {sum(h[2] for h in hills)} m2")
    for h in hills[:40]:
        print("  %.5f, %.5f  %6d m2  up to %.1f m" % h)
    if a.csv:
        with open(a.csv, "w", encoding="utf-8", newline="") as f:
            csv.writer(f).writerows([("lat", "lon", "m2", "height_m")] + hills)
    if not a.check:
        print(f"wrote {len(write(src, a.out or os.path.join(data, 'terrarium_under_bridges'), cut))} tiles")
    return 0


if __name__ == "__main__":
    sys.exit(main())
