#!/usr/bin/env python3
"""Which ground the static Vilnius models stand on: a 1 m footprint map of every chunk and landmark model.

The road server leaves out the OSM buildings inside the static area (server/pastataibld.exclude_static), because the
3d.vilnius.lt chunks hold them. The chunks do not hold every building, though, so the server needs to know which ones
are really there. This writes data/lithuania/city/vilnius_chunk_footprints.npz: one packed bit grid per 500 m square
("i_j", 1 m cells, rows south to north) in the chunks' own metres.

Run it again after a bake that adds or removes buildings (a repaint of the same walls does not matter):
    python scripts/vilnius_chunk_footprints.py [--budget SECONDS]
With --budget it stops after that time and goes on at the next run.
"""
import argparse
import json
import os
import pickle
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "server"))
import cdae  # noqa: E402

LOD2 = os.path.join(ROOT, "mod", "beamng_earth", "levels", "beamng_earth", "art", "shapes", "vilnius_lod2")
OUT = os.path.join(os.path.dirname(ROOT), "data", "lithuania", "city", "vilnius_chunk_footprints.npz")
SQUARE_M = 500          # one grid of the file
PAD_M = 60              # roofs this far past a square's edge are drawn too, then folded into the neighbour
MIN_NZ = 0.2            # flatter than this from upright: a roof (walls add nothing seen from above)
SKIP = ("neris_quay", "ground_floor")      # paving and shop rooms, not buildings


def model_files():
    """Paths of the active chunks' and landmarks' models, relative to LOD2."""
    with open(os.path.join(LOD2, "chunks_manifest.json"), encoding="utf-8") as f:
        files = [c["file"] for c in json.load(f)["chunks"]]
    with open(os.path.join(LOD2, "landmarks_manifest.json"), encoding="utf-8") as f:
        files += [c["file"] for c in json.load(f)["landmarks"]]
    return sorted({f for f in files if not any(s in f for s in SKIP)})


def generated(grids):
    """The look_gen buildings (taken out of the chunks, drawn by the road server with its own walls) painted too."""
    import vilnius_classifier as vc
    folder, n = os.path.join(LOD2, "look_gen"), 0
    for name in sorted(os.listdir(folder)) if os.path.isdir(folder) else ():
        if not name.endswith(".json"):
            continue
        with open(os.path.join(folder, name), encoding="utf-8") as f:
            recs = json.load(f).get("buildings", [])
        for r in recs:
            ring = np.array([vc.latlon_to_local_m(p[0], p[1]) for p in r["ring"]], dtype=np.float64)
            if len(ring) < 3:
                continue
            o = np.floor(ring.min(axis=0) / SQUARE_M).astype(int)
            e = np.floor(ring.max(axis=0) / SQUARE_M).astype(int)
            for i in range(o[0], e[0] + 1):
                for j in range(o[1], e[1] + 1):
                    g = grids.setdefault((i, j), np.zeros((SQUARE_M, SQUARE_M), dtype=np.uint8))
                    cv2.fillPoly(g, [np.round(ring - (i * SQUARE_M, j * SQUARE_M) - 0.5).astype(np.int32)], 1)
            n += 1
    return n


def triangles(path):
    """(n, 3, 3) array of a .cdae's or .dae's triangles in local metres."""
    if path.endswith(".cdae"):
        meshes = [m for m in cdae.read(path)["meshes"] if "verts" in m]     # (the rest are empty detail slots)
        pos, _uv, tris, _mat = cdae.drawn_triangles(meshes)
        return np.asarray(pos, dtype=np.float64)[np.asarray(tris).ravel()].reshape(-1, 3, 3)
    from compile_vilnius_lod2_cdae import parse_dae
    pos, tris = [parse_dae(path)[k] for k in (0, 4)]
    return np.asarray(pos, dtype=np.float64)[np.asarray(tris).ravel()].reshape(-1, 3, 3)


def roofs(tri):
    """The triangles that show from above, as (n, 3, 2)."""
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    a = np.linalg.norm(n, axis=1)
    return tri[(a > 0.02) & (np.abs(n[:, 2]) > MIN_NZ * a)][:, :, :2]


def add(grids, xy):
    """Paint the (n, 3, 2) triangles into the squares' grids {(i, j): uint8 [SQUARE_M, SQUARE_M]}."""
    if not len(xy):
        return
    size = SQUARE_M + 2 * PAD_M
    home = np.floor(xy.mean(axis=1) / SQUARE_M).astype(int)
    for i, j in np.unique(home, axis=0):
        own = xy[(home[:, 0] == i) & (home[:, 1] == j)]
        big = np.zeros((size, size), dtype=np.uint8)
        # (cell k covers k..k+1 m and cv2 draws at cell centres, hence the half cell; 4 bits of sub-cell precision)
        px = np.round((own - (i * SQUARE_M - PAD_M, j * SQUARE_M - PAD_M) - 0.5) * 16).astype(np.int32)
        for t in px:
            cv2.fillConvexPoly(big, t, 1, shift=4)
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                x0, y0 = PAD_M + di * SQUARE_M, PAD_M + dj * SQUARE_M
                sx0, sy0 = max(x0, 0), max(y0, 0)
                sx1, sy1 = min(x0 + SQUARE_M, size), min(y0 + SQUARE_M, size)
                part = big[sy0:sy1, sx0:sx1]
                if part.any():
                    g = grids.setdefault((int(i + di), int(j + dj)), np.zeros((SQUARE_M, SQUARE_M), dtype=np.uint8))
                    g[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] |= part


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--budget", type=float, default=0.0, help="stop after this many seconds and resume next time")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--state", default="", help="where a --budget run keeps its place (default: beside --out)")
    a = ap.parse_args()
    state = a.state or a.out + ".part"
    t0 = time.time()
    files, grids, done = model_files(), {}, set()
    if a.budget and os.path.exists(state):
        with open(state, "rb") as f:
            grids, done = pickle.load(f)
    bad = []
    for f in files:
        if f in done:
            continue
        if a.budget and time.time() - t0 > a.budget:
            break
        try:
            add(grids, roofs(triangles(os.path.join(LOD2, *f.split("/")))))
        except Exception as ex:
            bad.append(f)
            print("cannot read %s: %r" % (f, ex))
        done.add(f)
    print("%d of %d models, %d squares, %.0f s" % (len(done), len(files), len(grids), time.time() - t0))
    if len(done) < len(files):
        with open(state, "wb") as f:
            pickle.dump((grids, done), f)
        return 2
    if bad:
        print("not written: %d models could not be read" % len(bad))
        return 1
    print("%d generated buildings" % generated(grids))
    tmp = a.out + ".tmp.npz"
    np.savez_compressed(tmp, **{"%d_%d" % k: np.packbits(g) for k, g in grids.items()})
    os.replace(tmp, a.out)
    print("wrote %s (%.1f MB)" % (a.out, os.path.getsize(a.out) / 1e6))
    return 0


if __name__ == "__main__":
    sys.exit(main())
