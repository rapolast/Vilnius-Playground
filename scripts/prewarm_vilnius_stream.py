#!/usr/bin/env python3
"""Pre-warm cache/facades_stream, Pastatai_3D .npz sidecars, and Vilnius_mesh_2022 nodes for Central Vilnius.
Zero Blender required (<600 MB RAM). Makes in-game loading instant (~7 ms per tile).
"""
import argparse
import concurrent.futures
import math
import os
import sys
import tempfile
import time
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vilnius_paths as vp  # noqa: E402

ROOT = vp.ROOT
SERVER_DIR = vp.SERVER_DIR
sys.path.insert(0, SERVER_DIR)

os.environ.setdefault("BNE_VILNIUS_STREAM", "1")
os.environ.setdefault("BNE_PASTATAI_DIR", os.path.join(ROOT, "data", "lithuania", "pastatai_3d"))
os.environ.setdefault("BNE_FACADE_I3S_DIR", os.path.join(ROOT, "data", "lithuania", "i3s_vilnius"))
os.environ.setdefault("BNE_TEXCONV_EXE", os.path.join(ROOT, "tools", "texconv.exe"))
os.environ.setdefault("BNGE_CACHE_DIR", os.path.join(ROOT, "cache"))

import geotiles
import pastataibld


def make_terrarium_ground(dtm_dir):
    cache = {}
    z = 16
    n = 2 ** z

    def ground(lats, lons):
        lats_a = np.atleast_1d(np.asarray(lats, dtype=np.float64))
        lons_a = np.atleast_1d(np.asarray(lons, dtype=np.float64))
        out = np.empty(len(lats_a), dtype=np.float64)
        for i, (la, lo) in enumerate(zip(lats_a, lons_a)):
            xt = (lo + 180.0) / 360.0 * n
            yt = (1.0 - math.asinh(math.tan(math.radians(la))) / math.pi) / 2.0 * n
            ix, iy = int(xt), int(yt)
            if (ix, iy) not in cache:
                p = os.path.join(dtm_dir, str(z), str(ix), f"{iy}.webp")
                cache[(ix, iy)] = np.asarray(Image.open(p).convert("RGB"), dtype=np.float64) if os.path.isfile(p) else None
            arr = cache[(ix, iy)]
            if arr is None:
                out[i] = 95.0
            else:
                px = min(511, max(0, int((xt - ix) * 512)))
                py = min(511, max(0, int((yt - iy) * 512)))
                r, g, b = arr[py, px]
                out[i] = (r * 256.0 + g + b / 256.0) - 32768.0
        return out

    return ground


def main():
    ap = argparse.ArgumentParser(description="Pre-warm Vilnius facades_stream cache (zero Blender)")
    ap.add_argument("--south", type=float, default=54.674)
    ap.add_argument("--west", type=float, default=25.268)
    ap.add_argument("--north", type=float, default=54.696)
    ap.add_argument("--east", type=float, default=25.298)
    ap.add_argument("--workers", type=int, default=4, help="Parallel worker threads (default 4)")
    args = ap.parse_args()

    st = pastataibld._get_state()
    if not st:
        raise SystemExit("pastataibld state unavailable — download Pastatai_3D first.")

    tx0, ty1 = geotiles.tile_of(args.south, args.west, 17)
    tx1, ty0 = geotiles.tile_of(args.north, args.east, 17)
    tiles = [(tx, ty) for tx in range(min(tx0, tx1), max(tx0, tx1) + 1) for ty in range(min(ty0, ty1), max(ty0, ty1) + 1)]
    print(f"Pre-warming {len(tiles)} geotiles in Central Vilnius ({args.south}..{args.north}, {args.west}..{args.east}, workers={args.workers})...")

    ground = make_terrarium_ground(os.path.join(ROOT, "data", "lithuania", "terrarium"))
    t0 = time.perf_counter()
    built = 0
    done = 0
    with tempfile.TemporaryDirectory() as td:
        def _one(tx_ty):
            tx, ty = tx_ty
            box = geotiles.geobox(tx, ty)
            # A geotile's box is in its own frame (box.frame), exactly as the game builds it; a fixed frame here
            # would read every tile's buildings from around that frame's origin and cache keys the game never asks for.
            m, _ = pastataibld.build_tile(box.frame, box, None, ground, None, td, "/levels/beamng_earth/art/shapes/session", sync_bake=True)
            return bool(m)

        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            for ok in pool.map(_one, tiles):
                done += 1
                if ok:
                    built += 1
                if done % 10 == 0 or done == len(tiles):
                    print(f"  [{done}/{len(tiles)}] built={built} elapsed={time.perf_counter() - t0:.1f}s", flush=True)
    print(f"Done! {built} building tiles cached in cache/facades_stream/ in {time.perf_counter() - t0:.1f}s.")


if __name__ == "__main__":
    main()
