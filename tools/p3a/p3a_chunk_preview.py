"""P3-A chunk previews: the baked photo chunk (textured from its atlas) + look_gen generated buildings (flat boxes in
their sampled colours, a stand-in for the server's buildings.plan shells) over the game ground.

    python tools/p3a/p3a_chunk_preview.py --dae <chunk.dae> --atlas <color.png> [--gen <look_gen.json>]
        --dem <terrarium dir> --label "now" --out <png> [--view LAT,LON,HEADING_DEG,EYE_H_M ...]
Each view is one panel; panels of one run go side by side.
"""
import argparse
import math
import os
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "scripts"))
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))
import p3a_render as R  # noqa: E402
import qc_vilnius_3d_data as q  # noqa: E402

DEFAULT_VIEWS = ["54.68135,25.27729,60,1.7", "54.68135,25.27729,140,1.7", "54.68030,25.27560,40,45"]


def hexrgb(h, default=(170, 165, 155)):
    try:
        h = h.lstrip("#")
        return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))
    except Exception:
        return default


def gen_boxes(path):
    import json
    P, T, C = [], [], []
    n = 0
    for b in json.load(open(path, encoding="utf-8")).get("buildings", []):
        ring = np.array([q.grid_xy(la, lo) for la, lo in b["ring"]], np.float64)
        if len(ring) < 3:
            continue
        z0, z1 = float(b["ground_z"]) - 0.3, float(b["top_z"])
        k = len(ring)
        P += [np.column_stack((ring, np.full(k, z0))), np.column_stack((ring, np.full(k, z1)))]
        wall, roof = hexrgb(b.get("wall_hex")), hexrgb(b.get("roof_hex") or b.get("wall_hex"))
        for i in range(k):
            j = (i + 1) % k
            T += [(n + i, n + j, n + k + j), (n + i, n + k + j, n + k + i)]
            C += [wall, wall]
        for i in range(1, k - 1):           # (fan: the rings are small convex-ish outlines)
            T.append((n + k, n + k + i, n + k + i + 1))
            C.append(roof)
        n += 2 * k
    if not P:
        return None
    return {"P": np.vstack(P), "T": np.asarray(T, np.int64), "colour": np.asarray(C, np.float64)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dae", required=True)
    ap.add_argument("--atlas", required=True)
    ap.add_argument("--gen", default=None)
    ap.add_argument("--dem", required=True)
    ap.add_argument("--label", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--view", action="append", default=[])
    ap.add_argument("--size", default="960x600")
    a = ap.parse_args(argv)
    w, h = (int(v) for v in a.size.split("x"))
    P, UV, tris = q.read_dae(a.dae)
    tex = np.asarray(Image.open(a.atlas).convert("RGB"))
    meshes = []
    for mat, vi, ti in tris:
        if ti is None or UV is None:
            continue
        # unshare: each corner its own vertex with its own uv
        Pv = P[vi].reshape(-1, 3)
        Uv = UV[ti].reshape(-1, 2)
        if "baked" in mat:
            meshes.append({"P": Pv, "T": np.arange(len(Pv)).reshape(-1, 3), "UV": Uv, "tex": tex})
        else:
            meshes.append({"P": Pv, "T": np.arange(len(Pv)).reshape(-1, 3),
                           "colour": np.tile([175.0, 165, 150], (len(vi), 1))})
    if a.gen and os.path.isfile(a.gen):
        g = gen_boxes(a.gen)
        if g:
            meshes.append(g)
    ground = q.Ground(a.dem)
    xs = np.arange(P[:, 0].min() - 60, P[:, 0].max() + 60, 2.0)
    ys = np.arange(P[:, 1].min() - 60, P[:, 1].max() + 60, 2.0)
    X, Y = np.meshgrid(xs, ys)
    Z = ground.at_grid(X.ravel(), Y.ravel()).reshape(X.shape)
    gm = R.grid_mesh(X, Y, Z, (120, 120, 112))
    gm["bias"] = 0.0
    panels = []
    for v in (a.view or DEFAULT_VIEWS):
        la, lo, hd, eh = (float(t) for t in v.split(","))
        ex, ey = q.grid_xy(la, lo)
        gz = float(ground.at_grid(np.array([ex]), np.array([ey]))[0])
        if not math.isfinite(gz):            # (eye outside the loaded DEM tiles: the ground median instead)
            gz = float(np.nanmedian(Z))
        eye = (float(ex), float(ey), gz + eh)
        d = 40.0
        tgt = (eye[0] + d * math.sin(math.radians(hd)), eye[1] + d * math.cos(math.radians(hd)),
               gz + (eh * 0.3 if eh > 10 else 3.0))
        if eh > 10:
            tgt = (eye[0] + 90 * math.sin(math.radians(hd)), eye[1] + 90 * math.cos(math.radians(hd)), gz)
        img = R.render([gm] + meshes, eye, tgt, w, h, fov=70 if eh < 10 else 55)
        panels.append(img)
    im = np.hstack([np.hstack([p, np.full((h, 6, 3), 255, np.uint8)]) for p in panels])
    if a.label:
        from PIL import ImageDraw
        pi = Image.fromarray(im)
        ImageDraw.Draw(pi).rectangle((0, 0, 9 * len(a.label) + 16, 22), fill=(0, 0, 0))
        ImageDraw.Draw(pi).text((8, 5), a.label, fill=(255, 255, 255))
        im = np.asarray(pi)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    Image.fromarray(im).save(a.out)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
