"""Take the fragments of buildings out of the static city model and put whole ones in (2026-12-23).

3d.vilnius.lt holds only a stairwell or one wing of some buildings. data/lithuania/city/vilnius_measured_buildings.json
(server/vilniusmeasured.py tells more) has their outlines with heights and roof forms from the city's 2025 survey. Here
every body of the model that stands inside such an outline goes; a "draw": "model" building comes back as plain walls on
its outline under a roof of its own (vilnius_facades.py then dresses it as any other house), a "generator" one is left to
the server. Run again after a bake of the squares, then vilnius_chunk_footprints.py and vilnius_facades.py --tier1.
Running it twice changes nothing more: its own buildings are taken out and put back.

    python scripts/vilnius_whole_buildings.py [--check] [--only w123,w456]
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "server")]
import vilnius_chunk_repair as cr                                     # noqa: E402
import vilnius_ground_floor as gf                                     # noqa: E402
from vilnius_chunk_heights import weld                                # noqa: E402

vpt = cr.vpt
CELL = .25                     # m, the outline's mask
SLACK_M = 1.0                  # the model's walls stand this far off the map's outline at most
INSIDE = .8                    # a body with this share of its surface inside the outline is a part of the building
ROOF_INSIDE = .5               # ... or with this share of its roof: an older house the new one was built over
SPOTS = np.array([(i + 1 / 3, j + 1 / 3, 6 - i - j - 2 / 3) for i in range(6) for j in range(6 - i)]) / 6     # over a triangle
REACH_M = 60.0
WALL, ROOF = "vilnius_wall_", "vilnius_roof_"


def xy(ring):
    q = np.asarray(ring, np.float64)
    return np.column_stack(vpt.to_local(q[:, 1], q[:, 0]))


def ccw(r, turn=1):
    r = np.asarray(r, np.float64)
    r = r[:-1] if len(r) > 3 and np.allclose(r[0], r[-1]) else r
    a = np.sum(r[:, 0] * np.roll(r[:, 1], -1) - np.roll(r[:, 0], -1) * r[:, 1])
    return r if a * turn > 0 else r[::-1]


def fragments(P, T, L, b):
    """Which triangles belong to bodies that stand inside the building's outline."""
    rings = [xy(r) for r in b["outline"]]
    lo = rings[0].min(0) - 3
    size = np.ceil((rings[0].max(0) + 3 - lo) / CELL).astype(int)
    m = np.zeros((size[1], size[0]), np.uint8)
    for k, r in enumerate(rings):
        cv2.fillPoly(m, [np.round((r - lo) / CELL).astype(np.int32)], 0 if k else 1)
    k = int(round(SLACK_M / CELL))
    m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1,) * 2))
    t = P[T]
    q = np.einsum("kj,tjd->tkd", SPOTS, t[:, :, :2])
    ij = np.floor((q - lo) / CELL).astype(int)
    ok = ((ij >= 0) & (ij < size)).all(2)
    into = np.zeros(ok.shape, bool)
    into[ok] = m[ij[ok][:, 1], ij[ok][:, 0]] > 0
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    area, flat = np.linalg.norm(n, axis=1) + 1e-6, np.maximum(n[:, 2], 0)
    part = np.bincount(L, area * into.mean(1)) / np.bincount(L, area)
    roof = np.bincount(L, flat * into.mean(1)) / np.maximum(np.bincount(L, flat), 1e-6)
    return (part[L] >= INSIDE) | (roof[L] >= ROOF_INSIDE)


def shell(b, ground):
    """(corners (n, 3, 3), is a roof (n,)) of the whole building: walls down into the ground, its roof on them."""
    import earthfast
    tri, top = [], []
    for p in b["parts"]:
        ring, holes = ccw(xy(p["ring"])), [ccw(xy(h), -1) for h in p["holes"]]
        z = b["ground"] + p["eave"]
        got = gab = ()
        if p["pitched"]:
            k = min(1.2, max(.25, p["slope"]))
            got, _g, gab = earthfast.skeleton_roof(np.ascontiguousarray(ring), [np.ascontiguousarray(ccw(h)) for h in holes],
                                                   float(k), float(z), float(p["rise"]), True)
        if not len(got):                       # (a flat roof, or an outline no skeleton can be drawn in)
            got, _g, gab = earthfast.skeleton_roof(np.ascontiguousarray(ring), [np.ascontiguousarray(ccw(h)) for h in holes],
                                                   1.0, float(z), .01, False)
            got = np.array(got, np.float64)
            if not len(got):
                raise ValueError(f"no roof over {b['name'] or b['lat']}")
            got[:, 2] = z
        got = np.asarray(got, np.float64)[:, :3].reshape(-1, 3, 3)
        n = np.cross(got[:, 1] - got[:, 0], got[:, 2] - got[:, 0])[:, 2]
        got[n < 0] = got[n < 0][:, ::-1]
        tri.append(got[np.abs(n) > 1e-6])
        top.append(np.ones(len(tri[-1]), bool))
        w = [np.asarray(gab, np.float64)[:, :3].reshape(-1, 3, 3)] if len(gab) else []
        for r in [ring] + holes:
            g = np.array([float(ground(*q)) for q in r])
            g = np.minimum(np.where(np.isfinite(g), g, b["ground"]), z - 1) - .6
            for i in range(len(r)):
                j = (i + 1) % len(r)
                if np.hypot(*(r[j] - r[i])) < .02:
                    continue
                A, B, C, D = (*r[i], g[i]), (*r[j], g[j]), (*r[j], z), (*r[i], z)
                w.append(np.array([[A, B, C], [A, C, D]]))
        tri.append(np.concatenate(w))
        top.append(np.zeros(len(tri[-1]), bool))
    return np.concatenate(tri), np.concatenate(top)


def outward(tri, top, b):
    """Gable triangles facing out of the building."""
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1)[:, None] + 1e-12
    rings = [xy(p["ring"]).astype(np.float32) for p in b["parts"]]
    for i in np.flatnonzero(~top):
        c = tri[i].mean(0)[:2] + n[i, :2] * .15
        d = tri[i].mean(0)[:2] - n[i, :2] * .15
        here = [any(cv2.pointPolygonTest(r, (float(q[0]), float(q[1])), False) > 0 for r in rings) for q in (c, d)]
        if here[0] and not here[1]:
            tri[i], n[i] = tri[i][::-1], -n[i]
    return tri, n


def square(c, blds, check):
    """One square with its fragments out and its whole buildings in: what was done, by building."""
    lod2 = gf.lod2_dir()
    p = gf.chunk_path(lod2, c, whole=False)
    if not p or not p.endswith(".cdae"):
        return {}
    P, N, UV, C, T, TM, names = vpt.chunk_read(gf.chunk_path(lod2, c))
    P, N, UV, T, TM = np.asarray(P, np.float64), np.asarray(N), np.asarray(UV), np.asarray(T), np.asarray(TM)
    x0, y0, s = gf.chunk_box(c)
    L, gone, did, add = weld(P, T), np.zeros(len(T), bool), {}, []
    names = list(names)

    def mat(kind):
        i = next((i for i, m in enumerate(names) if m.startswith(kind)), None)
        if i is None:
            names.append(kind + ("urban_plaster" if kind == WALL else "slate"))
            i = len(names) - 1
        return i
    for rec, b in blds:
        f = fragments(P, T, L, b) & ~gone
        gone |= f
        ctr = xy(b["outline"][0]).mean(0)
        mine = b["draw"] == "model" and x0 <= ctr[0] < x0 + s and y0 <= ctr[1] < y0 + s
        if mine:
            tri, top = shell(b, lambda x, y: vpt.ground(*vpt.from_local(x, y)) or np.nan)
            add.append((*outward(tri, top, b), top))
        if f.any() or mine:
            did[rec] = (int(f.sum()), len(add[-1][0]) if mine else 0)
    if check or not did:
        return did
    T, TM = T[~gone], TM[~gone]
    for tri, n, top in add:
        q = tri.reshape(-1, 3)
        up = np.repeat(top, 3)
        along = np.where(np.abs(np.repeat(n[:, 0], 3)) > np.abs(np.repeat(n[:, 1], 3)), q[:, 1], q[:, 0])
        uv = np.where(up[:, None], q[:, :2] / 6.0, np.c_[along / 6.0, q[:, 2] * .345])
        T = np.vstack([T, np.arange(len(q)).reshape(-1, 3) + len(P)])
        P, N, UV = np.vstack([P, q]), np.vstack([N, np.repeat(n, 3, 0)]), np.vstack([UV, uv])
        C = None if C is None else np.vstack([C, np.full((len(q), 4), 255, C.dtype)])
        TM = np.concatenate([TM, np.where(top, mat(ROOF), mat(WALL))]).astype(np.int32)
    used = np.unique(T)
    back = np.zeros(len(P), np.int64)
    back[used] = np.arange(len(used))
    P, N, UV, C, T = P[used], N[used], UV[used], None if C is None else C[used], back[T]
    import cdae
    raw = cdae.encode(P.astype(np.float32), T.astype(np.int32), normals=N.astype(np.float32), uvs=UV.astype(np.float32),
                      material=names, tri_materials=TM, colors=C, close=False, split_drawn=len(P) > cdae.VERTS_MAX)
    with open(p + ".tmp", "wb") as f:
        f.write(raw)
    os.replace(p + ".tmp", p)
    for t in vpt._temp_dirs():                             # (the engine's own copy of the older square would be shown instead)
        q = os.path.join(t, os.path.basename(p))
        if os.path.isfile(q):
            os.replace(q, q + ".old")
    return did


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="count, change nothing")
    ap.add_argument("--only", help="only these buildings (OSM records)")
    a = ap.parse_args()
    path = os.path.join(os.path.dirname(vpt.data_dir()), "city", "vilnius_measured_buildings.json")
    with open(path, encoding="utf-8") as f:
        blds = json.load(f)["buildings"]
    if a.only:
        blds = {k: blds[k] for k in a.only.split(",")}
    jobs = {}
    for c in gf.chunk_list(gf.lod2_dir()):
        x0, y0, s = gf.chunk_box(c)
        for k, b in blds.items():
            r = xy(b["outline"][0])
            if (r.max(0) > (x0 - REACH_M, y0 - REACH_M)).all() and (r.min(0) < (x0 + s + REACH_M, y0 + s + REACH_M)).all():
                jobs.setdefault(c, []).append((k, b))
    out, n, new = {}, 0, 0
    for i, (c, bs) in enumerate(sorted(jobs.items()), 1):
        for k, (f, m) in square(c, bs, a.check).items():
            was = out.get(k, (0, 0))
            out[k] = (was[0] + f, was[1] + m)
            n += f > 0
        if i % 10 == 0 or i == len(jobs):
            print(f"[whole] {i} of {len(jobs)} squares", flush=True)
    for k, b in blds.items():
        f, m = out.get(k, (0, 0))
        new += m > 0
        print(f"  {k:14} {b['draw']:9} {b['lat']:.5f},{b['lon']:.5f}  fragment triangles {f:5}  new triangles {m:4}  {b['name']}")
    print(f"[whole] {'would take' if a.check else 'took'} the fragments of {sum(v[0] > 0 for v in out.values())} buildings out, "
          f"{new} whole ones {'would go' if a.check else 'went'} in, {sum(b['draw'] != 'model' for b in blds.values())} are the server's")


if __name__ == "__main__":
    main()
