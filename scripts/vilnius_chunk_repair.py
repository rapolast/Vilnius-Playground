"""The photo buildings (vilnius_lod2 chunks): walls that end in the air are taken down to the ground, and gates that are still
walled up are opened.

Why (2026-12-23, "floating" blocks on Mindaugo g.): the 3D city data gives each building one level base; where the ground
falls away under it the walls ended 0.5 - 6 m up (one wall point in seven, 571 of the 838 squares).

A building that hangs with nothing under it goes down whatever the height, at most HANG_M (hanging()).
Which walls: an open lower edge at most NEAR_M over the ground; one up to FAR_M over it only when it is the building's own
lowest edge (everything of it floats) and the building is no canopy. A jetty, a bridge between houses or an arch stays as it
is. The strip of wall right over the edge is repeated below it. Gates: vilnius_passthroughs.py's corridors.

    python scripts\\vilnius_chunk_repair.py --check          (counts only)
    python scripts\\vilnius_chunk_repair.py                  (all chunks; then run vilnius_facades.py --tier1)
    python scripts\\vilnius_chunk_repair.py --chunks L-1_-4

Safe to repeat (nothing left to do then). Works on the chunks as they were before the facades opened walls for shop rooms:
run `vilnius_facades.py --tier1` after it, or the rooms stay closed. Run it again after a chunk is baked anew.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import vilnius_ground_floor as gf        # noqa: E402
import vilnius_passages as vpass         # noqa: E402
import build_gv_tunnel as gv             # noqa: E402
vpt = gf.vpt

NEAR_M, FAR_M = 2.5, 6.0        # m over the ground: any wall, a whole floating building
LEAST_M = 0.12                  # m of gap that is worth a strip
HANG_M, HANG_SHARE, HANG_LEAST = 30.0, .4, 8.0   # m over the ground, part and m of its foot: a building with nothing under it
CANOPY_M = 2.5                  # a floating thing less tall than this is a roof on posts
_G = {}


class Ground(gf.Ground):
    """gf.Ground's 2 m lattice, read a terrain picture at a time instead of point by point."""

    def __init__(self, x0, y0, x1, y1):
        self.x0, self.y0 = x0, y0
        xs, ys = np.meshgrid(np.arange(x0, x1 + 2, 2.0), np.arange(y0, y1 + 2, 2.0))
        la, lo = vpt.from_local(xs, ys)
        Z = np.full(xs.shape, np.nan)
        for z in (16, 15, 14):
            m = 1 << z
            fx = (lo + 180.0) / 360.0 * m
            fy = (1.0 - np.arcsinh(np.tan(np.radians(la))) / math.pi) / 2.0 * m
            tx, ty = fx.astype(int), fy.astype(int)
            need = np.isnan(Z)
            for x, y in {(int(i), int(j)) for i, j in np.unique(np.c_[tx[need], ty[need]], axis=0)} if need.any() else ():
                k = need & (tx == x) & (ty == y)
                i = np.flatnonzero(k.ravel())[0]
                vpt.ground(float(la.ravel()[i]), float(lo.ravel()[i]))          # (reads the picture into vpt._DEM)
                a = vpt._DEM.get((z, x, y))
                if a is None:
                    continue
                h, w, _c = a.shape
                q = a[np.minimum(h - 1, ((fy[k] - y) * h).astype(int)), np.minimum(w - 1, ((fx[k] - x) * w).astype(int))]
                v = q[:, 0] * 256.0 + q[:, 1] + q[:, 2] / 256.0 - 32768.0
                Z[k] = np.where(v > -1000.0, v, np.nan)
        if np.isnan(Z).all():
            raise ValueError("no terrain height under the area")
        self.K = ~np.isnan(Z)                      # (elsewhere the last height goes on: a guess, 20 m off in places)
        for A in (Z, Z[:, ::-1], Z.T, Z.T[:, ::-1]) if np.isnan(Z).any() else ():
            for i in range(1, A.shape[1]):
                A[:, i] = np.where(np.isnan(A[:, i]), A[:, i - 1], A[:, i])
        self.Z = Z

    def known(self, xy):
        i = np.clip(((xy[:, 0] - self.x0) / 2.0).astype(int), 0, self.K.shape[1] - 1)
        j = np.clip(((xy[:, 1] - self.y0) / 2.0).astype(int), 0, self.K.shape[0] - 1)
        return self.K[j, i]


def upright_edges(P, T):
    """(tri, corner j, corner k, normal) of open, about level lower edges of upright triangles, and each triangle's building."""
    tr = P[T]
    n = np.cross(tr[:, 1] - tr[:, 0], tr[:, 2] - tr[:, 0])
    ln = np.linalg.norm(n, axis=1)
    n = n / (ln[:, None] + 1e-12)
    _u, inv = np.unique(np.round(P / .02).astype(np.int64), axis=0, return_inverse=True)
    inv = inv.ravel()
    IT = inv[T]
    J, K, O = T.ravel(), T[:, (1, 2, 0)].ravel(), T[:, (2, 0, 1)].ravel()
    a, b = IT.ravel(), IT[:, (1, 2, 0)].ravel()
    key = np.minimum(a, b).astype(np.int64) * (len(_u) + 1) + np.maximum(a, b)
    _k, back, cnt = np.unique(key, return_inverse=True, return_counts=True)
    ti = np.repeat(np.arange(len(T)), 3)
    d = np.hypot(*(P[K] - P[J])[:, :2].T)
    ok = (cnt[back.ravel()] == 1) & (np.abs(n[ti, 2]) < .3) & (ln[ti] > 1e-5) & (d >= .08) \
        & (np.abs(P[J, 2] - P[K, 2]) <= .3 * d) & (P[O, 2] >= np.minimum(P[J, 2], P[K, 2]))
    lab = np.arange(len(_u))                                       # (one building: triangles sharing corners)
    E = np.vstack([IT[:, :2], IT[:, 1:]])
    while True:
        m = np.minimum(lab[E[:, 0]], lab[E[:, 1]])
        new = lab.copy()
        np.minimum.at(new, E[:, 0], m)
        np.minimum.at(new, E[:, 1], m)
        new = new[new]
        if (new == lab).all():
            break
        lab = new
    return ti[ok], J[ok], K[ok], n, lab[IT[:, 0]]


def beneath(P, T, Q, z, step=.6):
    """The height of the nearest thing of the square under points Q (n, 2) at heights z (-1e9: nothing): roofs up to z + .4,
    walls below z - .3, in the point's metre of ground and the eight round it."""
    tr = P[T].astype(np.float32)
    n = np.cross(tr[:, 1] - tr[:, 0], tr[:, 2] - tr[:, 0])
    ln = np.linalg.norm(n, axis=1)
    level = np.abs(n[:, 2]) > .3 * ln
    o = np.floor(Q.min(0)).astype(np.int64) - 3
    W = np.ceil(Q.max(0)).astype(np.int64) + 4 - o
    qc = np.floor(Q).astype(np.int64) - o
    near = np.zeros((W[1], W[0]), bool)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            near[qc[:, 1] + dy, qc[:, 0] + dx] = True
    long = np.linalg.norm(tr - np.roll(tr, -1, 1), axis=2).max(1)
    parts = np.clip(np.maximum(np.ceil(np.sqrt(ln / 2) / step), np.ceil(long / .8)).astype(int) + 1, 2, 80)
    best = np.full(len(Q), -1e9)
    M = 2000.0                                             # (one number for a cell and a height in it)
    for sel, dz in ((level, .4), (~level, -.3)):
        found = []
        for k in np.unique(parts[sel]):
            g = np.array([(i, j) for i in range(k + 1) for j in range(k + 1 - i)]) / k
            b = np.c_[g, 1 - g.sum(1)].astype(np.float32)
            q, m = tr[sel & (parts == k)], max(1, 400000 // len(b))
            for i in range(0, len(q), m):
                p = np.einsum("gb,tbc->tgc", b, q[i:i + m]).reshape(-1, 3)
                c = np.floor(p[:, :2]).astype(np.int64) - o
                ok = (c >= 0).all(1) & (c < W).all(1)
                p, c = p[ok], c[ok]
                ok = near[c[:, 1], c[:, 0]]
                found.append((c[ok, 1] * W[0] + c[ok, 0]) * M + p[ok, 2] + 500)
        key = np.sort(np.concatenate(found)) if found else np.zeros(0)
        if not len(key):
            continue
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                cell = (qc[:, 1] + dy) * W[0] + qc[:, 0] + dx
                i = np.searchsorted(key, cell * M + z + dz + 500, side="right") - 1
                v = np.where(i >= 0, key[np.maximum(i, 0)], -1.0)
                best = np.where(np.floor(v / M) == cell, np.maximum(best, v - cell * M - 500), best)
    return best


def hanging(P, T, ti, a, b, q, gap, comp, tall):
    """Edges of buildings that hang with nothing under them (no roof, no ground) along HANG_SHARE of their foot: parts the
    city model has at the right height over a building it lacks."""
    out = np.zeros(len(ti), bool)
    far = np.flatnonzero((gap > NEAR_M) & (gap <= HANG_M) & tall & (np.ptp(P[T[ti]][:, :, 2], axis=1) > 1.2))
    if not len(far):
        return out
    Q = q[far].reshape(-1, 2)
    z = (a[far, 2][:, None] * (1 - np.linspace(0, 1, 5)) + b[far, 2][:, None] * np.linspace(0, 1, 5)).ravel()
    clear = np.median((z - beneath(P, T, Q, z)).reshape(-1, 5), 1) > NEAR_M
    far = far[clear]
    d = np.hypot(*(b - a)[:, :2].T)
    n = comp.max() + 1
    foot, up = np.bincount(comp[ti], d, n), np.bincount(comp[ti][far], d[far], n)
    out[far] = (up >= np.maximum(HANG_SHARE * foot, HANG_LEAST))[comp[ti][far]]
    return out


def goes_on(tr, n, lo, hi, a, b, nn):
    """Is there wall in the same plane right under the edge a-b?"""
    pl = np.flatnonzero((n @ nn > .99) & (np.abs((tr[:, 0] - a) @ nn) < .08) & (lo[:, 2] < min(a[2], b[2]) - .05)
                        & (lo[:, 0] < max(a[0], b[0]) + .1) & (hi[:, 0] > min(a[0], b[0]) - .1)
                        & (lo[:, 1] < max(a[1], b[1]) + .1) & (hi[:, 1] > min(a[1], b[1]) - .1))
    return sum(any(gv.inside(tr[t], a + (b - a) * f - (0, 0, .1)) for t in pl) for f in (.2, .5, .8)) >= 2


def near_line(q, xy, half):
    out = np.zeros(len(q), bool)
    for a, b in zip(xy[:-1], xy[1:]):
        d = b - a
        t = np.clip(((q - a) @ d) / max(float(d @ d), 1e-9), 0, 1)
        out |= np.hypot(*(q - (a + t[:, None] * d)).T) < half
    return out


def floating(P, T, ground, skip):
    """The edges to take down [(tri, j, k, normal)] and how many metres of them there are."""
    ti, J, K, n, comp = upright_edges(P, T)
    if not len(ti):
        return [], 0.0
    f = np.linspace(0, 1, 5)
    q = P[J][:, None, :2] * (1 - f)[None, :, None] + P[K][:, None, :2] * f[None, :, None]
    g = ground(q[..., 0], q[..., 1]).min(1)
    z = np.minimum(P[J, 2], P[K, 2])
    gap = z - g
    low, top = np.full(comp.max() + 1, 1e9), np.full(comp.max() + 1, -1e9)
    np.minimum.at(low, np.repeat(comp, 3), P[T].reshape(-1, 3)[:, 2])
    np.maximum.at(top, np.repeat(comp, 3), P[T].reshape(-1, 3)[:, 2])
    c = comp[ti]
    # (the least gap of the building: does any wall of it stand on the ground?)
    least = np.full(len(low), 1e9)
    np.minimum.at(least, c, gap)
    whole = (z < low[c] + .3) & (top[c] - low[c] >= CANOPY_M)
    take = (gap > LEAST_M) & ((gap <= NEAR_M) & ~((least[c] > 1.5) & (top[c] - low[c] < CANOPY_M)) | (gap <= FAR_M) & whole)
    take |= hanging(P, T, ti, P[J], P[K], q, gap, comp, (top[c] - low[c]) >= CANOPY_M)
    mid = q[:, 2]
    take &= ground.known(mid)
    for xy, half in skip:
        if len(mid) and take.any():
            take &= ~near_line(mid, xy, half)
    if len(mid) and take.any():
        import cv2
        for xy in _G.get("holes", ()):
            o = xy.mean(0)
            for i in np.flatnonzero(take & (np.abs(mid - o).max(1) < 200)):
                if cv2.pointPolygonTest((xy - o).astype(np.float32), tuple(map(float, mid[i] - o)), True) > -3.0:
                    take[i] = False
    if not take.any():
        return [], 0.0
    tr = P[T]
    lo, hi = tr.min(1), tr.max(1)
    out = [(i, j, k, n[i]) for i, j, k in zip(ti[take], J[take], K[take]) if not goes_on(tr, n, lo, hi, P[j], P[k], n[i])]
    return out, float(sum(math.hypot(*(P[k] - P[j])[:2]) for _i, j, k, _n in out))


def one(job):
    c, check = job
    lod2 = gf.lod2_dir()
    p = gf.chunk_path(lod2, c, whole=False)
    if not p or not p.endswith(".cdae"):
        return c, None
    src = gf.chunk_path(lod2, c)
    P, N, UV, C, T, TM, names = vpt.chunk_read(src)
    P = np.asarray(P, np.float64)
    a, b = P[:, :2].min(0) - 4, P[:, :2].max(0) + 4
    try:
        ground = Ground(*a, *b)
    except ValueError:
        return c, None
    E, metres = floating(P, T, ground, _G["skip"])
    # (what hangs over a gate that is open already hangs there on purpose: it went down and was cut open again every run)
    free = [g["bb"] for g in _G["gates"] if (g["bb"][2] > a[0]) & (g["bb"][0] < b[0]) & (g["bb"][3] > a[1]) & (g["bb"][1] < b[1])
            and not vpt.blocking(P, T, g)]
    if E and free:
        mid = np.array([(P[j, :2] + P[k, :2]) / 2 for _i, j, k, _n in E])
        fb = np.array(free, np.float64)
        over = ((mid[:, None] > fb[None, :, :2]) & (mid[:, None] < fb[None, :, 2:4])).all(2).any(1)
        E = [e for e, o in zip(E, over) if not o]
        metres = float(sum(np.hypot(*(P[j, :2] - P[k, :2])) for _i, j, k, _n in E))
    n_edges = len(E)
    if E:
        add, _done = gv.walls_down(P, N, UV, C, T, TM, lambda q: ground(q[:, 0], q[:, 1]) - .18, E=E)
        if add is not None:
            P2, N2, UV2, C2, T2, TM2 = add
            T = np.vstack([T, T2 + len(P)])
            P, N, UV = np.vstack([P, P2]), np.vstack([N, N2]), np.vstack([UV, UV2])
            C = None if C is None else np.vstack([C, C2])
            TM = np.concatenate([TM, TM2]).astype(np.int32)
    gates = [g for g in _G["gates"] if (g["bb"][2] > a[0]) & (g["bb"][0] < b[0]) & (g["bb"][3] > a[1]) & (g["bb"][1] < b[1])]
    hit = [g for g in gates if vpt.blocking(P, T, g)]
    if hit:
        P, N, UV, C, T, TM, _n = vpt.chunk_cut(P, N, UV, C, T, TM, hit, vpt._touching(gates, hit))
        P = np.asarray(P, np.float64)
    left = sum(bool(vpt.blocking(P, T, g)) for g in hit)
    got = {"edges": n_edges, "m": metres, "gates": len(hit), "left": left, "tris": len(T)}
    if check or not (n_edges or hit):
        return c, got
    import cdae
    raw = cdae.encode(P.astype(np.float32), T.astype(np.int32), normals=np.asarray(N, np.float32), uvs=np.asarray(UV, np.float32),
                      material=names, tri_materials=np.asarray(TM, np.int32), colors=C, close=False, split_drawn=len(P) > cdae.VERTS_MAX)
    keep = os.path.join(_G["backup"], os.path.basename(p))
    os.makedirs(_G["backup"], exist_ok=True)
    if not os.path.exists(keep):
        with open(src, "rb") as f, open(keep + ".tmp", "wb") as o:
            o.write(f.read())
        os.replace(keep + ".tmp", keep)
    with open(p + ".tmp", "wb") as f:
        f.write(raw)
    os.replace(p + ".tmp", p)
    got["wrote"] = True
    for t in vpt._temp_dirs():                     # (the engine's own copy of the older chunk would be shown instead)
        q = os.path.join(t, os.path.basename(p))
        if os.path.isfile(q):
            os.replace(q, q + ".old")
    return c, got


def setup(backup):
    cs = vpt.corridors(log=lambda *_a: None)
    for c in cs:
        c["bb"] = vpt.bbox_of(c, 2.0)
    skip = []                                      # (over a road tunnel the walls end where they do on purpose)
    for ps in vpass.load(os.path.join(vpt.data_dir(), "vilnius_passages.json")):
        if ps.get("cls") in vpass.MAJOR or float(ps.get("h", 0)) < vpass.H_MINOR:
            q = np.asarray(ps["pts"], np.float64)
            skip.append((np.column_stack(vpt.to_local(q[:, 1], q[:, 0])), float(ps["half"]) + 2.0))
    skip.append((np.array([gv.xy(0, -60), gv.xy(0, 400)]), 45.0))
    # (nor over the hand-made models' own tunnels and decks)
    import json as _json
    with open(os.path.join(gf.lod2_dir(), "terrain_holes.json"), encoding="utf-8") as f:
        for h in _json.load(f)["holes"]:
            q = np.asarray(h["poly"], np.float64)
            xy = np.column_stack(vpt.to_local(q[:, 0], q[:, 1]))
            _G.setdefault("holes", []).append(xy)
    gv.REACH = max(gv.REACH, HANG_M + 1)           # (which edges go down is decided here)
    _G.update(gates=cs, skip=skip, backup=backup)


def main():
    from multiprocessing import Pool
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="count, change nothing")
    ap.add_argument("--chunks", help="only these (X_Y a 250 m one, LX_Y a 500 m one)")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--backup", default=os.path.join(os.path.dirname(HERE), "_backup_before_claude_fixes", "round_chunk_repair"))
    ap.add_argument("--done", help="a file with the chunks done so far: goes on after a break")
    a = ap.parse_args()
    t0 = time.time()
    setup(a.backup)
    chunks = [c.strip() for c in a.chunks.split(",")] if a.chunks else sorted(gf.chunk_list(gf.lod2_dir()))
    done = set()
    if a.done and os.path.isfile(a.done):
        with open(a.done, encoding="utf-8") as f:
            done = {json.loads(line)[0] for line in f if line.strip()}
    chunks = [c for c in chunks if c not in done]
    tot = {"edges": 0, "m": 0.0, "gates": 0, "left": 0, "wrote": 0}
    with Pool(max(1, min(a.jobs, len(chunks) or 1)), initializer=setup, initargs=(a.backup,), maxtasksperchild=40) as pool:
        for k, (c, got) in enumerate(pool.imap_unordered(one, [(c, a.check) for c in chunks]), 1):
            for q in tot:
                tot[q] += (got or {}).get(q, 0)
            if a.done:
                with open(a.done, "a", encoding="utf-8") as f:
                    f.write(json.dumps([c, got]) + "\n")
            if k % 25 == 0 or k == len(chunks):
                dt = time.time() - t0
                print(f"[repair] {k} of {len(chunks)} squares, {tot['m'] / 1000:.1f} km of wall taken to the ground, {tot['gates']} gates "
                      f"opened, {dt:.0f} s, about {dt / k * (len(chunks) - k) / 60:.0f} min left", flush=True)
    print(f"[repair] {'would change' if a.check else 'changed'}: {tot}")


if __name__ == "__main__":
    main()
