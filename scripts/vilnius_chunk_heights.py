#!/usr/bin/env python3
"""Photo buildings back at the city model's own height (2026-12-23: Halės turgus hung 7 m over the street).

The bake (bake_vilnius_lod2_textures.py) set every building on our LiDAR ground at its centre. Where that ground is false
(a roof or a yard deck taken for ground, a slope, a pit) the whole building went up or down with it. The city model's heights
are absolute; against the city's 2025 survey its roofs are right to 0.2 m, and of 3,172 buildings moved by more than
1.5 m the moved height was the better one for 22. So every building standing more than LEAST_M off its own height goes back.

How far a building is off is read from its own corners in the square, so a second run finds nothing. Afterwards run
vilnius_chunk_repair.py (walls down to the ground), build_gv_tunnel.py and vilnius_facades.py --tier1, in this order.

  python scripts/vilnius_chunk_heights.py --check      count, change nothing
  python scripts/vilnius_chunk_heights.py              the installed squares (originals kept in --backup)
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, os.path.join(os.path.dirname(HERE), "server")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import vilnius_ground_floor as gf  # noqa: E402
import vilnius_passthroughs as vpt  # noqa: E402

LEAST_M = 1.5                    # m off its own height that is worth moving a building
SAME_M = 0.03                    # a corner is the same one within this
_B = {}


def source(cache):
    """{square: [(id, corners (n, 3), lowest z)]} of the city model's buildings, by the square of their centre."""
    if os.path.isfile(cache):
        with np.load(cache) as z:
            ids, off, v, sq = z["ids"], z["off"], z["v"], z["sq"]
    else:
        root = os.path.join(os.path.dirname(vpt.terrarium_dir()), "pastatai_3d", "meshes")
        ids, vs = [], []
        for f in sorted(glob.glob(os.path.join(root, "*.obj"))):
            with open(f, encoding="utf-8") as h:
                blocks = ("\n" + h.read()).split("\no ")[1:]
            for b in blocks:
                ls = b.split("\n")
                q = np.array([s.split()[1:4] for s in ls[1:] if s[:2] == "v "], np.float64)
                if len(q):
                    ids.append(ls[0].strip())
                    vs.append((q, q[:, :2].mean(0)))
        off = np.cumsum([0] + [len(q) for q, _c in vs])
        v, sq = np.vstack([q for q, _c in vs]), np.array([c for _q, c in vs])
        ids = np.array(ids)
        np.savez(cache + ".tmp.npz", ids=ids, off=off, v=v, sq=sq)
        os.replace(cache + ".tmp.npz", cache)
    return ids, off, v, sq


def weld(P, T, tol=.012):
    """Each triangle's body: triangles that share corners."""
    _u, inv = np.unique(np.round(P / tol).astype(np.int64), axis=0, return_inverse=True)
    IT = inv.ravel()[T]
    lab = np.arange(len(_u))
    E = np.vstack([IT[:, :2], IT[:, 1:]])
    while True:
        m = np.minimum(lab[E[:, 0]], lab[E[:, 1]])
        new = lab.copy()
        np.minimum.at(new, E[:, 0], m)
        np.minimum.at(new, E[:, 1], m)
        new = new[new]
        if (new == lab).all():
            return np.unique(lab[IT[:, 0]], return_inverse=True)[1].ravel()
        lab = new


class Corners:
    """The square's corners by their place on the map."""

    def __init__(self, P):
        self.P, self.o = P, np.floor(P[:, :2].min(0)) - 1
        k = self.key(np.floor((P[:, :2] - self.o) / .1).astype(np.int64))
        self.order = np.argsort(k, kind="stable")
        self.k = k[self.order]

    @staticmethod
    def key(c):
        return c[..., 0] * 1000003 + c[..., 1]

    def at(self, xy):
        """(row of xy, corner) pairs within SAME_M on the map."""
        c = np.floor((xy - self.o) / .1).astype(np.int64)
        a, b = [], []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                k = self.key(c + (dx, dy))
                lo, hi = np.searchsorted(self.k, k), np.searchsorted(self.k, k, side="right")
                n = hi - lo
                r = np.repeat(np.arange(len(xy)), n)
                a.append(r)
                b.append(self.order[np.repeat(lo, n) + np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)])
        a, b = np.concatenate(a), np.concatenate(b)
        ok = np.abs(self.P[b, :2] - xy[a]).max(1) <= SAME_M
        return a[ok], b[ok]


def shift_of(co, q):
    """(how far the building stands off its own height, its share of corners found there), or None."""
    up = np.unique(np.round(q[q[:, 2] > q[:, 2].min() + 1.0], 2), axis=0)
    if len(up) < 3:
        return None
    a, b = co.at(up[:, :2])
    if not len(a):
        return None
    d = co.P[b, 2] - up[a, 2]
    bins = np.round(d / .04).astype(int)
    best = None
    for k in np.unique(bins):
        n = len(np.unique(a[np.abs(d - k * .04) <= .05]))
        if best is None or n > best[0] or (n == best[0] and abs(k) < abs(best[1])):
            best = (n, k)
    near = np.abs(d - best[1] * .04) <= .05
    return float(np.median(d[near])), best[0] / len(up)


def lift(P, T, L, blds):
    """(metres each triangle goes up, [(id, metres, triangles)]) for the buildings of one square."""
    co = Corners(P)
    size = np.bincount(L)
    got = {}
    for i, q in blds:
        s = shift_of(co, q)
        if s is not None and s[1] >= .5:
            got[i] = (s[0], q)
    move, done = np.zeros(len(T)), []
    if not any(abs(d) > LEAST_M for d, _q in got.values()):
        return move, done
    # whose is each corner: the building with a corner there, at its height
    own = np.full(len(P), -1)
    names = list(got)
    for j, i in enumerate(names):
        d, q = got[i]
        a, b = co.at(q[:, :2])
        hit = np.abs(P[b, 2] - (q[a, 2] + d)) <= .06
        own[b[hit]] = j
    votes = own[T]
    n = len(names)
    tab = np.zeros((len(size), n + 1), np.int32)
    for k in range(3):
        np.add.at(tab, (L, votes[:, k]), 1)               # (-1 lands in the last column)
    named = tab[:, :n].sum(1)
    chief = tab[:, :n].argmax(1)
    pure = (named > 0) & (tab[np.arange(len(size)), chief] >= .9 * np.maximum(named, 1))
    who = np.where(pure[L], chief[L], -1)
    mixed = ~pure[L] & (named[L] > 0)                      # (several buildings in one body: corner by corner)
    for j in range(n):
        who[mixed & ((votes == j).sum(1) >= 2)] = j
    for j, i in enumerate(names):
        d = got[i][0]
        if abs(d) > LEAST_M:
            m = who == j
            if m.any():
                move[m] = -d
                done.append((i, round(-d, 2), int(m.sum())))
    return move, done


def moved(P, N, UV, C, T, move):
    """The square with its triangles taken up or down; a corner that two of them pull apart is doubled."""
    key = np.round(move * 1000).astype(np.int64)
    pairs, inv = np.unique(np.stack([T.ravel(), np.repeat(key, 3)], 1), axis=0, return_inverse=True)
    v = pairs[:, 0]
    P2 = P[v].copy()
    P2[:, 2] += pairs[:, 1] / 1000.0
    return P2, N[v], UV[v], None if C is None else C[v], inv.reshape(-1, 3)


def one(job):
    c, check = job
    lod2 = gf.lod2_dir()
    p = gf.chunk_path(lod2, c, whole=False)
    if not p or not p.endswith(".cdae"):
        return c, None
    ids, off, v, sq = _B["src"]
    x0, y0, s = gf.chunk_box(c)
    at = np.flatnonzero((sq[:, 0] >= x0) & (sq[:, 0] < x0 + s) & (sq[:, 1] >= y0) & (sq[:, 1] < y0 + s))
    if not len(at):
        return c, []
    src = gf.chunk_path(lod2, c)
    P, N, UV, C, T, TM, names = vpt.chunk_read(src)
    P = np.asarray(P, np.float64)
    move, done = lift(P, T, weld(P, T), [(str(ids[i]), v[off[i]:off[i + 1]]) for i in at])
    if check or not done:
        return c, done
    P, N, UV, C, T = moved(P, np.asarray(N), np.asarray(UV), C, T, move)
    import cdae
    raw = cdae.encode(P.astype(np.float32), T.astype(np.int32), normals=np.asarray(N, np.float32), uvs=np.asarray(UV, np.float32),
                      material=names, tri_materials=np.asarray(TM, np.int32), colors=C, close=False, split_drawn=len(P) > cdae.VERTS_MAX)
    os.makedirs(_B["backup"], exist_ok=True)
    keep = os.path.join(_B["backup"], os.path.basename(p))
    if not os.path.exists(keep):
        with open(src, "rb") as f, open(keep + ".tmp", "wb") as o:
            o.write(f.read())
        os.replace(keep + ".tmp", keep)
    with open(p + ".tmp", "wb") as f:
        f.write(raw)
    os.replace(p + ".tmp", p)
    for t in vpt._temp_dirs():                             # (the engine's own copy of the older square would be shown instead)
        q = os.path.join(t, os.path.basename(p))
        if os.path.isfile(q):
            os.replace(q, q + ".old")
    return c, done


def setup(backup, cache):
    _B.update(backup=backup, src=source(cache))


def main():
    from multiprocessing import Pool
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="count, change nothing")
    ap.add_argument("--chunks", help="only these (X_Y a 250 m one, LX_Y a 500 m one)")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--backup", default=os.path.join(os.path.dirname(HERE), "_backup_before_claude_fixes", "round_heights", "chunks"))
    ap.add_argument("--done", help="a file with the squares done so far: goes on after a break")
    a = ap.parse_args()
    cache = os.path.join(os.path.dirname(vpt.terrarium_dir()), "pastatai_3d", "corners.npz")
    source(cache)
    t0 = time.time()
    chunks = [c.strip() for c in a.chunks.split(",")] if a.chunks else sorted(gf.chunk_list(gf.lod2_dir()))
    had = set()
    if a.done and os.path.isfile(a.done):
        with open(a.done, encoding="utf-8") as f:
            had = {json.loads(line)[0] for line in f if line.strip()}
    chunks = [c for c in chunks if c not in had]
    tot = [0, 0, 0]
    with Pool(max(1, min(a.jobs, len(chunks) or 1)), initializer=setup, initargs=(a.backup, cache), maxtasksperchild=60) as pool:
        for k, (c, got) in enumerate(pool.imap_unordered(one, [(c, a.check) for c in chunks]), 1):
            if got:
                tot[0] += 1
                tot[1] += len(got)
                tot[2] += sum(d < 0 for _i, d, _n in got)
            if a.done:
                with open(a.done, "a", encoding="utf-8") as f:
                    f.write(json.dumps([c, got]) + "\n")
            if k % 50 == 0 or k == len(chunks):
                dt = time.time() - t0
                print(f"[heights] {k} of {len(chunks)} squares, {tot[1]} buildings, {dt:.0f} s, about {dt / k * (len(chunks) - k) / 60:.0f} min left", flush=True)
    print(f"[heights] {'would move' if a.check else 'moved'} {tot[1]} buildings in {tot[0]} squares: {tot[2]} down, {tot[1] - tot[2]} up")


if __name__ == "__main__":
    main()
