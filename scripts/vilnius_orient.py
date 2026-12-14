"""Face winding for one Pastatai_3D building, before it is merged into a bake chunk (no bpy: testable anywhere).

P2-A upgrade (per-triangle external raycast for open/non-manifold shells):
  1. Weld corners (1 cm) and walk faces across manifold edges (count == 2), making each connected patch internally consistent.
  2. For closed, watertight 2-manifold patches: flip if signed volume < 0 (Gauss's divergence theorem).
  3. For open or non-manifold patches (e.g. Cathedral portico/colonnade, roof vaults, recessed podiums, curtain walls):
     test each triangle individually with vectorized Moller-Trumbore external raycast visibility against the building's
     full triangle set. If -normal escapes to open sky while +normal hits the interior, flip that triangle outward!
"""
import collections

import numpy as np


def _ray_hit_count(orig: np.ndarray, direction: np.ndarray, v0: np.ndarray, e1: np.ndarray, e2: np.ndarray,
                   self_idx: int, bmin: np.ndarray | None = None, bmax: np.ndarray | None = None,
                   t_min: float = 0.02) -> int:
    """Vectorized Moller-Trumbore ray-triangle hit count with fast AABB slab pre-filter."""
    if bmin is not None and bmax is not None and len(v0) > 64:
        # Fast ray-AABB slab test
        inv_d = np.where(np.abs(direction) > 1e-9, 1.0 / np.where(np.abs(direction) > 1e-9, direction, 1.0), 1e12)
        t1 = (bmin - orig) * inv_d
        t2 = (bmax - orig) * inv_d
        tmin = np.maximum.reduce(np.minimum(t1, t2), axis=1)
        tmax = np.minimum.reduce(np.maximum(t1, t2), axis=1)
        cand = (tmax >= np.maximum(tmin, t_min))
        if 0 <= self_idx < len(cand):
            cand[self_idx] = False
        if not cand.any():
            return 0
        v0 = v0[cand]
        e1 = e1[cand]
        e2 = e2[cand]
        self_idx = -1

    pvec = np.cross(direction, e2)
    det = np.einsum("ij,ij->i", e1, pvec)
    valid = np.abs(det) > 1e-9
    if not valid.any():
        return 0
    inv_det = np.where(valid, 1.0 / np.where(valid, det, 1.0), 0.0)
    tvec = orig - v0
    u = np.einsum("ij,ij->i", tvec, pvec) * inv_det
    qvec = np.cross(tvec, e1)
    v = np.einsum("j,ij->i", direction, qvec) * inv_det
    t = np.einsum("ij,ij->i", e2, qvec) * inv_det
    hit = valid & (u >= 0.0) & (v >= 0.0) & (u + v <= 1.0) & (t > t_min)
    if 0 <= self_idx < len(hit):
        hit[self_idx] = False
    return int(hit.sum())


def _orient_open_patch_raycast(P: np.ndarray, patch_indices: np.ndarray, flip: np.ndarray) -> None:
    """Per-triangle external raycast escape test on an open/non-manifold patch (mutates `flip`)."""
    v0 = P[:, 0]
    e1 = P[:, 1] - v0
    e2 = P[:, 2] - v0
    cr = np.cross(e1, e2)
    area2 = np.linalg.norm(cr, axis=1)
    bmin = P.min(axis=1)
    bmax = P.max(axis=1)

    for fi in patch_indices:
        a2 = float(area2[fi])
        if a2 <= 1e-6:
            continue
        n = cr[fi] / a2
        if flip[fi]:
            n = -n
        cent = P[fi].mean(axis=0)
        h_pos = _ray_hit_count(cent + 0.05 * n, n, v0, e1, e2, int(fi), bmin, bmax)
        h_neg = _ray_hit_count(cent - 0.05 * n, -n, v0, e1, e2, int(fi), bmin, bmax)
        if (h_neg == 0 and h_pos > 0) or (h_neg % 2 == 0 and h_pos % 2 == 1):
            flip[fi] = ~flip[fi]


def fix_open_component_winding(pos: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """Return boolean flip mask for any inward-facing triangles on open/non-manifold building components.

    Groups triangles into connected building components (5 cm vertex weld) and runs per-triangle
    external raycast escape on every component that has open or non-manifold edges.
    """
    n_tris = len(tris)
    if n_tris == 0:
        return np.zeros(0, dtype=bool)
    V = np.asarray(pos, dtype=np.float64)[:, :3]
    T = np.asarray(tris, dtype=np.int64).reshape(-1, 3)
    _, weld = np.unique(np.round(V / 0.05).astype(np.int64), axis=0, return_inverse=True)
    W = weld.ravel()[T]

    parent = np.arange(len(V), dtype=np.int64)
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for a, b, c in W:
        union(a, b)
        union(b, c)

    comps = collections.defaultdict(list)
    for ti, (a, _, _) in enumerate(W):
        comps[find(a)].append(ti)

    flip_all = np.zeros(n_tris, dtype=bool)
    for tidxs in comps.values():
        if len(tidxs) < 4:
            continue
        idx_arr = np.asarray(tidxs, dtype=np.int64)
        # Check if component has open or non-manifold edges
        ec = collections.Counter()
        for a, b, c in W[idx_arr]:
            for u, v in ((a, b), (b, c), (c, a)):
                ec[(u, v) if u < v else (v, u)] += 1
        if all(cnt == 2 for cnt in ec.values()):
            continue
        P_comp = V[T[idx_arr]]
        local_flip = np.zeros(len(idx_arr), dtype=bool)
        _orient_open_patch_raycast(P_comp, np.arange(len(idx_arr), dtype=np.int64), local_flip)
        if local_flip.any():
            flip_all[idx_arr[local_flip]] = True
    return flip_all


def orient(verts, tris):
    """tris (list of (a, b, c)) re-wound outward for the building `verts`; same length and order as given."""
    if not len(tris):
        return list(tris)
    V = np.asarray(verts, np.float64)[:, :3]
    T = np.asarray(tris, np.int64).reshape(-1, 3)
    _, weld = np.unique(np.round(V / 0.01).astype(np.int64), axis=0, return_inverse=True)
    W = weld.ravel()[T]
    good = (W[:, 0] != W[:, 1]) & (W[:, 1] != W[:, 2]) & (W[:, 0] != W[:, 2])
    edges = collections.defaultdict(list)          # undirected welded edge -> [(face, a->b as wound)]
    for f in np.nonzero(good)[0]:
        a, b, c = W[f]
        for u, v in ((a, b), (b, c), (c, a)):
            edges[(u, v) if u < v else (v, u)].append((f, u < v))
    flip = np.zeros(len(T), bool)
    patch = np.full(len(T), -1, np.int64)
    n_patch = 0
    for start in np.nonzero(good)[0]:
        if patch[start] >= 0:
            continue
        patch[start] = n_patch
        stack = [start]
        while stack:
            f = stack.pop()
            a, b, c = W[f]
            for u, v in ((a, b), (b, c), (c, a)):
                key = (u, v) if u < v else (v, u)
                lst = edges[key]
                if len(lst) != 2:
                    continue
                g, g_fwd = lst[1] if lst[0][0] == f else lst[0]
                if patch[g] >= 0:
                    continue
                f_fwd = (u < v) != bool(flip[f])          # f's direction along key after its own flip
                # consistent neighbours run a shared edge in opposite directions
                flip[g] = (g_fwd == f_fwd)
                patch[g] = n_patch
                stack.append(g)
        n_patch += 1
    P = V[T]
    centre = V.mean(axis=0)
    A, B, C = P[:, 0] - centre, P[:, 1] - centre, P[:, 2] - centre
    vol = np.einsum("ij,ij->i", A, np.cross(B, C))
    vol = np.where(flip, -vol, vol)

    for p in range(n_patch):
        p_idx = np.nonzero(patch == p)[0]
        if not len(p_idx):
            continue
        pec = collections.Counter()
        for f in p_idx:
            a, b, c = W[f]
            for u, v in ((a, b), (b, c), (c, a)):
                pec[(u, v) if u < v else (v, u)] += 1
        is_closed_manifold = all(cnt == 2 for cnt in pec.values())
        if is_closed_manifold:
            if vol[p_idx].sum() < 0:
                flip[p_idx] = ~flip[p_idx]
        else:
            _orient_open_patch_raycast(P, p_idx, flip)

    out = T.copy()
    out[flip, 1], out[flip, 2] = T[flip, 2], T[flip, 1]
    return [tuple(map(int, t)) for t in out]
