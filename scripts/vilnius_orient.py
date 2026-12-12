"""Face winding for one Pastatai_3D building, before it is merged into a bake chunk (no bpy: testable anywhere).

Why (2026-12-09): the chunk bake used to weld the whole chunk and then call bmesh.ops.recalc_face_normals on it. Where
buildings touch or a building has a few non-manifold edges, Blender's guess turned whole walls (and sometimes roofs)
inside out: walls then showed only from inside (the building looked hollow, its far walls seen through the near ones)
and inverted roofs were deleted with the floors (normal.z < -0.5). Measured on the 836 baked chunks: 617 buildings in
212 chunks, e.g. bld_320877 on Tilto g. (all 6,876 m2 of walls inverted).

The source meshes are already wound outward (38,932 of 38,939 buildings); 5 are wholly inverted and 2 mixed. So keep
the source winding and only fix what is wrong, per building:
  1. weld the corners (1 cm) and walk the faces across edges that join exactly two faces, making each patch's winding
     agree with its first face;
  2. flip each patch whose signed volume (about the building's centre) is negative.
Only the order of a triangle's corners changes; vertices and the triangle count stay the same.
"""
import collections

import numpy as np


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
        m = patch == p
        if vol[m].sum() < 0:
            flip[m] = ~flip[m]
    out = T.copy()
    out[flip, 1], out[flip, 2] = T[flip, 2], T[flip, 1]
    return [tuple(map(int, t)) for t in out]
