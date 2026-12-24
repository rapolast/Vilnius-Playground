"""Vilnius: the driveable gates and passages cut through the buildings' collision, on the server (2026-12-23).

A road tile's building collision ("bldcol") is a solid prism per building: it stood across every gate arch and courtyard
passage. scripts/vilnius_passthroughs.py used to cut finished tiles and the game swapped its copies in by the mesh's hash
(vilniuspassthroughs.lua), so after every change that rebuilt a tile its arches were solid until the script ran again.
Now the same script only writes the corridors (data/lithuania/passages/vilnius_gates.json) and each tile is built with
them open. Also in that file: "lifts", ground a building stands on that is not its own base - the Gelezinio Vilko tunnel
(scripts/build_gv_tunnel.py): its two car parks and offices reached 7 m down through the carriageways.

Off: BNE_VILNIUS_GATES=0. Without the file nothing changes.
"""
import hashlib
import json
import logging
import math
import os
import sys

import numpy as np

log = logging.getLogger("earthd.vilniusgates")
R_E = 6378137.0
_REL = ("data", "lithuania", "passages", "vilnius_gates.json")
_CACHE = {"path": None, "mtime": None, "data": None}
CAR_HALF, CAR_Z0, CAR_Z1 = .95, .4, 1.9


def path():
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.environ.get("BNE_VILNIUS_ROOT") or os.path.join(here, "..", "..")
    return os.environ.get("BNE_VILNIUS_GATES_FILE") or os.path.join(root, *_REL)


def on():
    return os.environ.get("BNE_VILNIUS_GATES", "1").strip() != "0"


def load():
    """The file's content with its corridors' boxes ("bb") as an array, or None."""
    c, p = _CACHE, path()
    try:
        mt = os.stat(p).st_mtime_ns
    except OSError:
        return None
    if c["path"] != p or c["mtime"] != mt:
        try:
            with open(p, encoding="utf-8") as f:
                d = json.load(f)
            for g in d.get("gates", []):
                g["test_xy"] = np.asarray(g["test_xy"], np.float64)
                g["boxes"] = [tuple(b) for b in g["boxes"]]
            d["bb"] = np.array([_bbox(g) for g in d.get("gates", [])], np.float64).reshape(-1, 4)
        except Exception as ex:
            log.warning("vilniusgates: cannot read %s: %s", p, ex)
            d = None
        c["path"], c["mtime"], c["data"] = p, mt, d
    return c["data"]


def key():
    """A short hash of the file ('' without it), for revisit.code_key."""
    if not on():
        return ""
    try:
        with open(path(), "rb") as f:
            return hashlib.sha1(f.read()).hexdigest()[:12]
    except OSError:
        return ""


def _bbox(g):
    b = np.array([[x[0], x[1]] for x in g["boxes"]] + [[x[2], x[3]] for x in g["boxes"]], np.float64)
    r = 2.0 * max(x[4] for x in g["boxes"]) + 2.0
    return b[:, 0].min() - r, b[:, 1].min() - r, b[:, 0].max() + r, b[:, 1].max() + r


def _to_local(frame, x, y):
    import vilnius_classifier as vc
    la, lo, _ = frame.enu_to_geodetic(x, y, np.zeros(len(x)))
    return np.column_stack((np.radians(np.asarray(lo) - vc.ORIGIN_LON) * R_E * math.cos(math.radians(vc.ORIGIN_LAT)),
                            np.radians(np.asarray(la) - vc.ORIGIN_LAT) * R_E))


def _affine(frame, P, x0, y0):
    """(to, back, dz): tile metres -> vilnius_classifier's local metres over the mesh's extent, as an affine map."""
    lo, hi = P[:, :2].min(0) - 1.0, P[:, :2].max(0) + 1.0
    c = np.array([(lo[0], lo[1]), (hi[0], lo[1]), (lo[0], hi[1]), (hi[0], hi[1]), tuple((lo + hi) / 2)])
    L = _to_local(frame, c[:, 0] + x0, c[:, 1] + y0)
    A, *_ = np.linalg.lstsq(np.c_[c, np.ones(5)], L, rcond=None)
    M, t = A[:2], A[2]
    inv = np.linalg.inv(M)
    mid = c[4:5]
    dz = float(np.asarray(frame.enu_to_geodetic(mid[:, 0] + x0, mid[:, 1] + y0, np.zeros(1))[2])[0])
    return (lambda q: q @ M + t), (lambda q: (q - t) @ inv), dz     # (dz: the frame's height 0 over the sea)


def _in_poly(p, poly):
    x, y, ins, j = p[:, 0], p[:, 1], np.zeros(len(p), bool), len(poly) - 1
    for i in range(len(poly)):
        (xa, ya), (xb, yb) = poly[j], poly[i]
        if ya != yb:
            ins ^= ((ya > y) != (yb > y)) & (x < xa + (y - ya) / (yb - ya) * (xb - xa))
        j = i
    return ins


def lift(P, T, lifts):
    """Buildings standing over a lift's outline get their base raised to its height: P changed in place, the number of
    corners raised. A building is one connected solid; it counts when a tenth of its base's area, or a corner, is over it."""
    n = 0
    if not lifts or not len(T):
        return 0
    comp = None
    for l_ in lifts:
        poly, z = np.asarray(l_["poly"], np.float64), float(l_["z"])
        lo, hi = poly.min(0) - 100.0, poly.max(0) + 100.0
        near = ((P[:, :2] > lo) & (P[:, :2] < hi)).all(1)
        if not near.any():
            continue
        if comp is None:
            comp = _components(P, T)
        for c in np.unique(comp[near & (P[:, 2] < z)]):
            v = np.flatnonzero(comp == c)
            if P[v, 2].max() < z + 1.0:             # (something wholly under the roof: none of ours)
                continue
            t = P[T[comp[T[:, 0]] == c]][:, :, :2]
            w = np.array([(1, 0, 0), (0, 1, 0), (0, 0, 1), (.5, .5, 0), (0, .5, .5), (.5, 0, .5), (1 / 3, 1 / 3, 1 / 3),
                          (.8, .1, .1), (.1, .8, .1), (.1, .1, .8), (.6, .3, .1), (.1, .6, .3), (.3, .1, .6)])
            s = np.einsum("kj,tjd->tkd", w, t).reshape(-1, 2)
            if not _in_poly(s, poly).any():
                continue
            low = v[P[v, 2] < z]
            P[low, 2] = z
            n += len(low)
    return n


def _components(P, T):
    _u, inv = np.unique(np.round(P / .02).astype(np.int64), axis=0, return_inverse=True)
    inv = inv.ravel()
    lab = np.arange(inv.max() + 1)
    E = np.vstack([inv[T[:, [0, 1]]], inv[T[:, [1, 2]]]])
    while True:
        m = np.minimum(lab[E[:, 0]], lab[E[:, 1]])
        new = lab.copy()
        np.minimum.at(new, E[:, 0], m)
        np.minimum.at(new, E[:, 1], m)
        new = new[new]
        if (new == lab).all():
            return lab[inv]
        lab = new


def cut_collider(frame, mesh, x0, y0):
    """buildings.collision_mesh's (P, UV, T, M, MATERIALS, C) in tile metres (origin x0, y0 in frame) with the gates
    open; the same mesh when none is near. Any trouble leaves it as it was."""
    if mesh is None or not on():
        return mesh
    d = load()
    if not d or not (len(d["bb"]) or d.get("lifts")):
        return mesh
    try:
        return _cut(d, frame, mesh, x0, y0)
    except Exception as ex:                         # (never lose a tile's collision over a gate)
        log.warning("vilniusgates: %s: %s", type(ex).__name__, ex)
        return mesh


def _cut(d, frame, mesh, x0, y0):
    P, UV, T, M, mats, C = mesh
    P0 = np.asarray(P, np.float64)
    T = np.asarray(T, np.int64).reshape(-1, 3)
    if not len(T):
        return mesh
    to, back, dz = _affine(frame, P0, x0, y0)
    L = np.column_stack((to(P0[:, :2]), P0[:, 2] + dz))
    lo, hi = L[:, :2].min(0), L[:, :2].max(0)
    raised = lift(L, T, [q for q in d.get("lifts", []) if (np.max(q["poly"], 0) > lo).all() and (np.min(q["poly"], 0) < hi).all()])
    bb = d["bb"]
    near = np.flatnonzero((bb[:, 2] >= lo[0]) & (bb[:, 0] <= hi[0]) & (bb[:, 3] >= lo[1]) & (bb[:, 1] <= hi[1])) if len(bb) else []
    gates = [d["gates"][i] for i in near]
    vpt = _tools()
    hit = [g for g in gates if vpt.blocking(L, T, g)]
    if not hit:
        if raised:
            return np.column_stack((P0[:, :2], L[:, 2] - dz)).astype(np.asarray(P).dtype), UV, mesh[2], M, mats, C
        return mesh
    C = np.asarray(C)
    V = np.hstack([L, np.asarray(UV, np.float64), C.astype(np.float64)])[T].reshape(-1, 5 + C.shape[1])
    V = np.hstack([V, np.repeat(np.asarray(M, np.float64), 3)[:, None], np.zeros((len(V), 1))])
    for g in gates:
        g["bb"] = _bbox(g)
    V, T2, _n = vpt.cut_all(V, np.arange(len(V)).reshape(-1, 3), hit, vpt._touching(gates, hit))
    used, T2 = np.unique(T2, return_inverse=True)
    T2 = T2.reshape(-1, 3)
    V = V[used]
    P2 = np.column_stack((back(V[:, :2]), V[:, 2] - dz))
    k = 5 + C.shape[1]
    return (P2.astype(np.asarray(P).dtype), V[:, 3:5].astype(np.asarray(UV).dtype), T2.astype(np.asarray(mesh[2]).dtype),
            np.rint(V[T2[:, 0], k]).astype(np.asarray(M).dtype), mats,
            np.clip(np.rint(V[:, 5:k]), 0, 255).astype(C.dtype))


def _tools():
    """scripts/vilnius_passthroughs.py: the car's box test and the cut."""
    try:
        import vilnius_passthroughs as vpt
    except ImportError:
        sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
        import vilnius_passthroughs as vpt
    return vpt
