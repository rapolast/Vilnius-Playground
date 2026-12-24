#!/usr/bin/env python3
"""Karaliaus Mindaugo tiltas: the steel of Rapolas's own model (custom buildings/MindaugasBridge.obj) on the map's deck.

The game keeps its road deck there (collision, markings, traffic); the arches, hangers, guard rails and stairs come from
the model. Its own road, walks, banks and river stay out: the map has the measured ones.
What the map invents at this bridge (river piers, an arch under the deck, one flight of stairs) is taken out by the
"mindaugo_tiltas" rules in data/lithuania/landmarks/vilnius_landmark_roads.json (server/vilniuslandmarks.py).

  python scripts/build_mindaugas_bridge.py --check     build and count, write nothing
  python scripts/build_mindaugas_bridge.py             install (safe to repeat); the next start of the game shows it

Frame while building: s = m north along the road from A, t = m to the left (west) of the deck's middle, z absolute.
The model is not to scale (deck 85 x 12 m, the real one 101 x 19.7 m), so it is stretched: along by KS, up by KZ (street
photos: the crown is about 7 m over the road), and sideways the arches are moved apart, not made thicker.
Undo: _backup_before_claude_fixes/round_mindaugas_bridge/README.txt
"""
import argparse
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
LOD2 = os.path.join(ROOT, "mod", "beamng_earth", "levels", "beamng_earth", "art", "shapes", "vilnius_lod2")
MODEL = os.path.join(os.path.dirname(ROOT), "custom buildings", "MindaugasBridge.obj")
SID = "mindaugo_tiltas"
VFS = "/levels/beamng_earth/art/shapes/vilnius_lod2/landmarks/"

A = np.array([543.41193173, 137.8135296])           # city grid m (vilnius_classifier's origin): 54.688395, 25.288097
B = np.array([563.10216869, 260.26496947])          # 54.689495, 25.288403
KS, S0, KZ, ZROAD = 1.208, 67.75, 0.85, 2.96
# the map's deck: its surface's height and its middle, read off the road tile the server built on 2026-12-23
ROAD = np.array([[16.4, 94.08], [20, 94.15], [30, 94.33], [70, 95.1], [100, 95.66], [119, 95.9]])
DECK_HALF = 10.28
STAIR_T, STAIR_W = DECK_HALF + 0.25, 0.4            # the flights beside the deck, between it and the outer leg

MATS = {   # name: (sRGB, rough, metal, extra)
    "mt_steel": ((0.40, 0.41, 0.49), 0.48, 0.15),
    "mt_joint": ((0.25, 0.26, 0.31), 0.60, 0.15),
    "mt_bolts": ((0.40, 0.41, 0.49), 0.48, 0.15),   # the bolted joints: a punched sheet over the dark plate
    "mt_cable": ((0.17, 0.19, 0.23), 0.45, 0.40),
    "mt_rail": ((0.50, 0.48, 0.45), 0.50, 0.55),
    "mt_grate": ((0.45, 0.46, 0.48), 0.50, 0.55),
}
NAMES = list(MATS)


def deck_mid(s):
    return -0.53 + 0.0059 * (np.asarray(s) - 30.0)


def road(s):
    return np.interp(s, ROAD[:, 0], ROAD[:, 1])


def camber(x):
    """The model's own road is arched: its height at x."""
    return 2.95 - 0.61 * (np.asarray(x) / 42.0) ** 2


def apart(y):
    """|y| of the model -> |t|: past the real 11.25 m roadway, and the outer legs clear of the wider deck's edge."""
    y = np.asarray(y)
    return np.where(y <= 5.5, y + 1.75, np.where(y <= 8.4, 7.25 + (y - 5.5) * 1.45, y + 3.055))


def load(path):
    V, F, o, m = [], {}, None, None
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            p = line.split()
            if not p:
                continue
            if p[0] == "v":
                V.append([float(x) for x in p[1:4]])
            elif p[0] == "o":
                o = p[1]
            elif p[0] == "usemtl":
                m = p[1]
            elif p[0] == "f":
                i = [int(x.split("/")[0]) - 1 for x in p[1:]]
                F.setdefault((o, m), []).extend((i[0], i[k], i[k + 1]) for k in range(1, len(i) - 1))
    V = np.array(V)
    V = np.c_[V[:, 0], -V[:, 2], V[:, 1]]           # (the OBJ is y up)
    return V, {k: np.array(t, np.int64) for k, t in F.items()}


def pieces(V, T):
    """The connected pieces of a part: [(k, 3, 3) triangles]."""
    _, inv = np.unique(V.round(4), axis=0, return_inverse=True)
    Q = inv.ravel()[T]
    ids, Q = np.unique(Q, return_inverse=True)
    Q = Q.reshape(-1, 3)
    lab = np.arange(len(ids))
    while True:                                      # (labels spread along the triangles until none changes)
        lo = lab[Q].min(1)
        new = lab.copy()
        np.minimum.at(new, Q.ravel(), np.repeat(lo, 3))
        new = new[new]
        if (new == lab).all():
            break
        lab = new
    L = lab[Q[:, 0]]
    order = np.argsort(L, kind="stable")
    cuts = np.flatnonzero(np.diff(L[order])) + 1
    return [V[T[k]] for k in np.split(order, cuts)]


def box(lo, hi):
    """12 triangles, outside counter-clockwise."""
    c = np.array([[x, y, z] for z in (lo[2], hi[2]) for y in (lo[1], hi[1]) for x in (lo[0], hi[0])], np.float64)
    f = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
    return np.array([c[[q[0], q[i], q[i + 1]]] for q in f for i in (1, 2)])


def put(C, side, tt, z):
    """Model triangles C with |t| tt and height z -> (s, t, z). The two mirrorings (x and y) keep the winding."""
    s = S0 - KS * C[..., 0]
    return np.stack([s, deck_mid(s) - side * tt, z], -1)


def arch_z(C):
    return road(S0) + 0.0155 * (-KS * C[..., 0]) + KZ * (C[..., 2] - ZROAD)


def rail_z(C):
    """Things that stand on the deck follow the map's road, not the model's arched one."""
    return road(S0 - KS * C[..., 0]) + C[..., 2] - camber(C[..., 0]) - 0.13


def build(ground):
    """{"near": [(triangles (n, 3, 3) in s, t, z, material, smooth)], "far": [...], "solid": [...]}"""
    V, F = load(MODEL)
    near, far, solid = [], [], []
    seen = {"stairs": 0, "treads": 0, "joints": 0, "hangers": 0}

    def side_of(C):
        return 1.0 if C[..., 1].mean() > 0 else -1.0

    # the arches and the struts between their legs (one piece: the side is each corner's own)
    st = V[F["Structure", "BridgeMetal"]]
    y = st[..., 1]
    G = put(st, np.sign(y), apart(np.abs(y)), arch_z(st))
    mid = np.abs(y) < 3.9                            # (the cross beam under the deck: straight across)
    G[..., 1] = np.where(mid, deck_mid(G[..., 0]) - y * (5.65 / 3.9), G[..., 1])
    near.append((G, "mt_steel", True))
    far.append((G, "mt_steel", True))
    solid.append(G)
    # the bolted joints: the dark plate, and one punched sheet in place of 38,000 triangles of bolts
    for C in pieces(V, F["Details", "DarkerBridgeMetal"]):
        P = put(C, side_of(C), apart(np.abs(C[..., 1])), arch_z(C))
        near.append((P, "mt_joint", False))
        far.append((P, "mt_joint", False))
        n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
        near.append((P + n[:, None] * 0.015, "mt_bolts", False))
        seen["joints"] += 1
    # hangers: hung from the arch, their feet on the map's deck. The edge railing stays out: the map's deck is wider
    # and has its own edge
    flights = {1.0: [], -1.0: []}
    for C in pieces(V, F["Details", "TealMetal"]):
        ay, d = np.abs(C[..., 1]).mean(), np.ptp(C.reshape(-1, 3), axis=0)
        if ay < 5.3 and d[2] > 1.2:
            zz, lo = arch_z(C), C[..., 2] < C[..., 2].min() + 0.35 * d[2]
            P = put(C, side_of(C), apart(np.abs(C[..., 1])), np.where(lo, road(S0 - KS * C[..., 0]) - 0.05, zz))
            near.append((P, "mt_cable", False))
            far.append((P, "mt_cable", False))
            seen["hangers"] += 1
        elif ay > 6.6:
            flights[side_of(C)].append((C, "mt_cable"))
    # guard rails between the roadway and the walks
    for C in pieces(V, F["Details", "Metal"]):
        near.append((put(C, side_of(C), np.abs(C[..., 1]) + 1.72, rail_z(C)), "mt_rail", True))
    s = np.linspace(18.5, 118.0, 34)
    for sd in (1.0, -1.0):
        for a, b in zip(s[:-1], s[1:]):
            q = box((0, 5.67, 0), (1, 5.76, 1))
            S = np.where(q[..., 0] > 0.5, b, a)
            P = np.stack([S, deck_mid(S) - sd * q[..., 1], road(S) + q[..., 2] * 0.62], -1)
            solid.append(P if sd < 0 else P[:, ::-1])
            q2 = np.stack([S, deck_mid(S) - sd * q[..., 1], road(S) + 0.3 + q[..., 2] * 0.3], -1)
            far.append((q2 if sd < 0 else q2[:, ::-1], "mt_rail", False))
    # the stairs: from the deck down to the promenade, as long a drop as the ground there asks
    for C in pieces(V, F["Bridge", "Metal"]):
        flights[side_of(C)].append((C, "mt_steel"))
    for C in pieces(V, F["Details", "Stair"]):
        if len(C) == 32:                             # (a tread's frame; its 40 bars become one punched sheet)
            p = C.reshape(-1, 3)
            flights[side_of(C)].append((box(p.min(0), p.max(0)), "mt_grate"))
            seen["treads"] += 1
    for sd, items in flights.items():
        lo = min(C[..., 2].min() for C, m in items if m == "mt_grate")
        x0 = min(C[..., 0].min() for C, m in items if m == "mt_grate")
        foot = S0 - KS * x0
        t0 = float(deck_mid(foot) - sd * (STAIR_T + 0.5))
        top, zg = float(road(S0 + KS * 23.4)), ground(foot, t0)
        k = (top - zg - 0.1) / (2.86 - lo)
        for C, m in items:
            yy = np.clip(np.abs(C[..., 1]), 6.9, 9.07)
            P = put(C, sd, STAIR_T + (yy - 6.9) * STAIR_W, top + k * (C[..., 2] - 2.86))
            area = np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1)
            P = P[area > 1e-6]
            near.append((P, m, False))
            if m != "mt_grate":
                far.append((P, m, False))
        seen["stairs"] += 1
        print("stairs %s: %.1f m down to the ground at s %.0f (%.1f), steepness %.2f"
              % ("east" if sd > 0 else "west", top - zg, foot, zg, (top - zg) / (KS * (-23.4 - x0))))
    return near, far, solid, seen


def corners(parts):
    """Drawn arrays: a corner a triangle corner (flat faces), round shading where a piece bends softly."""
    P, N, UV, M = [], [], [], []
    for C, mat, smooth in parts:
        n = np.cross(C[:, 1] - C[:, 0], C[:, 2] - C[:, 0])
        ar = np.linalg.norm(n, axis=1)
        C, n = C[ar > 1e-9], n[ar > 1e-9]
        u = n / np.linalg.norm(n, axis=1, keepdims=True)
        nn = np.repeat(u[:, None], 3, 1)
        if smooth:
            _, inv = np.unique(C.reshape(-1, 3).round(3), axis=0, return_inverse=True)
            inv = inv.ravel()
            tri = np.repeat(np.arange(len(C)), 3)
            at = {}
            for c, v in enumerate(inv.tolist()):
                at.setdefault(v, []).append(c)
            flat = nn.reshape(-1, 3).copy()
            for cs in at.values():
                t = tri[cs]
                ok = u[t] @ u[t].T > math.cos(math.radians(28))
                w = ok.astype(float) @ n[t]
                flat[cs] = w / np.linalg.norm(w, axis=1, keepdims=True)
            nn = flat.reshape(-1, 3, 3)
        h = np.stack([-u[:, 1], u[:, 0], np.zeros(len(u))], 1)
        ln = np.linalg.norm(h, axis=1, keepdims=True)
        h = np.where(ln > 0.3, h / np.maximum(ln, 1e-9), np.array([1.0, 0, 0]))
        w = np.cross(u, h)
        uv = np.stack([(C * h[:, None]).sum(2), (C * w[:, None]).sum(2)], -1) / PERF_M
        P.append(C.reshape(-1, 3))
        N.append(nn.reshape(-1, 3))
        UV.append(uv.reshape(-1, 2))
        M.append(np.full(len(C), NAMES.index(mat)))
    P, N, UV = np.vstack(P), np.vstack(N), np.vstack(UV)
    key = np.c_[P.round(4), N.round(3), UV.round(3)]
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    G, GN = to_grid(P[first]), turn(N[first])
    return {"positions": G, "normals": GN, "uvs": UV[first], "tris": inv.ravel().reshape(-1, 3),
            "tri_materials": np.concatenate(M).astype(np.int64)}


PERF_M = 0.5        # m of the punched sheet's picture
U = (B - A) / np.hypot(*(B - A))
W = np.array([-U[1], U[0]])


def to_grid(P):
    return np.c_[A + P[:, :1] * U + P[:, 1:2] * W, P[:, 2]]


def turn(N):
    return np.c_[N[:, :1] * U + N[:, 1:2] * W, N[:, 2]]


def encode(near, far, solid):
    import cdae
    a, b = corners(near), corners(far)
    S = np.concatenate(solid)
    cols = []
    for k in range(0, len(S), 400):
        q, inv = np.unique(to_grid(S[k:k + 400].reshape(-1, 3)).round(4), axis=0, return_inverse=True)
        cols.append((q, inv.ravel().reshape(-1, 3), np.zeros(len(S[k:k + 400]), np.int64)))
    for d in (a, b):
        if len(d["positions"]) > cdae.VERTS_MAX:
            raise SystemExit("%d vertices are too many for one shape" % len(d["positions"]))
    return a, b, cols


def shape(name, d, cols, cdae):
    return cdae.encode(d["positions"], d["tris"], normals=d["normals"], uvs=d["uvs"], material=NAMES,
                       tri_materials=d["tri_materials"], object_name=name, collisions=cols, packed=False)


def materials():
    out = {}
    for n, (rgb, rough, metal) in MATS.items():
        out[n] = {"name": n, "mapTo": n, "class": "Material", "persistentId": "vilnius-lm-" + n, "version": 1.5,
                  "Stages": [{"baseColorMap": VFS + "white.dds", "baseColorFactor": [*rgb, 1.0], "roughnessFactor": rough,
                              "metallicFactor": metal, "useAnisotropic": True}, {}, {}, {}],
                  "translucentBlendOp": "None", "groundmodelName": "METAL"}
        if n in ("mt_bolts", "mt_grate"):
            out[n]["Stages"][0]["baseColorMap"] = VFS + "cup_perf.dds"
            out[n].update(alphaTest=True, alphaRef=120, doubleSided=True)
    return out


def _write(path, data):
    with open(path + ".tmp", "wb") as f:
        f.write(data)
    os.replace(path + ".tmp", path)


def _json(path, change):
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    change(d)
    _write(path, json.dumps(d, indent=2, ensure_ascii=False).encode("utf-8"))


def lidar():
    import vilnius_riverbank as vr
    data = os.path.join(os.path.dirname(ROOT), "data", "lithuania")
    gs = [vr.Ground(os.path.join(data, d, "16")) for d in ("terrarium_under_bridges", "terrarium")]

    def ground(s, t):
        p = A + s * U + t * W
        for g in gs:                                 # (the ground put right under the bridge first)
            z = float(g(p[:1], p[1:])[0])
            if np.isfinite(z):
                return z
        raise SystemExit("no ground heights at the bridge: data/lithuania/terrarium is missing")
    return ground


def main():
    for p in (HERE, os.path.join(ROOT, "server")):
        if p not in sys.path:
            sys.path.insert(0, p)
    import cdae
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="build and count, write nothing")
    a = ap.parse_args()
    near, far, solid, seen = build(lidar())
    n, f, cols = encode(near, far, solid)
    P = n["positions"]
    raw = cdae.encode(P, n["tris"], normals=n["normals"], uvs=n["uvs"], material=NAMES, tri_materials=n["tri_materials"],
                      object_name=SID, lods=[(420, f)], packed=False)
    # (the engine takes either coarser details or collision meshes in one shape: the collision is a shape of its own)
    # (its drawn mesh one triangle inside the steel: a shape needs one)
    tri = cols[0][0][cols[0][1][0]]
    hit = cdae.encode(tri, np.array([[0, 1, 2]]), material=[NAMES[0]], object_name=SID, collisions=cols, packed=False)
    print("%s: %d triangles near, %d from afar, %d for collision, %.1f MB, z %.1f to %.1f, %s"
          % (SID, len(n["tris"]), len(f["tris"]), sum(len(c[1]) for c in cols), len(raw) / 1e6, P[:, 2].min(), P[:, 2].max(), seen))
    if a.check:
        return
    lm = os.path.join(LOD2, "landmarks")
    _write(os.path.join(lm, SID + ".cdae"), raw)
    _write(os.path.join(lm, SID + "_col.cdae"), hit)
    _json(os.path.join(lm, "vilnius_landmark_models.materials.json"), lambda d: d.update(materials()))
    lo, hi = P[:, :2].min(0), P[:, :2].max(0)

    def manifest(d):
        old = {e["id"]: e for e in d["landmarks"]}
        new = [{"id": i, "file": "landmarks/%s.cdae" % i, "origin_m": [round(float(v), 2) for v in lo],
                "size_m": round(float((hi - lo).max()), 2), "collide": c,
                "version": old.get(i, {}).get("version", 0) + 1} for i, c in ((SID, False), (SID + "_col", True))]
        d["landmarks"] = [e for e in d["landmarks"] if e["id"] not in (SID, SID + "_col")] + new
    _json(os.path.join(LOD2, "landmarks_manifest.json"), manifest)
    print("installed, the next start of the game shows it")


if __name__ == "__main__":
    main()
