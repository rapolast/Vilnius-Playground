"""Per-building look choice for Vilnius Pastatai_3D buildings: keep the 3d.vilnius photo bake, or let the generator
draw the walls (windows, doors) in the building's own colour sampled from the photo ("gen").

Rules (first match wins; see vilnius-fixes/r40_building_looks/building_looks_plan.md):
  1 old town district (vilnius_classifier.classify_district)            -> photo
  2 photo hit rate < MIN_HIT (only when bake stats are given)            -> gen
  3 small simple house: A < 250 m2, H < 12 m, R >= 0.85, T <= 2, V <= 60 -> gen
  4 plain slab: 12 <= H < 30 m, flat roof, R >= 0.70, T <= 4, V <= 260 -> gen (a panel block's sections count as tiers)
  5 big / complex: A >= 1500 or H >= 30 or T >= 5 or V >= 260 or R < 0.70 -> photo
  6 the rest: photo quality score Q >= MIN_Q -> photo, else gen (no stats: "mid")
A footprint area (up-facing faces projected), H height, R = A / minimum-area bounding rectangle, T roof tiers
(distinct flat-roof levels, 1 m bins), V vertices after a 2 cm weld.

Stats only (no Blender):  python scripts/vilnius_look_rules.py [--bbox S W N E] [--name label] [--csv out.csv]
"""
import argparse
import collections
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vilnius_classifier as vc  # noqa: E402

SMALL_A, SMALL_H, SMALL_R, SMALL_V = 250.0, 12.0, 0.85, 60
SLAB_H, SLAB_H_MAX, SLAB_R, SLAB_T, SLAB_V = 12.0, 30.0, 0.70, 4, 260
BIG_A, BIG_H, BIG_T, BIG_V, BIG_R = 1500.0, 30.0, 5, 260, 0.70
MIN_HIT, MIN_Q = 0.80, 0.35


def _cross2(u, w):
    return u[0] * w[1] - u[1] * w[0]


def _hull(pts):
    pts = np.unique(np.round(pts, 3), axis=0)
    if len(pts) < 3:
        return pts
    pts = pts[np.lexsort((pts[:, 1], pts[:, 0]))]

    def half(ps):
        h = []
        for p in ps:
            while len(h) >= 2 and _cross2(h[-1] - h[-2], p - h[-2]) <= 0:
                h.pop()
            h.append(p)
        return h
    lo, up = half(pts), half(pts[::-1])
    return np.array(lo[:-1] + up[:-1])


def min_rect_area(xy):
    h = _hull(xy)
    if len(h) < 3:
        return 0.0
    best = None
    e = np.roll(h, -1, axis=0) - h
    for dx, dy in e:
        n = np.hypot(dx, dy)
        if n < 1e-9:
            continue
        u = np.array([dx, dy]) / n
        v = np.array([-u[1], u[0]])
        a = np.ptp(h @ u) * np.ptp(h @ v)
        best = a if best is None or a < best else best
    return float(best or 0.0)


def metrics(verts, tris):
    """A, H, R, T, V of one building's mesh (verts (n,3) local metres, tris (m,3))."""
    v = np.asarray(verts, np.float64)
    t = np.asarray(tris, np.int64)
    a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    n = np.cross(b - a, c - a)
    ln = np.linalg.norm(n, axis=1)
    ok = ln > 1e-9
    nz = np.zeros(len(t))
    nz[ok] = n[ok, 2] / ln[ok]
    zlo = float(v[np.unique(t), 2].min())
    floor = np.maximum(np.maximum(a[:, 2], b[:, 2]), c[:, 2]) <= zlo + 0.35     # (a closed mesh's bottom)
    up = (np.abs(nz) > 0.3) & ~floor   # roofs (either winding)
    area = float(np.sum(np.abs(n[up, 2])) * 0.5)
    used = v[np.unique(t)]
    rect = min_rect_area(used[:, :2])
    flat = (np.abs(nz) > 0.95) & ~floor
    zf = ((a[flat, 2] + b[flat, 2] + c[flat, 2]) / 3.0)
    zmin = float(used[:, 2].min())
    tiers = len({int(round(z - zmin)) for z in zf if z - zmin > 1.5}) if len(zf) else 0
    nv = len(np.unique(np.round(used / 0.02).astype(np.int64), axis=0))
    return {"A": area, "H": float(used[:, 2].max() - zmin), "R": (area / rect) if rect > 0 else 0.0,
            "T": tiers, "V": nv, "pitched": float(np.sum(np.abs(n[up & ~flat, 2])) * 0.5) > 0.3 * max(area, 1e-9)}


def choose(m, district, hit=None, q=None):
    """(look, rule number) for one building's metrics (and its bake stats when known)."""
    A, H, R, T, V = m["A"], m["H"], m["R"], m["T"], m["V"]
    if district == "senamiestis":
        return "photo", 1
    if hit is not None and hit < MIN_HIT:
        return "gen", 2
    if A < SMALL_A and H < SMALL_H and R >= SMALL_R and T <= 2 and V <= SMALL_V:
        return "gen", 3
    if SLAB_H <= H < SLAB_H_MAX and not m["pitched"] and R >= SLAB_R and T <= SLAB_T and V <= SLAB_V:
        return "gen", 4
    if A >= BIG_A or H >= BIG_H or T >= BIG_T or V >= BIG_V or R < BIG_R:
        return "photo", 5
    if q is None:
        return "mid", 6         # (the bake keeps the photo for these until a sharpness score exists)
    return ("photo" if q >= MIN_Q else "gen"), 6


def base_ring(verts, tris, tol=0.35):
    """The footprint ring (k, 2) of one building mesh: the longest closed loop of its walls' bottom edges (2 cm
    weld), counter-clockwise; None if there is none (then the caller uses the bounding rectangle)."""
    v = np.asarray(verts, np.float64)
    t = np.asarray(tris, np.int64)
    zmin = float(v[:, 2].min())
    key = [tuple(k) for k in np.round(v[:, :2] / 0.02).astype(np.int64)]
    base = [bool(b) for b in (v[:, 2] <= zmin + tol)]
    cnt = collections.Counter()
    for a, b, c in t:
        if int(base[a]) + int(base[b]) + int(base[c]) != 2:        # (a wall triangle with one bottom edge)
            continue
        e = [(i, j) for i, j in ((a, b), (b, c), (c, a)) if base[i] and base[j]]
        if e:
            ka, kb = key[e[0][0]], key[e[0][1]]
            if ka != kb:
                cnt[(min(ka, kb), max(ka, kb))] += 1
    adj = collections.defaultdict(list)
    for (ka, kb), n in cnt.items():
        if n == 1:
            adj[ka].append(kb)
            adj[kb].append(ka)
    seen, best, best_a = set(), None, 0.0
    for start in list(adj):
        if start in seen or len(adj[start]) != 2:
            continue
        loop, prev, cur = [start], None, start
        seen.add(start)
        while True:
            nxt = [k for k in adj[cur] if k != prev]
            if not nxt or len(adj[cur]) != 2:
                loop = None
                break
            prev, cur = cur, nxt[0]
            if cur == start:
                break
            if cur in seen:
                loop = None
                break
            seen.add(cur)
            loop.append(cur)
        if loop and len(loop) >= 3:
            r = np.asarray(loop, np.float64) * 0.02
            ar = 0.5 * float(np.sum(r[:, 0] * np.roll(r[:, 1], -1) - np.roll(r[:, 0], -1) * r[:, 1]))
            if abs(ar) > best_a:
                best, best_a = (r if ar > 0 else r[::-1]), abs(ar)
    return best


def rect_ring(xy):
    """The minimum-area rectangle (4, 2) around points xy, counter-clockwise."""
    h = _hull(np.asarray(xy, np.float64)[:, :2])
    best = None
    for i in range(len(h)):
        d = h[(i + 1) % len(h)] - h[i]
        n = np.hypot(*d)
        if n < 1e-9:
            continue
        u = d / n
        w = np.array([-u[1], u[0]])
        pu, pw = h @ u, h @ w
        a = np.ptp(pu) * np.ptp(pw)
        if best is None or a < best[0]:
            best = (a, u, w, pu.min(), pu.max(), pw.min(), pw.max())
    _a, u, w, u0, u1, w0, w1 = best
    return np.array([u * u0 + w * w0, u * u1 + w * w0, u * u1 + w * w1, u * u0 + w * w1])


def median_colour(samples):
    """'#rrggbb' of sRGB samples (n, 3) in [0, 1]: the per-channel median of the middle of the brightness range
    (windows, shadows and glints left out), None for too few samples."""
    c = np.asarray(samples, np.float64)
    if len(c) < 12:
        return None
    lum = c @ np.array([0.2126, 0.7152, 0.0722])
    lo, hi = np.percentile(lum, 30), np.percentile(lum, 92)
    k = c[(lum >= lo) & (lum <= hi)]
    if len(k) < 6:
        k = c
    m = np.clip(np.median(k, axis=0), 0.0, 1.0)
    return "#%02x%02x%02x" % tuple(int(round(255 * x)) for x in m)


def iter_buildings(meshes_dir):
    for fn in sorted(os.listdir(meshes_dir)):
        if not fn.endswith(".obj"):
            continue
        fp = os.path.join(meshes_dir, fn)
        if os.path.isfile(fp + ".npz"):
            z = np.load(fp + ".npz", allow_pickle=False)
            verts, tris, bids, off = z["verts"], z["tris"], z["bids"], z["f_off"]
            for i, bid in enumerate(bids):
                yield str(bid), verts, tris[off[i]:off[i + 1]]
            continue
        verts, cur, faces = [], None, []
        with open(fp, encoding="utf-8") as f:
            for line in f:
                if line.startswith("v "):
                    s = line.split()
                    verts.append((float(s[1]), float(s[2]), float(s[3])))
                elif line.startswith("f "):
                    idx = [int(q.split("/")[0]) - 1 for q in line.split()[1:]]
                    faces.extend((idx[0], idx[k], idx[k + 1]) for k in range(1, len(idx) - 1))
                elif line.startswith("o "):
                    if cur is not None and faces:
                        yield cur, *_local(verts, faces)
                    cur, faces = line[2:].strip(), []
        if cur is not None and faces:
            yield cur, *_local(verts, faces)


def _local(verts, faces):
    t = np.asarray(faces, np.int64)
    used, inv = np.unique(t, return_inverse=True)
    return np.asarray([verts[i] for i in used], np.float64), inv.reshape(t.shape)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pastatai-dir", default=None)
    p.add_argument("--bbox", nargs=4, type=float, metavar=("S", "W", "N", "E"), action="append", default=[])
    p.add_argument("--name", action="append", default=[])
    p.add_argument("--district", action="append", default=[], help="a vilnius_classifier district name")
    p.add_argument("--csv", default=None)
    a = p.parse_args()
    root = a.pastatai_dir
    if root is None:
        import vilnius_paths
        root = os.path.join(vilnius_paths.data_dir(), "lithuania", "pastatai_3d") \
            if hasattr(vilnius_paths, "data_dir") else None
    with open(os.path.join(root, "metadata.json"), encoding="utf-8") as f:
        meta = json.load(f)
    areas = [(nm, ("bbox", bb)) for nm, bb in zip(a.name, a.bbox)]
    areas += [(d, ("district", d)) for d in a.district]
    areas.append(("whole city", None))
    counts = {nm: collections.Counter() for nm, _ in areas}
    rows = []
    for bid, verts, tris in iter_buildings(os.path.join(root, "meshes")):
        info = meta.get(bid, {})
        lat, lon = float(info.get("lat", 0)), float(info.get("lon", 0))
        if len(tris) == 0:
            continue
        m = metrics(verts, tris)
        dist = vc.classify_district(lat, lon)
        look, rule = choose(m, dist)
        rows.append({"bid": bid, "lat": lat, "lon": lon, "district": dist, "look": look, "rule": rule,
                     **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in m.items()}})
        for nm, sel in areas:
            if sel is None or (sel[0] == "district" and dist == sel[1]) or \
                    (sel[0] == "bbox" and sel[1][0] <= lat <= sel[1][2] and sel[1][1] <= lon <= sel[1][3]):
                counts[nm][(look, rule)] += 1
    for nm, c in counts.items():
        tot = sum(c.values())
        print(f"\n== {nm}: {tot} buildings")
        for (look, rule), n in sorted(c.items(), key=lambda x: x[0][1]):
            print(f"  rule {rule} -> {look:5s} {n:6d}  ({100.0 * n / max(tot, 1):.1f} %)")
    if a.csv:
        with open(a.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
