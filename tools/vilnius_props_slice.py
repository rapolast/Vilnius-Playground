#!/usr/bin/env python3
"""Offline dry run of the street furniture kit on a slice of the city (no game, no server): reads the OSM extract for the
slice's roads and buildings, the kit's points file, runs vilniusprops.place() / localize() as the tile glue does, and
prints the instance counts per model, the unique materials and the triangles per prop. Optionally draws a top-down PNG.

    python tools/vilnius_props_slice.py --pbf lithuania-latest.osm.pbf --points vilnius_street_points.json \
        --manifest .../lt_props/props_manifest.json --lat 54.70749 --lon 25.21548 --radius 700 --png slice.png

Roads get the widths of their class (the server uses the real ones), the stock bench / bin / shelter rows are not
simulated (stock = none), so benches / bins come from the OSM points alone here: counts are the kit's own, not the
final in-game totals. Needs pyosmium + numpy (+ matplotlib for --png).
"""
import argparse
import collections
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "server"))
sys.path.insert(0, HERE)
import osmium                      # noqa: E402

WIDTH = {"motorway": 14.0, "trunk": 12.0, "primary": 10.5, "secondary": 8.5, "tertiary": 7.0, "unclassified": 6.0,
         "residential": 6.0, "living_street": 5.0, "service": 4.0}


class Spec:
    def __init__(self, cls):
        self.cls = cls
        self.width = WIDTH.get(cls, 6.0)


class Flat:
    """east / north metres about (lat0, lon0): the dry run's frame."""

    def __init__(self, lat0, lon0):
        self.lat0, self.lon0 = lat0, lon0
        self.kx = 111320.0 * math.cos(math.radians(lat0))
        self.ky = 110574.0

    def geodetic_to_enu(self, la, lo, h):
        la, lo = np.asarray(la, float), np.asarray(lo, float)
        return (lo - self.lon0) * self.kx, (la - self.lat0) * self.ky, np.asarray(h, float)

    def enu_to_geodetic(self, e, n, u):
        return self.lat0 + np.asarray(n, float) / self.ky, self.lon0 + np.asarray(e, float) / self.kx, np.asarray(u, float)


class H(osmium.SimpleHandler):
    def __init__(self, bb):
        super().__init__()
        self.bb = bb
        self.roads, self.blds = [], []

    def way(self, w):
        t = w.tags
        hw = t.get("highway")
        isb = t.get("building") is not None
        if not (hw in WIDTH or isb):
            return
        try:
            ll = [(n.lat, n.lon) for n in w.nodes if n.location.valid()]
        except osmium.InvalidLocationError:
            return
        if len(ll) < 2:
            return
        la = [p[0] for p in ll]
        lo = [p[1] for p in ll]
        if max(la) < self.bb[0] or min(la) > self.bb[2] or max(lo) < self.bb[1] or min(lo) > self.bb[3]:
            return
        (self.blds if isb else self.roads).append((hw, ll))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pbf", required=True)
    ap.add_argument("--points", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--lat", type=float, default=54.70749)
    ap.add_argument("--lon", type=float, default=25.21548)
    ap.add_argument("--radius", type=float, default=700.0)
    ap.add_argument("--png", default=None)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    import vilniusprops as vp
    fr = Flat(a.lat, a.lon)
    R = a.radius
    bb = (a.lat - (R + 80) / fr.ky, a.lon - (R + 80) / fr.kx, a.lat + (R + 80) / fr.ky, a.lon + (R + 80) / fr.kx)
    h = H(bb)
    h.apply_file(a.pbf, locations=True)

    def xy(ll):
        la = np.array([p[0] for p in ll])
        lo = np.array([p[1] for p in ll])
        e, n, _ = fr.geodetic_to_enu(la, lo, 0)
        return np.column_stack((e, n))
    roads = [(i, Spec(c), np.column_stack((xy(ll), np.zeros(len(ll)))), 0) for i, (c, ll) in enumerate(h.roads)]
    rings = [xy(ll) for c, ll in h.blds if len(ll) >= 4]
    rd = vp.Roads(roads)
    doc = json.load(open(a.points, encoding="utf-8"))
    pts = []
    for q in doc["points"]:
        e, n, _ = fr.geodetic_to_enu(q["la"], q["lo"], 0)
        if abs(e) <= R + 40 and abs(n) <= R + 40:
            pts.append({"k": q["k"], "id": q["id"], "x": float(e), "y": float(n), "la": q["la"], "lo": q["lo"],
                        "t": q.get("t") or {}})
    cyc = []
    for c in doc["cycleways"]:
        ll = [(p[0], p[1]) for p in c["ll"]]
        e, n, _ = fr.geodetic_to_enu([p[0] for p in ll], [p[1] for p in ll], 0)
        if np.any(np.abs(e) <= R) and np.any(np.abs(n) <= R):
            cyc.append((c["id"], c.get("t") or {}, np.column_stack((e, n))))

    def dist_of(x, y):
        la, lo, _ = fr.enu_to_geodetic(x, y, 0)
        return vp.district(float(la), float(lo))
    box = (-R, -R, R, R)
    items = vp.place(pts, cyc, rd, rings, box, {}, dist_of)
    man = json.load(open(a.manifest, encoding="utf-8"))
    cnt = collections.Counter(i[0] for i in items)
    fam = collections.Counter()
    for m, n in cnt.items():
        fam[m.split("_")[0] if not m.startswith(("semi", "bench", "locker", "scooter")) else m.rsplit("_", 1)[0]] += n
    print(f"slice r={R:.0f} m at {a.lat},{a.lon}: {len(h.roads)} road ways, {len(rings)} buildings, {len(pts)} OSM points, "
          f"{len(cyc)} cycleways")
    print(f"INSTANCES {len(items)} in {len(cnt)} models; materials added: 2 (bne_ltp_trim, bne_ltp_glass); "
          f"trim sheet 1x 2048^2")
    tri = 0
    for m, n in sorted(cnt.items()):
        t = man[m]["tris_lod0"] if m in man else 0
        tri += t * n
        print(f"  {m:24s} x{n:4d}  tris {t:4d}  collision {man[m]['collision'] if m in man else '?'}")
    print(f"  total drawn triangles (near LOD) {tri}")
    print("by family:", dict(fam))
    print("input points in slice:", dict(collections.Counter(p['k'] for p in pts)))
    if a.json:
        json.dump({"items": items, "counts": cnt}, open(a.json, "w"), default=list)
    if a.png:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(11, 11), dpi=100)
        for r in rings:
            ax.fill(r[:, 0], r[:, 1], color="#d9d4cb", lw=0)
        for (_, sp, pts3, _) in roads:
            ax.plot(pts3[:, 0], pts3[:, 1], color="#888", lw=max(sp.width / 4, 0.8), solid_capstyle="round", zorder=1)
        colour = {"eurobin": "#1f77b4", "semi": "#17becf", "litter": "#7f7f7f", "salt": "#bcbd22", "shelter": "#9467bd",
                  "totem": "#8c564b", "cabinet": "#e377c2", "locker": "#ff7f0e", "hemisphere": "#2ca02c", "bollard": "#000",
                  "delineator": "#d62728", "bench": "#8b5a2b", "scooter": "#76c442", "cone": "#ff4500", "barrier": "#c00"}
        seen = set()
        for m, x, y, yaw, lift in items:
            k = m.split("_")[0]
            ax.scatter([x], [y], s=14, c=colour.get(k, "k"), zorder=3, label=None if k in seen else k)
            seen.add(k)
        ax.set_xlim(-R, R)
        ax.set_ylim(-R, R)
        ax.set_aspect("equal")
        ax.legend(loc="upper right", fontsize=8, ncol=2)
        ax.set_title(f"Street furniture kit, dry run: {len(items)} instances (roads at class widths, buildings OSM)")
        fig.savefig(a.png, bbox_inches="tight")


if __name__ == "__main__":
    main()
