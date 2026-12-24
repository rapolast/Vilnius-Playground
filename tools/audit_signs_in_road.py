#!/usr/bin/env python3
"""audit_signs_in_road.py: the Vilnius KET signs (vilniussigns.place) that stand in, or too near, a drivable carriageway.

    venv\\Scripts\\python BeamNG.Earth\\tools\\audit_signs_in_road.py [--bbox s,w,n,e] [--out logs\\signs_in_road_audit.json]
                                                                   [--top 25] [--limit N]

Read-only. The roads are the live pipeline's: the cached Overture roads cells (cache\\mapdata, mapdata-mirror; offline,
no fetch) through roads.road_specs + ground_parts + placement_context, the same widths and lane placement the road
tiles give vilniussigns.streetscape's near_roads. The signs go through vilniussigns.place() with
carriagewaymask.CarriagewayMask.from_roads(near_roads) exactly as vilniussigns.tile() calls it, on 500 m work tiles of
one city frame (each sign emitted by the work tile that holds it, the neighbours' within GHOST_M seen as ghosts).

Left out against the server: the trolley / lamp / traffic-light poles signs strap onto (no props here, every stack
gets a post), building footprints (no snap-back from houses). So it audits the posts' footing, the part the
carriageway checks own.

Each row is flagged when its post / plate (not an overhead arm, not z > 4.6 m) has:
  - in_mask:   the strict mask's contains(x, y, margin_m=0.0): CarriagewayMask.from_roads(near_roads,
               close_gaps_m=MEDIAN_CLOSE_M, floor_halves=True), inside a driveable ribbon (arterials' half-widths
               floored) or a divider narrower than 2 m between carriageways
  - clearance: vilniusprops.Roads.nearest edge distance < vilniussigns.CLEAR_WARN_M
--signs-module PATH audits another copy of vilniussigns.py (the code before a fix) against the same strict mask.
The block id is the z17 road geotile (geotiles.key) whose revisit "roadsg" entry carries the row.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
ROOT = os.path.dirname(REPO)
sys.path.insert(0, os.path.join(REPO, "server"))
sys.path.insert(0, os.path.join(REPO, "scripts"))

CITY_BBOX = (54.5749, 25.0232, 54.8084, 25.4817)      # s, w, n, e (vilnius_lod2 chunks)
LAT0, LON0 = 54.69, 25.28
TS = 500.0
ROAD_HALO_M = 80.0


def _setup(cache_dir):
    import prewarm_vilnius_highways as pw       # (run_vilnius.bat's BNE_* switches, so specs match the live server)
    pw.apply_live_env()
    import blockworker
    import roads as roadsmod
    blockworker.init(cache_dir, True, True, True, True, True, None, logging.ERROR, blockworker.AIRPORTS_POINTER, True, 0,
                     roadsmod.ROADS_IN_GROUND, False, True)
    return blockworker._s


class CityRoads:
    """The cached roads cells' ground carriageways as build_tile's roads_out has them ((fid, spec, (k, 3), lon)),
    in one frame, by 500 m work tile."""

    def __init__(self, s, frame):
        import roads as roadsmod
        self.s, self.frame, self.rm = s, frame, roadsmod
        self.urban = s.surface.urban if getattr(s, "surface", None) is not None else None
        self.cells = {}
        self.names = {}
        self.missing = 0

    def _cell(self, k):
        sk = str(k)
        if sk not in self.cells:
            try:
                got = self.s.md.cell(k, layers=("roads",), kind="demand").layers.get("roads")
            except Exception:
                got = None
            if got is None:
                self.missing += 1
            self.cells[sk] = got
        return self.cells[sk]

    def near(self, x0, y0, x1, y1):
        import lanesections
        import mapcells
        rm, frame = self.rm, self.frame
        la, lo, _ = frame.enu_to_geodetic(np.array([x0, x1, x0, x1], np.float64), np.array([y0, y0, y1, y1], np.float64),
                                          np.zeros(4))
        keys = mapcells.cells_for_bbox(float(la.min()), float(lo.min()), float(la.max()), float(lo.max()))
        cells = [c for c in (self._cell(k) for k in keys) if c is not None]
        if not cells:
            return []
        replaced = lanesections.replaced_roads(cells) if lanesections.ON else set()
        seen = {}
        for feats in cells:
            if feats is None or len(feats) == 0:
                continue
            specs = rm.road_specs(feats, self.urban, self.s.widths, False)
            for i in range(len(feats)):
                fid = str(feats.ids[i])
                if specs[i] is None or fid in seen or fid in replaced:
                    continue
                seen[fid] = (feats, i, specs[i])
        placement = rm.placement_context(cells, self.urban, self.s.widths, False)
        out = []
        for fid in sorted(seen):
            feats, i, spec = seen[fid]
            for ring in rm.ground_parts(feats, i):
                ring = placement.ring(frame, feats, i, ring, spec, fid)
                e, n, _ = frame.geodetic_to_enu(ring[:, 1], ring[:, 0], 0.0)
                e, n = np.asarray(e, np.float64), np.asarray(n, np.float64)
                if e.max() < x0 or e.min() > x1 or n.max() < y0 or n.min() > y1 or len(e) < 2:
                    continue
                out.append((fid, spec, np.stack([e, n, np.zeros(len(e))], axis=1), float(np.mean(ring[:, 0]))))
                nm = feats.attrs.get("name")
                if nm is not None and fid not in self.names:
                    try:
                        v = nm[i]
                        self.names[fid] = "" if v is None else str(v)
                    except Exception:
                        pass
        return out


def _signs_module(path):
    if not path:
        import vilniussigns
        return vilniussigns
    import importlib.util
    spec = importlib.util.spec_from_file_location("vilniussigns", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["vilniussigns"] = mod
    spec.loader.exec_module(mod)
    mod._repo = lambda: REPO            # (its data files: the checkout's, wherever the copy sits)
    return mod


def audit(cache_dir, bbox, limit=0, log=print, signs_module=None):
    import geodesy
    import geotiles
    import carriagewaymask
    vs = _signs_module(signs_module)
    import vilniusprops as vp
    s = _setup(cache_dir)
    frame = geodesy.EnuFrame(LAT0, LON0)
    data = vs.load()
    if not len(data["lat"]):
        raise SystemExit("no sign data (vilnius_mapillary_signs.npz / ket_map.json)")
    m = (data["lat"] >= bbox[0]) & (data["lat"] <= bbox[2]) & (data["lon"] >= bbox[1]) & (data["lon"] <= bbox[3])
    ids = np.flatnonzero(m)
    e, n, _ = frame.geodetic_to_enu(data["lat"][ids], data["lon"][ids], np.zeros(len(ids)))
    e, n = np.asarray(e, np.float64), np.asarray(n, np.float64)
    tiles = {}
    for j, i in enumerate(ids):
        tiles.setdefault((int(e[j] // TS), int(n[j] // TS)), []).append(j)
    heights = {k[len("bne_lts_"):]: float(v.get("height", 1.0)) for k, v in data["manifest"].items()}
    signs = data["signs"]
    for k, v in data["manifest"].items():
        sg = signs.setdefault(k[len("bne_lts_"):], {})
        for f in ("h_m", "role", "code"):
            if v.get(f):
                sg.setdefault(f, v[f] if f != "code" else str(v[f]))
    roads = CityRoads(s, frame)
    G = vs.GHOST_M
    ST = vs.Stats()
    flagged, rows_n = [], 0
    order = sorted(tiles, key=lambda t: (t[0] ** 2 + t[1] ** 2))
    if limit:
        order = order[:limit]
    t0 = time.time()
    for w, (tx, ty) in enumerate(order):
        bx0, by0, bx1, by1 = tx * TS, ty * TS, tx * TS + TS, ty * TS + TS
        near_roads = roads.near(bx0 - ROAD_HALO_M, by0 - ROAD_HALO_M, bx1 + ROAD_HALO_M, by1 + ROAD_HALO_M)
        jj = [j for dx in (-1, 0, 1) for dy in (-1, 0, 1) for j in tiles.get((tx + dx, ty + dy), ())
              if bx0 - G <= e[j] < bx1 + G and by0 - G <= n[j] < by1 + G]
        cands = [(float(e[j]), float(n[j]), str(data["key"][ids[j]]), float(data["facing"][ids[j]]), int(ids[j]),
                  bool(bx0 <= e[j] < bx1 and by0 <= n[j] < by1)) for j in jj]
        if not cands:
            continue
        R = vp.Roads(near_roads)
        mask = vs.sign_mask(near_roads) if hasattr(vs, "sign_mask") else \
            carriagewaymask.CarriagewayMask.from_roads(near_roads, margin_m=0.40)        # (what tile() gives place())
        strict = carriagewaymask.CarriagewayMask.from_roads(near_roads, margin_m=0.0, floor_halves=True,
                                                            close_gaps_m=carriagewaymask.MEDIAN_CLOSE_M)
        drawn = carriagewaymask.CarriagewayMask.from_roads(near_roads, margin_m=0.0)       # (the widths as drawn)
        gapped = carriagewaymask.CarriagewayMask.from_roads(near_roads, margin_m=0.0,
                                                            close_gaps_m=carriagewaymask.MEDIAN_CLOSE_M)

        def dist_of(x, y):
            la, lo, _ = frame.enu_to_geodetic(np.array([x]), np.array([y]), np.zeros(1))
            return vp.district(float(la[0]), float(lo[0]))
        rows = vs.place(cands, R, [], dist_of, signs, heights, ST, rings=None, mask=mask)
        rows_n += len(rows)
        for r in rows:
            g = str(r[0])
            if (vs.is_mount(g) and not g.startswith(vs.PREFIX + "post_")) or float(r[3]) > 4.6 \
                    or g.startswith(vs.PREFIX + "clamp"):
                continue
            x, y = float(r[1]), float(r[2])
            nr = R.nearest(x, y, 5.0)
            edge = nr[0] if nr is not None else None
            in_mask = strict.contains(x, y, margin_m=0.0)
            warn = edge is not None and edge < vs.CLEAR_WARN_M
            if not (in_mask or warn):
                continue
            mc = strict.clearance_m(x, y, margin_m=0.0, search_m=10.0)
            worst = min(v for v in (edge, mc, 1e9) if v is not None and math.isfinite(v))
            la, lo, _ = frame.enu_to_geodetic(np.array([x]), np.array([y]), np.zeros(1))
            la, lo = float(la[0]), float(lo[0])
            gx, gy = geotiles.tile_of(la, lo)
            near_fid = None
            if nr is not None:
                best = None
                for fid, spec, pts, _lon in near_roads:
                    d = float(np.min(np.hypot(pts[:, 0] - nr[1], pts[:, 1] - nr[2])))
                    if best is None or d < best[0]:
                        best = (d, fid)
                near_fid = best[1] if best else None
            flagged.append({
                "lat": round(la, 7), "lon": round(lo, 7),
                "group": g, "sign_code": g[len(vs.PREFIX):],
                "highway": nr[6] if nr is not None else None,
                "street": roads.names.get(near_fid, "") if near_fid else "",
                "half_width_m": round(nr[5], 2) if nr is not None else None,
                "edge_dist_m": round(edge, 3) if edge is not None else None,
                "mask_clearance_m": round(mc, 3) if math.isfinite(mc) else None,
                "intrusion_m": round(max(0.0, vs.CLEAR_WARN_M - worst), 3),
                "in_mask": bool(in_mask), "clearance_warn": bool(warn),
                # ribbon: in the carriageway as drawn; median_gap: on a divider < 2 m; floor: only in the arterial's
                # floored half-width (lanes x URBAN_LANE_MIN_M); clearance: outside, but nearer than CLEAR_WARN_M
                "reason": ("ribbon" if drawn.contains(x, y, margin_m=0.0) else
                           "median_gap" if gapped.contains(x, y, margin_m=0.0) else
                           "floor" if in_mask else "clearance"),
                "block_id": geotiles.key(gx, gy), "work_tile": [tx, ty],
            })
        if (w + 1) % 25 == 0:
            log(f"  {w + 1}/{len(order)} work tiles, {rows_n} rows, {len(flagged)} flagged ({time.time() - t0:.0f} s)")
    flagged.sort(key=lambda v: -v["intrusion_m"])
    return flagged, dict(ST), rows_n, len(order), roads.missing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bbox", default=",".join(str(v) for v in CITY_BBOX))
    ap.add_argument("--out", default=os.path.join(REPO, "logs", "signs_in_road_audit.json"))
    ap.add_argument("--cache", default=os.path.join(ROOT, "cache"))
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--signs-module", default=None, help="audit this copy of vilniussigns.py instead of the server's")
    ap.add_argument("--limit", type=int, default=0, help="only the first N work tiles (centre outward)")
    a = ap.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    bbox = tuple(float(v) for v in a.bbox.split(","))
    t0 = time.time()
    flagged, stats, rows_n, tiles_n, missing = audit(a.cache, bbox, a.limit, signs_module=a.signs_module)
    blocks = sorted({f["block_id"] for f in flagged})
    doc = {"bbox": bbox, "signs_module": a.signs_module or "server/vilniussigns.py", "work_tiles": tiles_n, "rows": rows_n, "flagged": len(flagged),
           "in_mask": sum(f["in_mask"] for f in flagged),
           "by_reason": {r: sum(f["reason"] == r for f in flagged) for r in ("ribbon", "median_gap", "floor", "clearance")}, "clearance_warn": sum(f["clearance_warn"] for f in flagged),
           "missing_road_cells": missing, "place_stats": stats, "blocks": blocks, "signs": flagged,
           "seconds": round(time.time() - t0, 1)}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1, ensure_ascii=False)
    print(f"\n{rows_n} rows in {tiles_n} work tiles; {len(flagged)} flagged "
          f"({doc['in_mask']} inside the mask, {doc['clearance_warn']} edge < {0.35} m); "
          f"{len(blocks)} blocks; {missing} road cells not cached -> {a.out}")
    print(f"by reason: {doc['by_reason']}")
    print(f"place stats: clearance_warn={stats.get('clearance_warn', 0)} "
          f"dropped_clearance={stats.get('dropped_clearance', 0)} dropped_in_carriageway={stats.get('dropped_in_carriageway', 0)}")
    print(f"\nTop {a.top} worst (intrusion = {0.35} m - min(edge, mask clearance)):")
    print("  lat, lon            | sign        | highway        | street                     | edge m | mask m | block")
    for v in flagged[:a.top]:
        print(f"  {v['lat']:.6f}, {v['lon']:.6f} | {v['sign_code']:<11} | {str(v['highway']):<14} | {v['street'][:26]:<26} | "
              f"{v['edge_dist_m'] if v['edge_dist_m'] is not None else '-':>6} | "
              f"{v['mask_clearance_m'] if v['mask_clearance_m'] is not None else '-':>6} | {v['block_id']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
