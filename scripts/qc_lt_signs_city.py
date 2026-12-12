#!/usr/bin/env python3
"""qc_lt_signs_city.py: the Step 3 full-city placement gates for the Vilnius KET signs (Pass 3).

    python scripts/qc_lt_signs.py --full-city [--roads data/lithuania/city/vilnius_qc_roads.json] [--png tmp/previews/lt_signs]

Runs server/vilniussigns.place() over EVERY 500 m tile of the city box the way the server does (the same ghost
neighbours, the same poles after the 20 m thinning), on the roads of vilnius_qc_roads.json (OSM carriageways with
lanes-based widths, the lamps / utility poles of OSM plus the furniture's 60 m arterial lamps). It is a rehearsal of the
real tile pass: road widths here are estimates, the game's are the real ones.

Hard-fail gates (each must be 0):  signs in carriageways, duplicates (same model within 3 m and +-35 deg), stack gaps
outside 0.02-0.15 m, standalone posts within 3 m of a surviving pole, signs strapped on poles that thin_poles removed (a
clamp not within 0.5 m of a surviving pole), stock road / speed signs not swapped (a tile in the box where signstream does
not skip them, or a missing hook), drop rate >= 5%, clearance < 0.35 m.  Informational: heading deviation > 25 deg (the
road axis wins), per-reason drop counts.
"""
import collections
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
if not os.path.isdir(os.path.join(REPO, "server")):       # the outer scripts\ copy: the repo is beside it
    REPO = os.path.join(REPO, "BeamNG.Earth")
sys.path.insert(0, os.path.join(REPO, "server"))

LAT0, LON0 = 54.69, 25.28
KX, KY = 111320.0 * math.cos(math.radians(LAT0)), 110574.0
TS = 500.0
WIDTH = {"motorway": 7.0, "trunk": 7.0, "primary": 7.0, "secondary": 7.0, "tertiary": 6.0, "unclassified": 5.5,
         "residential": 5.5, "living_street": 5.0, "service": 3.5}
HOOKS = (("server/blockworker.py", "vilniussigns.streetscape"), ("server/earthd.py", "vilniussigns.streetscape"),
         ("server/signstream.py", "vilniussigns.replaces"), ("server/signstream.py", "speeds, rsign_mesh = None, None"), ("server/revisit.py", "vilniussigns.key"))


def enu(la, lo):
    return (np.asarray(lo) - LON0) * KX, (np.asarray(la) - LAT0) * KY


def geo(x, y):
    return LAT0 + np.asarray(y) / KY, LON0 + np.asarray(x) / KX


class _Spec:
    def __init__(self, cls, width):
        self.cls, self.width = cls, width


def _road_width(w):
    c = w["cls"]
    base = c.replace("_link", "")
    try:
        return float(w["lanes"]) * 3.25
    except (TypeError, ValueError):
        pass
    one = w.get("oneway") == "yes" or c.endswith("_link")
    return WIDTH.get(base, 5.5) if one else WIDTH.get(base, 5.5) + (WIDTH.get(base, 5.5) if base in ("motorway", "trunk", "primary", "secondary") else 0.0)


def run(roads_json, png_dir=None, report=None, buildings_json=None):
    import vilniussigns as vs
    import vilniusprops as vp
    osm = json.load(open(roads_json, encoding="utf-8"))
    segs = []
    for w in osm["ways"]:
        x, y = enu([p[0] for p in w["pts"]], [p[1] for p in w["pts"]])
        segs.append((w["cls"], _Spec(w["cls"], _road_width(w)), np.column_stack([x, y])))
    poles = [(float(a), float(b), g) for (la, lo, g) in osm["poles"] for a, b in [enu(la, lo)]]
    for c, s, p in segs:                            # the furniture's 60 m lamps on both sides of trunk / primary
        if c.replace("_link", "") in ("trunk", "primary", "secondary"):
            acc = 0.0
            for i in range(len(p) - 1):
                d = p[i + 1] - p[i]
                L = math.hypot(*d)
                if L < 1e-6:
                    continue
                t = d / L
                n = np.array([-t[1], t[0]])
                s0 = (-acc) % 60.0
                while s0 < L:
                    q = p[i] + t * s0
                    for sg in (1, -1):
                        poles.append((float(q[0] + n[0] * sg * (s.width / 2 + 0.6)),
                                      float(q[1] + n[1] * sg * (s.width / 2 + 0.6)), "streetlight"))
                    s0 += 60.0
                acc += L
    grid, kept = {}, []                              # thin_poles: 20 m between guessed lamps / poles
    for x, y, g in poles:
        cx, cy = int(x // 20), int(y // 20)
        if any(math.hypot(x - a, y - b) < 20 for i in (-1, 0, 1) for j in (-1, 0, 1) for a, b, _ in grid.get((cx + i, cy + j), ())):
            continue
        grid.setdefault((cx, cy), []).append((x, y, g))
        kept.append((x, y, g))
    poles = kept
    roads_by, poles_by = {}, {}
    for c, s, p in segs:
        for tx in range(int(p[:, 0].min() // TS) - 1, int(p[:, 0].max() // TS) + 2):
            for ty in range(int(p[:, 1].min() // TS) - 1, int(p[:, 1].max() // TS) + 2):
                roads_by.setdefault((tx, ty), []).append((c, s, p))
    for x, y, g in poles:
        poles_by.setdefault((int(x // TS), int(y // TS)), []).append((x, y, g))
    bld = []                                         # the buildings' rings (OSM footprints), ENU
    bj = buildings_json or os.path.join(os.path.dirname(roads_json), "vilnius_qc_buildings.json")
    if os.path.isfile(bj):
        for ring in json.load(open(bj, encoding="utf-8"))["rings"]:
            a = np.asarray(ring, np.float64)
            bx, by = enu(a[:, 0], a[:, 1])
            bld.append(np.column_stack([bx, by]))
    else:
        print("  FAIL no building footprints (%s): the 'signs inside buildings' gate cannot run" % bj)
    bld_by = {}
    for r in bld:
        for tx in range(int(r[:, 0].min() // TS), int(r[:, 0].max() // TS) + 1):
            for ty in range(int(r[:, 1].min() // TS), int(r[:, 1].max() // TS) + 1):
                bld_by.setdefault((tx, ty), []).append(r)
    data = vs.load()
    if not len(data["lat"]):
        print("  FAIL no sign data (vilnius_mapillary_signs.npz / ket_map.json)")
        return 1
    x, y = enu(data["lat"], data["lon"])
    heights = {k[8:]: float(v.get("height", 1)) for k, v in data["manifest"].items()}
    signs = data["signs"]
    for k, v in data["manifest"].items():
        s = signs.setdefault(k[8:], {})
        for f in ("h_m", "role", "code"):
            if v.get(f):
                s.setdefault(f, v[f] if f != "code" else str(v[f]))
    tiles = collections.defaultdict(list)
    for i in range(len(x)):
        tiles[(int(x[i] // TS), int(y[i] // TS))].append(i)
    ST = vs.Stats()
    inroad = clr = straps_n = 0
    rows, cand_n = [], 0
    t0 = time.time()
    G = vs.GHOST_M
    for (tx, ty), idx in tiles.items():
        rd = [it for dx in (-1, 0, 1) for dy in (-1, 0, 1) for it in roads_by.get((tx + dx, ty + dy), ())
              if it[2][:, 0].max() > tx * TS - 60 and it[2][:, 0].min() < tx * TS + TS + 60
              and it[2][:, 1].max() > ty * TS - 60 and it[2][:, 1].min() < ty * TS + TS + 60]
        pl = [p for dx in (-1, 0, 1) for dy in (-1, 0, 1) for p in poles_by.get((tx + dx, ty + dy), ())]
        ii = [i for dx in (-1, 0, 1) for dy in (-1, 0, 1) for i in tiles.get((tx + dx, ty + dy), ())
              if tx * TS - G <= x[i] < tx * TS + TS + G and ty * TS - G <= y[i] < ty * TS + TS + G]
        c = [(float(x[i]), float(y[i]), str(data["key"][i]), float(data["facing"][i]), int(i),
              (int(x[i] // TS), int(y[i] // TS)) == (tx, ty)) for i in ii]
        cand_n += len(idx)
        R = vp.Roads(rd)
        rg = [r for dx in (-1, 0, 1) for dy in (-1, 0, 1) for r in bld_by.get((tx + dx, ty + dy), ())
              if r[:, 0].max() > tx * TS - G - 2 and r[:, 0].min() < tx * TS + TS + G + 2
              and r[:, 1].max() > ty * TS - G - 2 and r[:, 1].min() < ty * TS + TS + G + 2]
        rr = vs.place(c, R, pl, lambda a, b: vp.district(*map(float, geo(a, b))), signs, heights, ST, rings=rg)
        rows += rr
        straps_n += len({(r[1], r[2]) for r in rr if r[0].startswith("lts_clamp")})   # (a pole in two tiles' rows counts per tile, like the stats)
        for r in rr:
            if vs.is_mount(r[0]) and not r[0].startswith("lts_post"):
                continue
            if r[3] > 4.6 or r[0].startswith("lts_clamp"):
                continue
            n = R.nearest(r[1], r[2], 5)
            if n and n[0] < -0.01:
                inroad += 1
            elif n and n[0] < vs.CLEAR_WARN_M:
                clr += 1
    elapsed = time.time() - t0
    plates = [r for r in rows if not vs.is_mount(r[0])]
    mounts = [r for r in rows if vs.is_mount(r[0])]
    # duplicates: same model within 3 m, +-35 deg, same height
    g = collections.defaultdict(list)
    for r in plates:
        g[(r[0], int(r[1] // 3), int(r[2] // 3))].append(r)
    dup = 0
    for r in plates:
        for i in (-1, 0, 1):
            for j in (-1, 0, 1):
                for q in g.get((r[0], int(r[1] // 3) + i, int(r[2] // 3) + j), ()):
                    if q is not r and id(q) > id(r) and math.hypot(q[1] - r[1], q[2] - r[2]) < 3.0 \
                            and vs._adiff(q[4], r[4]) <= 35 and abs(q[3] - r[3]) < 0.05:
                        dup += 1
    # z-stack gaps
    st = collections.defaultdict(list)
    for r in plates:
        if r[0] != "lts_k534a":
            st[(round(r[1], 2), round(r[2], 2), r[4])].append(r)
    gaps = []
    for v in st.values():
        v = sorted(v, key=lambda r: -r[3])
        for a, b in zip(v, v[1:]):
            gaps.append((a[3] - vs._plate_h(a[0][4:], signs, heights) / 2) - (b[3] + vs._plate_h(b[0][4:], signs, heights) / 2))
    gaps = np.array(gaps)
    gaps_out = int(((gaps < 0.02) | (gaps > 0.15)).sum()) if len(gaps) else 0
    # posts near surviving poles; clamps on surviving poles only
    pg = {}
    for px, py, _ in poles:
        pg.setdefault((int(px // 3), int(py // 3)), []).append((px, py))

    def near_pole(r, d):
        return any(math.hypot(r[1] - a, r[2] - b) < d for i in (-1, 0, 1) for j in (-1, 0, 1)
                   for a, b in pg.get((int(r[1] // 3) + i, int(r[2] // 3) + j), ()))
    postnear = sum(1 for r in mounts if r[0].startswith("lts_post") and near_pole(r, 3.0))
    on_removed = sum(1 for r in mounts if r[0].startswith("lts_clamp") and not near_pole(r, 0.5))
    # stock signs: signstream skips roadsigns / speedsigns in the box when vilniussigns.replaces() says so (the hooks
    # must be in the files; the tile test itself is in test_vilniussigns.py)
    unswapped = 0
    for rel, needle in HOOKS:
        p = os.path.join(REPO, *rel.split("/"))
        try:
            ok = needle in open(p, encoding="utf-8", errors="replace").read()
        except OSError:
            ok = False
        if not ok:
            unswapped += 1
            print("  FAIL hook missing: %s in %s" % (needle, rel))
    bld_rings = {k: vs.Rings(v) for k, v in bld_by.items()}
    inb = 0
    for r in rows:
        if bld_rings.get((int(r[1] // TS), int(r[2] // TS))) is not None \
                and bld_rings[(int(r[1] // TS), int(r[2] // TS))].hit(r[1], r[2], vs.BUILDING_BUF_M):
            inb += 1
    posts = sum(1 for r in mounts if r[0].startswith("lts_post"))
    overhead = sum(1 for r in mounts if r[0].startswith(("lts_cantilever", "lts_gantry")))
    straps = straps_n
    mount_total = posts + straps + overhead
    sum_ok = int(ST.get("mount_post", 0) + ST.get("mount_pole", 0) + ST.get("mount_overhead", 0) != mount_total)
    dropped = ST.get("dropped_unsnappable", 0)
    rep = dict(candidates=cand_n, rows=len(rows), plates=len(plates), mount_total=mount_total,
               mounts=dict(posts=posts, pole_straps=straps, overhead=overhead,
                           clamp_pieces=sum(1 for r in mounts if r[0].startswith("lts_clamp")),
                           by_model=dict(collections.Counter(r[0] for r in mounts))),
               seconds=round(elapsed, 1), hard=dict(in_carriageway=inroad, signs_in_buildings=inb, mount_summary_mismatch=sum_ok, duplicates=dup, stack_gaps_out=gaps_out,
                                                    posts_near_pole=postnear, on_removed_poles=on_removed, unswapped_stock=unswapped,
                                                    drop_rate_pct=round(100.0 * dropped / max(cand_n, 1), 2), clearance_lt_035=clr),
               info=dict(heading_gt_25=ST.get("heading_warn", 0), **{k: v for k, v in sorted(ST.items()) if k != "heading_warn"}))
    print("[qc lt signs] full city: %d signs -> %d plates on %d mounts (%d posts + %d pole straps + %d overhead; %d clamp pieces) in %.0f s"
          % (cand_n, len(plates), mount_total, posts, straps, overhead, rep["mounts"]["clamp_pieces"], elapsed))
    hard = rep["hard"]
    fails = [k for k, v in hard.items() if (v >= 5.0 if k == "drop_rate_pct" else v != 0)]
    for k, v in hard.items():
        print("  %-18s %s%s" % (k, v, "   FAIL" if k in fails else ""))
    print("  info: heading deviation > 25 deg (road axis wins): %d; %s" % (ST.get("heading_warn", 0), {k: v for k, v in sorted(ST.items()) if k != "heading_warn"}))
    if report:
        os.makedirs(os.path.dirname(os.path.abspath(report)), exist_ok=True)
        with open(report, "w", encoding="utf-8") as fh:
            json.dump(rep, fh, indent=1)
    if png_dir:
        try:
            _png(png_dir, rows, segs, poles, signs, bld)
        except ImportError:
            print("  (matplotlib is not installed: no QA PNGs)")
    return 1 if fails else 0


AREAS = (("old_town", 54.6786, 25.2870, 170), ("seskine", 54.7209, 25.2252, 190), ("gedimino_pr", 54.6869, 25.2698, 170),
         ("ukmerges_primary", 54.7160, 25.2420, 230), ("a1_overpass", 54.7370, 25.1500, 600))


def _png(out, rows, segs, poles, signs, bld=()):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import vilniussigns as vs
    os.makedirs(out, exist_ok=True)
    COL = {"1": "#d62828", "2": "#1d4ed8", "3": "#b45309", "4": "#0f766e", "5": "#4b5563"}
    for name, la, lo, rad in AREAS:
        cx, cy = enu(la, lo)
        fig, ax = plt.subplots(figsize=(9, 9), dpi=110)
        from matplotlib.patches import Polygon
        for b in bld:                                # the OSM building footprints, light grey
            if b[:, 0].max() < cx - rad or b[:, 0].min() > cx + rad or b[:, 1].max() < cy - rad or b[:, 1].min() > cy + rad:
                continue
            ax.add_patch(Polygon(b, closed=True, fc="#e3e5e8", ec="#c4c8cd", lw=0.4, zorder=0))
        for c, s, p in segs:
            if p[:, 0].max() < cx - rad or p[:, 0].min() > cx + rad or p[:, 1].max() < cy - rad or p[:, 1].min() > cy + rad:
                continue
            ax.plot(p[:, 0], p[:, 1], color="#9aa0a6", lw=max(s.width * 0.55, 0.8), solid_capstyle="butt", zorder=1)
        for px, py, g in poles:
            if abs(px - cx) < rad and abs(py - cy) < rad:
                ax.plot(px, py, "s", ms=5, color="#2a9d8f", zorder=2)
        for r in rows:
            if abs(r[1] - cx) >= rad or abs(r[2] - cy) >= rad:
                continue
            g = r[0]
            if g.startswith("lts_post") or g.startswith("lts_cantilever") or g.startswith("lts_gantry"):
                ax.plot(r[1], r[2], "o", ms=3.5, color="#111", zorder=3)
                continue
            if g.startswith("lts_clamp"):
                continue
            code = str(signs.get(g[4:], {}).get("code", "5"))[:1]
            f = math.radians(r[4] - 90.0)
            ax.arrow(r[1], r[2], 4.5 * math.cos(f), 4.5 * math.sin(f), head_width=2.2, length_includes_head=True,
                     color=COL.get(code, "#4b5563"), lw=0.4, zorder=4, alpha=0.9)
        ax.set_xlim(cx - rad, cx + rad)
        ax.set_ylim(cy - rad, cy + rad)
        ax.set_aspect("equal")
        ax.set_title("KET signs: %s (arrows = the way the plate faces; red 1xx warning, blue 2xx priority, brown 3xx prohibitory, teal 4xx mandatory, grey 5xx; black = post / mast, teal squares = surviving poles, light grey = building footprints)" % name.replace("_", " "), fontsize=6.5, wrap=True)
        ax.tick_params(labelsize=6)
        fig.savefig(os.path.join(out, "step3_%s.png" % name), bbox_inches="tight")
        plt.close(fig)
    # city overview: sign density (50 m cells)
    xs = np.array([r[1] for r in rows if not vs.is_mount(r[0])])
    ys = np.array([r[2] for r in rows if not vs.is_mount(r[0])])
    fig, ax = plt.subplots(figsize=(9, 9), dpi=110)
    h = ax.hist2d(xs, ys, bins=(int((xs.max() - xs.min()) / 100), int((ys.max() - ys.min()) / 100)), cmap="magma", cmin=1)
    ax.set_aspect("equal")
    ax.set_title("KET signs per 100 m cell, whole city (%d plates)" % len(xs), fontsize=8)
    fig.colorbar(h[3], ax=ax, shrink=0.7)
    fig.savefig(os.path.join(out, "step3_city_density.png"), bbox_inches="tight")
    plt.close(fig)
    print("  QA PNGs in %s" % out)


if __name__ == "__main__":
    sys.exit(run(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(REPO), "data", "lithuania", "city", "vilnius_qc_roads.json")))
