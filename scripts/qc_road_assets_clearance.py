#!/usr/bin/env python3
"""Automated Hard-Fail QC Gate for P1-A: Zero Signs, Lamps, Poles, Props & Trees on Driveable Roads.

Supports --tiles (4 representative Vilnius tiles) and --full-city (Vilnius city box grid),
printing total_chunks_scanned, total_items_repaired, % kept / % relocated / % dropped,
floating-Z check (<= 0.15 m), and rendering before/after 2D top-down clearance plots.
Exits non-zero on any hard-fail violation.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
DATA_ROOT = REPO_ROOT.parent / "data" / "lithuania"
PREVIEW_DIR = REPO_ROOT / "tmp" / "previews" / "p1a_clearance"

sys.path.insert(0, str(REPO_ROOT / "server"))

import carriagewaymask as cm  # noqa: E402
import citylamps  # noqa: E402
import furniture  # noqa: E402
import roadwear  # noqa: E402
import vilniusads  # noqa: E402
import vilniuscafes  # noqa: E402
import vilniusmly  # noqa: E402
import vilniusprops  # noqa: E402
import vilniussigns  # noqa: E402
import vilniustrolley  # noqa: E402

REPRO_TILES = [
    ("old_town", "Old Town (Pilies / Didzioji)", 54.6835, 25.2875),
    ("naujamiestis", "Naujamiestis (Basanaviciaus)", 54.6799, 25.2720),
    ("snipiskes", "Snipiskes (Konstitucijos / Lvovo)", 54.6955, 25.2765),
    ("major_junction", "Major Junction (GV / Ukmerges)", 54.6915, 25.2630),
]

CLS_WIDTH = {
    "motorway": 12.0, "motorway_link": 6.5, "trunk": 11.0, "trunk_link": 6.0,
    "primary": 10.0, "primary_link": 5.5, "secondary": 8.5, "secondary_link": 5.0,
    "tertiary": 7.5, "tertiary_link": 4.5, "residential": 6.0, "unclassified": 6.0,
    "living_street": 4.5, "service": 4.0, "busway": 7.0, "track": 3.5,
}
DRIVEABLE = set(CLS_WIDTH.keys())
# Footways, paths, cycleways, pedestrian streets: their own non-car category (qc_walks.py), never in the carriageway
# mask; props standing on them and their overlap with the carriageways are reported (--strict-walks fails on them).
import qc_walks  # noqa: E402
NON_CAR = set(qc_walks.NON_CAR_CLASSES)
HALF_TILE = 128.0
HALO = 40.0


def _in_compact_mask(x: float, y: float, segs: list[list[float]]) -> bool:
    """Exact mirror of trees.lua's inRoadMask() segment-distance check."""
    for ax, ay, bx, by, r in segs:
        dx, dy = bx - ax, by - ay
        l2 = dx * dx + dy * dy
        t = 0.0
        if l2 > 1e-9:
            t = max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / l2))
        ex = x - (ax + t * dx)
        ey = y - (ay + t * dy)
        if ex * ex + ey * ey < r * r:
            return True
    return False


def _render_tile_plot(slug: str, title: str, near_roads, before_pts, after_pts, before_trees, after_trees):
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    W, H = 640, 640
    im = Image.new("RGB", (W * 2 + 12, H + 36), (22, 24, 28))
    dr = ImageDraw.Draw(im)

    def to_px(x, y, xoff):
        u = int((x + HALF_TILE) / (2.0 * HALF_TILE) * (W - 1)) + xoff
        v = int((HALF_TILE - y) / (2.0 * HALF_TILE) * (H - 1)) + 36
        return u, v

    for panel_idx, (lbl, pts, trs) in enumerate([
        (f"BEFORE: {title}", before_pts, before_trees),
        (f"AFTER (P1-A CarriagewayMask): {title}", after_pts, after_trees),
    ]):
        xoff = panel_idx * (W + 12)
        dr.rectangle([xoff, 0, xoff + W, 34], fill=(32, 36, 44))
        dr.text((xoff + 8, 10), lbl, fill=(240, 240, 245))
        dr.rectangle([xoff, 36, xoff + W, H + 36], fill=(34, 40, 34))
        # Draw roads
        for _fid, sp, pts3 in near_roads:
            xy = pts3[:, :2]
            pw = max(2, int(sp.width * (W / (2.0 * HALF_TILE))))
            coords = [to_px(float(px), float(py), xoff) for px, py in xy]
            if len(coords) >= 2:
                dr.line(coords, fill=(78, 82, 90), width=pw)
        # Draw trees
        for x, y, viol in trs:
            u, v = to_px(x, y, xoff)
            col = (255, 60, 60) if viol else (60, 190, 85)
            dr.ellipse([u - 3, v - 3, u + 3, v + 3], fill=col)
        # Draw props/signs/poles
        for x, y, viol in pts:
            u, v = to_px(x, y, xoff)
            col = (255, 220, 40) if viol else (80, 190, 255)
            dr.rectangle([u - 3, v - 3, u + 3, v + 3], fill=col)

    im.save(PREVIEW_DIR / f"clearance_{slug}.png")


def evaluate_tile(slug: str, title: str, lat0: float, lon0: float, shared: dict, render: bool = False) -> dict:
    kx = 111320.0 * math.cos(math.radians(lat0))
    ky = 110574.0

    def to_xy(la, lo):
        return (np.asarray(lo, np.float64) - lon0) * kx, (np.asarray(la, np.float64) - lat0) * ky

    dlat = (HALF_TILE + HALO) / ky
    dlon = (HALF_TILE + HALO) / kx
    la0, la1 = lat0 - dlat, lat0 + dlat
    lo0, lo1 = lon0 - dlon, lon0 + dlon

    near_roads = []
    f_roads = []
    for idx, w in enumerate(shared["ways"]):
        cls = str(w.get("cls") or "")
        if cls not in DRIVEABLE:
            continue
        pts_ll = np.asarray(w["pts"], np.float64)
        if len(pts_ll) < 2:
            continue
        if pts_ll[:, 0].max() < la0 or pts_ll[:, 0].min() > la1 or pts_ll[:, 1].max() < lo0 or pts_ll[:, 1].min() > lo1:
            continue
        x, y = to_xy(pts_ll[:, 0], pts_ll[:, 1])
        lanes = w.get("lanes")
        try:
            nl = int(str(lanes).split(";")[0]) if lanes else 0
        except Exception:
            nl = 0
        width = max(3.5, nl * 3.25) if nl > 0 else CLS_WIDTH.get(cls, 6.0)
        if w.get("oneway") in ("yes", "1", True) and nl == 0:
            width *= 0.6
        spec = SimpleNamespace(
            cls=cls, width=width, bridge=bool(w.get("bridge")), layer=int(w.get("layer") or 0),
            oneway=bool(w.get("oneway") in ("yes", "1", True)), dir=1, link=cls.endswith("_link"),
            urban=True, median=0.0, lit=True, lanes=max(1, nl or 2), speed=50.0,
            surface="asphalt", shoulder=0.0, tunnel=False, bridge_deck=False,
        )
        pts3 = np.column_stack([x, y, np.zeros(len(x))])
        near_roads.append((f"w{idx}", spec, pts3))
        f_roads.append((f"w{idx}", spec, pts3, None))

    mask = cm.CarriagewayMask.from_roads(near_roads, margin_m=cm.PROP_MARGIN_M)
    rd = vilniusprops.Roads(near_roads)
    box = (-HALF_TILE, -HALF_TILE, HALF_TILE, HALF_TILE)

    # Mock sloped ground DTM for Z-resample floating check (max 5% grade)
    def ground_z(x, y):
        return 100.0 + 0.03 * x - 0.02 * y

    class _DummyFrame:
        def enu_to_geodetic(self, x, y, z):
            return lat0 + y / ky, lon0 + x / kx, z

        def geodetic_to_enu(self, la, lo, h):
            return (lo - lon0) * kx, (la - lat0) * ky, h

    frame = _DummyFrame()

    def elev_fn(la, lo):
        x, y = to_xy(la, lo)
        return ground_z(x, y)

    # 1. Signs
    signs_data = shared["signs"]
    s_idx = vilniussigns.near(signs_data, lat0 - HALF_TILE / ky, lon0 - HALF_TILE / kx,
                              lat0 + HALF_TILE / ky, lon0 + HALF_TILE / kx)
    sx, sy = to_xy(signs_data["lat"][s_idx], signs_data["lon"][s_idx])
    cands = [(float(x), float(y), str(signs_data["key"][i]), float(signs_data["facing"][i]), int(i), True)
             for x, y, i in zip(sx, sy, s_idx)]
    heights = {k[len("bne_lts_"):]: float(v.get("height", 1.0)) for k, v in signs_data["manifest"].items()}
    s_rows = vilniussigns.place(
        cands, rd, [], lambda x, y: vilniusprops.district(lat0 + y / ky, lon0 + x / kx),
        signs_data["signs"], heights, rings=[], mask=mask,
    )
    sign_mounts = [r for r in s_rows if vilniussigns.is_mount(r[0]) or not str(r[0]).startswith("lts_k")]

    # 2. Props (before vs after)
    props_data = shared["props"]
    pm = ((props_data["lat"] >= la0) & (props_data["lat"] <= la1) &
          (props_data["lon"] >= lo0) & (props_data["lon"] <= lo1))
    p_idx = np.flatnonzero(pm)
    pts = []
    if len(p_idx):
        px, py = to_xy(props_data["lat"][p_idx], props_data["lon"][p_idx])
        for k, x, y in zip(p_idx.tolist(), px.tolist(), py.tolist()):
            q = props_data["pts"][k]
            pts.append({"k": q["k"], "id": q["id"], "x": x, "y": y, "la": q["la"], "lo": q["lo"], "t": q.get("t") or {}})
    cyc = []
    for cid, tags, cla, clo in props_data["cycle"]:
        if cla.max() < la0 or cla.min() > la1 or clo.max() < lo0 or clo.min() > lo1:
            continue
        cx, cy = to_xy(cla, clo)
        cyc.append((cid, tags, np.column_stack([cx, cy])))

    p_before = vilniusprops.place(pts, cyc, rd, [], box, {"bench": [], "bin": [], "recyclebin": [], "bench_yaw": []},
                                  lambda x, y: vilniusprops.district(lat0 + y / ky, lon0 + x / kx), mask=None)
    p_after = vilniusprops.place(pts, cyc, rd, [], box, {"bench": [], "bin": [], "recyclebin": [], "bench_yaw": []},
                                 lambda x, y: vilniusprops.district(lat0 + y / ky, lon0 + x / kx), mask=mask)

    # 3. Lamps / Furniture + Ads -> enforce_props_clearance with Z-resample
    f_rows = furniture.place(f_roads, [], box, town=True, country="LT")
    f_rows = citylamps.localize(f_rows, lambda x, y, z: "LT", mask=mask, elev_fn=elev_fn, frame=frame)

    ads_lat, ads_lon = shared["ads_lat"], shared["ads_lon"]
    am = ((ads_lat >= lat0 - HALF_TILE / ky) & (ads_lat <= lat0 + HALF_TILE / ky) &
          (ads_lon >= lon0 - HALF_TILE / kx) & (ads_lon <= lon0 + HALF_TILE / kx))
    ax, ay = to_xy(ads_lat[am], ads_lon[am])
    ad_rows_before = [["lt_ad_city", float(x), float(y), float(ground_z(x, y)), 0.0, 1.0, 2.6, 0.0]
                      for x, y in zip(ax, ay)]
    st_enforce = {}
    ad_rows_after = mask.enforce_props_clearance(ad_rows_before, elev_fn=elev_fn, frame=frame, stats=st_enforce)

    # 3b. Mapillary street props (vilniusmly.py): hydrants / pay stations join the clearance check, banners must sit on a
    # post, the manhole / storm-grate decals must lie inside a carriageway (no rings here: shop signs are not placed)
    dist_fn = lambda x, y: vilniusprops.district(lat0 + y / ky, lon0 + x / kx)
    mly = {"hydrant": 0, "judu_meter": 0, "lamp_banner": 0, "manhole": 0, "grate": 0, "decal_off_road": 0}
    mly_rows = []
    mpts = vilniusmly.near(frame, box, pad_m=5.0, classes=(vilniusmly.HYDRANT, vilniusmly.METER, vilniusmly.BANNER))
    if mpts:
        mout = vilniusprops.Out(box, mask=mask)
        vilniusmly.props(mpts, rd, [], mout, [list(r) for r in f_rows], dist_fn, mask=mask)
        for it in mout.items:
            if it[0] in ("hydrant", "judu_meter"):
                mly[it[0]] += 1
                mly_rows.append(["ltp_" + it[0], float(it[1]), float(it[2]), float(ground_z(it[1], it[2]))])
            elif it[0].startswith("lamp_banner"):
                mly["lamp_banner"] += 1
    mspots = vilniusmly.spots(frame, box)
    if mspots:
        droads = [(fid, SimpleNamespace(**{**vars(spec), "kind": "paved"}), p3, None) for fid, spec, p3, _ in f_roads]
        chunks, mst = roadwear.mapped_spots([], droads, box, mspots, 2)
        mly["manhole"], mly["grate"] = mst["manhole"], mst["grate"]
        for ch in chunks:
            q = np.asarray(ch["poly"], np.float64).reshape(-1, 4, 3)
            for c in q[:, :, :2].mean(1):
                if not mask.contains(float(c[0]), float(c[1]), margin_m=0.0):
                    mly["decal_off_road"] += 1

    # 3c. outdoor cafe terraces (vilniuscafes.py) with the QC building rings: every set must keep the cafe kerb
    # clearance (KERB_MIN_M + 0.65 m + its radius) from the carriageways
    cafe_rows = []
    lac, loc = np.array([la0, la1]), np.array([lo0, lo1])
    cven = vilniuscafes.near(frame, lac, loc)
    if cven and shared.get("rings_bb") is not None:
        bb = shared["rings_bb"]
        sel = np.flatnonzero((bb[:, 2] >= la0) & (bb[:, 0] <= la1) & (bb[:, 3] >= lo0) & (bb[:, 1] <= lo1))
        rings = []
        for k in sel.tolist():
            r = np.asarray(shared["rings"][k], np.float64)
            x, y = to_xy(r[:, 0], r[:, 1])
            rings.append(np.column_stack((x, y)))
        cout = vilniusprops.Out(box, mask=mask)
        vilniuscafes.place(cven, rd, rings, cout, [list(r) for r in f_rows], dist_fn, mask=mask)
        for it in cout.items:
            mly["cafe_sets" if it[0].startswith("cafe_set") else "cafe_planters"] = mly.get(
                "cafe_sets" if it[0].startswith("cafe_set") else "cafe_planters", 0) + 1
            lim = vilniuscafes.KERB_CLEAR_M + (vilniuscafes.SET_R if it[0].startswith("cafe_set") else 0.0)
            if mask.clearance_m(float(it[1]), float(it[2]), margin_m=0.0) < lim - 1e-6:
                mly["cafe_kerb_viol"] = mly.get("cafe_kerb_viol", 0) + 1
            cafe_rows.append(["ltp_" + it[0], float(it[1]), float(it[2]), float(ground_z(it[1], it[2]))])
    mly.setdefault("cafe_sets", 0)
    mly.setdefault("cafe_kerb_viol", 0)

    # Combine all solid road-side props/signs/lamps/ads for final clearance & float check
    all_after_rows = list(mly_rows) + cafe_rows
    for r in sign_mounts:
        all_after_rows.append([r[0], float(r[1]), float(r[2]), float(ground_z(r[1], r[2]))])
    for it in p_after:
        all_after_rows.append([it[0], float(it[1]), float(it[2]), float(ground_z(it[1], it[2]))])
    for r in f_rows:
        if r[0] not in cm.OVERHEAD_EXEMPT_GROUPS:
            all_after_rows.append([r[0], float(r[1]), float(r[2]), float(ground_z(r[1], r[2]))])
    for r in ad_rows_after:
        all_after_rows.append([r[0], float(r[1]), float(r[2]), float(r[3])])

    prop_violations = sum(1 for r in all_after_rows if mask.clearance_m(r[1], r[2], margin_m=cm.PROP_MARGIN_M) < -1e-6)
    # Non-car ways: solid props standing on a footway / cycleway (not on a crossing) and walk lines inside carriageways
    walk_near = qc_walks.near(shared.get("walks") or [], lat0, lon0, HALF_TILE)
    walk_stats = qc_walks.overlap(walk_near, lambda x, y: mask.contains(x, y, margin_m=0.0))
    walk_prop_hits = sum(1 for r in all_after_rows if qc_walks.on_walk(walk_near, r[1], r[2], margin_m=0.2))
    max_float_m = max((abs(r[3] - ground_z(r[1], r[2])) for r in all_after_rows), default=0.0)

    # 4. City Trees filtered by compact mask (half_width + 0.80 m)
    tree_lat, tree_lon = shared["tree_lat"], shared["tree_lon"]
    trm = ((tree_lat >= lat0 - HALF_TILE / ky) & (tree_lat <= lat0 + HALF_TILE / ky) &
           (tree_lon >= lon0 - HALF_TILE / kx) & (tree_lon <= lon0 + HALF_TILE / kx))
    trx, try_ = to_xy(tree_lat[trm], tree_lon[trm])
    compact_segs = mask.export_compact_mask(box, margin_m=cm.TREE_MARGIN_M)
    trees_before = [(float(x), float(y), mask.contains(float(x), float(y), margin_m=cm.TREE_MARGIN_M))
                    for x, y in zip(trx, try_)]
    trees_after = [(x, y, False) for (x, y, _) in trees_before if not _in_compact_mask(x, y, compact_segs)]
    tree_violations = sum(1 for x, y, _ in trees_after if mask.clearance_m(x, y, margin_m=cm.TREE_MARGIN_M) < -1e-6)

    if render:
        before_pts = [(float(it[1]), float(it[2]), mask.contains(float(it[1]), float(it[2]), margin_m=cm.PROP_MARGIN_M))
                      for it in p_before] + [
            (float(r[1]), float(r[2]), mask.contains(float(r[1]), float(r[2]), margin_m=cm.PROP_MARGIN_M))
            for r in ad_rows_before
        ]
        after_pts = [(r[1], r[2], mask.contains(r[1], r[2], margin_m=cm.PROP_MARGIN_M)) for r in all_after_rows]
        _render_tile_plot(slug, title, near_roads, before_pts, after_pts, trees_before, trees_after)

    total_before = len(p_before) + len(ad_rows_before) + len(trees_before) + len(sign_mounts) + len(f_rows)
    dropped_trees = len(trees_before) - len(trees_after)
    dropped_props = max(0, len(p_before) - len(p_after)) + st_enforce.get("dropped", 0)
    relocated = st_enforce.get("relocated", 0) + sum(
        1 for it in p_before if mask.contains(float(it[1]), float(it[2]), margin_m=cm.PROP_MARGIN_M)
    )
    kept = max(0, total_before - dropped_trees - dropped_props - relocated)

    return {
        "slug": slug,
        "title": title,
        "prop_violations": prop_violations,
        "tree_violations": tree_violations,
        "max_float_m": max_float_m,
        "kept": kept,
        "relocated": relocated,
        "dropped": dropped_trees + dropped_props,
        "repaired": relocated + dropped_trees + dropped_props,
        "compact_segs": len(compact_segs),
        "walk_prop_hits": walk_prop_hits,
        "walk_overlaps": walk_stats["overlaps"],
        "walk_km": walk_stats["walk_km"],
        "bike_km": walk_stats["bike_km"],
        "mly": mly,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiles", action="store_true", help="Run on 4 representative Vilnius tiles + render plots")
    ap.add_argument("--full-city", action="store_true", help="Run across Vilnius city box grid")
    ap.add_argument("--strict-walks", action="store_true",
                    help="fail on props standing on footways / cycleways (reported either way)")
    args = ap.parse_args()
    if not args.tiles and not args.full_city:
        args.tiles = True

    roads_doc = json.load(open(DATA_ROOT / "city" / "vilnius_qc_roads.json", encoding="utf-8"))
    ads_lat, ads_lon, _ = vilniusads._load()
    trees_npz = np.load(DATA_ROOT / "trees" / "vilnius_trees.npz", allow_pickle=False)
    shared = {
        "ways": roads_doc["ways"],
        "walks": qc_walks.load(DATA_ROOT),
        "signs": vilniussigns.load(),
        "props": vilniusprops.load(),
        "ads_lat": ads_lat,
        "ads_lon": ads_lon,
        "tree_lat": np.asarray(trees_npz["lat"], np.float64),
        "tree_lon": np.asarray(trees_npz["lon"], np.float64),
    }
    try:                                    # (the building rings the cafe terraces need: their facades)
        rings = json.load(open(DATA_ROOT / "city" / "vilnius_qc_buildings.json", encoding="utf-8"))["rings"]
        shared["rings"] = rings
        shared["rings_bb"] = np.array([[min(p[0] for p in r), min(p[1] for p in r), max(p[0] for p in r),
                                        max(p[1] for p in r)] if r else [0, 0, 0, 0] for r in rings], np.float64)
    except (OSError, KeyError, ValueError):
        shared["rings_bb"] = None

    targets = list(REPRO_TILES)
    if args.full_city:
        # 4x4 city-wide grid across Vilnius urban box (54.655..54.735, 25.215..25.325)
        for r_i, la in enumerate(np.linspace(54.660, 54.730, 4)):
            for c_i, lo in enumerate(np.linspace(25.220, 25.320, 4)):
                targets.append((f"city_{r_i}_{c_i}", f"Vilnius Grid ({la:.4f}, {lo:.4f})", float(la), float(lo)))

    tot_prop_viol = 0
    tot_tree_viol = 0
    max_float = 0.0
    tot_kept = tot_reloc = tot_drop = tot_repaired = 0
    tot_walk_hits = tot_walk_overlaps = 0
    tot_mly = {}

    for idx, (slug, title, la, lo) in enumerate(targets):
        res = evaluate_tile(slug, title, la, lo, shared, render=(args.tiles and idx < 4))
        tot_prop_viol += res["prop_violations"]
        tot_tree_viol += res["tree_violations"]
        max_float = max(max_float, res["max_float_m"])
        tot_kept += res["kept"]
        tot_reloc += res["relocated"]
        tot_drop += res["dropped"]
        tot_repaired += res["repaired"]
        tot_walk_hits += res["walk_prop_hits"]
        tot_walk_overlaps += res["walk_overlaps"]
        for k, v in res["mly"].items():
            tot_mly[k] = tot_mly.get(k, 0) + v
        if args.tiles or res["prop_violations"] or res["tree_violations"]:
            print(f"[{slug}] prop_viol={res['prop_violations']} tree_viol={res['tree_violations']} "
                  f"max_float={res['max_float_m']:.3f}m compact_segs={res['compact_segs']} "
                  f"walk_km={res['walk_km']} bike_km={res['bike_km']} props_on_walks={res['walk_prop_hits']} "
                  f"walk_overlaps={res['walk_overlaps']}")

    total = max(1, tot_kept + tot_reloc + tot_drop)
    print(f"\ntotal_chunks_scanned={len(targets)}")
    print(f"total_items_repaired={tot_repaired}")
    print(f"kept={100.0 * tot_kept / total:.1f}% ({tot_kept}) | "
          f"relocated={100.0 * tot_reloc / total:.1f}% ({tot_reloc}) | "
          f"dropped={100.0 * tot_drop / total:.1f}% ({tot_drop})")
    print(f"prop_violations={tot_prop_viol} | tree_violations={tot_tree_viol} | max_float_m={max_float:.3f}")
    print(f"non_car: props_on_walks={tot_walk_hits} | walk_carriageway_overlaps={tot_walk_overlaps}"
          f"{' [strict]' if args.strict_walks else ' [report only]'}")
    walk_fail = args.strict_walks and tot_walk_hits > 0
    print("mapillary street props: " + " | ".join(f"{k}={v}" for k, v in tot_mly.items()))

    if tot_prop_viol > 0 or tot_tree_viol > 0 or max_float > 0.15 or walk_fail or tot_mly.get("decal_off_road", 0) \
            or tot_mly.get("cafe_kerb_viol", 0):
        print("FAIL: P1-A roadside asset clearance gate failed.")
        return 1
    print("PASS: P1-A roadside asset clearance gate passed (0 violations).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
