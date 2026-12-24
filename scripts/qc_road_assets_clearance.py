#!/usr/bin/env python3
"""Automated Hard-Fail QC Gate for P1-A: Zero Signs, Lamps, Poles, Props & Trees on Driveable Roads.

Supports --tiles (4 representative Vilnius tiles) and --full-city (Vilnius city box grid),
printing total_chunks_scanned, total_items_repaired, % kept / % relocated / % dropped,
floating-Z check (<= 0.15 m), and rendering before/after 2D top-down clearance plots.
The roads and bridges are the server's own (2026-12-23): the cached Overture map cells through roads.road_specs /
placement_context and roads.BridgeProfiles on the graded ground, real roads.Spec / DeckSpec objects. (It built mock
specs with a "bridge" field the server's Spec did not have, so it passed while 41 poles stood through real bridges.)
Bridge check: seeded items under and on every deck near the tile (sign with plates, trolleybus pole with its wire,
hydrant) go through the server's final pass, with the tile's own signs, poles and lamps; none may be left in a deck.
Exits non-zero on any hard-fail violation.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
DATA_ROOT = REPO_ROOT.parent / "data" / "lithuania"
PREVIEW_DIR = REPO_ROOT / "tmp" / "previews" / "p1a_clearance"

sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(REPO_ROOT / "server"))

os.environ.setdefault("BNE_REGIONAL_POLES", "europe")
os.environ.setdefault("BNE_GRADE_MAJOR", "60")

import carriagewaymask as cm  # noqa: E402
import citylamps  # noqa: E402
import furniture  # noqa: E402
import geodesy  # noqa: E402
import grading  # noqa: E402
import mapcells  # noqa: E402
import mapgeom  # noqa: E402
import roads as roadsmod  # noqa: E402
import roadwear  # noqa: E402
import roadwidth  # noqa: E402
import vilniusads  # noqa: E402
import vilniuscafes  # noqa: E402
import vilniuscity  # noqa: E402
import vilniuswalls  # noqa: E402
import vilniusmly  # noqa: E402
import vilniusprops  # noqa: E402
import vilniussigns  # noqa: E402
import vilniustrolley  # noqa: E402

REPRO_TILES = [
    ("old_town", "Old Town (Pilies / Didzioji)", 54.6835, 25.2875),
    ("naujamiestis", "Naujamiestis (Basanaviciaus)", 54.6799, 25.2720),
    ("snipiskes", "Snipiskes (Konstitucijos / Lvovo)", 54.6955, 25.2765),
    ("major_junction", "Major Junction (GV / Ukmerges)", 54.6915, 25.2630),
    ("savanoriu_viaduct", "Savanoriu viaduct (A1)", 54.6699, 25.2279),
]

DRIVEABLE = {"motorway", "trunk", "primary", "secondary", "tertiary", "residential", "unclassified", "living_street",
             "service", "busway"}
# Footways, paths, cycleways, pedestrian streets: their own non-car category (qc_walks.py), never in the carriageway
# mask; props standing on them and their overlap with the carriageways are reported (--strict-walks fails on them).
import qc_walks  # noqa: E402
NON_CAR = set(qc_walks.NON_CAR_CLASSES)
HALF_TILE = 128.0
HALO = 40.0


def _urban(la, lo):
    return np.ones(np.shape(la), bool)


class ServerMap:
    """The server's roads and bridges round a point, from the game's own map cache (cache/mapdata, no network)."""

    def __init__(self):
        import vilnius_road_check
        root = REPO_ROOT.parent / "cache" / "mapdata" / "v2" / "overture-pmt2"
        rel = sorted((p for p in root.glob("*") if (p / "roads.10" / "14").is_dir()), key=lambda p: p.name)
        if not rel:
            raise SystemExit(f"FAIL: no cached map cells under {root}: start the server once near Vilnius")
        self.release = rel[-1]
        self.dem = vilnius_road_check.Dem(str(DATA_ROOT / "terrarium"))
        self.cells = {}
        self.widths = roadwidth.RoadWidths(self._buildings, None).get
        self.grader = grading.Grader(geodesy.EnuFrame(54.68, 25.29), self, self.raw)

    def raw(self, la, lo, *_):
        la, lo = np.asarray(la, np.float64), np.asarray(lo, np.float64)
        h = np.asarray(self.dem.at(la.ravel(), lo.ravel()), np.float64)
        miss = ~np.isfinite(h)                  # (no LiDAR there: level ground)
        if miss.any():
            h[miss] = float(np.median(h[~miss])) if not miss.all() else 100.0
        return h.reshape(la.shape)

    def ground(self, la, lo):
        la, lo = np.asarray(la, np.float64), np.asarray(lo, np.float64)
        return np.asarray(self.grader.apply(la, lo, self.raw(la, lo)), np.float64)

    def _features(self, layer, name, x, y):
        p = self.release / name / "14" / str(x) / f"{y}.npz"
        if not p.exists():
            return None
        q = np.load(p, allow_pickle=True)
        return mapgeom.Features.from_arrays(layer, {n: q[n] for n in q.files if n not in ("provenance", "en.local")}, "")

    def _buildings(self, key):
        return self._features("buildings", "buildings", key.x, key.y)

    def cell(self, key, layers=("roads",), kind="demand"):
        z, x, y = (key.z, key.x, key.y) if hasattr(key, "x") else tuple(key)
        if (x, y) not in self.cells:
            f = self._features("roads", "roads.10", x, y)
            if f is not None:
                vilniuscity.join(f)             # (the city's own widths, as the server's cell load does)
            self.cells[x, y] = f
        return SimpleNamespace(layers={n: (self.cells[x, y] if n == "roads" else None) for n in layers}, key=key)

    def near(self, frame, lat, lon, reach):
        """(near_roads, decks) as blockworker hands them to the props' final pass: roads_out's tuples with real Specs;
        the bridges' parts with DeckSpecs and the slabs they are drawn with (sidewalks, shift, tapers)."""
        dla, dlo = reach / 110574.0, reach / (111320.0 * math.cos(math.radians(lat)))
        box = (lat - dla, lon - dlo, lat + dla, lon + dlo)
        cells = [self.cell(k).layers["roads"] for k in mapcells.cells_for_bbox(*box)]
        cells = [f for f in cells if f is not None]
        place = roadsmod.placement_context(cells, _urban, self.widths, False)
        out, seen, where = [], set(), {}
        for f in cells:
            specs = roadsmod.road_specs(f, _urban, self.widths)
            for i in range(len(f)):
                fid = str(f.ids[i])
                where.setdefault(fid, (f, i))
                if specs[i] is None or fid in seen:
                    continue
                seen.add(fid)
                for ring in roadsmod.ground_parts(f, i):
                    e, n = mapgeom.enu_xy(f, frame, ring)
                    if len(e) < 2 or e.max() < -reach or e.min() > reach or n.max() < -reach or n.min() > reach:
                        continue
                    ring = place.ring(frame, f, i, ring, specs[i], fid)
                    e, n, _ = frame.geodetic_to_enu(ring[:, 1], ring[:, 0], 0.0)
                    out.append((fid, specs[i], np.column_stack((e, n, np.zeros(len(e)))), ring[:, 0]))
        prof = roadsmod.BridgeProfiles(frame, lambda k: self.cell(k).layers["roads"], self.ground)
        prof.wet, prof.infra_fn, prof.water_fn = None, (lambda k: None), (lambda k: None)
        parts = list(prof.parts(cells, (-reach, -reach, reach, reach)))
        shift = roadsmod.deck_shift_fn(frame, cells, _urban, self.widths, False)
        width = roadsmod.deck_width_fn(frame, cells)
        slabs = []
        for fid, spec, xy, z, *_ in parts:
            f, i = where[str(fid)]
            pts = np.column_stack((np.asarray(xy, np.float64)[:, :2], z))
            sh = shift(fid, pts)
            pts = pts if sh is None else roadsmod.offset_polyline(pts, sh)
            ws = width(fid, pts)
            w, off = roadsmod._deck_frame(spec, roadsmod.deck_walks(f, i, roadsmod.road_specs(f, _urban, self.widths)))
            slab = {"fid": str(fid), "deck": True, "w": w, "n": roadsmod.offset_polyline(pts, off) if off else pts}
            if ws is not None:
                slab["ws"] = [float(v + w - spec.width) for v in ws]
            slabs.append(slab)
        return out, parts, slabs


def bridge_check(frame, box, near_roads, parts, slabs, elev_fn, ground_z, rows) -> dict:
    """The server's final pass (carriagewaymask.enforce_props_clearance) on rows, the tile's own items, and on seeded
    ones under / on every deck: what is left in a deck, a painted strip or a lane, and plates or wires off their post."""
    for _fid, spec, *_ in near_roads:
        assert isinstance(spec, roadsmod.Spec) and not spec.bridge, "a ground road's Spec says bridge"
    for _fid, spec, *_ in parts:
        assert isinstance(spec, roadsmod.DeckSpec) and spec.bridge and spec.layer == 1, "a deck's spec hides its bridge"
    mask = cm.CarriagewayMask.from_roads(near_roads, margin_m=cm.PROP_MARGIN_M, decks=list(parts) + slabs,
                                         painted_gaps=True)
    seeds, wires = [], []
    for _fid, spec, xy, z, *_ in parts:
        xy = np.asarray(xy, np.float64)[:, :2]
        k = len(xy) // 2
        t = xy[k] - xy[k - 1]
        t = t / max(float(math.hypot(*t)), 1e-9)
        for side in (1.0, -1.0):
            x, y = (0.5 * (xy[k] + xy[k - 1]) + side * 0.3 * spec.width * np.array([-t[1], t[0]])).tolist()
            if not (box[0] <= x <= box[2] and box[1] <= y <= box[3]):
                continue
            g = float(ground_z(x, y))
            seeds.append(["lts_post_tall_galv", x, y, g, 30.0, 1.0, 4.445, 0.0])
            seeds.append(["lts_k203", x, y, g + 3.6, 30.0, 1.0, 0.35, 0.0])
            pole = ["lt_trolley_pole", x + 2.0 * t[0], y + 2.0 * t[1], g, 0.0, 1.0, vilniustrolley.POLE_H, 0.0]
            far = ["lt_trolley_pole", x + 30.0 * t[0], y + 30.0 * t[1], g, 0.0, 1.0, vilniustrolley.POLE_H, 0.0]
            seeds += [pole, far, ["ltp_hydrant", x + t[0], y + t[1], float(np.asarray(z)[k]), 0.0, 1.0, 0.8, 0.0]]
            wires += furniture.with_ends([(np.array([[*pole[1:3], g + 8.0], [*far[1:3], g + 8.0]]), 0.01)], pole, far)

    def bad(rs):
        n = {"in_deck": 0, "in_gap": 0}
        for r in rs:
            g = str(r[0])
            if g in cm.OVERHEAD_EXEMPT_GROUPS or g.startswith(cm.DECK_FREE_PREFIXES):
                continue
            n["in_deck"] += mask.deck_conflict(float(r[1]), float(r[2]), *cm._span(r), pad=0.0) is not None
            n["in_gap"] += (not g.startswith(cm.GAP_FREE_PREFIXES + ("lts_k",)) and g not in cm.LENS_GROUPS
                            and g != "polelamp" and any(p.covers(cm.Point(float(r[1]), float(r[2])))
                                                        for p in mask._gap_index()[0]))
        return n
    every = [list(r) for r in rows] + seeds
    before = bad(every)
    after_rows = mask.enforce_props_clearance(every, elev_fn=elev_fn, frame=frame, wires=wires)
    after = bad(after_rows)
    posts = {(round(float(r[1]), 2), round(float(r[2]), 2)) for r in after_rows if str(r[0]).startswith("lt_trolley")}
    loose = sum(1 for w in wires for e, p in zip(furniture.wire_ends(w), (w[0][0], w[0][-1]))
                if (round(float(e[1]), 2), round(float(e[2]), 2)) not in posts
                or math.hypot(float(p[0]) - float(e[1]), float(p[1]) - float(e[2])) > 0.05)
    foot = {(round(float(r[1]), 2), round(float(r[2]), 2)) for r in after_rows if str(r[0]).startswith("lts_post")}
    loose += sum(1 for r in after_rows if r[0] == "lts_k203" and r[4] == 30.0 and seeds
                 and (round(float(r[1]), 2), round(float(r[2]), 2)) not in foot)
    return {"decks": len(parts), "seeds": len(seeds), "before": before, "after": after, "loose": loose}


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
    frame = geodesy.EnuFrame(lat0, lon0)
    server = shared["server"]

    def to_xy(la, lo):
        e, n, _ = frame.geodetic_to_enu(np.asarray(la, np.float64), np.asarray(lo, np.float64), 0.0)
        return e, n

    dlat = (HALF_TILE + HALO) / ky
    dlon = (HALF_TILE + HALO) / kx
    la0, la1 = lat0 - dlat, lat0 + dlat
    lo0, lo1 = lon0 - dlon, lon0 + dlon

    f_roads, parts, slabs = server.near(frame, lat0, lon0, HALF_TILE + HALO)
    f_roads = [r for r in f_roads if r[1].cls.replace("_link", "") in DRIVEABLE]
    near_roads = [r[:3] for r in f_roads]

    mask = cm.CarriagewayMask.from_roads(near_roads, margin_m=cm.PROP_MARGIN_M)
    rd = vilniusprops.Roads(near_roads)
    box = (-HALF_TILE, -HALF_TILE, HALF_TILE, HALF_TILE)

    elev_fn = server.ground                 # (the server's graded ground)

    def ground_z(x, y):
        la, lo, _ = frame.enu_to_geodetic(np.atleast_1d(np.asarray(x, np.float64)), np.atleast_1d(np.asarray(y, np.float64)), 0.0)
        z = np.asarray(frame.geodetic_to_enu(la, lo, elev_fn(la, lo))[2], np.float64)
        return z if np.ndim(x) else float(z[0])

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
    ad_rows_before = [["lt_ad_city", float(x), float(y), float(z), 0.0, 1.0, 2.6, 0.0]
                      for x, y, z in zip(ax, ay, ground_z(ax, ay) if len(ax) else ())]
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
        droads = [r for r in f_roads if r[1].kind == "paved"]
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
        vilniuscafes.place(cven, rd, rings, cout, [list(r) for r in f_rows], dist_fn, mask=mask,
                           walls=vilniuswalls.near(frame, lac, loc))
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

    # 3d. the bridges: the server's trolleybus poles, signs, lamps and ads through its final pass, decks and all
    tx = SimpleNamespace(box=box)
    b_rows, b_wires = [list(r) for r in f_rows] + [list(r) for r in ad_rows_after], []
    vilniustrolley.tile(frame, tx, None, None, elev_fn, b_rows, b_wires, near_roads=f_roads, decks=list(parts) + slabs)
    vilniussigns.tile(frame, tx, None, b_rows, elev_fn, f_roads, "LT", rings_fn=lambda: [])
    bridges = bridge_check(frame, box, f_roads, parts, slabs, elev_fn, ground_z, b_rows)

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
        "bridges": bridges,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiles", action="store_true", help="Run on 5 representative Vilnius tiles + render plots")
    ap.add_argument("--full-city", action="store_true", help="Run across Vilnius city box grid")
    ap.add_argument("--strict-walks", action="store_true",
                    help="fail on props standing on footways / cycleways (reported either way)")
    args = ap.parse_args()
    if not args.tiles and not args.full_city:
        args.tiles = True

    ads_lat, ads_lon, _ = vilniusads._load()
    trees_npz = np.load(DATA_ROOT / "trees" / "vilnius_trees.npz", allow_pickle=False)
    shared = {
        "server": ServerMap(),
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
    tot_br = {"decks": 0, "seeds": 0, "deck_before": 0, "deck_after": 0, "gap_before": 0, "gap_after": 0, "loose": 0}

    for idx, (slug, title, la, lo) in enumerate(targets):
        res = evaluate_tile(slug, title, la, lo, shared, render=(args.tiles and idx < len(REPRO_TILES)))
        br = res["bridges"]
        for k, v in (("decks", br["decks"]), ("seeds", br["seeds"]), ("deck_before", br["before"]["in_deck"]),
                     ("deck_after", br["after"]["in_deck"]), ("gap_before", br["before"]["in_gap"]),
                     ("gap_after", br["after"]["in_gap"]), ("loose", br["loose"])):
            tot_br[k] += v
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
                  f"walk_overlaps={res['walk_overlaps']} decks={br['decks']} "
                  f"in_deck={br['before']['in_deck']}->{br['after']['in_deck']} "
                  f"in_painted_gap={br['before']['in_gap']}->{br['after']['in_gap']} loose={br['loose']}")

    total = max(1, tot_kept + tot_reloc + tot_drop)
    print(f"\ntotal_chunks_scanned={len(targets)}")
    print(f"total_items_repaired={tot_repaired}")
    print(f"kept={100.0 * tot_kept / total:.1f}% ({tot_kept}) | "
          f"relocated={100.0 * tot_reloc / total:.1f}% ({tot_reloc}) | "
          f"dropped={100.0 * tot_drop / total:.1f}% ({tot_drop})")
    print(f"prop_violations={tot_prop_viol} | tree_violations={tot_tree_viol} | max_float_m={max_float:.3f}")
    print(f"non_car: props_on_walks={tot_walk_hits} | walk_carriageway_overlaps={tot_walk_overlaps}"
          f"{' [strict]' if args.strict_walks else ' [report only]'}")
    print("bridges (real DeckSpec): " + " | ".join(f"{k}={v}" for k, v in tot_br.items()))
    if not tot_br["decks"] or not tot_br["deck_before"]:
        print("FAIL: no bridge deck was tested: the check would pass on anything.")
        return 1
    walk_fail = args.strict_walks and tot_walk_hits > 0
    print("mapillary street props: " + " | ".join(f"{k}={v}" for k, v in tot_mly.items()))

    if tot_prop_viol > 0 or tot_tree_viol > 0 or max_float > 0.15 or walk_fail or tot_mly.get("decal_off_road", 0) \
            or tot_mly.get("cafe_kerb_viol", 0) or tot_br["deck_after"] or tot_br["gap_after"] or tot_br["loose"]:
        print("FAIL: P1-A roadside asset clearance gate failed.")
        return 1
    print("PASS: P1-A roadside asset clearance gate passed (0 violations).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
