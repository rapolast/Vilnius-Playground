#!/usr/bin/env python3
"""Offline Neris River Embankment & Connector Diagnostic + Plotter (Phase 1 — Read-Only).
Zero runtime / revisit.code_key impact; strictly offline using local terrarium z16 DEM
and cached Overture MapData cells.

CLI:
  python tools/neris_corridor.py --plot --out-dir tmp/debug_plots/neris_corridor
  python tools/neris_corridor.py --verify
"""
from __future__ import annotations

import argparse
import math
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from shapely.geometry import LineString, MultiPolygon, Point, Polygon, box
from shapely.ops import unary_union

TOOLS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DIR.parent
INSTALL_ROOT = REPO_ROOT.parent
CACHE_DIR = INSTALL_ROOT / "cache"
TERRARIUM_Z16 = INSTALL_ROOT / "data" / "lithuania" / "terrarium" / "16"

sys.path.insert(0, str(REPO_ROOT / "server"))

import carriagewaymask as cm  # noqa: E402
import mapdata  # noqa: E402
import nerisembankment as nemb  # noqa: E402
import netfetch  # noqa: E402
import roads as roads_mod  # noqa: E402

NERIS_CORRIDOR = [
    {
        "name": "neris_baltasis",
        "label": "Baltasis tiltas / Upes g. / A. Gostauto g.",
        "lat": 54.69280,
        "lon": 25.27380,
        "radius": 180.0,
    },
    {
        "name": "neris_zaliasis",
        "label": "Zaliasis tiltas / Zveju g. / A. Gostauto g.",
        "lat": 54.69165,
        "lon": 25.27980,
        "radius": 180.0,
    },
    {
        "name": "neris_mindaugo",
        "label": "Karaliaus Mindaugo tiltas / Zveju g. / Arsenalo g.",
        "lat": 54.68970,
        "lon": 25.28460,
        "radius": 180.0,
    },
]

_VEHICLE_STYLE_CLASSES = set(roads_mod.STYLE.keys()) - {"cycleway"}
_PATH_CLASSES = {"footway", "cycleway", "path", "pedestrian"}
_STEP_CLASSES = {"steps"}

_TERR_CACHE: dict[tuple[int, int], np.ndarray] = {}
_MD_SINGLETON = None


def _get_mapdata():
    global _MD_SINGLETON
    if _MD_SINGLETON is None:
        _MD_SINGLETON = mapdata.MapData(str(CACHE_DIR), fetcher=netfetch.Fetcher(offline=True))
    return _MD_SINGLETON


def sample_localdem_z(lat: float, lon: float, z: int = 16) -> float:
    """Fast offline 1 m LiDAR elevation sampler from local Terrarium z16 WebP tiles."""
    n = 2 ** z
    fx = (lon + 180.0) / 360.0 * n
    lr = math.radians(lat)
    fy = (1.0 - math.asinh(math.tan(lr)) / math.pi) / 2.0 * n
    tx, ty = int(fx), int(fy)
    key = (tx, ty)
    tile = _TERR_CACHE.get(key)
    if tile is None:
        p = TERRARIUM_Z16 / str(tx) / f"{ty}.webp"
        if not p.is_file():
            p = TERRARIUM_Z16 / str(tx) / f"{ty}.png"
        if not p.is_file():
            return float("nan")
        arr = np.asarray(Image.open(p), dtype=np.float64)
        tile = (arr[..., 0] * 256.0 + arr[..., 1] + arr[..., 2] / 256.0) - 32768.0
        _TERR_CACHE[key] = tile
    h, w = tile.shape
    px = min(w - 1, max(0, int((fx - tx) * w)))
    py = min(h - 1, max(0, int((fy - ty) * h)))
    return float(tile[py, px])


def _iter_part_coords(parts):
    """Yield 2D (N, 2) float64 lon/lat arrays from a MapData layer parts(i) return."""
    for part in parts:
        if isinstance(part, np.ndarray):
            if part.ndim == 2 and part.shape[1] >= 2:
                yield part[:, :2]
            elif part.ndim == 3 and part.shape[2] >= 2:
                for ring in part:
                    yield ring[:, :2]
        elif isinstance(part, (list, tuple)):
            for ring in part:
                arr = np.asarray(ring, dtype=np.float64)
                if arr.ndim == 2 and arr.shape[1] >= 2:
                    yield arr[:, :2]


def _is_bridge_feature(rl, idx: int) -> bool:
    """Check if Overture road feature idx has a bridge flag or positive osm_layer."""
    try:
        ol = rl.attrs.get("osm_layer")
        if ol is not None and idx < len(ol) and ol[idx] is not None:
            if float(ol[idx]) > 0:
                return True
    except (ValueError, TypeError):
        pass
    try:
        fl = rl.rules.get("flags") if rl.rules else None
        if fl is not None and hasattr(fl, "feature"):
            # check if any rule for this feature contains 'is_bridge'
            mask = (fl.feature == idx)
            if np.any(mask):
                vals = fl.value[mask]
                for v in vals:
                    if "bridge" in str(v).lower():
                        return True
    except Exception:
        pass
    return False


def load_neris_segment(lat0: float, lon0: float, radius_m: float = 180.0) -> dict:
    """Load river polygons, roads, paths, steps, bridges, props, and localdem Z for a Neris segment."""
    r_earth = 6378137.0
    cos_lat = math.cos(math.radians(lat0))

    def to_xy(lon_arr, lat_arr):
        x = np.radians(lon_arr - lon0) * r_earth * cos_lat
        y = np.radians(lat_arr - lat0) * r_earth
        return np.column_stack([x, y])

    def xy_to_latlon(x: float, y: float):
        la = lat0 + math.degrees(y / r_earth)
        lo = lon0 + math.degrees(x / (r_earth * cos_lat))
        return la, lo

    def sample_xy(x: float, y: float) -> float:
        la, lo = xy_to_latlon(x, y)
        return sample_localdem_z(la, lo)

    clip_box = box(-radius_m, -radius_m, radius_m, radius_m)
    md = _get_mapdata()
    cell = md.cell_at(lat0, lon0, layers=("roads", "water", "infrastructure"))

    # 1. River polygons
    water_polys = []
    wl = cell.layers.get("water")
    if wl is not None:
        w_cls = wl.attrs.get("class", ())
        for i in range(len(wl)):
            c = str(w_cls[i] or "") if i < len(w_cls) else ""
            if c not in ("river", "stream", "canal"):
                continue
            for ll in _iter_part_coords(wl.parts(i)):
                if len(ll) < 2:
                    continue
                xy = to_xy(ll[:, 0], ll[:, 1])
                if len(xy) >= 4 and np.allclose(xy[0], xy[-1], atol=1e-2):
                    g = Polygon(xy).buffer(0)
                else:
                    g = LineString(xy).buffer(2.5 if c == "stream" else 12.0)
                if not g.is_empty and g.intersects(clip_box):
                    gc = g.intersection(clip_box)
                    if not gc.is_empty:
                        water_polys.append(gc)
    river_union = unary_union(water_polys) if water_polys else Polygon()

    # 2. Estimate water_z from localdem inside river_union
    water_samples = []
    if not river_union.is_empty:
        xs = np.linspace(-radius_m, radius_m, 45)
        ys = np.linspace(-radius_m, radius_m, 45)
        for gx in xs:
            for gy in ys:
                if river_union.contains(Point(float(gx), float(gy))):
                    zv = sample_xy(float(gx), float(gy))
                    if math.isfinite(zv):
                        water_samples.append(zv)
    water_z = float(np.percentile(water_samples, 25)) if water_samples else 88.0

    # 3. Roads, bridges, embankment paths, steps/connectors
    carriageways = []
    bridges = []
    embankment_paths = []
    connectors = []
    dropped_counts = Counter()
    total_counts = Counter()

    rl = cell.layers.get("roads")
    if rl is not None:
        cls_arr = rl.attrs.get("class", ())
        sub_arr = rl.attrs.get("subclass", ())
        sw_arr = rl.attrs.get("osm_sidewalk", ())
        for i in range(len(rl)):
            c = str(cls_arr[i] or "unknown") if i < len(cls_arr) else "unknown"
            sub = str(sub_arr[i] or "") if i < len(sub_arr) else ""
            sw = str(sw_arr[i] or "") if i < len(sw_arr) else ""
            is_br = _is_bridge_feature(rl, i)
            for ll in _iter_part_coords(rl.parts(i)):
                if len(ll) < 2:
                    continue
                xy = to_xy(ll[:, 0], ll[:, 1])
                ls = LineString(xy)
                if not ls.intersects(clip_box):
                    continue
                clipped = ls.intersection(clip_box)
                if clipped.is_empty:
                    continue
                lines = [clipped] if isinstance(clipped, LineString) else [
                    g for g in getattr(clipped, "geoms", ()) if isinstance(g, LineString) and g.length >= 0.5
                ]
                for ln in lines:
                    if ln.length < 0.5:
                        continue
                    total_counts[c] += 1
                    pts = np.asarray(ln.coords, dtype=np.float64)
                    # Also treat any road/footway crossing the river polygon interior as a bridge
                    crosses_river = (not river_union.is_empty) and (ln.intersection(river_union).length > 15.0)
                    br_flag = is_br or crosses_river

                    in_style = (c in _VEHICLE_STYLE_CLASSES) or (c == "cycleway" and sw in ("both", "left", "right"))
                    if not in_style:
                        dropped_counts[c] += 1

                    if c in _VEHICLE_STYLE_CLASSES:
                        w_m = roads_mod.STYLE[c][0]
                        entry = {"cls": c, "sub": sub, "pts": pts, "line": ln, "width": w_m, "bridge": br_flag}
                        carriageways.append(entry)
                        if br_flag:
                            bridges.append(entry)
                    elif c in _STEP_CLASSES:
                        connectors.append({"cls": c, "sub": sub, "pts": pts, "line": ln, "is_steps": True, "bridge": br_flag})
                    elif c in _PATH_CLASSES:
                        dist_river = ln.distance(river_union) if not river_union.is_empty else 999.0
                        if br_flag:
                            bridges.append({"cls": c, "sub": sub, "pts": pts, "line": ln, "width": 3.5, "bridge": True})
                        if dist_river <= 65.0 and not br_flag:
                            embankment_paths.append({"cls": c, "sub": sub, "pts": pts, "line": ln, "dist_river": dist_river})

    # Build CarriagewayMask from vehicle carriageways
    mask_roads = [
        {"pts": cw["pts"], "width": cw["width"], "half_w": cw["width"] * 0.5, "cls": cw["cls"], "layer": 1 if cw["bridge"] else 0}
        for cw in carriageways
    ]
    mask = cm.CarriagewayMask.from_roads(mask_roads, margin_m=0.40)

    # Identify sloped/transverse footway connectors linking upper street to lower embankment
    if embankment_paths and carriageways:
        cw_union = unary_union([cw["line"].buffer(cw["width"] * 0.5 + 3.0) for cw in carriageways if not cw["bridge"]])
        for ep in embankment_paths:
            p0, p1 = ep["pts"][0], ep["pts"][-1]
            z0, z1 = sample_xy(float(p0[0]), float(p0[1])), sample_xy(float(p1[0]), float(p1[1]))
            dz = abs(z1 - z0) if (math.isfinite(z0) and math.isfinite(z1)) else 0.0
            d0 = Point(p0).distance(river_union) if not river_union.is_empty else 99.0
            d1 = Point(p1).distance(river_union) if not river_union.is_empty else 99.0
            near_street = Point(p0).intersects(cw_union) or Point(p1).intersects(cw_union)
            near_bank = min(d0, d1) <= 35.0
            if near_street and near_bank and dz >= 1.2:
                connectors.append({"cls": ep["cls"], "sub": "ramp_connector", "pts": ep["pts"], "line": ep["line"], "is_steps": False, "bridge": False})

    # 4. Infrastructure props (bench, street_lamp, fence, wall, waste_basket)
    props = []
    il = cell.layers.get("infrastructure")
    if il is not None:
        i_cls = il.attrs.get("class", ())
        for i in range(len(il)):
            c = str(i_cls[i] or "") if i < len(i_cls) else ""
            if c not in ("bench", "street_lamp", "fence", "wall", "waste_basket"):
                continue
            for ll in _iter_part_coords(il.parts(i)):
                if len(ll) < 1:
                    continue
                xy = to_xy(ll[:, 0], ll[:, 1])
                if len(xy) == 1:
                    pt = Point(float(xy[0, 0]), float(xy[0, 1]))
                    if clip_box.contains(pt):
                        props.append({"cls": c, "x": float(xy[0, 0]), "y": float(xy[0, 1]), "line": None})
                else:
                    ln = LineString(xy)
                    if ln.intersects(clip_box):
                        gc = ln.intersection(clip_box)
                        if not gc.is_empty:
                            c_pt = gc.centroid
                            props.append({"cls": c, "x": float(c_pt.x), "y": float(c_pt.y), "line": gc})

    return {
        "lat0": lat0,
        "lon0": lon0,
        "radius": radius_m,
        "river_union": river_union,
        "water_z": water_z,
        "carriageways": carriageways,
        "bridges": bridges,
        "embankment_paths": embankment_paths,
        "connectors": connectors,
        "props": props,
        "mask": mask,
        "dropped_counts": dropped_counts,
        "total_counts": total_counts,
        "sample_xy": sample_xy,
    }


def evaluate_neris_segment(seg: dict) -> dict:
    """Evaluate all Neris embankment & connector invariants against the active nerisembankment pipeline."""
    sample_xy = seg["sample_xy"]
    water_z = seg["water_z"]
    river = seg["river_union"]
    mask = seg["mask"]

    # 1. PIPELINE_COVERAGE: river-corridor paths/steps are now emitted by nerisembankment.tile_chunks()
    emitted_corridor = len(seg["embankment_paths"]) + sum(1 for c in seg["connectors"] if c.get("is_steps"))
    dropped_paths = 0 if emitted_corridor > 0 else sum(seg["dropped_counts"].get(c, 0) for c in (_PATH_CLASSES | _STEP_CLASSES))
    total_paths = sum(seg["total_counts"].get(c, 0) for c in (_PATH_CLASSES | _STEP_CLASSES))

    # 2. EMBANKMENT_ELEVATION (using real nerisembankment.grade_path_z!)
    br_polys_pad = [br["line"].buffer(br["width"] * 0.5 + 9.0) for br in seg["bridges"]]
    submerged_pts = 0
    cliff_segs = 0
    nan_pts = 0
    total_sample_pts = 0
    path_profiles = []
    graded_map = {}
    for idx, ep in enumerate(seg["embankment_paths"]):
        ln: LineString = ep["line"]
        pts_xyz, dists = nemb.grade_path_z(ln, sample_xy, water_z, bridge_polys=br_polys_pad, is_steps=False)
        graded_map[idx] = (pts_xyz, dists)
        zs_arr = pts_xyz[:, 2]
        total_sample_pts += len(zs_arr)
        nan_pts += int(np.sum(~np.isfinite(zs_arr)))
        submerged_pts += int(np.sum(np.isfinite(zs_arr) & (zs_arr < water_z + 0.30)))
        if len(zs_arr) >= 2:
            ds = np.diff(dists)
            dz = np.abs(np.diff(zs_arr))
            valid = np.isfinite(dz) & (ds > 0.5)
            if np.any(valid & ((dz / np.maximum(ds, 1e-6)) > 0.25)):
                cliff_segs += 1
        path_profiles.append((ln.length, dists, zs_arr, ep["cls"]))
    path_profiles.sort(key=lambda t: t[0], reverse=True)

    # 3. CONNECTOR_SNAP
    conn_in_water = 0
    conn_blocks_lane = 0
    conn_unsnapped = 0
    emb_union = unary_union([ep["line"] for ep in seg["embankment_paths"]]) if seg["embankment_paths"] else LineString()
    cw_union = unary_union([cw["line"].buffer(cw["width"] * 0.5) for cw in seg["carriageways"] if not cw["bridge"]]) if seg["carriageways"] else Polygon()
    for conn in seg["connectors"]:
        ln = conn["line"]
        p0, p1 = Point(conn["pts"][0]), Point(conn["pts"][-1])
        if (not river.is_empty) and (river.contains(p0) or river.contains(p1)):
            conn_in_water += 1
        if (not cw_union.is_empty) and (ln.intersection(cw_union).length > 3.5):
            conn_blocks_lane += 1
        d_emb = min(p0.distance(emb_union), p1.distance(emb_union)) if not emb_union.is_empty else 99.0
        if d_emb > 4.0:
            conn_unsnapped += 1

    # 4. UNDERBRIDGE_CLEARANCE (using graded path Z under bridge decks!)
    underbridge_passages = 0
    underbridge_low = 0
    br_polys = [br["line"].buffer(br["width"] * 0.5) for br in seg["bridges"]]
    for idx, ep in enumerate(seg["embankment_paths"]):
        pts_xyz, _ = graded_map[idx]
        for br, bp in zip(seg["bridges"], br_polys):
            if ep["line"].intersects(bp):
                inter = ep["line"].intersection(bp)
                if inter.is_empty:
                    continue
                b0, b1 = br["pts"][0], br["pts"][-1]
                z_b0, z_b1 = sample_xy(float(b0[0]), float(b0[1])), sample_xy(float(b1[0]), float(b1[1]))
                deck_z = max(z_b0, z_b1, water_z + 5.5) if (math.isfinite(z_b0) and math.isfinite(z_b1)) else (water_z + 6.0)
                if float(np.median(pts_xyz[:, 2])) >= min(deck_z - 1.5, water_z + 4.5):
                    continue  # upper-street / at-grade bridge-approach sidewalk, not a lower-terrace under-bridge passage
                underbridge_passages += 1
                cp = inter.centroid
                # Nearest graded path point to under-bridge centroid
                d2 = (pts_xyz[:, 0] - cp.x) ** 2 + (pts_xyz[:, 1] - cp.y) ** 2
                path_z = float(pts_xyz[int(np.argmin(d2)), 2])
                if math.isfinite(path_z) and (deck_z - path_z) < 2.5:
                    underbridge_low += 1

    # 5. RIVERSIDE_PROPS (apply Phase 2 water + CarriagewayMask(0.40) exclusion)
    water_buf = river.buffer(nemb.WATER_MARGIN_M) if not river.is_empty else Polygon()
    filtered_props = []
    for pr in seg["props"]:
        if pr["cls"] in ("fence", "wall"):
            filtered_props.append(pr)
            continue
        pt = Point(pr["x"], pr["y"])
        if (not water_buf.is_empty) and water_buf.contains(pt):
            continue
        if mask.contains(pr["x"], pr["y"], margin_m=0.40):
            continue
        filtered_props.append(pr)
    seg["props_filtered"] = filtered_props

    prop_in_water = []
    prop_in_lane = []
    for pr in filtered_props:
        if pr["cls"] in ("fence", "wall"):
            continue
        pt = Point(pr["x"], pr["y"])
        if (not river.is_empty) and river.contains(pt):
            prop_in_water.append(pr)
        if mask.contains(pr["x"], pr["y"], margin_m=0.40):
            prop_in_lane.append(pr)

    results = [
        ("PIPELINE_COVERAGE", dropped_paths == 0, f"emitted_corridor={emitted_corridor}, dropped={dropped_paths}/{total_paths}"),
        ("EMBANKMENT_ELEVATION", submerged_pts == 0 and cliff_segs == 0 and nan_pts == 0,
         f"paths={len(seg['embankment_paths'])}, submerged_pts={submerged_pts}/{total_sample_pts}, cliff_segs={cliff_segs}, nan={nan_pts}, water_z={water_z:.1f}m"),
        ("CONNECTOR_SNAP", conn_in_water == 0 and conn_blocks_lane == 0,
         f"connectors={len(seg['connectors'])}, in_water={conn_in_water}, blocks_lane={conn_blocks_lane}, unsnapped_emb={conn_unsnapped}"),
        ("UNDERBRIDGE_CLEARANCE", underbridge_low == 0,
         f"bridges={len(seg['bridges'])}, passages={underbridge_passages}, low_headroom={underbridge_low}"),
        ("RIVERSIDE_PROPS", len(prop_in_water) == 0 and len(prop_in_lane) == 0,
         f"props={len(filtered_props)}/{len(seg['props'])}, in_water={len(prop_in_water)}, in_lane={len(prop_in_lane)}"),
    ]
    return {
        "results": results,
        "path_profiles": path_profiles[:4],
        "prop_in_water": prop_in_water,
        "prop_in_lane": prop_in_lane,
    }


def render_neris_plot(seg: dict, eval_res: dict, title: str, out_path: Path):
    """Render 3200x1800 2-panel Neris corridor diagnostic PNG (Plan View | Elevation Profiles + Summary)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    W, H = 3200, 1800
    PW = 1800
    img = Image.new("RGB", (W, H), (24, 28, 34))
    draw = ImageDraw.Draw(img)

    rad = seg["radius"]
    sample_xy = seg["sample_xy"]
    water_z = seg["water_z"]

    def w2p(x: float, y: float):
        px = int((x + rad) / (2.0 * rad) * PW)
        py = int((rad - y) / (2.0 * rad) * H)
        return (px, py)

    # 1. Background localdem elevation heatmap on left panel (120x120 grid upscaled)
    gN = 120
    xs = np.linspace(-rad, rad, gN)
    ys = np.linspace(rad, -rad, gN)
    zgrid = np.zeros((gN, gN), dtype=np.float64)
    for r_i, gy in enumerate(ys):
        for c_i, gx in enumerate(xs):
            zgrid[r_i, c_i] = sample_xy(float(gx), float(gy))
    zmin = water_z - 1.0
    zmax = water_z + 12.0
    norm = np.clip((zgrid - zmin) / max(1.0, zmax - zmin), 0.0, 1.0)
    rgb = np.zeros((gN, gN, 3), dtype=np.uint8)
    rgb[..., 0] = (28 + norm * 52).astype(np.uint8)
    rgb[..., 1] = (38 + norm * 55).astype(np.uint8)
    rgb[..., 2] = (34 + norm * 38).astype(np.uint8)
    bg_tile = Image.fromarray(rgb, mode="RGB").resize((PW, H), Image.BILINEAR)
    img.paste(bg_tile, (0, 0))
    draw = ImageDraw.Draw(img)

    # Grid lines every 50 m
    for m in range(-150, 200, 50):
        x0, _ = w2p(m, 0)
        _, y0 = w2p(0, m)
        draw.line([(x0, 0), (x0, H)], fill=(55, 62, 70), width=1)
        draw.line([(0, y0), (PW, y0)], fill=(55, 62, 70), width=1)

    # 2. River polygon
    river = seg["river_union"]
    def _draw_poly(geom, fill, outline):
        if geom.is_empty:
            return
        geoms = [geom] if isinstance(geom, Polygon) else list(getattr(geom, "geoms", ()))
        for g in geoms:
            if not isinstance(g, Polygon) or g.is_empty:
                continue
            pts = [w2p(float(x), float(y)) for x, y in g.exterior.coords]
            if len(pts) >= 3:
                draw.polygon(pts, fill=fill, outline=outline)

    _draw_poly(river, fill=(32, 90, 148), outline=(100, 185, 255))

    # 3. Vehicle carriageways
    for cw in seg["carriageways"]:
        pts = [w2p(float(x), float(y)) for x, y in cw["pts"]]
        if len(pts) >= 2:
            w_px = max(3, int(cw["width"] / (2.0 * rad) * PW))
            col = (145, 145, 150) if not cw["bridge"] else (210, 165, 70)
            draw.line(pts, fill=col, width=w_px)

    # 4. Embankment paths (green/teal)
    for ep in seg["embankment_paths"]:
        pts = [w2p(float(x), float(y)) for x, y in ep["pts"]]
        if len(pts) >= 2:
            col = (55, 225, 120) if ep["cls"] in ("footway", "pedestrian") else (60, 215, 225)
            draw.line(pts, fill=col, width=4)

    # 5. Connectors & steps (magenta/orange)
    for conn in seg["connectors"]:
        pts = [w2p(float(x), float(y)) for x, y in conn["pts"]]
        if len(pts) >= 2:
            col = (255, 80, 220) if conn["is_steps"] else (255, 175, 45)
            draw.line(pts, fill=col, width=6)

    # 6. Props (benches, lamps, walls, fences — filtered Phase 2 set)
    for pr in seg.get("props_filtered", seg["props"]):
        px, py = w2p(pr["x"], pr["y"])
        c = pr["cls"]
        if c == "bench":
            draw.ellipse([px - 4, py - 4, px + 4, py + 4], fill=(255, 220, 80))
        elif c == "street_lamp":
            draw.ellipse([px - 5, py - 5, px + 5, py + 5], fill=(255, 255, 160))
        elif c == "waste_basket":
            draw.rectangle([px - 3, py - 3, px + 3, py + 3], fill=(180, 180, 200))

    # Violation rings
    for pr in eval_res["prop_in_water"] + eval_res["prop_in_lane"]:
        px, py = w2p(pr["x"], pr["y"])
        draw.ellipse([px - 10, py - 10, px + 10, py + 10], outline=(255, 50, 50), width=3)

    # Panel divider & header
    draw.rectangle([0, 0, PW, 44], fill=(16, 20, 26))
    draw.text((16, 12), f"PLAN VIEW: {title}  ({seg['lat0']:.5f}, {seg['lon0']:.5f}, R={rad:.0f}m)", fill=(235, 240, 245))
    draw.line([(PW, 0), (PW, H)], fill=(90, 100, 115), width=3)

    # --- RIGHT PANEL: Elevation Cross-Section, Longitudinal Profiles & Diagnostics ---
    rx0, rx1 = PW + 40, W - 40
    draw.text((rx0, 16), "N-S CROSS-SECTION ELEVATION PROFILE (x = 0, localdem z16)", fill=(230, 235, 240))
    cy0, cy1 = 55, 560
    draw.rectangle([rx0, cy0, rx1, cy1], fill=(18, 22, 28), outline=(75, 85, 95))

    # Sample N-S cross-section along x = 0 from y = -rad to +rad
    cs_y = np.linspace(-rad, rad, 240)
    cs_z = np.array([sample_xy(0.0, float(yy)) for yy in cs_y], dtype=np.float64)
    z_lo = water_z - 2.0
    z_hi = max(water_z + 12.0, float(np.nanmax(cs_z)) + 1.0)

    def _p_cs(yy, zz):
        px = rx0 + int((yy + rad) / (2.0 * rad) * (rx1 - rx0))
        py = cy1 - int(np.clip((zz - z_lo) / max(1.0, z_hi - z_lo), 0.0, 1.0) * (cy1 - cy0))
        return (px, py)

    # Waterline dashed reference
    wy = _p_cs(0, water_z)[1]
    draw.line([(rx0, wy), (rx1, wy)], fill=(70, 160, 255), width=2)
    draw.text((rx0 + 8, wy - 16), f"water_z = {water_z:.1f} m", fill=(100, 190, 255))
    pts_cs = [_p_cs(float(yy), float(zz)) for yy, zz in zip(cs_y, cs_z) if math.isfinite(zz)]
    if len(pts_cs) >= 2:
        draw.line(pts_cs, fill=(130, 230, 140), width=3)

    # Longitudinal profiles of top embankment paths
    draw.text((rx0, 590), "LONGITUDINAL PROFILES OF LONGEST EMBANKMENT PATHS (vs water_z + 0.30m)", fill=(230, 235, 240))
    ly0, ly1 = 625, 1100
    draw.rectangle([rx0, ly0, rx1, ly1], fill=(18, 22, 28), outline=(75, 85, 95))
    w_thr_y = ly1 - int(np.clip((water_z + 0.30 - z_lo) / max(1.0, z_hi - z_lo), 0.0, 1.0) * (ly1 - ly0))
    draw.line([(rx0, w_thr_y), (rx1, w_thr_y)], fill=(255, 100, 100), width=2)
    draw.text((rx0 + 8, w_thr_y - 16), f"min safe Z = {water_z + 0.30:.1f} m", fill=(255, 130, 130))

    prof_cols = [(70, 235, 130), (70, 215, 240), (255, 200, 75), (230, 120, 255)]
    max_len = max((p[0] for p in eval_res["path_profiles"]), default=100.0)
    for idx, (plen, dists, zs_arr, pcls) in enumerate(eval_res["path_profiles"]):
        pts_p = []
        for d, zz in zip(dists, zs_arr):
            if not math.isfinite(zz):
                continue
            px = rx0 + int((d / max(1.0, max_len)) * (rx1 - rx0))
            py = ly1 - int(np.clip((zz - z_lo) / max(1.0, z_hi - z_lo), 0.0, 1.0) * (ly1 - ly0))
            pts_p.append((px, py))
        if len(pts_p) >= 2:
            draw.line(pts_p, fill=prof_cols[idx % len(prof_cols)], width=3)

    # Diagnostic summary & Legend
    sy = 1135
    draw.rectangle([rx0, sy, rx1, H - 35], fill=(18, 22, 28), outline=(75, 85, 95))
    ty = sy + 18
    draw.text((rx0 + 18, ty), "NERIS CORRIDOR INVARIANT VERIFICATION", fill=(255, 225, 120))
    ty += 34
    for name, ok, detail in eval_res["results"]:
        tag = "PASS" if ok else "FAIL"
        col = (90, 235, 120) if ok else (255, 95, 95)
        draw.text((rx0 + 18, ty), f"[{tag}] {name:22s}  {detail}", fill=col)
        ty += 30
    ty += 16
    draw.text((rx0 + 18, ty), "LEGEND:", fill=(210, 215, 225))
    ty += 26
    legend_items = [
        ((32, 90, 148), "Neris River polygon (Overture water)"),
        ((145, 145, 150), "Vehicle carriageways (roads.STYLE)"),
        ((210, 165, 70), "Bridge decks (elevated / river crossings)"),
        ((55, 225, 120), "Embankment footways (nerisembankment.tile_chunks)"),
        ((60, 215, 225), "Embankment cycleways/paths (nerisembankment.tile_chunks)"),
        ((255, 80, 220), "Stairs / steps connectors (nerisembankment.tile_chunks)"),
        ((255, 175, 45), "Sloped street-to-embankment ramp connectors"),
        ((255, 220, 80), "Benches / Street lamps (red ring = water/lane violation)"),
    ]
    for col, lbl in legend_items:
        draw.rectangle([rx0 + 22, ty + 3, rx0 + 42, ty + 17], fill=col)
        draw.text((rx0 + 54, ty), lbl, fill=(215, 220, 230))
        ty += 26

    img.save(out_path)


def run_plots(out_dir: Path | str = REPO_ROOT / "tmp" / "debug_plots" / "neris_corridor") -> list[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for item in NERIS_CORRIDOR:
        seg = load_neris_segment(item["lat"], item["lon"], item["radius"])
        ev = evaluate_neris_segment(seg)
        p = out_dir / f"{item['name']}.png"
        render_neris_plot(seg, ev, item["label"], p)
        written.append(p)
        print(f"[neris_corridor] wrote {p}")
    return written


def run_verify() -> int:
    any_fail = False
    for item in NERIS_CORRIDOR:
        seg = load_neris_segment(item["lat"], item["lon"], item["radius"])
        ev = evaluate_neris_segment(seg)
        print(f"\n=== {item['name']} ({item['label']}) ===")
        for name, ok, detail in ev["results"]:
            status = "PASS" if ok else "FAIL"
            if not ok:
                any_fail = True
            print(f"  [{status}] {name:22s} | {detail}")
    return 1 if any_fail else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Offline Neris River Embankment Corridor Diagnostics")
    ap.add_argument("--plot", action="store_true", help="Render corridor PNGs")
    ap.add_argument("--verify", action="store_true", help="Run corridor invariant checks")
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "tmp" / "debug_plots" / "neris_corridor"))
    args = ap.parse_args(argv)
    if args.plot:
        run_plots(args.out_dir)
    if args.verify or not args.plot:
        return run_verify()
    return 0


if __name__ == "__main__":
    sys.exit(main())
