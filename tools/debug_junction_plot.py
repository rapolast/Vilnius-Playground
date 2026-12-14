#!/usr/bin/env python3
"""Offline 2D Top-Down Junction Debug Plotter — Two-Panel (Clean | Diagnostics + Mapillary).
Zero runtime / revisit.code_key impact.

CLI:
  python tools/debug_junction_plot.py --lat 54.69480 --lon 25.28166 --radius 65 --out tmp/debug_plots/kalvariju.png [--mapillary]
  python tools/debug_junction_plot.py --preset vilnius_suite [--mapillary] [--out-dir tmp/debug_plots/vilnius_suite]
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
from shapely.geometry import LineString, MultiPolygon, Point, Polygon
from shapely.ops import unary_union

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = REPO_ROOT.parent / "data" / "lithuania"
sys.path.insert(0, str(REPO_ROOT / "server"))

import carriagewaymask as cm  # noqa: E402
import islands as islands_mod  # noqa: E402
import markings as markings_mod  # noqa: E402
import vilniusprops  # noqa: E402
import vilniustrafficlights as vtl  # noqa: E402

CLS_WIDTH = {
    "motorway": 12.0, "motorway_link": 6.5, "trunk": 11.0, "trunk_link": 6.0,
    "primary": 10.0, "primary_link": 5.5, "secondary": 8.5, "secondary_link": 5.0,
    "tertiary": 7.5, "tertiary_link": 4.5, "residential": 6.0, "unclassified": 6.0,
    "living_street": 4.5, "service": 4.0, "busway": 7.0,
}

VILNIUS_SUITE = [
    {
        "name": "kalvariju",
        "label": "Kalvariju g. / Konstitucijos pr.",
        "lat": 54.69480,
        "lon": 25.28166,
        "radius": 65.0,
        "archetype": "signalized_arterial",
    },
    {
        "name": "olandu_ziedas",
        "label": "Olandu ziedas",
        "lat": 54.69340,
        "lon": 25.30435,
        "radius": 90.0,
        "archetype": "roundabout",
    },
    {
        "name": "gostauto_juozapaviciaus",
        "label": "A. Gostauto / A. Juozapaviciaus",
        "lat": 54.69227,
        "lon": 25.27174,
        "radius": 55.0,
        "archetype": "signalized_t_or_skewed",
    },
    {
        "name": "oldtown_dominikonu",
        "label": "Old Town (Dominikonu / Sv. Jono)",
        "lat": 54.68155,
        "lon": 25.28565,
        "radius": 50.0,
        "archetype": "old_town_unsignalized",
    },
]

_ROADS_CACHE = None
_MAPILLARY_PTS_CACHE = None
_MAPILLARY_SIGNS_CACHE = None
_KET_MAP_CACHE = None

_CLUTTER_EXACT = {
    "object--sign--advertisement",
    "object--street-light",
    "object--trash-can",
    "object--catch-basin",
    "object--fire-hydrant",
    "object--junction-box",
    "object--bench",
    "object--mailbox",
    "object--parking-meter",
    "construction--flat--driveway",
    "marking--discrete--other-marking",
}


def _get_raw_roads():
    global _ROADS_CACHE
    if _ROADS_CACHE is None:
        roads_p = DATA_ROOT / "city" / "vilnius_qc_roads.json"
        raw_doc = json.loads(roads_p.read_text(encoding="utf-8"))
        _ROADS_CACHE = raw_doc.get("ways", raw_doc.get("roads", raw_doc)) if isinstance(raw_doc, dict) else raw_doc
    return _ROADS_CACHE


def _get_ket_map() -> dict:
    global _KET_MAP_CACHE
    if _KET_MAP_CACHE is None:
        p = DATA_ROOT / "city" / "ket_map.json"
        _KET_MAP_CACHE = json.loads(p.read_text(encoding="utf-8")).get("mly", {}) if p.is_file() else {}
    return _KET_MAP_CACHE


def load_local_junction(lat0: float, lon0: float, radius_m: float):
    """Read-only offline loader for roads, signal nodes, and crossing nodes around (lat0, lon0)."""
    r_earth = 6378137.0
    cos_lat = math.cos(math.radians(lat0))

    def to_xy(la, lo):
        return (math.radians(lo - lon0) * r_earth * cos_lat, math.radians(la - lat0) * r_earth)

    raw_roads = _get_raw_roads()
    near_roads = []
    pad = radius_m + 40.0
    for idx, r in enumerate(raw_roads):
        cls = str(r.get("cls", "residential"))
        if cls not in CLS_WIDTH:
            continue
        coords = r.get("coords") or r.get("pts") or []
        if len(coords) < 2:
            continue
        pts = np.array([[*to_xy(float(p[0]), float(p[1])), 0.0] for p in coords], dtype=np.float64)
        if pts[:, 0].max() < -pad or pts[:, 0].min() > pad or pts[:, 1].max() < -pad or pts[:, 1].min() > pad:
            continue
        w = float(r.get("width") or CLS_WIDTH.get(cls, 6.5))
        lanes = int(r.get("lanes") or max(1, round(w / 3.25)))
        sp = SimpleNamespace(
            cls=cls, width=w, lanes=lanes, kind="paved",
            oneway=bool(r.get("oneway", False)), dir=int(r.get("dir", 1) or 1),
            bridge=bool(r.get("bridge", False)), tunnel=bool(r.get("tunnel", False)),
            layer=int(r.get("layer", 0) or 0), turn_lanes=str(r.get("turn_lanes", "") or ""),
        )
        near_roads.append((str(r.get("id", f"r{idx}")), sp, pts))

    data = vilniusprops.load()
    sig_nodes, xing_nodes = [], []
    if len(data["lat"]):
        dlat = pad / 111000.0
        dlon = pad / (111000.0 * cos_lat)
        m = ((data["lat"] >= lat0 - dlat) & (data["lat"] <= lat0 + dlat) &
             (data["lon"] >= lon0 - dlon) & (data["lon"] <= lon0 + dlon))
        for k in np.flatnonzero(m).tolist():
            q = data["pts"][k]
            x, y = to_xy(float(data["lat"][k]), float(data["lon"][k]))
            if abs(x) > pad or abs(y) > pad:
                continue
            if q["k"] == "traffic_signals":
                sig_nodes.append({"x": x, "y": y, "t": q.get("t") or {}})
            elif q["k"] == "crossing" and (q.get("t") or {}).get("crossing") == "traffic_signals":
                xing_nodes.append({"x": x, "y": y, "t": q.get("t") or {}})

    def in_senamiestis(x, y):
        la = lat0 + math.degrees(y / r_earth)
        lo = lon0 + math.degrees(x / (r_earth * cos_lat))
        return vilniusprops._in_poly(la, lo, vilniusprops._POLY["senamiestis"])

    mask = cm.CarriagewayMask.from_roads(near_roads, margin_m=0.40)
    isl_res = islands_mod.extract_traffic_islands(near_roads, mask)
    island_polys = [it["poly"] for it in isl_res]
    tl_rows = vtl.place(sig_nodes, xing_nodes, near_roads, mask, in_senamiestis, island_polys=island_polys)
    return near_roads, sig_nodes, xing_nodes, mask, isl_res, tl_rows


def _poly_metrics(p: Polygon) -> tuple[float, float, float, float]:
    area = float(p.area)
    hull_area = float(p.convex_hull.area)
    solidity = (area / hull_area) if hull_area > 1e-6 else 0.0
    perim = float(p.length)
    min_width = (2.0 * area / perim) if perim > 1e-6 else 0.0
    mrr = p.minimum_rotated_rectangle
    mc = np.asarray(mrr.exterior.coords, dtype=np.float64)[:4]
    l0 = math.hypot(float(mc[1, 0] - mc[0, 0]), float(mc[1, 1] - mc[0, 1]))
    l1 = math.hypot(float(mc[2, 0] - mc[1, 0]), float(mc[2, 1] - mc[1, 1]))
    aspect = max(l0, l1) / max(min(l0, l1), 1e-6)
    return area, solidity, min_width, aspect


def analyze_islands_diagnostic(near_roads, mask) -> dict:
    """Roundabout-safe island diagnostic analyzer returning raw, rejected, accepted, and roundabout_central."""
    roads4 = [(fid, sp, pts, 0.0) for fid, sp, pts in near_roads]
    found = islands_mod.find(roads4)
    ring_fids = islands_mod.ring_fids(roads4)
    ring_apps = islands_mod.ring_approaches(roads4, ring_fids)

    raw_list, rejected_list, accepted_list, roundabout_central, rb_centers = [], [], [], [], []

    for f in found:
        if f.get("round") and f.get("ring") is not None:
            p = Polygon(np.asarray(f["ring"], dtype=np.float64)[:, :2]).buffer(0.0)
            if isinstance(p, Polygon) and not p.is_empty:
                area, sol, mw, asp = _poly_metrics(p)
                item = {
                    "poly": p, "kind": "roundabout_central", "area": area,
                    "solidity": sol, "min_width": mw, "aspect": asp, "cut_throughs": [],
                }
                roundabout_central.append(item)
                accepted_list.append(item)
                rb_centers.append((float(p.centroid.x), float(p.centroid.y)))

    drive_polys = [f.poly.buffer(islands_mod.ISLAND_CLEARANCE_M) for f in mask.features if f.priority >= 50]
    excl_union = unary_union(drive_polys) if drive_polys else None

    raw_cands: list[tuple[str, Polygon, bool]] = []
    for f in found:
        if not f.get("round") and f.get("ring") is not None:
            p = Polygon(np.asarray(f["ring"], dtype=np.float64)[:, :2]).buffer(0.0)
            if isinstance(p, Polygon) and not p.is_empty:
                is_sp = bool(set(f.get("inner", {}).keys()) & ring_apps)
                raw_cands.append(("loop", p, is_sp))

    oneways = [f for f in mask.features if f.priority >= 50]
    for i in range(len(oneways)):
        fa = oneways[i]
        if len(fa.centerline_xy) < 2 or LineString(fa.centerline_xy).length < 6.0:
            continue
        ta = fa.centerline_xy[-1] - fa.centerline_xy[0]
        ta = ta / max(math.hypot(float(ta[0]), float(ta[1])), 1e-6)
        for j in range(i + 1, len(oneways)):
            fb = oneways[j]
            if len(fb.centerline_xy) < 2 or (fa.half_width + fb.half_width) * 2.0 < 10.5:
                continue
            if LineString(fb.centerline_xy).length < 6.0:
                continue
            d_edge = float(fa.poly.distance(fb.poly))
            if not (islands_mod.ISLAND_MIN_WIDTH_M <= d_edge <= islands_mod.ISLAND_MAX_WIDTH_M):
                continue
            tb = fb.centerline_xy[-1] - fb.centerline_xy[0]
            tb = tb / max(math.hypot(float(tb[0]), float(tb[1])), 1e-6)
            if abs(float(ta[0] * tb[0] + ta[1] * tb[1])) < 0.70:
                continue
            hull = unary_union([fa.poly, fb.poly]).convex_hull
            gap = hull.difference(fa.poly.buffer(islands_mod.ISLAND_CLEARANCE_M)).difference(
                fb.poly.buffer(islands_mod.ISLAND_CLEARANCE_M)
            )
            if gap.is_empty:
                continue
            parts = list(gap.geoms) if isinstance(gap, MultiPolygon) else ([gap] if isinstance(gap, Polygon) else [])
            for g in parts:
                if float(g.area) >= 1.5:
                    raw_cands.append(("geometric", g, False))

    for src, cand, is_splitter_tag in raw_cands:
        raw_list.append({"poly": cand, "source": src})
        clipped = cand.difference(excl_union) if excl_union is not None else cand
        if clipped.is_empty:
            continue
        parts = list(clipped.geoms) if isinstance(clipped, MultiPolygon) else ([clipped] if isinstance(clipped, Polygon) else [])
        for p in parts:
            if not p.is_valid:
                p = p.buffer(0.0)
            if not isinstance(p, Polygon) or p.is_empty:
                continue
            p_r = islands_mod._round_endcaps(p, islands_mod.ISLAND_ENDCAP_R_M)
            if excl_union is not None:
                p_r = p_r.difference(excl_union)
            if not isinstance(p_r, Polygon) or p_r.is_empty:
                continue
            area, sol, mw, asp = _poly_metrics(p_r)
            cx, cy = float(p_r.centroid.x), float(p_r.centroid.y)
            is_splitter = is_splitter_tag or any(math.hypot(cx - rx, cy - ry) <= 45.0 for rx, ry in rb_centers)

            reasons = []
            if area < islands_mod.ISLAND_MIN_AREA_M2:
                reasons.append(f"area<{islands_mod.ISLAND_MIN_AREA_M2:.0f}")
            elif area > islands_mod.ISLAND_MAX_AREA_M2:
                reasons.append(f"area>{islands_mod.ISLAND_MAX_AREA_M2:.0f}")
            if sol < islands_mod.ISLAND_MIN_SOLIDITY:
                reasons.append(f"sol<{islands_mod.ISLAND_MIN_SOLIDITY:.2f}")
            if mw < islands_mod.ISLAND_MIN_INSCRIBED_M:
                reasons.append(f"w<{islands_mod.ISLAND_MIN_INSCRIBED_M:.1f}")
            if not is_splitter:
                if hasattr(mask, "is_in_junction") and mask.is_in_junction(cx, cy):
                    reasons.append("conflict_box")
                elif asp < islands_mod.ISLAND_MEDIAN_ASPECT and area < 25.0:
                    reasons.append(f"asp<{islands_mod.ISLAND_MEDIAN_ASPECT:.1f}")

            rec = {
                "poly": p_r, "kind": "roundabout_splitter" if is_splitter else src,
                "area": area, "solidity": sol, "min_width": mw, "aspect": asp,
                "cut_throughs": [],
            }
            if reasons:
                rec["reject_reason"] = ",".join(reasons)
                rejected_list.append(rec)
            else:
                accepted_list.append(rec)

    return {
        "raw": raw_list,
        "rejected": rejected_list,
        "accepted": accepted_list,
        "roundabout_central": roundabout_central,
    }


def _classify_point_value(vname: str) -> str | None:
    if vname in _CLUTTER_EXACT:
        return None
    if vname.startswith("object--traffic-light--"):
        return "tl"
    if (vname == "construction--flat--crosswalk-plain"
            or vname == "marking--discrete--crosswalk-zebra"
            or vname == "marking--discrete--stop-line"
            or vname.startswith("marking--discrete--give-way-")):
        return "marking_xwalk"
    if vname.startswith("marking--discrete--arrow--") or vname == "marking--discrete--symbol--bicycle":
        return "marking_arrow"
    return None


def load_local_mapillary(lat0: float, lon0: float, radius_m: float) -> tuple[list[dict], int]:
    """Load local Mapillary detections with prefix-based class mapping and clutter stripping."""
    global _MAPILLARY_PTS_CACHE, _MAPILLARY_SIGNS_CACHE
    r_earth = 6378137.0
    cos_lat = math.cos(math.radians(lat0))
    dlat = radius_m / 111000.0
    dlon = radius_m / (111000.0 * cos_lat)
    kept: list[dict] = []
    clutter_n = 0

    pts_p = DATA_ROOT / "city" / "vilnius_mapillary_points.npz"
    if pts_p.is_file():
        if _MAPILLARY_PTS_CACHE is None:
            z = np.load(pts_p, allow_pickle=True)
            _MAPILLARY_PTS_CACHE = (z["lat"], z["lon"], z["value"], [str(v) for v in z["values"]])
        lats, lons, vals, vocab = _MAPILLARY_PTS_CACHE
        m = (lats >= lat0 - dlat) & (lats <= lat0 + dlat) & (lons >= lon0 - dlon) & (lons <= lon0 + dlon)
        for k in np.flatnonzero(m).tolist():
            x = math.radians(float(lons[k]) - lon0) * r_earth * cos_lat
            y = math.radians(float(lats[k]) - lat0) * r_earth
            if abs(x) > radius_m or abs(y) > radius_m:
                continue
            vname = vocab[int(vals[k])]
            kind = _classify_point_value(vname)
            if kind is None:
                clutter_n += 1
            else:
                kept.append({"x": x, "y": y, "kind": kind, "value": vname, "ket": ""})

    signs_p = DATA_ROOT / "city" / "vilnius_mapillary_signs.npz"
    ket_mly = _get_ket_map()
    if signs_p.is_file():
        if _MAPILLARY_SIGNS_CACHE is None:
            z = np.load(signs_p, allow_pickle=True)
            _MAPILLARY_SIGNS_CACHE = (z["lat"], z["lon"], z["value"], [str(v) for v in z["values"]])
        lats, lons, vals, vocab = _MAPILLARY_SIGNS_CACHE
        m = (lats >= lat0 - dlat) & (lats <= lat0 + dlat) & (lons >= lon0 - dlon) & (lons <= lon0 + dlon)
        for k in np.flatnonzero(m).tolist():
            x = math.radians(float(lons[k]) - lon0) * r_earth * cos_lat
            y = math.radians(float(lats[k]) - lat0) * r_earth
            if abs(x) > radius_m or abs(y) > radius_m:
                continue
            vname = vocab[int(vals[k])]
            if vname.startswith(("regulatory--", "information--", "warning--", "complementary--")):
                kept.append({"x": x, "y": y, "kind": "sign", "value": vname, "ket": ket_mly.get(vname, "")})
            else:
                clutter_n += 1
    return kept, clutter_n


def _draw_poly(draw, poly: Polygon, to_px, fill=None, outline=None, width=2):
    if poly is None or poly.is_empty:
        return
    pts = [to_px(x, y) for x, y in poly.exterior.coords]
    if len(pts) >= 3:
        if fill is not None:
            draw.polygon(pts, fill=fill)
        if outline is not None:
            draw.line(pts + [pts[0]], fill=outline, width=width)


def _draw_dashed_line(draw, p0, p1, color, width=2, dash_px=10):
    dist = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
    if dist < 1.0:
        return
    steps = max(1, int(dist // dash_px))
    for s in range(0, steps, 2):
        t0 = s / steps
        t1 = min(1.0, (s + 1) / steps)
        q0 = (p0[0] + (p1[0] - p0[0]) * t0, p0[1] + (p1[1] - p0[1]) * t0)
        q1 = (p0[0] + (p1[0] - p0[0]) * t1, p0[1] + (p1[1] - p0[1]) * t1)
        draw.line([q0, q1], fill=color, width=width)


def _draw_dashed_poly(draw, poly: Polygon, to_px, color, width=2, dash_px=12):
    if poly is None or poly.is_empty:
        return
    coords = list(poly.exterior.coords)
    for a, b in zip(coords[:-1], coords[1:]):
        _draw_dashed_line(draw, to_px(a[0], a[1]), to_px(b[0], b[1]), color, width=width, dash_px=dash_px)


def _draw_cross(draw, px, py, size=7, color=(255, 64, 255, 255), width=2):
    draw.line([(px - size, py - size), (px + size, py + size)], fill=color, width=width)
    draw.line([(px - size, py + size), (px + size, py - size)], fill=color, width=width)


def _draw_diamond(draw, px, py, size=8, color=(255, 0, 255, 255)):
    pts = [(px, py - size), (px + size, py), (px, py + size), (px - size, py)]
    draw.polygon(pts, fill=color, outline=(255, 255, 255, 255))


def _draw_triangle(draw, px, py, size=8, color=(255, 224, 48, 255)):
    pts = [(px, py - size), (px + size, py + size * 0.8), (px - size, py + size * 0.8)]
    draw.polygon(pts, fill=color, outline=(40, 35, 10, 255))


def _draw_tick(draw, px, py, size=7, color=(48, 232, 255, 255), width=3):
    draw.line([(px - size, py), (px + size, py)], fill=color, width=width)
    draw.line([(px, py - size), (px, py + size)], fill=color, width=width)


def _draw_arrow(draw, p0, p1, color, width=4, head_len=13):
    draw.line([p0, p1], fill=color, width=width)
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    L = max(math.hypot(dx, dy), 1e-6)
    ux, uy = dx / L, dy / L
    px, py = -uy, ux
    h1 = (p1[0] - ux * head_len + px * (head_len * 0.45), p1[1] - uy * head_len + py * (head_len * 0.45))
    h2 = (p1[0] - ux * head_len - px * (head_len * 0.45), p1[1] - uy * head_len - py * (head_len * 0.45))
    draw.polygon([p1, h1, h2], fill=color)


def _draw_grid(draw, radius_m, to_px, x_off, panel_w, panel_h):
    step = 10
    for g in range(-int(radius_m), int(radius_m) + 1, step):
        gx, _ = to_px(g, 0)
        _, gy = to_px(0, g)
        draw.line([(gx, 0), (gx, panel_h)], fill=(40, 44, 50, 255), width=1)
        draw.line([(x_off, gy), (x_off + panel_w, gy)], fill=(40, 44, 50, 255), width=1)
        draw.text((gx + 3, 28), f"{g:+d}m", fill=(110, 118, 130, 255))
        draw.text((x_off + 6, gy + 3), f"{g:+d}m", fill=(110, 118, 130, 255))


def render_plot(lat: float, lon: float, radius_m: float, out_path: Path, show_mapillary: bool = False, label: str = ""):
    near_roads, sig_nodes, xing_nodes, mask, isl_res, tl_rows = load_local_junction(lat, lon, radius_m)
    isl_diag = analyze_islands_diagnostic(near_roads, mask)
    PW, PH = 1800, 1800
    LEGEND_H = 140
    W = PW * 2
    # Render Panel A and Panel B onto separate 1800x1800 canvases so ZERO geometry can bleed across panels
    img_a = Image.new("RGBA", (PW, PH), (22, 24, 28, 255))
    ov_a = Image.new("RGBA", (PW, PH), (0, 0, 0, 0))
    da, doa = ImageDraw.Draw(img_a), ImageDraw.Draw(ov_a)

    img_b = Image.new("RGBA", (PW, PH), (22, 24, 28, 255))
    ov_b = Image.new("RGBA", (PW, PH), (0, 0, 0, 0))
    db, dob = ImageDraw.Draw(img_b), ImageDraw.Draw(ov_b)

    def to_px(x, y):
        return (x + radius_m) / (2.0 * radius_m) * (PW - 1), (radius_m - y) / (2.0 * radius_m) * (PH - 1)

    px_per_m = PW / (2.0 * radius_m)

    # Grids for Panel A and Panel B
    _draw_grid(da, radius_m, to_px, 0, PW, PH)
    _draw_grid(db, radius_m, to_px, 0, PW, PH)

    # --- PANEL A (Clean) & PANEL B (Base Roads) ---
    for feat in mask.features:
        if feat.priority >= 50:
            _draw_poly(da, feat.poly, to_px, fill=(135, 140, 148, 255), outline=(95, 100, 108, 255), width=2)
            _draw_dashed_poly(da, feat.poly.buffer(0.40), to_px, color=(215, 75, 75, 255), width=2, dash_px=12)
            _draw_poly(db, feat.poly, to_px, fill=(65, 70, 78, 255), outline=(90, 95, 105, 255), width=1)

    # Conflict boxes (Panel B only, keeping Panel A clean)
    jboxes = mask.merged_junction_boxes(cluster_radius_m=18.0)
    for jb in jboxes:
        _draw_poly(dob, jb, to_px, fill=(235, 55, 55, 55), outline=(255, 80, 80, 220), width=2)

    # Islands: Panel A = accepted only; Panel B = raw + rejected + accepted outlines
    for rc in isl_diag["raw"]:
        _draw_dashed_poly(db, rc["poly"], to_px, color=(170, 175, 185, 210), width=2, dash_px=9)
    for rj in isl_diag["rejected"]:
        _draw_dashed_poly(db, rj["poly"], to_px, color=(255, 145, 40, 255), width=3, dash_px=9)
        cx, cy = to_px(float(rj["poly"].centroid.x), float(rj["poly"].centroid.y))
        db.text((cx + 4, cy - 6), f"A={rj['area']:.1f} S={rj['solidity']:.2f} W={rj['min_width']:.2f} ({rj['reject_reason']})",
                fill=(255, 175, 70, 255))
    for ac in isl_diag["accepted"]:
        is_rb = ac["kind"] == "roundabout_central"
        fill_c = (45, 200, 145, 145) if is_rb else (55, 185, 95, 135)
        out_c = (50, 255, 180, 255) if is_rb else (40, 235, 110, 255)
        _draw_poly(doa, ac["poly"], to_px, fill=fill_c, outline=out_c, width=3)
        _draw_poly(dob, ac["poly"], to_px, fill=(40, 165, 90, 60), outline=out_c, width=2)
        if is_rb:
            cx, cy = to_px(float(ac["poly"].centroid.x), float(ac["poly"].centroid.y))
            da.text((cx - 48, cy - 6), f"ROUNDABOUT ({ac['area']:.0f}m2)", fill=(210, 255, 235, 255))
    for it in isl_res:
        for ct in it.get("cut_throughs", []):
            _draw_poly(doa, ct, to_px, fill=(45, 225, 240, 170), outline=(0, 255, 255, 255), width=2)

    # KET Markings (Panel A + collect snap anchors for Panel B)
    xwalk_anchors: list[tuple[float, float]] = []
    arrow_anchors: list[tuple[float, float]] = []
    curb_anchors: list[tuple[float, float]] = []
    if sig_nodes:
        core_sigs = [s for s in sig_nodes if math.hypot(s["x"], s["y"]) <= 30.0] or sig_nodes
        jx = float(np.mean([s["x"] for s in core_sigs]))
        jy = float(np.mean([s["y"] for s in core_sigs]))
        apps = vtl._find_incoming_approaches(jx, jy, near_roads, radius_m=36.0)
        for a in apps:
            a["dir"] = (-a["tx"], -a["ty"])
            a["width"] = a["half_w"] * 2.0
            a["half_width"] = a["half_w"]
        box_r = 12.0
        for a in apps:
            ux, uy = -a["tx"], -a["ty"]
            nx, ny = -uy, ux
            hw = a["half_w"]
            sd = box_r + 4.8
            sx, sy = jx + ux * sd, jy + uy * sd
            da.line([to_px(sx, sy), to_px(sx - nx * hw, sy - ny * hw)], fill=(230, 245, 255, 255), width=max(4, int(0.40 * px_per_m)))
            xwalk_anchors.append((sx - nx * (hw * 0.5), sy - ny * (hw * 0.5)))
            curb_anchors.append((sx - nx * (hw + 0.6), sy - ny * (hw + 0.6)))
            for off_c in (-1.6, -4.6):
                cx0, cy0 = jx + ux * (sd + off_c), jy + uy * (sd + off_c)
                xwalk_anchors.append((cx0, cy0))
                for bi in range(max(2, int((hw * 2) // 1.0))):
                    t0 = -hw + bi * 1.0 + 0.15
                    t1 = min(hw, t0 + 0.50)
                    da.line([to_px(cx0 + nx * t0, cy0 + ny * t0), to_px(cx0 + nx * t1, cy0 + ny * t1)],
                            fill=(40, 235, 255, 255), width=max(3, int(0.38 * px_per_m)))
            da.line([to_px(sx, sy), to_px(sx + ux * 18.0, sy + uy * 18.0)], fill=(50, 55, 65, 255), width=3)
            ax, ay = sx + ux * 5.0 - nx * (hw * 0.5), sy + uy * 5.0 - ny * (hw * 0.5)
            arrow_anchors.append((ax, ay))
            _draw_arrow(da, to_px(ax + ux * 2.0, ay + uy * 2.0), to_px(ax - ux * 2.0, ay - uy * 2.0), (60, 150, 255, 255), width=3, head_len=12)
        main_jb = min(jboxes, key=lambda jb: jb.distance(Point(jx, jy))) if jboxes else None
        if main_jb is not None and main_jb.distance(Point(jx, jy)) > 15.0:
            main_jb = None
        box132 = markings_mod.ket_132_yellow_box((jx, jy), apps, conflict_poly=main_jb)
        if box132 is not None:
            c4 = np.asarray(box132["polygon"], dtype=np.float64)
            for ei in range(4):
                da.line([to_px(*c4[ei]), to_px(*c4[(ei + 1) % 4])], fill=(255, 210, 40, 255), width=4)
            u_vec, v_vec = c4[1] - c4[0], c4[3] - c4[0]
            n_g = max(3, int(round(max(np.linalg.norm(u_vec), np.linalg.norm(v_vec)) / 2.5)))
            for gi in range(1, n_g):
                f = gi / n_g
                da.line([to_px(*(c4[0] + u_vec * f)), to_px(*(c4[0] + v_vec * f))], fill=(255, 200, 30, 255), width=2)
                da.line([to_px(*(c4[2] - u_vec * f)), to_px(*(c4[2] - v_vec * f))], fill=(255, 200, 30, 255), width=2)
                da.line([to_px(*(c4[1] - u_vec * f)), to_px(*(c4[1] + v_vec * f))], fill=(255, 200, 30, 255), width=2)
                da.line([to_px(*(c4[3] + u_vec * f)), to_px(*(c4[3] - v_vec * f))], fill=(255, 200, 30, 255), width=2)

    img_a.alpha_composite(ov_a, (0, 0))
    img_b.alpha_composite(ov_b, (0, 0))

    # Traffic lights on Panel A (clean) + collect TL snap anchors
    pole_coords = []
    tl_anchors: list[tuple[float, float]] = []
    for r in tl_rows:
        grp, x, y, z, yaw = str(r[0]), float(r[1]), float(r[2]), float(r[3]), float(r[4])
        px, py = to_px(x, y)
        tl_anchors.append((x, y))
        if grp in (vtl.POLE_CANTILEVER, vtl.POLE_CANTILEVER_R):
            col = (40, 235, 120, 255) if grp == vtl.POLE_CANTILEVER else (255, 70, 70, 255)
            da.ellipse([px - 8, py - 8, px + 8, py + 8], fill=col, outline=(255, 255, 255, 255), width=2)
            rad = math.radians(yaw)
            arm_x = x - math.cos(rad) * vtl.CANTILEVER_HEAD_ARM_X
            arm_y = y - math.sin(rad) * vtl.CANTILEVER_HEAD_ARM_X
            _draw_arrow(da, (px, py), to_px(arm_x, arm_y), col, width=4, head_len=13)
            fx, fy = arm_x + math.sin(rad) * 2.5, arm_y - math.cos(rad) * 2.5
            _draw_arrow(da, to_px(arm_x, arm_y), to_px(fx, fy), (255, 255, 100, 255), width=2, head_len=9)
            pole_coords.append((x, y, grp))
        elif grp == vtl.POLE_STRAIGHT:
            da.ellipse([px - 6, py - 6, px + 6, py + 6], fill=(120, 190, 255, 255), outline=(255, 255, 255, 255), width=2)
            pole_coords.append((x, y, grp))
        elif grp == vtl.HEAD_PED:
            da.rectangle([px - 4, py - 4, px + 4, py + 4], fill=(255, 180, 40, 255), outline=(0, 0, 0, 255), width=1)

    for x, y, grp in pole_coords:
        if mask.contains(x, y, margin_m=0.40) or mask.is_in_junction(x, y):
            px, py = to_px(x, y)
            da.ellipse([px - 18, py - 18, px + 18, py + 18], outline=(255, 30, 30, 255), width=4)

    # --- PANEL B: Mapillary Overlay (--mapillary) ---
    map_summary = ""
    if show_mapillary:
        dets, clutter_n = load_local_mapillary(lat, lon, radius_m)
        sign_targets = [(x, y) for x, y, _ in pole_coords] + curb_anchors
        counts = {k: {"kept": 0, "snapped": 0, "dropped": 0} for k in ("tl", "marking_xwalk", "marking_arrow", "sign")}
        label_pts: list[tuple[float, float]] = []

        for det in dets:
            mx, my, kind = det["x"], det["y"], det["kind"]
            counts[kind]["kept"] += 1
            mpx, mpy = to_px(mx, my)
            if kind == "tl":
                _draw_diamond(db, mpx, mpy, size=7, color=(255, 0, 255, 255))
                targets, max_d = tl_anchors, 15.0
            elif kind == "marking_xwalk":
                _draw_triangle(db, mpx, mpy, size=7, color=(255, 224, 48, 255))
                targets, max_d = xwalk_anchors, 12.0
            elif kind == "marking_arrow":
                _draw_tick(db, mpx, mpy, size=6, color=(48, 232, 255, 255), width=3)
                targets, max_d = arrow_anchors, 12.0
            else:
                _draw_cross(db, mpx, mpy, size=6, color=(255, 64, 255, 255), width=2)
                targets, max_d = sign_targets, 12.0

            drop_reason = None
            if kind == "sign" and not det.get("ket"):
                drop_reason = "unmapped"
            else:
                best_t, best_d = None, max_d
                for tx, ty in targets:
                    dist = math.hypot(tx - mx, ty - my)
                    if dist <= best_d:
                        best_d, best_t = dist, (tx, ty)
                if best_t is not None:
                    counts[kind]["snapped"] += 1
                    _draw_dashed_line(db, (mpx, mpy), to_px(best_t[0], best_t[1]), (255, 90, 255, 210), width=2, dash_px=7)
                else:
                    drop_reason = "no_slot"

            if drop_reason:
                counts[kind]["dropped"] += 1
                if all(math.hypot(mpx - lx, mpy - ly) >= 22.0 for lx, ly in label_pts):
                    label_pts.append((mpx, mpy))
                    db.text((mpx + 8, mpy - 6), f"DROP:{drop_reason}", fill=(255, 130, 190, 255))

        tot_kept = sum(c["kept"] for c in counts.values())
        tot_snap = sum(c["snapped"] for c in counts.values())
        tot_drop = sum(c["dropped"] for c in counts.values())
        map_summary = f" | Mapillary: kept={tot_kept} snapped={tot_snap} dropped={tot_drop} clutter_stripped={clutter_n}"

        # Corner summary count box (top-right of Panel B)
        bx0, by0, bx1, by1 = PW - 430, 34, PW - 16, 178
        db.rectangle([bx0, by0, bx1, by1], fill=(14, 16, 22, 235), outline=(220, 80, 220, 255), width=2)
        db.text((bx0 + 12, by0 + 10), f"MAPILLARY SUMMARY (clutter stripped: {clutter_n})", fill=(255, 150, 255, 255))
        db.text((bx0 + 12, by0 + 34), f"TL (diamond):       kept={counts['tl']['kept']:3d}  snap={counts['tl']['snapped']:3d}  drop={counts['tl']['dropped']:3d}", fill=(255, 120, 255, 255))
        db.text((bx0 + 12, by0 + 56), f"XWalk/Stop (tri):   kept={counts['marking_xwalk']['kept']:3d}  snap={counts['marking_xwalk']['snapped']:3d}  drop={counts['marking_xwalk']['dropped']:3d}", fill=(255, 230, 90, 255))
        db.text((bx0 + 12, by0 + 78), f"Arrow/Bike (tick):  kept={counts['marking_arrow']['kept']:3d}  snap={counts['marking_arrow']['snapped']:3d}  drop={counts['marking_arrow']['dropped']:3d}", fill=(80, 235, 255, 255))
        db.text((bx0 + 12, by0 + 100), f"Signs (cross):      kept={counts['sign']['kept']:3d}  snap={counts['sign']['snapped']:3d}  drop={counts['sign']['dropped']:3d}", fill=(255, 130, 255, 255))
        db.text((bx0 + 12, by0 + 124), f"TOTAL KEPT:         {tot_kept:3d}  | SNAPPED: {tot_snap:3d}  | DROP: {tot_drop:3d}", fill=(235, 240, 245, 255))

    # Composite hard-clipped Panel A and Panel B onto final canvas
    img = Image.new("RGBA", (W, PH + LEGEND_H), (14, 16, 20, 255))
    img.paste(img_a, (0, 0))
    img.paste(img_b, (PW, 0))
    d = ImageDraw.Draw(img)

    # Panel divider & headers
    d.line([(PW, 0), (PW, PH)], fill=(95, 105, 120, 255), width=4)
    d.rectangle([0, 0, PW - 2, 26], fill=(16, 20, 28, 230))
    d.rectangle([PW + 2, 0, W, 26], fill=(16, 20, 28, 230))
    d.text((14, 6), "PANEL A: CLEAN GEOMETRY, ISLANDS, MARKINGS & SIGNALS", fill=(180, 235, 255, 255))
    d.text((PW + 14, 6), "PANEL B: ISLAND DIAGNOSTICS (RAW / REJECTED) & MAPILLARY OVERLAY", fill=(255, 190, 255, 255))

    # Bottom legend bar
    d.rectangle([0, PH, W, PH + LEGEND_H], fill=(14, 16, 20, 255))
    title_lbl = f" [{label}]" if label else ""
    d.text((20, PH + 14), f"Vilnius Junction Debug Plot{title_lbl} | ({lat:.5f}, {lon:.5f}) | R={radius_m:.0f}m | Roads={len(near_roads)} | Poles={len(pole_coords)} | Islands: raw={len(isl_diag['raw'])} acc={len(isl_diag['accepted'])} rej={len(isl_diag['rejected'])} rb={len(isl_diag['roundabout_central'])}{map_summary}", fill=(235, 240, 245, 255))
    d.text((20, PH + 48), "Panel A: Grey=Carriageway | Red-Dash=Mask(0.40) | Green=AcceptedIsland | Cyan=1.13.3 Crosswalk | White=1.11 StopBar | Gold=1.32 YellowBox | Green/Red-Arrow=Cantilever Arm | Yellow-Arrow=Facing | Orange-Sq=PedHead", fill=(180, 190, 200, 255))
    d.text((20, PH + 82), "Panel B: Grey-Dash=RawIsland | Orange-Dash=RejectedIsland (A/S/W/reason) | Red-Fill=ConflictBox | Magenta-Diamond=Mapillary TL | Yellow-Tri=XWalk/Stop/Yield | Cyan-Tick=Arrow/Bike | Magenta-X=Sign | Dashed-Tether=Snapped", fill=(180, 190, 200, 255))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.convert("RGB").save(out_path)
    print(f"Saved 2-panel junction debug plot -> {out_path} ({W}x{PH + LEGEND_H}, poles={len(pole_coords)}, islands_acc={len(isl_diag['accepted'])}{map_summary})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=["vilnius_suite"], default=None)
    ap.add_argument("--corridor", choices=["neris"], default=None)
    ap.add_argument("--lat", type=float, default=None)
    ap.add_argument("--lon", type=float, default=None)
    ap.add_argument("--radius", type=float, default=65.0)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--mapillary", action="store_true")
    a = ap.parse_args()
    if a.corridor == "neris":
        import neris_corridor
        out_dir = a.out_dir or (REPO_ROOT / "tmp" / "debug_plots" / "neris_corridor")
        neris_corridor.run_plots(out_dir=out_dir)
    elif a.preset == "vilnius_suite":
        out_dir = a.out_dir or Path("tmp/debug_plots/vilnius_suite")
        for item in VILNIUS_SUITE:
            out_p = out_dir / f"{item['name']}.png"
            render_plot(item["lat"], item["lon"], item["radius"], out_p, show_mapillary=a.mapillary, label=item["label"])
    else:
        if a.lat is None or a.lon is None or a.out is None:
            ap.error("--lat, --lon, and --out are required unless --preset vilnius_suite or --corridor neris is specified")
        render_plot(a.lat, a.lon, a.radius, a.out, show_mapillary=a.mapillary)


if __name__ == "__main__":
    main()
