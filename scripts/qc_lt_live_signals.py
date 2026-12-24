#!/usr/bin/env python3
"""Offline check of the live Vilnius signal heads (round_lt_traffic_lights): no server, no game, no cache key.

1. One junction window (default Kalvariju g. / Konstitucijos pr.): the road tile's props as furniture.junction_props
   makes them from the city's road file (data/lithuania/city/vilnius_qc_roads.json) and OpenStreetMap's mapped signals
   (vilnius_street_points.json), then vilniustrafficlights.tile (static booms out, their spots as strap poles) and
   vilniussigns.place with the Mapillary signs there: static Forest signal rows left, plates strapped onto the live
   masts, their lowest bottom edge above the head.
2. The whole city: every mapped traffic_signals junction's incoming arms through vilniustrafficlights.variant (no
   turn:lanes in the offline road file: the untagged rule) -> variant counts.

  python scripts/qc_lt_live_signals.py [--lat 54.6960 --lon 25.2788] [--half 160]
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
DATA = REPO.parent / "data" / "lithuania" / "city"
sys.path.insert(0, str(REPO / "server"))

import geodesy  # noqa: E402
import furniture  # noqa: E402
import roads  # noqa: E402
import vilniusprops  # noqa: E402
import vilniussigns  # noqa: E402
import vilniustrafficlights as vtl  # noqa: E402

DRIVE = {"motorway", "trunk", "primary", "secondary", "tertiary", "unclassified", "residential", "living_street",
         "motorway_link", "trunk_link", "primary_link", "secondary_link", "tertiary_link", "service"}
WIDTH = {"trunk": 14.0, "primary": 12.0, "secondary": 9.0, "tertiary": 7.5, "residential": 6.0, "unclassified": 6.0,
         "service": 4.5, "living_street": 5.0}


def _spec(w):
    cls = str(w.get("cls") or "")
    try:
        nl = int(str(w.get("lanes")).split(";")[0]) if w.get("lanes") else 0
    except ValueError:
        nl = 0
    ow = str(w.get("oneway") or "") in ("yes", "1", "true", "-1")
    width = max(3.5, nl * 3.25) if nl else WIDTH.get(cls.replace("_link", ""), 6.0)
    return roads.Spec(width, "paved", True, cls, ow, lanes=nl or None)


def _ways():
    return json.load(open(DATA / "vilnius_qc_roads.json", encoding="utf-8"))["ways"]


def window(lat0, lon0, half, ways, pts_data):
    frame = geodesy.EnuFrame(lat0, lon0, 0.0)
    kx, ky = 111320.0 * math.cos(math.radians(lat0)), 110574.0
    la0, la1, lo0, lo1 = lat0 - (half + 150) / ky, lat0 + (half + 150) / ky, lon0 - (half + 150) / kx, lon0 + (half + 150) / kx
    rds = []
    for i, w in enumerate(ways):
        if str(w.get("cls")) not in DRIVE:
            continue
        ll = np.asarray(w["pts"], np.float64)
        if len(ll) < 2 or ll[:, 0].max() < la0 or ll[:, 0].min() > la1 or ll[:, 1].max() < lo0 or ll[:, 1].min() > lo1:
            continue
        e, n, _ = frame.geodetic_to_enu(ll[:, 0], ll[:, 1], np.zeros(len(ll)))
        rds.append((f"w{i}", _spec(w), np.column_stack([e, n, np.zeros(len(ll))]), float(ll[:, 1].mean())))
    sig = []
    for q in pts_data["pts"]:
        if q["k"] == "traffic_signals" and la0 <= q["la"] <= la1 and lo0 <= q["lo"] <= lo1:
            e, n, _ = frame.geodetic_to_enu(np.array([q["la"]]), np.array([q["lo"]]), np.zeros(1))
            sig.append([float(e[0]), float(n[0])])
    return frame, rds, np.asarray(sig, np.float64).reshape(-1, 2)


def tile_check(lat0, lon0, half):
    ways = _ways()
    pdata = vilniusprops.load()
    frame, rds, sig = window(lat0, lon0, half, ways, pdata)
    box = (-half, -half, half, half)
    props = furniture.junction_props(rds, box, signals=sig, country="LT")
    n_static_before = sum(1 for r in props if r[0] in vtl.LEGACY_SIGNAL_GROUPS)
    # vilniustrafficlights.tile without the tile grid (its LT-box test needs a real tile index): the same body
    poles = [(round(float(r[1]), 2), round(float(r[2]), 2), vtl.TL_POLE) for r in props if r[0] in vtl.LEGACY_SIGNAL_GROUPS]
    props[:] = [r for r in props if r[0] not in vtl.LEGACY_SIGNAL_GROUPS]
    # the Mapillary signs in the window, as vilniussigns.tile hands them to place()
    data = vilniussigns.load()
    kx, ky = 111320.0 * math.cos(math.radians(lat0)), 110574.0
    idx = vilniussigns.near(data, lat0 - half / ky, lon0 - half / kx, lat0 + half / ky, lon0 + half / kx)
    e, n, _ = frame.geodetic_to_enu(data["lat"][idx], data["lon"][idx], np.zeros(len(idx)))
    cands = [(float(x), float(y), str(data["key"][i]), float(data["facing"][i]), int(i), True)
             for x, y, i in zip(np.atleast_1d(e), np.atleast_1d(n), idx)]
    heights = {k[len("bne_lts_"):]: float(v.get("height", 1.0)) for k, v in data["manifest"].items()}
    signs = data["signs"]
    for k, v in data["manifest"].items():
        s = signs.setdefault(k[len("bne_lts_"):], {})
        for f in ("h_m", "role", "code"):
            if v.get(f):
                s.setdefault(f, v[f] if f != "code" else str(v[f]))
    st = vilniussigns.Stats()
    import carriagewaymask
    near_roads = [(fid, s, p) for fid, s, p, _ in rds]
    mask = carriagewaymask.CarriagewayMask.from_roads(near_roads, margin_m=0.40)
    strap_poles = [(float(r[1]), float(r[2]), r[0]) for r in props if vilniussigns.is_strap_pole(r[0])] + poles
    rows = vilniussigns.place(cands, vilniusprops.Roads(near_roads), strap_poles, lambda x, y: "central", signs,
                              heights, st, rings=[], mask=mask)
    on_tl = []
    for r in rows:
        if vilniussigns.is_mount(r[0]):
            continue
        for px, py, _g in poles:
            if math.hypot(r[1] - px, r[2] - py) < 0.4:
                on_tl.append(r)
                break
    bottoms = [r[3] - vilniussigns._plate_h(r[0][len("lts_"):], signs, heights) / 2 for r in on_tl]
    tops = [r[3] + vilniussigns._plate_h(r[0][len("lts_"):], signs, heights) / 2 for r in on_tl]
    posts_near = sum(1 for r in rows if r[0].startswith("lts_post_")
                     and any(math.hypot(r[1] - px, r[2] - py) < 2.0 for px, py, _ in poles))
    return {
        "window": [lat0, lon0, half], "mapped_signals": int(len(sig)), "static_booms_from_props": n_static_before,
        "live_head_masts": len(poles),
        "static_forest_signal_rows_left": sum(1 for r in props + rows if r[0] in vtl.LEGACY_SIGNAL_GROUPS
                                              or str(r[0]).startswith("lt_tl_")),
        "sign_rows": len([r for r in rows if not vilniussigns.is_mount(r[0])]),
        "plates_on_signal_masts": len(on_tl), "plate_codes_on_masts": sorted({r[0] for r in on_tl}),
        "lowest_plate_bottom_on_mast_m": round(min(bottoms), 3) if bottoms else None,
        "clearance_above_head_m": round(min(bottoms) - vtl.HEAD_TOP_Z, 3) if bottoms else None,
        "highest_plate_top_on_mast_m": round(max(tops), 3) if tops else None,
        "standalone_posts_within_2m_of_mast": posts_near,
        "sign_stats": {k: v for k, v in sorted(dict(st.counts if hasattr(st, "counts") else vars(st)).items())
                       if isinstance(v, (int, float))},
    }


def city_counts():
    """Every mapped signal junction's incoming arms -> variant (untagged rule; the server adds turn:lanes)."""
    ways = _ways()
    pdata = vilniusprops.load()
    lat0, lon0 = 54.6872, 25.2797
    kx, ky = 111320.0 * math.cos(math.radians(lat0)), 110574.0
    # node index: rounded lat/lon of every vertex -> [(way, vertex index)]
    def key(la, lo):
        return (round(la, 6), round(lo, 6))
    sigs = [q for q in pdata["pts"] if q["k"] == "traffic_signals"]
    sig_keys = {}
    for q in sigs:
        sig_keys.setdefault((round(q["la"], 4), round(q["lo"], 4)), []).append(q)
    vert = collections.defaultdict(list)
    for wi, w in enumerate(ways):
        if str(w.get("cls")) not in DRIVE:
            continue
        for vi, (la, lo) in enumerate(w["pts"]):
            if (round(la, 4), round(lo, 4)) in sig_keys or any((round(la, 4) + a, round(lo, 4) + b) in sig_keys
                                                               for a in (-1e-4, 0, 1e-4) for b in (-1e-4, 0, 1e-4)):
                vert[key(la, lo)].append((wi, vi))
    counts = collections.Counter()
    junctions = 0
    seen_j = []
    for q in sigs:
        # the junction vertex nearest the mapped signal (within 25 m) where 3+ way ends / passes meet
        best = None
        for (la, lo), occ in vert.items():
            d = math.hypot((la - q["la"]) * ky, (lo - q["lo"]) * kx)
            if d < 25 and len(occ) >= 2 and (best is None or d < best[0]):
                best = (d, la, lo, occ)
        if best is None:
            continue
        _, la, lo, occ = best
        if any(math.hypot((la - a) * ky, (lo - b) * kx) < 30 for a, b in seen_j):
            continue
        seen_j.append((la, lo))
        junctions += 1
        arms = []
        for wi, vi in occ:
            w = ways[wi]
            P = w["pts"]
            sp = _spec(w)
            for step, end in ((-1, -1), (1, 0)):        # the piece before the vertex (travel forward in), after it
                j = vi + step
                if 0 <= j < len(P):
                    u = np.array([(P[j][1] - lo) * kx, (P[j][0] - la) * ky])
                    L = float(np.hypot(*u))
                    if L > 1e-6:
                        ow = str(w.get("oneway") or "")
                        incoming = not ((ow in ("yes", "1", "true") and end == 0) or (ow == "-1" and end == -1))
                        arms.append((wi, sp, u / L, end, incoming))
        old = vtl.in_old_town(la, lo)
        for k, (wi, sp, u, end, incoming) in enumerate(arms):
            if not incoming:
                continue
            others = [a[2] for i, a in enumerate(arms) if i != k]
            counts[vtl.NAMES[vtl.variant(sp, None, end, -u, others, old, f"{la},{lo}|{wi}|{end}")]] += 1
    return {"junctions": junctions, "approaches": sum(counts.values()), "variants": dict(counts.most_common())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lat", type=float, default=54.6960)
    ap.add_argument("--lon", type=float, default=25.2788)
    ap.add_argument("--half", type=float, default=160.0)
    ap.add_argument("--no-city", action="store_true")
    a = ap.parse_args()
    out = {"tile": tile_check(a.lat, a.lon, a.half)}
    if not a.no_city:
        out["city"] = city_counts()
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
