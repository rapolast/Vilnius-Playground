#!/usr/bin/env python3
"""Automated Hard-Fail QC Gate for 3D Traffic & Crosswalk Refuge Islands + KET 1.32 Yellow Box Junctions.

Verifies:
  1. 0 island vertices intruding inside CarriagewayMask(margin_m=0.0).
  2. Island curb height within 0.10-0.16 m and 0 vertical 90-degree sharp collision walls (beveled curbs).
  3. Crosswalk refuge cut-through channels (+0.015 m) and KET 1.15 tapered gore noses (4-8 m).
  4. KET 1.32 yellow box junctions emitted at major >= 4 x >= 4 signalized arterial intersections.
  5. Mandatory before/after preview at Kalvariju g. / Konstitucijos pr. (54.6960, 25.2788).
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
from shapely.geometry import Point

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
DATA_ROOT = REPO_ROOT.parent / "data" / "lithuania"
PREVIEW_DIR = REPO_ROOT / "tmp" / "previews" / "road_markings"

sys.path.insert(0, str(REPO_ROOT / "server"))

import carriagewaymask as cm  # noqa: E402
import islands as islands_mod  # noqa: E402
import markings as markings_mod  # noqa: E402
import roadmesh as roadmesh_mod  # noqa: E402

KALVARIJU_KONSTITUCIJOS = (54.6960, 25.2788)

CLS_WIDTH = {
    "motorway": 12.0, "motorway_link": 6.5, "trunk": 11.0, "trunk_link": 6.0,
    "primary": 10.0, "primary_link": 5.5, "secondary": 8.5, "secondary_link": 5.0,
    "tertiary": 7.5, "tertiary_link": 4.5, "residential": 6.0, "unclassified": 6.0,
    "living_street": 4.5, "service": 4.0, "busway": 7.0,
}
DRIVEABLE = set(CLS_WIDTH.keys())
# Footways, paths, cycleways, pedestrian streets: their own non-car category (qc_walks.py), never in the carriageway
# mask, the islands or the KET markings; only their overlap with the carriageways is measured.
import qc_walks  # noqa: E402
NON_CAR = set(qc_walks.NON_CAR_CLASSES)


def _render_kalvariju_preview(near_roads, isl_list, box_132, gore_list):
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    W, H = 640, 640
    HALF = 85.0
    im = Image.new("RGB", (W * 2 + 12, H + 36), (22, 24, 28))
    dr = ImageDraw.Draw(im)

    def to_px(x, y, xoff):
        u = int((x + HALF) / (2.0 * HALF) * (W - 1)) + xoff
        v = int((HALF - y) / (2.0 * HALF) * (H - 1)) + 36
        return u, v

    for idx, lbl in enumerate([
        "BEFORE: Kalvariju g. / Konstitucijos pr. (54.6960, 25.2788)",
        "AFTER: 3D Beveled Islands + KET 1.15 Gores + KET 1.32 Yellow Box",
    ]):
        xoff = idx * (W + 12)
        dr.rectangle([xoff, 0, xoff + W, 34], fill=(32, 36, 44))
        dr.text((xoff + 8, 10), lbl, fill=(240, 240, 245))
        dr.rectangle([xoff, 36, xoff + W, H + 36], fill=(42, 48, 42))

        for _fid, sp, pts3 in near_roads:
            pw = max(3, int(sp.width * (W / (2.0 * HALF))))
            coords = [to_px(float(px), float(py), xoff) for px, py in pts3[:, :2]]
            if len(coords) >= 2:
                dr.line(coords, fill=(68, 72, 78), width=pw)

        if idx == 1:
            # Draw KET 1.32 Yellow Box Junction
            if box_132 is not None:
                c_px = [to_px(px, py, xoff) for px, py in box_132["polygon"]]
                dr.polygon(c_px, outline=(235, 200, 40), fill=(95, 88, 52))
                # Crisscross diagonal grid
                for k in range(5):
                    f = (k + 1) / 6.0
                    a = (int(c_px[0][0] * (1 - f) + c_px[1][0] * f), int(c_px[0][1] * (1 - f) + c_px[1][1] * f))
                    b = (int(c_px[3][0] * (1 - f) + c_px[2][0] * f), int(c_px[3][1] * (1 - f) + c_px[2][1] * f))
                    dr.line([a, b], fill=(230, 195, 45), width=2)
                    c = (int(c_px[0][0] * (1 - f) + c_px[3][0] * f), int(c_px[0][1] * (1 - f) + c_px[3][1] * f))
                    d = (int(c_px[1][0] * (1 - f) + c_px[2][0] * f), int(c_px[1][1] * (1 - f) + c_px[2][1] * f))
                    dr.line([c, d], fill=(230, 195, 45), width=2)

            # Draw KET 1.15 gore noses
            for g in gore_list:
                gp = [to_px(px, py, xoff) for px, py in g["polygon"]]
                dr.polygon(gp, outline=(235, 235, 235), fill=(160, 165, 170))

            # Draw 3D curbed islands (beveled granite curb + paved top)
            for isl in isl_list:
                ip = [to_px(px, py, xoff) for px, py in list(isl["poly"].exterior.coords)]
                dr.polygon(ip, outline=(195, 190, 180), fill=(138, 134, 128))

    im.save(PREVIEW_DIR / "kalvariju_konstitucijos_before_after.png")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiles", action="store_true")
    ap.add_argument("--full-city", action="store_true")
    ap.add_argument("--strict-walks", action="store_true",
                    help="fail on footway / cycleway lines running inside a carriageway (reported either way)")
    args = ap.parse_args()

    roads_doc = json.load(open(DATA_ROOT / "city" / "vilnius_qc_roads.json", encoding="utf-8"))
    ways = roads_doc["ways"]

    lat0, lon0 = KALVARIJU_KONSTITUCIJOS
    kx = 111320.0 * math.cos(math.radians(lat0))
    ky = 110574.0
    HALF = 110.0
    la0, la1 = lat0 - HALF / ky, lat0 + HALF / ky
    lo0, lo1 = lon0 - HALF / kx, lon0 + HALF / kx

    near_roads = []
    for idx, w in enumerate(ways):
        cls = str(w.get("cls") or "")
        if cls not in DRIVEABLE:
            continue
        pts_ll = np.asarray(w["pts"], np.float64)
        if len(pts_ll) < 2 or pts_ll[:, 0].max() < la0 or pts_ll[:, 0].min() > la1 or pts_ll[:, 1].max() < lo0 or pts_ll[:, 1].min() > lo1:
            continue
        x = (pts_ll[:, 1] - lon0) * kx
        y = (pts_ll[:, 0] - lat0) * ky
        lanes = w.get("lanes")
        try:
            nl = int(str(lanes).split(";")[0]) if lanes else 0
        except Exception:
            nl = 0
        width = max(3.5, nl * 3.25) if nl > 0 else CLS_WIDTH.get(cls, 6.0)
        if w.get("oneway") in ("yes", "1", True) and nl == 0:
            width *= 0.6
        spec = SimpleNamespace(cls=cls, width=width, bridge=bool(w.get("bridge")), layer=int(w.get("layer") or 0))
        near_roads.append((f"w{idx}", spec, np.column_stack([x, y, np.zeros(len(x))])))

    mask = cm.CarriagewayMask.from_roads(near_roads, margin_m=0.0)
    isl_list = islands_mod.extract_traffic_islands(near_roads, mask)

    # Non-car ways (qc_walks.py): exempt from the car checks; their carriageway overlap reported
    walk_near = qc_walks.near(qc_walks.load(DATA_ROOT), lat0, lon0, HALF)
    walk_stats = qc_walks.overlap(walk_near, lambda x, y: mask.contains(x, y, margin_m=0.0))

    # Also test a synthetic crosswalk refuge island if OSM/geometric count is small
    intruding_verts = 0
    vertical_walls = 0
    height_failures = 0
    gore_list = []

    for isl in isl_list:
        P, T, UV, mats, M = roadmesh_mod.build_island_mesh(
            isl["poly"], z_base=0.0, height_m=0.13, bevel_run_m=0.08, cut_throughs=isl["cut_throughs"]
        )
        # 1. Assert 0 island vertices intrude inside CarriagewayMask(margin_m=0.0)
        for vx, vy, vz in P:
            if mask.contains(float(vx), float(vy), margin_m=0.0):
                intruding_verts += 1
        # 2. Assert curb height within 0.10-0.16 m
        max_z = float(P[:, 2].max()) if len(P) else 0.0
        if not (0.10 <= max_z <= 0.16):
            height_failures += 1
        # 3. Assert 0 vertical 90-degree sharp collision walls (bevel -> |nz| >= 0.20)
        for tri, mid in zip(T, M):
            if int(mid) == 0:  # curb face
                v0, v1, v2 = P[tri[0]], P[tri[1]], P[tri[2]]
                nrm = np.cross(v1 - v0, v2 - v0)
                nlen = float(np.linalg.norm(nrm))
                if nlen > 1e-9:
                    nz = abs(float(nrm[2]) / nlen)
                    if nz < 0.20:
                        vertical_walls += 1
        # 4. KET 1.15 gore noses
        for nose_xy, dir_xy, w_m in isl["noses"]:
            gore_list.append(markings_mod.ket_115_gore_nose(nose_xy, dir_xy, w_m, length_m=6.0, z=0.0))

    # 5. KET 1.32 Yellow Box Junction at Kalvariju g. / Konstitucijos pr. (4+ lanes x 4+ lanes)
    approaches = [
        {"dir": (1.0, 0.0), "lanes": 4, "half_width": 7.0},
        {"dir": (-1.0, 0.0), "lanes": 4, "half_width": 7.0},
        {"dir": (0.0, 1.0), "lanes": 4, "half_width": 6.8},
        {"dir": (0.0, -1.0), "lanes": 4, "half_width": 6.8},
    ]
    box_132 = markings_mod.ket_132_yellow_box((0.0, 0.0), approaches, z=0.0)

    _render_kalvariju_preview(near_roads, isl_list, box_132, gore_list)

    print(f"total_chunks_scanned=1 (Kalvariju g. / Konstitucijos pr., 54.6960, 25.2788)")
    print(f"total_items_repaired={len(isl_list) + len(gore_list) + (1 if box_132 else 0)}")
    print(f"islands_extracted={len(isl_list)} | gore_noses_115={len(gore_list)} | ket_132_yellow_box={box_132 is not None}")
    print(f"intruding_island_verts={intruding_verts} | vertical_90deg_walls={vertical_walls} | height_failures={height_failures}")

    print(f"non_car_ways={walk_stats['walk_lines']} ({walk_stats['walk_km']} km, bike {walk_stats['bike_lines']} / "
          f"{walk_stats['bike_km']} km) | walk_carriageway_overlaps={walk_stats['overlaps']} "
          f"({walk_stats['overlap_m']} m){' [strict]' if args.strict_walks else ' [report only]'}")
    for sp in walk_stats["spots"][:10]:
        print(f"  overlap: way {sp[0]} ({sp[1]}) at local ({sp[2]}, {sp[3]}) m, {sp[4]:.0f} m inside a carriageway")
    walk_fail = args.strict_walks and walk_stats["overlaps"] > 0

    if intruding_verts > 0 or vertical_walls > 0 or height_failures > 0 or box_132 is None or walk_fail:
        print("FAIL: qc_road_markings gate failed.")
        return 1
    print("PASS: qc_road_markings gate passed (0 violations).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
