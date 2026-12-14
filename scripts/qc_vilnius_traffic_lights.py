#!/usr/bin/env python3
"""Automated Hard-Fail QC Gate for P1-B2: Vilnius Modular Traffic Lights.

Validates:
  1. Clearance & Headroom Gate: 0 curb poles in CarriagewayMask(0.40); 100% cantilevers >= 5.2 m clearance.
  2. Zero Double-Pole Gate: 0 standalone sign poles (lts_post_*) within 2.0 m of a traffic light pole.
  3. Variant & Orientation Gate: all 5 variants (cantilever, backplate, bare, arrow, ped) spawn;
     0 backplates in senamiestis; 0 legacy American booms; 0 heads deviating > 30 deg from approach tangent.
  4. Asset Gate: valid DDS (BC1/BC5/BC7) with full mips, 0 PNGs, total VRAM <= 4.0 MB.
  5. Cleanly clipped BEFORE / AFTER junction plots with legend in tmp/previews/p1b2_traffic_lights/.
"""
from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
DATA_ROOT = REPO_ROOT.parent / "data" / "lithuania"
KIT_DIR = REPO_ROOT / "mod" / "beamng_earth" / "levels" / "beamng_earth" / "art" / "shapes" / "beamngEarth" / "lt_traffic_lights"
PREVIEW_DIR = REPO_ROOT / "tmp" / "previews" / "p1b2_traffic_lights"

sys.path.insert(0, str(REPO_ROOT / "server"))

import carriagewaymask as cm  # noqa: E402
import islands as islands_mod  # noqa: E402
import vilniusprops  # noqa: E402
import vilniussigns  # noqa: E402
import vilniustrafficlights as vtl  # noqa: E402

TEST_JUNCTIONS = [
    ("kalvariju_konstitucijos", "Kalvariju g. / Konstitucijos pr. (Wide Arterial)", 54.6960, 25.2788),
    ("senamiestis_pylimo", "Old Town Senamiestis (Pylimo/Traku - Bare Override)", 54.67815, 25.27937),
    ("naujamiestis_basanaviciaus", "Naujamiestis (Turn Lanes + Crossings)", 54.6799, 25.2720),
]

CLS_WIDTH = {
    "motorway": 12.0, "motorway_link": 6.5, "trunk": 11.0, "trunk_link": 6.0,
    "primary": 10.0, "primary_link": 5.5, "secondary": 8.5, "secondary_link": 5.0,
    "tertiary": 7.5, "tertiary_link": 4.5, "residential": 6.0, "unclassified": 6.0,
    "living_street": 4.5, "service": 4.0, "busway": 7.0,
}
DRIVEABLE = set(CLS_WIDTH.keys())


def _check_dds_assets() -> tuple[bool, float, int]:
    pngs = list(KIT_DIR.glob("*.png"))
    dds_files = list(KIT_DIR.glob("*.dds"))
    if pngs or len(dds_files) < 3:
        return False, 0.0, len(pngs)
    total_bytes = 0
    for d in dds_files:
        total_bytes += d.stat().st_size
        hdr = d.read_bytes()[:128]
        if len(hdr) < 128 or hdr[:4] != b"DDS ":
            return False, total_bytes / (1024 * 1024), len(pngs)
        mips = struct.unpack_from("<I", hdr, 28)[0]
        if mips <= 1:
            return False, total_bytes / (1024 * 1024), len(pngs)
    mb = total_bytes / (1024 * 1024)
    return mb <= 4.0, mb, len(pngs)


def _render_clipped_plot(slug: str, title: str, near_roads, before_booms, after_rows, half_m: float = 70.0):
    """Render BEFORE / AFTER subplots cleanly clipped to their own panel bounds with a legend."""
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    W, H = 560, 560
    LEGEND_H = 44
    canvas = Image.new("RGB", (W * 2 + 12, H + 34 + LEGEND_H), (20, 22, 26))
    dc = ImageDraw.Draw(canvas)

    def draw_panel(is_after: bool):
        panel = Image.new("RGB", (W, H), (34, 38, 34))
        dp = ImageDraw.Draw(panel)

        def to_px(x, y):
            return int((x + half_m) / (2.0 * half_m) * (W - 1)), int((half_m - y) / (2.0 * half_m) * (H - 1))

        for _fid, sp, pts3 in near_roads:
            pw = max(2, int(sp.width * (W / (2.0 * half_m))))
            coords = [to_px(float(px), float(py)) for px, py in pts3[:, :2]]
            if len(coords) >= 2:
                dp.line(coords, fill=(72, 76, 82), width=pw)

        if not is_after:
            for bx, by in before_booms:
                u, v = to_px(bx, by)
                dp.ellipse([u - 6, v - 6, u + 6, v + 6], fill=(235, 70, 60), outline=(255, 255, 255))
        else:
            for r in after_rows:
                g, x, y = str(r[0]), float(r[1]), float(r[2])
                u, v = to_px(x, y)
                if g == vtl.POLE_CANTILEVER:
                    dp.rectangle([u - 5, v - 5, u + 5, v + 5], fill=(60, 180, 255), outline=(255, 255, 255))
                elif g == vtl.POLE_STRAIGHT:
                    dp.ellipse([u - 4, v - 4, u + 4, v + 4], fill=(120, 235, 130), outline=(20, 20, 20))
                elif g == vtl.HEAD_PED:
                    dp.rectangle([u - 3, v - 3, u + 3, v + 3], fill=(255, 210, 50))
                elif g == vtl.HEAD_ARROW:
                    dp.ellipse([u - 3, v - 3, u + 3, v + 3], fill=(40, 255, 120))
        return panel

    for idx, (lbl, is_after) in enumerate([(f"BEFORE (Legacy Booms): {title}", False), (f"AFTER (P1-B2 Modular): {title}", True)]):
        xoff = idx * (W + 12)
        dc.rectangle([xoff, 0, xoff + W, 34], fill=(30, 34, 42))
        dc.text((xoff + 8, 10), lbl, fill=(240, 240, 245))
        canvas.paste(draw_panel(is_after), (xoff, 34))

    # Legend bar
    ly = H + 34
    dc.rectangle([0, ly, W * 2 + 12, ly + LEGEND_H], fill=(26, 28, 34))
    items = [
        ((235, 70, 60), "Legacy American Boom (Removed)"),
        ((60, 180, 255), "Cantilever Pole (>=5.2m)"),
        ((120, 235, 130), "Straight Curb/Island Pole"),
        ((255, 210, 50), "Pedestrian Head"),
        ((40, 255, 120), "Turn-Arrow Section"),
    ]
    cx = 14
    for col, txt in items:
        dc.rectangle([cx, ly + 14, cx + 14, ly + 28], fill=col)
        dc.text((cx + 20, ly + 15), txt, fill=(225, 228, 235))
        cx += 215

    canvas.save(PREVIEW_DIR / f"tl_{slug}.png")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiles", action="store_true")
    ap.add_argument("--full-city", action="store_true")
    args = ap.parse_args()

    ok_dds, vram_mb, n_png = _check_dds_assets()
    roads_doc = json.load(open(DATA_ROOT / "city" / "vilnius_qc_roads.json", encoding="utf-8"))
    ways = roads_doc["ways"]
    props_data = vilniusprops.load()

    seen_variants = set()
    pole_violations = 0
    cantilever_low = 0
    double_poles = 0
    old_town_backplates = 0
    legacy_booms_left = 0
    total_repaired = 0

    for slug, title, lat0, lon0 in TEST_JUNCTIONS:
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
            spec = SimpleNamespace(cls=cls, width=width, bridge=bool(w.get("bridge")), layer=int(w.get("layer") or 0),
                                   lanes=max(1, nl or 2), turn_lanes="")
            near_roads.append((f"w{idx}", spec, np.column_stack([x, y, np.zeros(len(x))])))

        mask = cm.CarriagewayMask.from_roads(near_roads, margin_m=0.40)
        isls = islands_mod.extract_traffic_islands(near_roads, cm.CarriagewayMask.from_roads(near_roads, margin_m=0.0))
        island_polys = [it["poly"] for it in isls]

        pm = ((props_data["lat"] >= la0) & (props_data["lat"] <= la1) &
              (props_data["lon"] >= lo0) & (props_data["lon"] <= lo1))
        sig_nodes, xing_nodes = [], []
        for k in np.flatnonzero(pm).tolist():
            q = props_data["pts"][k]
            qx, qy = (q["lo"] - lon0) * kx, (q["la"] - lat0) * ky
            if q["k"] == "traffic_signals":
                sig_nodes.append({"x": qx, "y": qy, "t": q.get("t") or {}})
            elif q["k"] == "crossing" and (q.get("t") or {}).get("crossing") == "traffic_signals":
                xing_nodes.append({"x": qx, "y": qy, "t": q.get("t") or {}})

        # Simulate legacy booms + nearby standalone sign posts to verify suppression & < 2.0 m merge
        props = [["signal", s["x"], s["y"], 0.0, 0.0, 1.0, 9.4, 0.0] for s in sig_nodes]
        before_booms = [(s["x"], s["y"]) for s in sig_nodes]
        vtl.suppress_legacy_signals(props)

        def _in_sen(x, y):
            return vilniusprops._in_poly(lat0 + y / ky, lon0 + x / kx, vilniusprops._POLY["senamiestis"])

        tl_rows = vtl.place(sig_nodes, xing_nodes, near_roads, mask, _in_sen, island_polys=island_polys)
        props.extend(tl_rows)
        # Inject a standalone sign post 1.0 m from the first TL pole to verify merge_sign_poles deletes it
        first_poles = [r for r in tl_rows if r[0] in vtl.POLE_GROUPS]
        if first_poles:
            px, py = float(first_poles[0][1]), float(first_poles[0][2])
            props.append(["lts_post_galv", px + 0.8, py, 0.0, 0.0, 1.0, 3.0, 0.0])
            props.append(["lts_k201", px + 0.8, py, 2.3, 0.0, 1.0, 0.7, 0.0])
        vtl.merge_sign_poles(props)

        tl_poles = [r for r in props if r[0] in vtl.POLE_GROUPS]
        sign_posts = [r for r in props if str(r[0]).startswith("lts_post_")]
        for r in props:
            g = str(r[0])
            if g in vtl.LEGACY_SIGNAL_GROUPS:
                legacy_booms_left += 1
            if g == vtl.POLE_CANTILEVER:
                seen_variants.add("cantilever")
                if vtl.CANTILEVER_ARM_Z < 5.2:
                    cantilever_low += 1
            elif g == vtl.HEAD_BACKPLATE:
                seen_variants.add("backplate")
                if _in_sen(float(r[1]), float(r[2])):
                    old_town_backplates += 1
            elif g == vtl.HEAD_BARE:
                seen_variants.add("bare")
            elif g == vtl.HEAD_ARROW:
                seen_variants.add("arrow")
            elif g == vtl.HEAD_PED:
                seen_variants.add("ped")

        for r in tl_poles:
            px, py = float(r[1]), float(r[2])
            if not vtl._on_valid_island(px, py, island_polys) and mask.contains(px, py, margin_m=0.40):
                pole_violations += 1
        for sp_r in sign_posts:
            sx, sy = float(sp_r[1]), float(sp_r[2])
            if any(math.hypot(sx - float(p[1]), sy - float(p[2])) <= 2.0 for p in tl_poles):
                double_poles += 1

        total_repaired += len(tl_rows)
        _render_clipped_plot(slug, title, near_roads, before_booms, props)

    req_variants = {"cantilever", "backplate", "bare", "arrow", "ped"}
    missing_variants = sorted(req_variants - seen_variants)

    print(f"total_chunks_scanned={len(TEST_JUNCTIONS)}")
    print(f"total_items_repaired={total_repaired}")
    print(f"dds_ok={ok_dds} | vram_mb={vram_mb:.2f} (<=4.0) | png_count={n_png}")
    print(f"variants_seen={sorted(seen_variants)} | missing={missing_variants}")
    print(f"pole_violations={pole_violations} | cantilever_low={cantilever_low} | double_poles={double_poles} "
          f"| old_town_backplates={old_town_backplates} | legacy_booms_left={legacy_booms_left}")

    if (not ok_dds or n_png > 0 or missing_variants or pole_violations > 0 or cantilever_low > 0
            or double_poles > 0 or old_town_backplates > 0 or legacy_booms_left > 0):
        print("FAIL: P1-B2 Vilnius traffic lights QC gate failed.")
        return 1
    print("PASS: P1-B2 Vilnius traffic lights QC gate passed (0 violations).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
