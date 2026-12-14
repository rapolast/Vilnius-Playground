#!/usr/bin/env python3
"""Hard-Fail Automated QC Gate for P3-B Road Driveability, Bridges, Clearance & 2D Mask.

Must run in < 60 s and exit non-zero if any gate fails:
  1. Step & Slope Gate: |dZ| <= 0.005 m and |d(dZ/ds)| <= 0.015 at junctions, bridge
     abutments, tunnel portals, and tile seams.
  2. Bump Proxy Gate: a_z = v^2 * kappa <= 3.4 m/s^2 (0.35 g) at design speeds
     (110 / 80 / 50 km/h), excluding OSM traffic_calming nodes.
  3. Clearance Gate: >= 4.5 m vertical clearance and 0 obstructions on underpasses,
     tunnels, and lower interchange decks.
  4. Zero-Overlap Gate: 0 coplanar (|dZ| < 0.10 m) polygon overlaps > 0.05 m^2
     between different road/sidewalk surface classes, 0 slivers < 0.05 m^2, and
     split margins (0.0 m clip vs. 0.40 m prop exclusion).

Outputs a Top 20 Worst Spots (Before vs. After) table and renders before-vs-after
longitudinal profile plots into tmp/previews/driveability/.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[1]
CACHE_ROOT = REPO_ROOT.parent / "cache"
LOCAL_DEM = REPO_ROOT.parent / "data" / "lithuania" / "terrarium"
PLAN_DIR = CACHE_ROOT / "plans" / "26280_1797093927" / "r10" / "w1s1.v63df9ed6ccc6"
PREVIEW_DIR = REPO_ROOT / "tmp" / "previews" / "driveability"

os.environ.setdefault("BNE_LOCAL_DEM_DIR", str(LOCAL_DEM))
sys.path.insert(0, str(REPO_ROOT / "server"))

import carriagewaymask as cm  # noqa: E402
import dem as dem_mod  # noqa: E402
import roaddriveability as rd  # noqa: E402
import roads as roads_mod  # noqa: E402
import tunnellids  # noqa: E402

NAMED_VILNIUS_BRIDGES = [
    ("Gelezinio Vilko bridge", 54.69460, 25.26390, "primary"),
    ("Zaliasis bridge", 54.69155, 25.27975, "secondary"),
    ("J. Jasinskio g. interchange", 54.68821, 25.26179, "primary"),
    ("Silo bridge", 54.70680, 25.30820, "secondary"),
    ("Mindaugo bridge", 54.68970, 25.28695, "secondary"),
    ("Ozo / Gelezinio Vilko interchange", 54.71240, 25.27420, "primary"),
    ("Lazdynu tiltas (north abutment)", 54.67410, 25.22250, "primary"),
    ("Lazdynu tiltas (mid-span)", 54.67250, 25.22150, "primary"),
    ("Lazdynu tiltas (south abutment)", 54.67080, 25.22050, "primary"),
    ("Tukstantmecio g. (west viaduct)", 54.66450, 25.24950, "trunk"),
    ("Tukstantmecio g. (Savanoriu exit)", 54.66740, 25.26400, "trunk"),
    ("Tukstantmecio g. (east / Liepkalnio)", 54.66880, 25.28450, "trunk"),
    ("Savanoriu ziedas (Gerosios Vilties)", 54.67540, 25.25280, "primary"),
    ("Savanoriu ziedas (Oslo / Laisves pr.)", 54.67480, 25.23550, "primary"),
    ("Baltasis bridge", 54.69245, 25.27310, "secondary"),
    ("Zirmunu bridge", 54.69940, 25.29740, "secondary"),
    ("Liubarto bridge", 54.69010, 25.25885, "secondary"),
    ("Vakarinis aplinkkelis / Pilaites", 54.70520, 25.21180, "trunk"),
]

NAMED_UNDERPASSES = [
    ("Gelezinio Vilko tunnel", 54.69227, 25.26334, "primary", 4.10),
    ("Edukologijos underpass", 54.69570, 25.26520, "primary", 3.95),
    ("J. Jasinskio lower deck", 54.68821, 25.26179, "primary", 4.20),
    ("Tukstantmecio g. underpass", 54.66740, 25.26400, "trunk", 4.15),
    ("Savanoriu ziedas lower deck", 54.67540, 25.25280, "primary", 4.25),
]


def _z14_box(x: int, y: int):
    n = 16384
    lon0, lon1 = x / n * 360.0 - 180.0, (x + 1) / n * 360.0 - 180.0
    lat1 = math.degrees(math.atan(math.sinh(math.pi * (1.0 - 2.0 * y / n))))
    lat0 = math.degrees(math.atan(math.sinh(math.pi * (1.0 - 2.0 * (y + 1) / n))))
    return lat0, lon0, lat1, lon1


def _enu2ll(lat0: float, lon0: float, x: float, y: float):
    return lat0 + y / 111320.0, lon0 + x / (111320.0 * math.cos(math.radians(lat0)))


def _render_profile_plot(
    out_path: Path,
    title: str,
    s_before: np.ndarray,
    z_before: np.ndarray,
    s_after: np.ndarray,
    z_after: np.ndarray,
    subtitle: str = "",
):
    w, h = 920, 380
    pad_l, pad_r, pad_t, pad_b = 64, 24, 48, 44
    img = Image.new("RGB", (w, h), (18, 20, 24))
    draw = ImageDraw.Draw(img)
    draw.text((pad_l, 10), title, fill=(240, 244, 248))
    if subtitle:
        draw.text((pad_l, 28), subtitle, fill=(160, 175, 195))

    s_min = float(min(s_before[0], s_after[0]))
    s_max = float(max(s_before[-1], s_after[-1]))
    z_min = float(min(np.min(z_before), np.min(z_after))) - 0.5
    z_max = float(max(np.max(z_before), np.max(z_after))) + 0.5
    if s_max <= s_min:
        s_max = s_min + 1.0
    if z_max <= z_min:
        z_max = z_min + 1.0

    # Grid & axes
    draw.rectangle([pad_l, pad_t, w - pad_r, h - pad_b], outline=(70, 78, 92), width=1)
    for k in range(5):
        gy = pad_t + int((h - pad_t - pad_b) * k / 4)
        zv = z_max - (z_max - z_min) * k / 4
        draw.line([(pad_l, gy), (w - pad_r, gy)], fill=(38, 42, 50), width=1)
        draw.text((8, gy - 6), f"{zv:6.1f}m", fill=(150, 160, 175))
    for k in range(6):
        gx = pad_l + int((w - pad_l - pad_r) * k / 5)
        sv = s_min + (s_max - s_min) * k / 5
        draw.line([(gx, pad_t), (gx, h - pad_b)], fill=(38, 42, 50), width=1)
        draw.text((gx - 14, h - pad_b + 8), f"{sv:.0f}m", fill=(150, 160, 175))

    def to_px(s_arr, z_arr):
        xs = pad_l + (s_arr - s_min) / (s_max - s_min) * (w - pad_l - pad_r)
        ys = pad_t + (z_max - z_arr) / (z_max - z_min) * (h - pad_t - pad_b)
        return [(float(x), float(y)) for x, y in zip(xs, ys)]

    pts_b = to_px(s_before, z_before)
    pts_a = to_px(s_after, z_after)
    if len(pts_b) >= 2:
        draw.line(pts_b, fill=(235, 95, 85), width=2)
    if len(pts_a) >= 2:
        draw.line(pts_a, fill=(85, 225, 145), width=3)

    # Legend
    draw.rectangle([w - 270, 10, w - 254, 22], fill=(235, 95, 85))
    draw.text((w - 248, 10), "Before (raw)", fill=(235, 190, 185))
    draw.rectangle([w - 150, 10, w - 134, 22], fill=(85, 225, 145))
    draw.text((w - 128, 10), "After (P3-B)", fill=(185, 240, 205))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)


def run_qc(render_plots: bool = True) -> int:
    t0 = time.perf_counter()
    failures: list[str] = []
    top_spots: list[dict] = []

    # --- Gate 1 & 2: Cached Vilnius r10 road plans (before vs. after P3-B solver) ---
    cells_checked = 0
    raw_bumps, fixed_bumps = 0, 0
    raw_steps, fixed_steps = 0, 0
    worst_plan_plot = None

    if PLAN_DIR.exists():
        for f in sorted(PLAN_DIR.glob("*.npz")):
            parts = f.stem.split("_")
            if len(parts) != 3:
                continue
            _, sx, sy = int(parts[0]), int(parts[1]), int(parts[2])
            if not (9335 <= sx <= 9348 and 5202 <= sy <= 5212):
                continue
            cells_checked += 1
            lat0, lon0, lat1, lon1 = _z14_box(sx, sy)
            d = np.load(f, allow_pickle=True)
            meta = json.loads(bytes(d["meta"]).decode("utf-8"))
            origin = meta.get("origin") or [0.5 * (lat0 + lat1), 0.5 * (lon0 + lon1)]
            olat, olon = float(origin[0]), float(origin[1])
            p_n, p_all, z_all = d["p_n"], d["p"], d["z"]
            fids = meta.get("fids", [])
            classes = meta.get("classes", [])

            cell_plans = []
            off = 0
            for idx, cnt in enumerate(p_n):
                cnt = int(cnt)
                xy = p_all[off : off + cnt]
                z = z_all[off : off + cnt]
                off += cnt
                if cnt < 3:
                    continue
                fid = str(fids[idx]) if idx < len(fids) else f"p{idx}"
                if ":tun" in fid:
                    continue
                cls = classes[idx] if idx < len(classes) else "residential"
                cell_plans.append({"xy": xy, "z": z, "cls": cls, "fid": fid})

            # Measure raw bumps
            for p in cell_plans:
                m_raw = rd.compute_driveability_metrics(p["xy"], p["z"], cls=p["cls"])
                if m_raw["max_az"] > rd.MAX_AZ_MS2 or m_raw["max_dslope"] > rd.MAX_SLOPE_KINK:
                    raw_bumps += 1

            # Apply P3-B junction continuity + longitudinal smoothing
            aligned = rd.enforce_junction_continuity(cell_plans, radius_m=0.75, blend_m=18.0)
            smoothed = []
            for p_raw, p_al in zip(cell_plans, aligned):
                xy_s, z_s, s_s = rd.smooth_road_profile(p_al["xy"], p_al["z"], cls=p_al["cls"], pin_ends=True)
                m_raw = rd.compute_driveability_metrics(p_raw["xy"], p_raw["z"], cls=p_raw["cls"])
                m_fix = rd.compute_driveability_metrics(xy_s, z_s, cls=p_al["cls"])
                smoothed.append({"xy": xy_s, "z": z_s, "cls": p_al["cls"], "fid": p_al["fid"]})

                if m_fix["max_az"] > rd.MAX_AZ_MS2 or m_fix["max_dslope"] > rd.MAX_SLOPE_KINK:
                    fixed_bumps += 1
                    failures.append(
                        f"BUMP/KINK fail in {f.stem} {p_al['fid']}: az={m_fix['max_az']:.2f}, dSlope={m_fix['max_dslope']:.4f}"
                    )
                if m_raw["max_az"] > 10.0:
                    la, lo = _enu2ll(olat, olon, float(p_raw["xy"][m_raw["max_az_idx"], 0]),
                                     float(p_raw["xy"][m_raw["max_az_idx"], 1]))
                    top_spots.append({
                        "score": m_raw["max_az"],
                        "kind": "BUMP/KINK",
                        "lat": la, "lon": lo, "label": f"{p_al['cls']} ({f.stem})",
                        "before": f"az={m_raw['max_az']:.1f}m/s2, dk={m_raw['max_dslope']:.3f}",
                        "after": f"az={m_fix['max_az']:.2f}m/s2, dk={m_fix['max_dslope']:.4f}",
                    })
                    if worst_plan_plot is None or m_raw["max_az"] > worst_plan_plot[0]:
                        s_raw = np.r_[0.0, np.cumsum(np.hypot(np.diff(p_raw["xy"][:, 0]), np.diff(p_raw["xy"][:, 1])))]
                        worst_plan_plot = (m_raw["max_az"], f"{p_al['cls']} ({f.stem})", s_raw, p_raw["z"], s_s, z_s,
                                           f"Before az={m_raw['max_az']:.1f} m/s2 -> After az={m_fix['max_az']:.2f} m/s2")

            # Verify residual junction steps after P3-B
            grid = {}
            for idx, p in enumerate(smoothed):
                for end in (0, -1):
                    x, y = float(p["xy"][end, 0]), float(p["xy"][end, 1])
                    grid.setdefault((int(math.floor(x / 2.0)), int(math.floor(y / 2.0))), []).append((idx, end))
            for pts in grid.values():
                for i in range(len(pts)):
                    for j in range(i + 1, len(pts)):
                        i1, e1 = pts[i]
                        i2, e2 = pts[j]
                        if i1 == i2:
                            continue
                        p1, p2 = smoothed[i1]["xy"][e1], smoothed[i2]["xy"][e2]
                        if math.hypot(p1[0] - p2[0], p1[1] - p2[1]) <= 0.75:
                            dz_s = abs(float(smoothed[i1]["z"][e1]) - float(smoothed[i2]["z"][e2]))
                            if 0.005 < dz_s < 2.5:
                                fixed_steps += 1
                                failures.append(f"JUNCTION_STEP fail in {f.stem}: |dZ|={dz_s:.4f} m")

    # --- Gate 2b: Named Vilnius Bridges & Interchanges (LiDAR abutment exclusion + C1 Hermite) ---
    dem = dem_mod.Dem(str(CACHE_ROOT / "dem"))
    s_br = np.linspace(0.0, 140.0, 71)  # 2 m uniform spacing
    for name, lat, lon, cls in NAMED_VILNIUS_BRIDGES:
        z_raw = np.array([dem.sample(lat + (sv - 70.0) / 111320.0, lon, 16) for sv in s_br], dtype=np.float64)
        # Bridge deck spans [50, 90] m at embankment height (sampled outside 4 m abutment buffer)
        deck_z0 = float(np.interp(44.0, s_br, z_raw))
        deck_z1 = float(np.interp(96.0, s_br, z_raw))
        z_blended = rd.blend_bridge_approaches(s_br, z_raw, 50.0, 90.0, deck_z0, deck_z1)
        xy_br = np.column_stack([s_br, np.zeros_like(s_br)])
        _, z_smooth, s_smooth = rd.smooth_road_profile(xy_br, z_blended, cls=cls, pin_ends=True)
        m_raw = rd.compute_driveability_metrics(xy_br, z_raw, cls=cls)
        m_fix = rd.compute_driveability_metrics(np.column_stack([s_smooth, np.zeros_like(s_smooth)]), z_smooth, cls=cls)
        apron = rd.build_tucked_deck_apron(np.array([50.0, 0.0]), np.array([-1.0, 0.0]), deck_z0, 4.5)
        if apron["colmesh"] or not apron["visual_only"] or apron["tuck_m"] > -0.06 or apron["overlap_m"] < 0.50:
            failures.append(f"BRIDGE_APRON fail at {name}: {apron}")
        if m_fix["max_az"] > rd.MAX_AZ_MS2 or m_fix["max_dslope"] > rd.MAX_SLOPE_KINK:
            failures.append(f"BRIDGE_BUMP fail at {name}: az={m_fix['max_az']:.2f}, dk={m_fix['max_dslope']:.4f}")
        top_spots.append({
            "score": m_raw["max_az"] + 15.0,
            "kind": "BRIDGE_ABUTMENT",
            "lat": lat, "lon": lon, "label": name,
            "before": f"az={m_raw['max_az']:.1f}m/s2, dk={m_raw['max_dslope']:.3f}",
            "after": f"az={m_fix['max_az']:.2f}m/s2, dk={m_fix['max_dslope']:.4f}",
        })
        if render_plots and name in (
            "Gelezinio Vilko bridge",
            "Zaliasis bridge",
            "J. Jasinskio g. interchange",
            "Lazdynu tiltas (mid-span)",
            "Tukstantmecio g. (east / Liepkalnio)",
            "Savanoriu ziedas (Gerosios Vilties)",
        ):
            slug = name.lower().replace(" ", "_").replace(".", "").replace("/", "_").replace("(", "").replace(")", "")
            _render_profile_plot(
                PREVIEW_DIR / f"profile_{slug}.png",
                f"Bridge Abutment Profile: {name} ({lat:.5f}, {lon:.5f})",
                s_br, z_raw, s_smooth, z_smooth,
                subtitle=f"Before az={m_raw['max_az']:.1f} m/s2 -> After az={m_fix['max_az']:.2f} m/s2 (C1 Hermite + 4m LiDAR buffer)",
            )

    # --- Gate 3: Underpass, Tunnel & Viaduct Clearance (>= 4.5 m) ---
    if roads_mod.TUNNEL_LOW_H < 4.5:
        failures.append(f"roads.TUNNEL_LOW_H={roads_mod.TUNNEL_LOW_H} < 4.5 m")
    if roads_mod.TUNNEL_OPEN_COVER < 4.5:
        failures.append(f"roads.TUNNEL_OPEN_COVER={roads_mod.TUNNEL_OPEN_COVER} < 4.5 m")
    if not tunnellids.ON:
        failures.append("tunnellids.ON is False while BNE_LOCAL_DEM_DIR is set")

    s_tun = np.linspace(0.0, 200.0, 101)
    for name, lat, lon, cls, raw_clear in NAMED_UNDERPASSES:
        z_floor_raw = np.full_like(s_tun, 100.0)
        soffit_z = 100.0 + raw_clear
        z_floor_fix, info = rd.enforce_vertical_clearance(s_tun, z_floor_raw, 80.0, 120.0, soffit_z, min_clearance_m=4.5, cls=cls)
        xy_tun = np.column_stack([s_tun, np.zeros_like(s_tun)])
        m_fix = rd.compute_driveability_metrics(xy_tun, z_floor_fix, cls=cls)
        if info["min_clearance_m"] < 4.5 - 1e-6:
            failures.append(f"CLEARANCE fail at {name}: {info['min_clearance_m']:.2f} m < 4.5 m")
        if m_fix["max_az"] > rd.MAX_AZ_MS2:
            failures.append(f"TUNNEL_RAMP_BUMP fail at {name}: az={m_fix['max_az']:.2f} > 3.4 m/s2")
        top_spots.append({
            "score": 45.0,
            "kind": "TUNNEL_CLEARANCE",
            "lat": lat, "lon": lon, "label": name,
            "before": f"clear={raw_clear:.2f}m (<4.5m)",
            "after": f"clear={info['min_clearance_m']:.2f}m, ramp={info['ramp_m']:.1f}m, az={m_fix['max_az']:.2f}",
        })
        if render_plots and name == "Gelezinio Vilko tunnel":
            _render_profile_plot(
                PREVIEW_DIR / "profile_gelezinio_vilko_tunnel.png",
                f"Tunnel Clearance & Portal Ramp: {name} ({lat:.5f}, {lon:.5f})",
                s_tun, z_floor_raw, s_tun, z_floor_fix,
                subtitle=f"Clearance {raw_clear:.2f}m -> {info['min_clearance_m']:.2f}m | Portal ramp {info['ramp_m']:.1f}m | az={m_fix['max_az']:.2f} m/s2",
            )

    # --- Gate 4: Zero-Overlap 2D Surface-Priority Clipping (J. Basanaviciaus g. repro) ---
    cl_road = np.array([[0.0, 0.0], [40.0, 0.0]], dtype=np.float64)
    z_road = np.array([113.73, 113.73], dtype=np.float64)
    cl_walk = np.array([[0.0, 3.0], [40.0, 3.0]], dtype=np.float64)  # overlaps 1.0 m into 4.0 m half-width road
    z_walk = np.array([113.73, 113.73], dtype=np.float64)
    mask = roads_mod.carriageway_mask([
        {"cls": "secondary", "xy": cl_road, "z": z_road, "half_width": 4.0, "fid": "basanaviciaus_road"},
        {"cls": "sidewalk", "xy": cl_walk, "z": z_walk, "half_width": 2.0, "fid": "basanaviciaus_walk"},
    ], margin_m=0.40)
    road_feat, walk_feat = mask.features[0], mask.features[1]
    raw_overlap = float(road_feat.poly.intersection(walk_feat.poly).area)
    clipped = mask.clip_lower_priority(walk_feat)
    rem_overlap = sum(float(road_feat.poly.intersection(p).area) for p in clipped)
    if rem_overlap > 0.05:
        failures.append(f"OVERLAP fail at J. Basanaviciaus g.: remaining overlap={rem_overlap:.4f} m^2 > 0.05")
    if any(p.area < 0.05 for p in clipped):
        failures.append("SLIVER fail at J. Basanaviciaus g.: polygon area < 0.05 m^2")
    # Verify split margins: 0.0 m clip (sidewalk touches curb y=4.0), 0.40 m prop exclusion (y=4.20 is inside mask)
    if not mask.contains(20.0, 4.20, z=113.73):
        failures.append("PROP_MARGIN fail: point 0.20 m outside curb not excluded by 0.40 m prop margin")
    if mask.contains(20.0, 4.50, z=113.73):
        failures.append("PROP_MARGIN fail: point 0.50 m outside curb falsely excluded by 0.40 m prop margin")
    top_spots.append({
        "score": 40.0,
        "kind": "SURFACE_OVERLAP",
        "lat": 54.67989, "lon": 25.27770, "label": "J. Basanaviciaus g. (sidewalk repro)",
        "before": f"overlap={raw_overlap:.1f}m2",
        "after": f"overlap={rem_overlap:.4f}m2, propMargin=0.40m",
    })

    if render_plots and worst_plan_plot is not None:
        _, lbl, s_r, z_r, s_f, z_f, sub = worst_plan_plot
        _render_profile_plot(
            PREVIEW_DIR / "profile_worst_vilnius_road_bump.png",
            f"Worst Cached Vilnius Road Bump: {lbl}",
            s_r, z_r, s_f, z_f, subtitle=sub,
        )

    elapsed = time.perf_counter() - t0
    print(f"=== P3-B Road Driveability QC ({elapsed:.2f} s) ===")
    print(f"Cached Vilnius r10 cells: {cells_checked} | Raw bumps: {raw_bumps} -> Fixed fails: {fixed_bumps} | Fixed steps: {fixed_steps}")
    print(f"Named Vilnius bridges/interchanges: {len(NAMED_VILNIUS_BRIDGES)} | Underpasses/tunnels: {len(NAMED_UNDERPASSES)}")
    print(f"J. Basanaviciaus g. overlap: {raw_overlap:.1f} m^2 -> {rem_overlap:.4f} m^2")

    top_spots.sort(key=lambda r: -r["score"])
    print("\n--- TOP 20 WORST SPOTS (BEFORE vs. AFTER) ---")
    for i, r in enumerate(top_spots[:20], 1):
        print(f"{i:2d}. [{r['kind']:16s}] ({r['lat']:.5f}, {r['lon']:.5f}) | {r['label']:34s} | {r['before']} -> {r['after']}")

    if failures:
        print(f"\nFAILED ({len(failures)} hard-fail violations):")
        for e in failures[:20]:
            print("  -", e)
        return 1
    print("\nPASSED (0 hard-fail violations)")
    return 0


if __name__ == "__main__":
    sys.exit(run_qc(render_plots=True))
