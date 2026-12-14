#!/usr/bin/env python3
"""Strictly Read-Only Phase 1 Audit for Geležinio Vilko g. Tunnel (54.68922, 25.26261).
Zero edits to server/*.py, .dae, .cdae, or .lua. Zero revisit.code_key() impact.
Outputs diagnostic PNGs to tmp/debug_plots/gv_tunnel_audit/.
"""
from __future__ import annotations

import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from shapely.geometry import LineString, Point, Polygon, box

TOOLS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DIR.parent
INSTALL_ROOT = REPO_ROOT.parent
CACHE_DIR = INSTALL_ROOT / "cache"
UNPACKED_MOD = Path(r"K:\SteamLibrary\steamapps\common\beamNG.drive.mods\current\mods\unpacked\beamng_earth")
LOD2_DIR = UNPACKED_MOD / "levels" / "beamng_earth" / "art" / "shapes" / "vilnius_lod2"
OUT_DIR = REPO_ROOT / "tmp" / "debug_plots" / "gv_tunnel_audit"

sys.path.insert(0, str(TOOLS_DIR))
sys.path.insert(0, str(REPO_ROOT / "server"))

import audit_3d_targets_phase1 as a3d  # noqa: E402
import mapdata  # noqa: E402
import neris_corridor as nc  # noqa: E402
import netfetch  # noqa: E402
import revisit  # noqa: E402
import roads as roads_mod  # noqa: E402

LAT0, LON0 = 54.68922, 25.26261
RADIUS_M = 240.0
R_EARTH = 6378137.0
COS_LAT = math.cos(math.radians(LAT0))


def to_xy(lon_arr, lat_arr):
    x = np.radians(lon_arr - LON0) * R_EARTH * COS_LAT
    y = np.radians(lat_arr - LAT0) * R_EARTH
    return np.column_stack([x, y])


def xy_to_latlon(x: float, y: float):
    return LAT0 + math.degrees(y / R_EARTH), LON0 + math.degrees(x / (R_EARTH * COS_LAT))


def sample_xy(x: float, y: float) -> float:
    la, lo = xy_to_latlon(x, y)
    return nc.sample_localdem_z(la, lo)


def _is_tunnel_feature(rl, idx: int) -> bool:
    try:
        ol = rl.attrs.get("osm_layer")
        if ol is not None and idx < len(ol) and ol[idx] is not None and float(ol[idx]) < 0:
            return True
    except (ValueError, TypeError):
        pass
    try:
        fl = rl.rules.get("flags") if rl.rules else None
        if fl is not None and hasattr(fl, "feature"):
            m = (fl.feature == idx)
            if np.any(m):
                for v in fl.value[m]:
                    if "tunnel" in str(v).lower():
                        return True
    except Exception:
        pass
    return False


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    md = mapdata.MapData(str(CACHE_DIR), fetcher=netfetch.Fetcher(offline=True))
    cell = md.cell_at(LAT0, LON0, layers=("roads",))
    rl = cell.layers.get("roads")
    clip_box = box(-RADIUS_M, -RADIUS_M, RADIUS_M, RADIUS_M)

    tunnels = []
    surface_roads = []
    cls_arr = rl.attrs.get("class", ())
    sub_arr = rl.attrs.get("subclass", ())
    lay_arr = rl.attrs.get("osm_layer", ())
    nm_arr = rl.attrs.get("name", ())

    for i in range(len(rl)):
        c = str(cls_arr[i] or "unknown") if i < len(cls_arr) else "unknown"
        sub = str(sub_arr[i] or "") if i < len(sub_arr) else ""
        lay = lay_arr[i] if i < len(lay_arr) else None
        nm = str(nm_arr[i] or "") if i < len(nm_arr) else ""
        is_tun = _is_tunnel_feature(rl, i)
        for ll in nc._iter_part_coords(rl.parts(i)):
            if len(ll) < 2:
                continue
            xy = to_xy(ll[:, 0], ll[:, 1])
            ln = LineString(xy)
            if not ln.intersects(clip_box):
                continue
            gc = ln.intersection(clip_box)
            lines = [gc] if isinstance(gc, LineString) else [
                g for g in getattr(gc, "geoms", ()) if isinstance(g, LineString) and g.length >= 1.0
            ]
            w_m = roads_mod.STYLE.get(c, (6.0, True))[0]
            for seg in lines:
                rec = {"idx": i, "cls": c, "sub": sub, "layer": lay, "name": nm, "w": w_m, "line": seg, "pts": np.asarray(seg.coords)}
                if is_tun:
                    tunnels.append(rec)
                elif c in roads_mod.STYLE:
                    surface_roads.append(rec)

    print(f"=== GV TUNNEL (54.68922, 25.26261, cell={cell.key}) ===")
    print(f"  Tunnel segments: {len(tunnels)} | Surface roads: {len(surface_roads)}")
    for t in tunnels:
        p0, p1 = t["pts"][0], t["pts"][-1]
        in_conc = t["cls"] in getattr(roads_mod, "CONCRETE_WALL_CLASSES", ())
        print(f"    tun[{t['idx']}] cls={t['cls']:14s} sub={t['sub']:10s} layer={t['layer']} w={t['w']:.1f}m "
              f"len={t['line'].length:5.1f}m concrete_box={in_conc} ({p0[0]:.1f},{p0[1]:.1f})->({p1[0]:.1f},{p1[1]:.1f}) name={t['name']!r}")

    # Check lateral gap between parallel tunnel bores
    if len(tunnels) >= 2:
        tun_bufs = [t["line"].buffer(t["w"] * 0.5 + 1.1) for t in tunnels]
        print("  Twin-bore lateral gap check (edge-to-edge with TUNNEL_HOLE_MARGIN=1.1m):")
        for a in range(len(tunnels)):
            for b in range(a + 1, len(tunnels)):
                d_center = tunnels[a]["line"].distance(tunnels[b]["line"])
                d_hole = tun_bufs[a].distance(tun_bufs[b])
                if d_center < 25.0:
                    print(f"    tun[{tunnels[a]['idx']}] <-> tun[{tunnels[b]['idx']}]: center_dist={d_center:.2f}m, hole_gap={d_hole:.2f}m")

    # Find exact vilnius_lod2 chunk covering (-1099.7, 224.9)
    mp = LOD2_DIR / "chunks_manifest.json"
    m = json.load(open(mp, encoding="utf-8"))
    orig = m.get("origin") or {}
    ola, olo = orig.get("lat", 54.6872), orig.get("lon", 25.2797)
    gv_ex = math.radians(LON0 - olo) * R_EARTH * math.cos(math.radians(ola))
    gv_ey = math.radians(LAT0 - ola) * R_EARTH
    dx_off = gv_ex  # local x=0 is LOD2 x=gv_ex
    dy_off = gv_ey  # local y=0 is LOD2 y=gv_ey

    lod2_hits = []
    cand_daes = [p for p in LOD2_DIR.glob("vilnius_chunk*.dae") if any(k in p.name for k in ("-3_0", "-2_0", "-5_0", "-5_1", "-4_0", "-4_1"))]
    print(f"  Scanning {len(cand_daes)} candidate LOD2 DAEs near ({gv_ex:.1f}, {gv_ey:.1f}):")
    lod2_portal_tris = []
    for dp in sorted(cand_daes):
        meshes = a3d.parse_dae_meshes(dp)
        n_near = 0
        for gid, mat, V, F, UV in meshes:
            tc = V[F].mean(axis=1)
            near = (np.abs(tc[:, 0] - gv_ex) <= 90.0) & (np.abs(tc[:, 1] - gv_ey) <= 120.0)
            if np.any(near):
                Fn = F[near]
                n_near += len(Fn)
                # Store in tunnel-local XY + absolute Z
                Vloc = V.copy()
                Vloc[:, 0] -= dx_off
                Vloc[:, 1] -= dy_off
                lod2_portal_tris.append((dp.name, mat, Vloc, Fn))
        if n_near:
            print(f"    HIT {dp.name}: {n_near} tris within 90x120m of GV tunnel")
            lod2_hits.append((dp.name, n_near))

    # Offline 4.5 m clearance sweep along every tunnel bore against raw localdem Z and LOD2 tris
    print("  Offline 4.5 m clearance sweep (baseline):")
    tun_floor_z = 92.5  # typical GV tunnel floor Z (estimated from portal approaches)
    # Estimate actual floor Z from northern & southern open approaches
    if tunnels:
        all_end_zs = []
        for t in tunnels:
            for end_pt in (t["pts"][0], t["pts"][-1]):
                zv = sample_xy(float(end_pt[0]), float(end_pt[1]))
                if math.isfinite(zv):
                    all_end_zs.append(zv)
        if all_end_zs:
            tun_floor_z = float(np.percentile(all_end_zs, 20))
    print(f"    Estimated tunnel floor Z = {tun_floor_z:.2f} m (clearance envelope: {tun_floor_z:.2f}..{tun_floor_z + 4.5:.2f} m)")

    terrain_hits = 0
    lod2_bore_hits = 0
    for t in tunnels:
        ln = t["line"]
        n_s = max(5, int(ln.length / 2.0))
        t_hits = 0
        for d in np.linspace(0.0, ln.length, n_s):
            p = ln.interpolate(float(d))
            tz = sample_xy(p.x, p.y)
            if math.isfinite(tz) and tz > tun_floor_z + 0.5:
                t_hits += 1
        terrain_hits += t_hits
        # Check LOD2 tris intersecting tunnel bbox in [tun_floor_z, tun_floor_z + 4.5]
        tb = ln.buffer(t["w"] * 0.5)
        for fn, mat, Vloc, Fn in lod2_portal_tris:
            tc = Vloc[Fn].mean(axis=1)
            in_z = (tc[:, 2] >= tun_floor_z - 0.5) & (tc[:, 2] <= tun_floor_z + 5.5)
            for k in np.flatnonzero(in_z):
                if tb.contains(Point(float(tc[k, 0]), float(tc[k, 1]))):
                    lod2_bore_hits += 1
    print(f"    Baseline terrain samples above floor+0.5m along tunnel bores: {terrain_hits}")
    print(f"    Baseline LOD2 triangles inside tunnel bore 4.5m clearance envelope: {lod2_bore_hits}")

    # Render Plan View (gv_tunnel_plan.png)
    W, H = 1800, 1800
    img = Image.new("RGB", (W, H), (22, 26, 32))
    draw = ImageDraw.Draw(img)

    def w2p(x, y):
        return (int((x + RADIUS_M) / (2 * RADIUS_M) * W), int((RADIUS_M - y) / (2 * RADIUS_M) * H))

    for sr in surface_roads:
        pts = [w2p(float(x), float(y)) for x, y in sr["pts"]]
        if len(pts) >= 2:
            draw.line(pts, fill=(110, 115, 125), width=max(3, int(sr["w"] / (2 * RADIUS_M) * W)))
    for t in tunnels:
        pts = [w2p(float(x), float(y)) for x, y in t["pts"]]
        if len(pts) >= 2:
            col = (60, 210, 255) if t["cls"] in getattr(roads_mod, "CONCRETE_WALL_CLASSES", ()) else (255, 150, 50)
            draw.line(pts, fill=col, width=max(5, int(t["w"] / (2 * RADIUS_M) * W)))
    for fn, mat, Vloc, Fn in lod2_portal_tris:
        tc = Vloc[Fn].mean(axis=1)
        for k in range(0, len(tc), max(1, len(tc) // 1500)):
            px, py = w2p(float(tc[k, 0]), float(tc[k, 1]))
            draw.rectangle([px - 1, py - 1, px + 1, py + 1], fill=(220, 90, 200))

    draw.rectangle([0, 0, W, 44], fill=(14, 18, 24))
    draw.text((16, 12), f"GV TUNNEL PLAN (54.68922, 25.26261): Cyan=CONCRETE_WALL tunnel | Orange=link/ramp tunnel | Grey=surface/roof roads | Magenta=LOD2", fill=(235, 240, 245))
    img.save(OUT_DIR / "gv_tunnel_plan.png")

    # Render 3 Cross-Sections (North y=+60, Mid y=0, South y=-60)
    CW, CH = 1800, 1200
    cimg = Image.new("RGB", (CW, CH), (20, 24, 30))
    cdraw = ImageDraw.Draw(cimg)
    slices = [("NORTH PORTAL (y = +60 m)", 60.0), ("MID-TUNNEL (y = 0 m)", 0.0), ("SOUTH PORTAL (y = -60 m)", -60.0)]
    xs = np.linspace(-40.0, 40.0, 160)
    for si, (lbl, yy) in enumerate(slices):
        y0, y1 = 50 + si * 380, 390 + si * 380
        cdraw.rectangle([60, y0, CW - 40, y1], fill=(16, 20, 26), outline=(70, 80, 95))
        cdraw.text((74, y0 + 8), lbl, fill=(255, 220, 120))
        zs = np.array([sample_xy(float(xx), yy) for xx in xs])
        zlo, zhi = tun_floor_z - 3.0, max(tun_floor_z + 14.0, float(np.nanmax(zs)) + 2.0)

        def p2s(xx, zz):
            px = 60 + int((xx + 40.0) / 80.0 * (CW - 100))
            py = y1 - int(np.clip((zz - zlo) / max(1.0, zhi - zlo), 0.0, 1.0) * (y1 - y0 - 30))
            return (px, py)

        # Draw 4.5 m clearance box at x in [-12, +12]
        bl = p2s(-12.0, tun_floor_z)
        tr = p2s(12.0, tun_floor_z + 4.5)
        cdraw.rectangle([bl[0], tr[1], tr[0], bl[1]], fill=(30, 65, 80), outline=(80, 220, 255), width=2)
        # Draw raw terrain profile
        pts = [p2s(float(xx), float(zz)) for xx, zz in zip(xs, zs) if math.isfinite(zz)]
        if len(pts) >= 2:
            cdraw.line(pts, fill=(130, 230, 130), width=3)

    cdraw.rectangle([0, 0, CW, 40], fill=(14, 18, 24))
    cdraw.text((16, 12), f"GV TUNNEL CROSS-SECTIONS: Green=localdem Terrain Z | Cyan Box=4.5m Clearance Envelope (floor={tun_floor_z:.1f}m) | LOD2 bore hits={lod2_bore_hits}", fill=(235, 240, 245))
    cimg.save(OUT_DIR / "gv_tunnel_cross_sections.png")
    print(f"  Saved PNGs -> {OUT_DIR}")
    print(f"revisit.code_key() = {revisit.code_key()} (UNCHANGED)")


if __name__ == "__main__":
    main()
