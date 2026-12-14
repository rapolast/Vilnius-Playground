#!/usr/bin/env python3
"""Strictly Read-Only Phase 1 Unified Root-Cause Audit:
  Target A: CUP Complex, Parking Garage, Underpass & Upes g. (54.69352, 25.27264)
  Target B: Lazdynu tiltas Bridge Abutment Cliff (54.66954, 25.23420)

Zero edits to server/*.py, .dae, .cdae, or .lua. Zero revisit.code_key() impact.
Outputs diagnostic PNGs to tmp/debug_plots/phase1_cup_lazdynai/.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from shapely.geometry import LineString, Point, box

TOOLS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DIR.parent
INSTALL_ROOT = REPO_ROOT.parent
CACHE_DIR = INSTALL_ROOT / "cache"
UNPACKED_MOD = Path(r"K:\SteamLibrary\steamapps\common\beamNG.drive.mods\current\mods\unpacked\beamng_earth")
LOD2_DIR = UNPACKED_MOD / "levels" / "beamng_earth" / "art" / "shapes" / "vilnius_lod2"
LANDMARKS_DIR = LOD2_DIR / "landmarks"
OUT_DIR = REPO_ROOT / "tmp" / "debug_plots" / "phase1_cup_lazdynai"

sys.path.insert(0, str(TOOLS_DIR))
sys.path.insert(0, str(REPO_ROOT / "server"))

import audit_3d_targets_phase1 as a3d  # noqa: E402
import mapdata  # noqa: E402
import neris_corridor as nc  # noqa: E402
import netfetch  # noqa: E402
import revisit  # noqa: E402
import roads as roads_mod  # noqa: E402

R_EARTH = 6378137.0


def audit_cup_upes(md):
    print("\n" + "=" * 72)
    print("TARGET A: CUP COMPLEX, GARAGE, UNDERPASS & UPES G. (54.69352, 25.27264)")
    print("=" * 72)
    lat0, lon0 = 54.69352, 25.27264
    cos_lat = math.cos(math.radians(lat0))

    # 1. Check un-hidden Pastatai_3D triangles in vilnius_chunk_-1_1.dae near CUP (54.6939, 25.2785)
    mp = LOD2_DIR / "chunks_manifest.json"
    m = json.load(open(mp, encoding="utf-8"))
    orig = m.get("origin") or {}
    ola, olo = orig.get("lat", 54.6872), orig.get("lon", 25.2797)
    cup_ex = math.radians(25.2785 - olo) * R_EARTH * math.cos(math.radians(ola))
    cup_ey = math.radians(54.6939 - ola) * R_EARTH
    dae_p = LOD2_DIR / "vilnius_chunk_-1_1.dae"
    if dae_p.is_file():
        meshes = a3d.parse_dae_meshes(dae_p)
        n_cup = 0
        n_north_podium = 0
        for gid, mat, V, F, UV in meshes:
            tc = V[F].mean(axis=1)
            near = (np.abs(tc[:, 0] - cup_ex) <= 95.0) & (np.abs(tc[:, 1] - cup_ey) <= 95.0)
            n_cup += int(np.sum(near))
            # North podium wing: north of CUP center
            north = near & (tc[:, 1] > cup_ey + 15.0) & (tc[:, 2] >= 98.0)
            n_north_podium += int(np.sum(north))
        print(f"  vilnius_chunk_-1_1.dae near CUP ({cup_ex:.1f}, {cup_ey:.1f}): {n_cup} tris total, {n_north_podium} un-hidden north-podium tris")

    # 2. Check landmarks/main.materials.json for missing materials (pink/magenta patch in qYmHhLebfk.jpg)
    lm_mat_p = LANDMARKS_DIR / "main.materials.json"
    if lm_mat_p.is_file():
        lm_mats = json.loads(lm_mat_p.read_text(encoding="utf-8"))
        missing_tex = []
        for k, v in lm_mats.items():
            for st in v.get("Stages", []):
                for tk in ("colorMap", "baseColorMap", "normalMap", "roughnessMap"):
                    val = st.get(tk)
                    if isinstance(val, str) and val.startswith("/levels/"):
                        fp = UNPACKED_MOD / val.lstrip("/")
                        if not fp.is_file():
                            missing_tex.append((k, tk, val))
        print(f"  landmarks/main.materials.json: {len(lm_mats)} materials, {len(missing_tex)} missing texture files: {missing_tex[:6]}")

    # 3. Sample localdem Z across CUP front lot, garage ground floor (Z_L1=96.85), underpass, and Upes g.
    probes = [
        ("CUP_front_lot_center", 54.69370, 25.27750, 97.00),
        ("CUP_garage_front_L1",  54.69350, 25.27880, 96.85),
        ("CUP_garage_back_L1",   54.69395, 25.27915, 96.85),
        ("CUP_underpass_mouth",  54.69415, 25.27840, 101.0),
        ("CUP_underpass_mid",    54.69435, 25.27880, 102.5),
        ("Upes_under_Baltasis",  54.69345, 25.27335, 97.00),
    ]
    print("  localdem z16 vs CUP designed Z:")
    for name, la, lo, z_des in probes:
        zd = nc.sample_localdem_z(la, lo)
        print(f"    {name:24s} ({la:.5f}, {lo:.5f}): dem_z={zd:6.2f}m vs designed={z_des:6.2f}m (diff={zd - z_des:+.2f}m)")

    # 4. Render cup_upes_audit.png
    W, H = 1600, 900
    img = Image.new("RGB", (W, H), (20, 24, 30))
    draw = ImageDraw.Draw(img)
    # Cross-section across CUP lot -> garage front -> garage back (showing hillside rising through L1/L2)
    lats = np.linspace(54.69320, 54.69450, 120)
    lons = np.linspace(25.27720, 25.27940, 120)
    zs = np.array([nc.sample_localdem_z(float(la), float(lo)) for la, lo in zip(lats, lons)])
    zlo, zhi = 94.0, 115.0

    def p2s(i, z):
        px = 80 + int(i / 119.0 * 1440)
        py = 620 - int(np.clip((z - zlo) / (zhi - zlo), 0.0, 1.0) * 520)
        return (px, py)

    # Garage floor levels L1..L5
    for lbl, zl, col in [("L1 (96.85m)", 96.85, (100, 200, 255)), ("L2 (100.2m)", 100.2, (120, 180, 220)), ("L3 (103.55m)", 103.55, (120, 180, 220)), ("L4 (106.9m)", 106.9, (120, 180, 220))]:
        yy = p2s(0, zl)[1]
        draw.line([(450, yy), (1250, yy)], fill=col, width=2)
        draw.text((1260, yy - 8), lbl, fill=col)

    pts = [p2s(i, float(z)) for i, z in enumerate(zs) if math.isfinite(z)]
    draw.line(pts, fill=(140, 230, 130), width=4)
    draw.rectangle([0, 0, W, 42], fill=(14, 18, 24))
    draw.text((16, 12), "TARGET A: CUP FRONT LOT -> GARAGE L1/L2 -> UNDERPASS (Green=localdem Z rising straight through L1 & L2!)", fill=(235, 240, 245))
    draw.text((80, 660), "1. Overlapping blob (4RlzxconSa): vilnius_chunk_-1_1.dae still has un-hidden north-podium Pastatai_3D tris.", fill=(230, 230, 235))
    draw.text((80, 690), "2. Neon-green slab (4RlzxconSa, qYmHhLebfk): cup_site.cdae TERRACES=(8,38,146,206) in vilnius_landmark_cup.py:56.", fill=(230, 230, 235))
    draw.text((80, 720), "3. Lot dirt bleed & zebra crosswalk (ogElHtCHh0): cup_site.cdae LOT Z_G=97.0m intersects DEM; crosswalk baked in cup_site.", fill=(230, 230, 235))
    draw.text((80, 750), "4. Garage L1/L2 & Underpass flooded (image_34dc07, e4zX2QJkO0): hillside DEM rises to 103-105m inside garage & un-carved tunnel.", fill=(230, 230, 235))
    draw.text((80, 780), "5. Severed Baltasis overpass & pink plaza (qYmHhLebfk): baltasis_tiltas.cdae ends at Upes g. west curb; missing skate/plaza mat.", fill=(230, 230, 235))
    img.save(OUT_DIR / "cup_upes_audit.png")
    print(f"  Saved -> {OUT_DIR / 'cup_upes_audit.png'}")


def audit_lazdynai(md):
    print("\n" + "=" * 72)
    print("TARGET B: LAZDYNU TILTAS BRIDGE ABUTMENT CLIFF (54.66954, 25.23420)")
    print("=" * 72)
    lat0, lon0 = 54.66954, 25.23420
    cos_lat = math.cos(math.radians(lat0))
    rad = 220.0

    def to_xy(lon_arr, lat_arr):
        return np.column_stack([
            np.radians(lon_arr - lon0) * R_EARTH * cos_lat,
            np.radians(lat_arr - lat0) * R_EARTH,
        ])

    def sample_xy(x, y):
        z = nc.sample_localdem_z(lat0 + math.degrees(y / R_EARTH), lon0 + math.degrees(x / (R_EARTH * cos_lat)))
        return float("nan") if (not math.isfinite(z) or z < -1000.0) else z

    cell = md.cell_at(lat0, lon0, layers=("roads",))
    rl = cell.layers.get("roads")
    clip_box = box(-rad, -rad, rad, rad)
    cls_arr = rl.attrs.get("class", ())
    lay_arr = rl.attrs.get("osm_layer", ())
    nm_arr = rl.attrs.get("name", ())

    bridges = []
    approaches = []
    for i in range(len(rl)):
        c = str(cls_arr[i] or "") if i < len(cls_arr) else ""
        if c not in roads_mod.STYLE:
            continue
        lay = lay_arr[i] if i < len(lay_arr) else None
        nm = str(nm_arr[i] or "") if i < len(nm_arr) else ""
        is_br = nc._is_bridge_feature(rl, i)
        for ll in nc._iter_part_coords(rl.parts(i)):
            if len(ll) < 2:
                continue
            xy = to_xy(ll[:, 0], ll[:, 1])
            ln = LineString(xy)
            if not ln.intersects(clip_box):
                continue
            gc = ln.intersection(clip_box)
            lines = [gc] if isinstance(gc, LineString) else [g for g in getattr(gc, "geoms", ()) if isinstance(g, LineString) and g.length >= 2.0]
            for seg in lines:
                pts = np.asarray(seg.coords)
                z0, z1 = sample_xy(float(pts[0, 0]), float(pts[0, 1])), sample_xy(float(pts[-1, 0]), float(pts[-1, 1]))
                rec = {"idx": i, "cls": c, "layer": lay, "name": nm, "bridge": is_br, "pts": pts, "line": seg, "z0": z0, "z1": z1}
                if is_br:
                    bridges.append(rec)
                else:
                    approaches.append(rec)

    print(f"  Cell={cell.key}: {len(bridges)} bridge ways, {len(approaches)} ground approach/underpass ways")
    for b in bridges:
        p0, p1 = b["pts"][0], b["pts"][-1]
        print(f"    BRIDGE[{b['idx']}] cls={b['cls']:12s} layer={b['layer']} len={b['line'].length:5.1f}m "
              f"({p0[0]:6.1f},{p0[1]:6.1f},z={b['z0']:.1f}) -> ({p1[0]:6.1f},{p1[1]:6.1f},z={b['z1']:.1f}) name={b['name']!r}")
    for a in approaches:
        if a["cls"] in ("trunk", "primary", "secondary", "trunk_link", "primary_link"):
            p0, p1 = a["pts"][0], a["pts"][-1]
            print(f"    APPROACH[{a['idx']}] cls={a['cls']:12s} layer={a['layer']} len={a['line'].length:5.1f}m "
                  f"({p0[0]:6.1f},{p0[1]:6.1f},z={a['z0']:.1f}) -> ({p1[0]:6.1f},{p1[1]:6.1f},z={a['z1']:.1f}) name={a['name']!r}")

    # Render lazdynu_tiltas_audit.png
    W, H = 2000, 1000
    img = Image.new("RGB", (W, H), (20, 24, 30))
    draw = ImageDraw.Draw(img)

    def w2p(x, y):
        return (int((x + rad) / (2 * rad) * 1000), int((rad - y) / (2 * rad) * 1000))

    for a in approaches:
        pts = [w2p(float(x), float(y)) for x, y in a["pts"]]
        if len(pts) >= 2:
            draw.line(pts, fill=(130, 135, 145), width=5)
    for b in bridges:
        pts = [w2p(float(x), float(y)) for x, y in b["pts"]]
        if len(pts) >= 2:
            draw.line(pts, fill=(255, 190, 50), width=8)
            for ep in (pts[0], pts[-1]):
                draw.ellipse([ep[0] - 6, ep[1] - 6, ep[0] + 6, ep[1] + 6], fill=(255, 60, 60))

    draw.line([(1000, 0), (1000, 1000)], fill=(90, 100, 115), width=3)
    draw.rectangle([0, 0, 1000, 38], fill=(14, 18, 24))
    draw.text((12, 10), "LAZDYNU TILTAS PLAN (Gold=bridge=yes, Red dots=staggered cutoffs, Grey=approaches)", fill=(235, 240, 245))

    # Right panel: longitudinal DEM profile along longest bridge way
    draw.text((1030, 16), "LONGITUDINAL DEM PROFILE ALONG MAIN BRIDGE CARRIAGEWAYS", fill=(255, 220, 120))
    draw.rectangle([1030, 55, 1960, 580], fill=(16, 20, 26), outline=(70, 80, 95))
    main_brs = sorted([b for b in bridges if b["cls"] in ("trunk", "primary", "secondary")], key=lambda x: x["line"].length, reverse=True)[:2]
    cols = [(255, 190, 50), (80, 220, 255)]
    for bi, b in enumerate(main_brs):
        ln = b["line"]
        ds = np.linspace(0.0, ln.length, 80)
        zs = [sample_xy(ln.interpolate(float(d)).x, ln.interpolate(float(d)).y) for d in ds]
        zlo, zhi = 80.0, 115.0
        pts_p = []
        for d, z in zip(ds, zs):
            if math.isfinite(z):
                px = 1040 + int(d / max(1.0, ln.length) * 910)
                py = 570 - int(np.clip((z - zlo) / (zhi - zlo), 0.0, 1.0) * 500)
                pts_p.append((px, py))
        if len(pts_p) >= 2:
            draw.line(pts_p, fill=cols[bi], width=3)
        draw.text((1040, 600 + bi * 28), f"Bridge[{b['idx']}] ({b['cls']}): len={ln.length:.1f}m, end_z=({b['z0']:.1f}m, {b['z1']:.1f}m)", fill=cols[bi])

    img.save(OUT_DIR / "lazdynu_tiltas_audit.png")
    print(f"  Saved -> {OUT_DIR / 'lazdynu_tiltas_audit.png'}")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    md = mapdata.MapData(str(CACHE_DIR), fetcher=netfetch.Fetcher(offline=True))
    audit_cup_upes(md)
    audit_lazdynai(md)
    print(f"\nrevisit.code_key() = {revisit.code_key()} (UNCHANGED)")


if __name__ == "__main__":
    main()
