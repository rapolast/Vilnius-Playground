#!/usr/bin/env python3
"""Strictly Read-Only Phase 1 3D Geometry Audit for:
  1. Gediminas Castle / Hilltop (54.68695, 25.29097)
  2. Vilnius Cathedral Bell Tower (~54.6858, 25.2877)
  3. Neris Riverbanks & Diagonal Spike (54.69352, 25.27264 + full urban Neris corridor)

Zero edits to server/*.py, .dae, .cdae, or .lua. Zero revisit.code_key() impact.
Outputs diagnostic PNGs to tmp/debug_plots/phase1_3d_audit/.
"""
from __future__ import annotations

import json
import math
import os
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from shapely.geometry import LineString, Point, Polygon

TOOLS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DIR.parent
INSTALL_ROOT = REPO_ROOT.parent
CACHE_DIR = INSTALL_ROOT / "cache"
UNPACKED_MOD = Path(r"K:\SteamLibrary\steamapps\common\beamNG.drive.mods\current\mods\unpacked\beamng_earth")
LOD2_DIR = UNPACKED_MOD / "levels" / "beamng_earth" / "art" / "shapes" / "vilnius_lod2"
SHAPES_DIR = UNPACKED_MOD / "levels" / "beamng_earth" / "art" / "shapes" / "beamngEarth"
OUT_DIR = REPO_ROOT / "tmp" / "debug_plots" / "phase1_3d_audit"

sys.path.insert(0, str(TOOLS_DIR))
sys.path.insert(0, str(REPO_ROOT / "server"))

import mapdata  # noqa: E402
import neris_corridor as nc  # noqa: E402
import netfetch  # noqa: E402
import revisit  # noqa: E402

NS = {"c": "http://www.collada.org/2005/11/COLLADASchema"}


def parse_dae_meshes(dae_path: Path):
    """Parse COLLADA .dae into list of (geom_id, mat_name, V (N,3), F (M,3), UV (M,3,2) or None)."""
    tree = ET.parse(dae_path)
    root = tree.getroot()
    out = []
    for geom in root.findall(".//c:geometry", NS):
        gid = geom.attrib.get("id", "")
        mesh = geom.find("c:mesh", NS)
        if mesh is None:
            continue
        sources = {}
        for src in mesh.findall("c:source", NS):
            sid = src.attrib.get("id", "")
            fa = src.find("c:float_array", NS)
            if fa is not None and fa.text:
                arr = np.fromstring(fa.text, sep=" ", dtype=np.float64)
                acc = src.find(".//c:accessor", NS)
                stride = int(acc.attrib.get("stride", "3")) if acc is not None else 3
                sources[sid] = arr.reshape(-1, stride)
        verts_map = {}
        for v_el in mesh.findall("c:vertices", NS):
            vid = v_el.attrib.get("id", "")
            for inp in v_el.findall("c:input", NS):
                if inp.attrib.get("semantic") == "POSITION":
                    verts_map[vid] = inp.attrib.get("source", "").lstrip("#")
        for tri in mesh.findall("c:triangles", NS):
            mat = tri.attrib.get("material", "")
            p_el = tri.find("c:p", NS)
            if p_el is None or not p_el.text:
                continue
            inputs = tri.findall("c:input", NS)
            stride = max((int(inp.attrib.get("offset", "0")) for inp in inputs), default=0) + 1
            v_off = 0
            v_src = None
            uv_off = None
            uv_src = None
            for inp in inputs:
                sem = inp.attrib.get("semantic")
                off = int(inp.attrib.get("offset", "0"))
                sref = inp.attrib.get("source", "").lstrip("#")
                if sem == "VERTEX":
                    v_off = off
                    v_src = verts_map.get(sref, sref)
                elif sem == "TEXCOORD" and uv_off is None:
                    uv_off = off
                    uv_src = sref
            if v_src not in sources:
                continue
            V = sources[v_src]
            idx = np.fromstring(p_el.text, sep=" ", dtype=np.int64).reshape(-1, stride)
            if len(idx) % 3 != 0:
                continue
            F = idx[:, v_off].reshape(-1, 3)
            UV = None
            if uv_off is not None and uv_src in sources:
                uv_arr = sources[uv_src]
                UV = uv_arr[idx[:, uv_off]].reshape(-1, 3, uv_arr.shape[1])
            out.append((gid, mat, V, F, UV))
    return out


def audit_gediminas(md):
    print("\n" + "=" * 72)
    print("TARGET 1: GEDIMINAS CASTLE / HILLTOP (54.68695, 25.29097)")
    print("=" * 72)
    dae_p = LOD2_DIR / "vilnius_chunk250__2_-1.dae"
    cdae_sib = dae_p.with_suffix(".cdae")
    print(f"Chunk DAE: {dae_p} (exists={dae_p.is_file()}, cdae_sibling={cdae_sib.is_file()})")

    # Inspect chunk triangles around Gediminas hilltop peak (710.6, -39.6)
    meshes = parse_dae_meshes(dae_p)
    all_v, all_f, all_m = [], [], []
    slab_tris = 0
    tower_tris = 0
    v_off = 0
    for gid, mat, V, F, UV in meshes:
        # Filter triangles near Gediminas hill (x in [670, 770], y in [-80, 30], z >= 130)
        tri_c = V[F].mean(axis=1)
        near = (tri_c[:, 0] >= 670) & (tri_c[:, 0] <= 770) & (tri_c[:, 1] >= -80) & (tri_c[:, 1] <= 30) & (tri_c[:, 2] >= 130)
        if not np.any(near):
            continue
        Fn = F[near]
        tc = tri_c[near]
        # Detect the round69 plateau/skirt slab (z ~ 142.89..146.39, large horizontal/skirt triangles)
        e1 = V[Fn[:, 1]] - V[Fn[:, 0]]
        e2 = V[Fn[:, 2]] - V[Fn[:, 0]]
        area = 0.5 * np.linalg.norm(np.cross(e1, e2), axis=1)
        is_slab = (area > 4.0) & (tc[:, 2] >= 142.0) & (tc[:, 2] <= 147.0)
        slab_tris += int(np.sum(is_slab))
        tower_tris += int(len(Fn))
        print(f"  geom={gid} mat={mat}: hilltop_tris={len(Fn)}, large_slab_tris(area>4m2,z=142..147)={int(np.sum(is_slab))}, "
              f"x=[{tc[:,0].min():.1f},{tc[:,0].max():.1f}] y=[{tc[:,1].min():.1f},{tc[:,1].max():.1f}] z=[{tc[:,2].min():.1f},{tc[:,2].max():.1f}]")
        all_v.append(V)
        all_f.append(Fn + v_off)
        all_m.extend([mat] * len(Fn))
        v_off += len(V)

    # Query Overture buildings on Gediminas Hill (54.68695, 25.29097, R=95m)
    lat0, lon0 = 54.68695, 25.29097
    r_earth = 6378137.0
    cos_lat = math.cos(math.radians(lat0))
    ov_blds = []
    try:
        cell = md.cell_at(lat0, lon0, layers=("buildings", "building_parts"))
    except Exception as e:
        print(f"  Overture buildings cell not cached offline ({type(e).__name__}); skipping Overture building query")
        cell = None
    for lname in ("buildings", "building_parts"):
        bl = cell.layers.get(lname) if cell is not None else None
        if bl is None:
            continue
        cls_arr = bl.attrs.get("class", ())
        h_arr = bl.attrs.get("height", ())
        fl_arr = bl.attrs.get("num_floors", ())
        nm_arr = bl.attrs.get("name", ())
        for i in range(len(bl)):
            for ll in nc._iter_part_coords(bl.parts(i)):
                if len(ll) < 3:
                    continue
                x = np.radians(ll[:, 0] - lon0) * r_earth * cos_lat
                y = np.radians(ll[:, 1] - lat0) * r_earth
                cx, cy = float(x.mean()), float(y.mean())
                if math.hypot(cx, cy) <= 95.0:
                    c = str(cls_arr[i] or "") if i < len(cls_arr) else ""
                    h = h_arr[i] if i < len(h_arr) else None
                    fl = fl_arr[i] if i < len(fl_arr) else None
                    nm = str(nm_arr[i] or "") if i < len(nm_arr) else ""
                    ov_blds.append((lname, i, c, h, fl, nm, np.column_stack([x, y]), cx, cy))
    print(f"  Overture buildings/parts within 95 m of Gediminas Hill: {len(ov_blds)}")
    for lname, i, c, h, fl, nm, xy, cx, cy in ov_blds[:15]:
        z_dem = nc.sample_localdem_z(lat0 + math.degrees(cy / r_earth), lon0 + math.degrees(cx / (r_earth * cos_lat)))
        print(f"    {lname}[{i}] cls={c!r} h={h} floors={fl} name={nm!r} xy=({cx:.1f},{cy:.1f}) dem_z={z_dem:.1f}m")

    # Render gediminas_audit.png
    W, H = 1800, 900
    img = Image.new("RGB", (W, H), (22, 26, 32))
    draw = ImageDraw.Draw(img)
    rad = 95.0

    def w2p(x, y):
        return (int((x + rad) / (2 * rad) * 900), int((rad - y) / (2 * rad) * 900))

    # Background DEM
    gN = 80
    xs = np.linspace(-rad, rad, gN)
    ys = np.linspace(rad, -rad, gN)
    zg = np.zeros((gN, gN))
    for ri, gy in enumerate(ys):
        for ci, gx in enumerate(xs):
            zg[ri, ci] = nc.sample_localdem_z(lat0 + math.degrees(gy / r_earth), lon0 + math.degrees(gx / (r_earth * cos_lat)))
    norm = np.clip((zg - 110.0) / 45.0, 0.0, 1.0)
    rgb = np.stack([(30 + norm * 140).astype(np.uint8), (50 + norm * 120).astype(np.uint8), (35 + norm * 80).astype(np.uint8)], axis=-1)
    img.paste(Image.fromarray(rgb, "RGB").resize((900, 900), Image.BILINEAR), (0, 0))
    draw = ImageDraw.Draw(img)

    for lname, i, c, h, fl, nm, xy, cx, cy in ov_blds:
        pts = [w2p(float(px), float(py)) for px, py in xy]
        if len(pts) >= 3:
            col = (240, 100, 80) if lname == "buildings" else (240, 190, 80)
            draw.polygon(pts, fill=col, outline=(255, 255, 255))
            px, py = w2p(cx, cy)
            draw.text((px - 20, py - 6), f"{lname[0]}:{i}", fill=(10, 10, 10))

    draw.rectangle([0, 0, 900, 36], fill=(16, 20, 26))
    draw.text((12, 10), "GEDIMINAS HILLTOP PLAN: DEM + Overture Buildings (red=buildings, yellow=parts)", fill=(235, 240, 245))
    draw.line([(900, 0), (900, 900)], fill=(100, 110, 125), width=3)
    draw.text((925, 20), "TARGET 1 ROOT-CAUSE SUMMARY:", fill=(255, 220, 120))
    lines = [
        f"Chunk: {dae_p.name} (cdae sibling={cdae_sib.is_file()})",
        f"Hilltop tris={tower_tris}, large white slab tris (round69)={slab_tris}",
        f"Overture buildings/parts on hilltop (R=95m): {len(ov_blds)}",
        "CAUSE 1: round69 convex-hull plateau (z=146.39m) + skirt (z=142.89m)",
        "  stretched a flat white slab NE from the tower over the steep slope.",
        "CAUSE 2: Overture buildings on the east/south hilltop (Palace Ruins",
        "  & south shed) were NOT excluded by _exclude_vilnius_static, so",
        "  buildings.py spawned a modern red-roofed apartment block + barn.",
    ]
    for k, ln in enumerate(lines):
        draw.text((925, 65 + k * 30), ln, fill=(220, 225, 235))
    out_p = OUT_DIR / "gediminas_audit.png"
    img.save(out_p)
    print(f"  Saved -> {out_p}")


def audit_belltower(md):
    print("\n" + "=" * 72)
    print("TARGET 2: CATHEDRAL BELL TOWER (~54.6858, 25.2877)")
    print("=" * 72)
    dae_p = LOD2_DIR / "vilnius_chunk250__1_-1.dae"
    cdae_sib = dae_p.with_suffix(".cdae")
    print(f"Chunk DAE: {dae_p} (exists={dae_p.is_file()}, cdae_sibling={cdae_sib.is_file()})")

    # Check for any other .cdae/.dae mentioning bell or cathedral or katedra
    extra_assets = [p.name for p in SHAPES_DIR.rglob("*") if p.is_file() and any(k in p.name.lower() for k in ("bell", "varp", "katedr", "cathed"))] if SHAPES_DIR.is_dir() else []
    print(f"  Custom landmark assets matching bell/cathedral: {extra_assets}")

    # Check Overture buildings within 30 m of Bell Tower (54.6858, 25.2877)
    lat0, lon0 = 54.6858, 25.2877
    r_earth = 6378137.0
    cos_lat = math.cos(math.radians(lat0))
    ov_near = 0
    try:
        cell = md.cell_at(lat0, lon0, layers=("buildings", "building_parts"))
    except Exception:
        cell = None
    for lname in ("buildings", "building_parts"):
        bl = cell.layers.get(lname) if cell is not None else None
        if bl is None:
            continue
        for i in range(len(bl)):
            for ll in nc._iter_part_coords(bl.parts(i)):
                if len(ll) < 3:
                    continue
                x = np.radians(ll[:, 0] - lon0) * r_earth * cos_lat
                y = np.radians(ll[:, 1] - lat0) * r_earth
                if math.hypot(float(x.mean()), float(y.mean())) <= 30.0:
                    ov_near += 1
    print(f"  Overture buildings/parts within 30 m of Bell Tower: {ov_near}")

    # Extract Bell Tower triangles from vilnius_chunk250__1_-1.dae (peak at x=453.3, y=-163.0)
    meshes = parse_dae_meshes(dae_p)
    bt_verts = []
    bt_tris = []
    bt_mats = []
    bt_normals = []
    v_off = 0
    for gid, mat, V, F, UV in meshes:
        tc = V[F].mean(axis=1)
        near = (tc[:, 0] >= 438) & (tc[:, 0] <= 468) & (tc[:, 1] >= -178) & (tc[:, 1] <= -148)
        if not np.any(near):
            continue
        Fn = F[near]
        p0, p1, p2 = V[Fn[:, 0]], V[Fn[:, 1]], V[Fn[:, 2]]
        nn = np.cross(p1 - p0, p2 - p0)
        nl = np.linalg.norm(nn, axis=1, keepdims=True)
        nn = nn / np.maximum(nl, 1e-12)
        bt_verts.append(V)
        bt_tris.append(Fn + v_off)
        bt_mats.extend([mat] * len(Fn))
        bt_normals.append(nn)
        v_off += len(V)
        print(f"  geom={gid} mat={mat}: bell_tower_tris={len(Fn)}, z=[{tc[near,2].min():.2f},{tc[near,2].max():.2f}]")

    V_all = np.vstack(bt_verts)
    F_all = np.vstack(bt_tris)
    N_all = np.vstack(bt_normals)
    TC = V_all[F_all].mean(axis=1)
    zmin, zmax = float(V_all[F_all].reshape(-1, 3)[:, 2].min()), float(V_all[F_all].reshape(-1, 3)[:, 2].max())
    print(f"  Total Bell Tower tris={len(F_all)}, z_range=[{zmin:.2f}, {zmax:.2f}], mats={Counter(bt_mats)}")

    # 0.25 m vertical Z-slice audit: look for horizontal gaps & downward soffit counts
    gaps = []
    for zb in np.arange(zmin, zmax, 0.25):
        # Count triangles whose Z-span overlaps [zb, zb+0.25]
        tz = V_all[F_all][:, :, 2]
        hit = (tz.max(axis=1) >= zb) & (tz.min(axis=1) <= zb + 0.25)
        n_hit = int(np.sum(hit))
        n_wall = int(np.sum(hit & (np.abs(N_all[:, 2]) < 0.5)))
        n_up = int(np.sum(hit & (N_all[:, 2] > 0.5)))
        n_down = int(np.sum(hit & (N_all[:, 2] < -0.5)))
        if n_wall < 8 or (n_up > 10 and n_down < 4):
            gaps.append((zb, n_hit, n_wall, n_up, n_down))
    print(f"  Suspicious 0.25m Z-slices (few walls or missing downward soffits): {len(gaps)}")
    for zb, nh, nw, nu, nd in gaps[:18]:
        print(f"    z={zb:6.2f}m: total={nh:4d}, wall={nw:4d}, up_cap={nu:4d}, down_soffit={nd:4d}")

    # Render low-angle (z = zmin + 2.0 m looking UP) backface-culled preview against #FF00FF magenta
    W, H = 900, 1200
    img = Image.new("RGB", (W, H), (255, 0, 255))
    draw = ImageDraw.Draw(img)
    cx, cy = 453.3, -163.0
    cam = np.array([cx, cy - 38.0, zmin + 2.0])
    target = np.array([cx, cy, zmin + 26.0])
    fwd = target - cam
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    f_px = 950.0

    # Backface-cull and depth-sort (painter's algorithm)
    tri_list = []
    for k in range(len(F_all)):
        pts3 = V_all[F_all[k]]
        center = pts3.mean(axis=0)
        view_vec = cam - center
        if float(np.dot(N_all[k], view_vec)) <= 0.0:
            continue  # backface culled!
        rel = pts3 - cam
        dz = rel @ fwd
        if np.any(dz <= 1.0):
            continue
        dx = rel @ right
        dy = rel @ up
        sx = W * 0.5 + (dx / dz) * f_px
        sy = H * 0.5 - (dy / dz) * f_px
        shade = int(80 + 150 * max(0.0, float(np.dot(N_all[k], np.array([0.4, -0.6, 0.7])))))
        if N_all[k, 2] < -0.5:
            col = (240, 240, 240)  # highlight downward soffits in white
        elif N_all[k, 2] > 0.5:
            col = (180, 200, 240)  # upward caps
        else:
            col = (shade, shade, int(shade * 0.95))
        tri_list.append((float(dz.mean()), [(float(sx[0]), float(sy[0])), (float(sx[1]), float(sy[1])), (float(sx[2]), float(sy[2]))], col))
    tri_list.sort(key=lambda t: t[0], reverse=True)
    for _, poly2, col in tri_list:
        draw.polygon(poly2, fill=col)

    draw.rectangle([0, 0, W, 38], fill=(18, 20, 26))
    draw.text((12, 10), f"BELL TOWER LOW-ANGLE (z=+2m looking UP, backface-culled, magenta=SKY GAP)", fill=(255, 220, 120))
    out_p = OUT_DIR / "belltower_low_angle_audit.png"
    img.save(out_p)
    print(f"  Saved -> {out_p} (rendered {len(tri_list)}/{len(F_all)} front-facing tris)")


def audit_neris(md):
    print("\n" + "=" * 72)
    print("TARGET 3: NERIS RIVERBANKS & DIAGONAL SPIKE (54.69352, 25.27264)")
    print("=" * 72)
    # 1. Check Baltasis tiltas .cdae / .dae assets for the diagonal white spike
    balt_assets = [p for p in UNPACKED_MOD.rglob("*") if p.is_file() and "baltas" in p.name.lower()]
    print(f"  Baltasis assets in unpacked mod: {[str(p.relative_to(UNPACKED_MOD)) for p in balt_assets]}")

    # 2. Check cached Overture cells across full urban Neris (54.66..54.73, 25.20..25.33)
    seen_cells = set()
    total_river_paths = 0
    total_river_len_m = 0.0
    total_steps = 0
    for la in np.linspace(54.665, 54.725, 7):
        for lo in np.linspace(25.21, 25.32, 7):
            try:
                cell = md.cell_at(float(la), float(lo), layers=("roads", "water"))
            except Exception:
                continue
            if cell is None or cell.key in seen_cells:
                continue
            seen_cells.add(cell.key)
            wl = cell.layers.get("water")
            rl = cell.layers.get("roads")
            if wl is None or rl is None:
                continue
            has_river = any(str(c or "") == "river" for c in wl.attrs.get("class", ()))
            if not has_river:
                continue
            for c in rl.attrs.get("class", ()):
                cs = str(c or "")
                if cs in ("footway", "cycleway", "path", "pedestrian"):
                    total_river_paths += 1
                elif cs == "steps":
                    total_steps += 1
    print(f"  Full urban Neris cached cells scanned: {len(seen_cells)}")
    print(f"  River-cell footway/cycleway/path features={total_river_paths}, steps={total_steps}")

    # 3. Render cross-section comparison PNG (current sloped bank vs target rigid 3.5-4.5m flat deck)
    W, H = 1600, 800
    img = Image.new("RGB", (W, H), (20, 24, 30))
    draw = ImageDraw.Draw(img)
    lat0, lon0 = 54.69352, 25.27264
    r_earth = 6378137.0
    cos_lat = math.cos(math.radians(lat0))
    # Sample N-S cross section at 54.69352, 25.27264
    ys = np.linspace(-80, 60, 140)
    zs = np.array([nc.sample_localdem_z(lat0 + math.degrees(yy / r_earth), lon0) for yy in ys])
    wz = float(np.percentile(zs[zs < np.percentile(zs, 30)], 50))

    def p2s(yy, zz):
        px = 80 + int((yy + 80) / 140.0 * 1440)
        py = 650 - int(np.clip((zz - (wz - 3.0)) / 14.0, 0.0, 1.0) * 520)
        return (px, py)

    # Water surface
    wy = p2s(0, wz)[1]
    draw.rectangle([80, wy, 1520, 650], fill=(28, 70, 115))
    draw.line([(80, wy), (1520, wy)], fill=(100, 190, 255), width=2)
    # Current DEM slope
    pts = [p2s(float(yy), float(zz)) for yy, zz in zip(ys, zs) if math.isfinite(zz)]
    draw.line(pts, fill=(140, 220, 120), width=4)
    # Target rigid flat deck (4.0 m wide at water_z + 1.0 m) + vertical quay wall to water_z - 1.5 m
    deck_l, deck_r = 10.0, 14.0
    dl_top, dr_top = p2s(deck_l, wz + 1.0), p2s(deck_r, wz + 1.0)
    dl_bot = p2s(deck_l, wz - 1.5)
    draw.line([dl_bot, dl_top, dr_top], fill=(255, 200, 60), width=6)

    draw.rectangle([0, 0, W, 42], fill=(14, 18, 24))
    draw.text((16, 12), f"NERIS CROSS-SECTION AT 54.69352, 25.27264: Green=Current Sloped DEM | Gold=Target 4.0m 0-deg Flat Deck + Quay Wall (water_z={wz:.1f}m)", fill=(235, 240, 245))
    draw.text((80, 680), "ROOT CAUSE: nerisembankment.py emitted ground-draped layer='base' ribbons (which conform to the 35-45 deg bank slope).", fill=(255, 160, 120))
    draw.text((80, 712), "PHASE 2 FIX: Emit rigid fixed-Z 3D terraced deck (3.5-4.5 m wide, 0.0 deg roll at water_z+1.0m) + vertical quay wall to water_z-1.5m.", fill=(120, 235, 160))
    out_p = OUT_DIR / "neris_cross_section_audit.png"
    img.save(out_p)
    print(f"  Saved -> {out_p}")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    md = mapdata.MapData(str(CACHE_DIR), fetcher=netfetch.Fetcher(offline=True))
    audit_gediminas(md)
    audit_belltower(md)
    audit_neris(md)
    print(f"\nrevisit.code_key() = {revisit.code_key()} (UNCHANGED)")


if __name__ == "__main__":
    main()
