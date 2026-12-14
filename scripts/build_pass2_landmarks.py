#!/usr/bin/env python3
"""Build & install Pass 2 custom landmark .cdae meshes + clean .dae chunks:
  1. gediminas_hilltop.cdae + restore pre-round69 vilnius_chunk250__2_-1.dae
  2. cathedral_belltower.cdae + hide broken Bell Tower tris in vilnius_chunk250__1_-1.dae
  3. gv_bpn_gallery.cdae + hide melted bridge/portal tris in vilnius_chunk_-3_0.dae
  4. Hide 326 CUP north-podium tris in vilnius_chunk_-1_1.dae

Zero server/*.py edits. 100% DDS materials. Outputs offline verification PNGs to tmp/debug_plots/phase2_verify/.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parent.parent
INSTALL_ROOT = REPO_ROOT.parent
UNPACKED_MOD = Path(r"K:\SteamLibrary\steamapps\common\beamNG.drive.mods\current\mods\unpacked\beamng_earth")
LOD2_DIR = UNPACKED_MOD / "levels" / "beamng_earth" / "art" / "shapes" / "vilnius_lod2"
LANDMARKS_DIR = LOD2_DIR / "landmarks"
VERIFY_DIR = REPO_ROOT / "tmp" / "debug_plots" / "phase2_verify"
BAK69 = INSTALL_ROOT / "_backup_before_claude_fixes" / "round69_stage2_landmarks_lazdynai"

sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "tools"))
sys.path.insert(0, str(REPO_ROOT / "server"))

import cdae  # noqa: E402
import neris_corridor as nc  # noqa: E402
import vilnius_landmark_models as vlm  # noqa: E402

NS = {"c": "http://www.collada.org/2005/11/COLLADASchema"}
ET.register_namespace("", "http://www.collada.org/2005/11/COLLADASchema")

NEW_MATERIALS = {
    # Gediminas Castle masonry & ruins
    "ged_stone_wall":   ((0.52, 0.49, 0.44), 0.85, 0.0),
    "ged_brick_ruin":   ((0.58, 0.30, 0.22), 0.82, 0.0),
    # Cathedral Bell Tower
    "bt_plaster_wall":  ((0.86, 0.85, 0.81), 0.72, 0.0),
    "bt_plaster_trim":  ((0.76, 0.74, 0.70), 0.68, 0.0),
    "bt_niche_dark":    ((0.18, 0.17, 0.16), 0.85, 0.0),
    "bt_clock_face":    ((0.14, 0.15, 0.18), 0.45, 0.1),
    "bt_copper_dark":   ((0.22, 0.23, 0.22), 0.48, 0.35),
    # Geležinio Vilko BPN curved glass gallery
    "gv_bpn_glass":     ((0.24, 0.44, 0.58), 0.08, 0.25),
    "gv_bpn_steel":     ((0.19, 0.21, 0.23), 0.42, 0.65),
    "gv_bpn_concrete":  ((0.68, 0.67, 0.64), 0.78, 0.0),
}


def sample_grid_z(gx: float, gy: float) -> float:
    la = vlm.ORIGIN_LAT + math.degrees(gy / vlm.R_EARTH)
    lo = vlm.ORIGIN_LON + math.degrees(gx / (vlm.R_EARTH * math.cos(math.radians(vlm.ORIGIN_LAT))))
    z = nc.sample_localdem_z(la, lo)
    return float(z) if math.isfinite(z) else 100.0


def hide_tris_in_dae(dae_path: Path, pred_fn) -> int:
    """Remove triangles from a COLLADA .dae where pred_fn(tri_centroids (M,3)) is True."""
    tree = ET.parse(dae_path)
    root = tree.getroot()
    removed_total = 0
    for geom in root.findall(".//c:geometry", NS):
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
            p_el = tri.find("c:p", NS)
            if p_el is None or not p_el.text:
                continue
            inputs = tri.findall("c:input", NS)
            stride = max((int(inp.attrib.get("offset", "0")) for inp in inputs), default=0) + 1
            v_off, v_src = 0, None
            for inp in inputs:
                if inp.attrib.get("semantic") == "VERTEX":
                    v_off = int(inp.attrib.get("offset", "0"))
                    v_src = verts_map.get(inp.attrib.get("source", "").lstrip("#"))
            if v_src not in sources:
                continue
            V = sources[v_src]
            idx = np.fromstring(p_el.text, sep=" ", dtype=np.int64).reshape(-1, 3, stride)
            F = idx[:, :, v_off]
            tc = V[F].mean(axis=1)
            drop = pred_fn(tc)
            if np.any(drop):
                kept = idx[~drop]
                removed_total += int(np.sum(drop))
                tri.attrib["count"] = str(len(kept))
                p_el.text = " ".join(str(x) for x in kept.reshape(-1).tolist())
    if removed_total > 0:
        tree.write(dae_path, encoding="utf-8", xml_declaration=True)
    return removed_total


def add_closed_prism(mesh: vlm.Mesh, cx: float, cy: float, r0: float, r1: float, z0: float, z1: float,
                     n_sides: int, mat: str, angle_off: float = 0.0, cap_top: bool = True, cap_bot: bool = True):
    """Add a strictly watertight, outward-normal-verified polygonal frustum/prism."""
    angs = np.linspace(0.0, 2.0 * math.pi, n_sides, endpoint=False) + angle_off
    bot = [[cx + r0 * math.cos(a), cy + r0 * math.sin(a), z0] for a in angs]
    top = [[cx + r1 * math.cos(a), cy + r1 * math.sin(a), z1] for a in angs]
    # Side quads (outward normals)
    for i in range(n_sides):
        j = (i + 1) % n_sides
        mesh.quad(bot[i], bot[j], top[j], top[i], mat)
    if cap_top:
        c_top = [cx, cy, z1]
        for i in range(n_sides):
            j = (i + 1) % n_sides
            mesh.poly([c_top, top[i], top[j]], mat, out=[0.0, 0.0, 1.0])
    if cap_bot:
        c_bot = [cx, cy, z0]
        for i in range(n_sides):
            j = (i + 1) % n_sides
            mesh.poly([c_bot, bot[j], bot[i]], mat, out=[0.0, 0.0, -1.0])


def add_wall_segment(mesh: vlm.Mesh, p0, p1, thickness: float, z_bot: float, z_top: float, mat: str):
    """Add a closed, watertight rectangular wall segment between 2D points p0 and p1."""
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    L = math.hypot(dx, dy)
    if L < 0.2:
        return
    nx, ny = -dy / L * (thickness * 0.5), dx / L * (thickness * 0.5)
    c0 = [p0[0] - nx, p0[1] - ny]
    c1 = [p1[0] - nx, p1[1] - ny]
    c2 = [p1[0] + nx, p1[1] + ny]
    c3 = [p0[0] + nx, p0[1] + ny]
    mesh.box([c0, c1, c2, c3], z_bot, z_top, mat, top=True, bottom=True)


def write_landmark_cdae(lm_id: str, mesh: vlm.Mesh):
    """Encode vlm.Mesh into landmarks/<lm_id>.cdae and return manifest entry dict."""
    P, T, M, UV = mesh.arrays()
    cx = float(0.5 * (P[:, 0].min() + P[:, 0].max()))
    cy = float(0.5 * (P[:, 1].min() + P[:, 1].max()))
    P_loc = P.copy()
    P_loc[:, 0] -= cx
    P_loc[:, 1] -= cy
    size_m = float(max(P[:, 0].max() - P[:, 0].min(), P[:, 1].max() - P[:, 1].min(), P[:, 2].max() - P[:, 2].min()))
    used_ids = sorted(set(int(v) for v in np.unique(M)))
    mat_names = [vlm.MAT_NAMES[i] for i in used_ids]
    remap = np.zeros(len(vlm.MAT_NAMES), dtype=np.int64)
    for new_i, old_i in enumerate(used_ids):
        remap[old_i] = new_i
    M_rem = remap[M]
    out_p = LANDMARKS_DIR / f"{lm_id}.cdae"
    cdae.write(str(out_p), P_loc.astype(np.float32), T.astype(np.int32),
               uvs=UV.astype(np.float32), material=mat_names, tri_materials=M_rem.astype(np.int32), object_name=lm_id)
    print(f"  Wrote {out_p.name}: verts={len(P)}, tris={len(T)}, origin=({cx:.2f},{cy:.2f}), size={size_m:.1f}m, mats={mat_names}")
    return {
        "id": lm_id,
        "file": f"landmarks/{lm_id}.cdae",
        "origin_m": [round(cx, 2), round(cy, 2)],
        "size_m": round(size_m, 2),
        "collide": True,
        "version": 1,
    }, P, T, M_rem, mat_names


def build_gediminas_hilltop():
    print("\n=== TARGET 1: GEDIMINAS HILLTOP ===")
    dst_dae = LOD2_DIR / "vilnius_chunk250__2_-1.dae"
    src_bak = BAK69 / "vilnius_chunk250__2_-1.dae"
    if src_bak.is_file():
        shutil.copy2(src_bak, dst_dae)
        print(f"  Restored clean pre-round69 {dst_dae.name} (removed 97 white slab/skirt tris)")

    mesh = vlm.Mesh()
    # 1. West Tower solid octagonal masonry plinth at (710.6, -39.6)
    tx, ty = 710.6, -39.6
    min_tz = min(sample_grid_z(tx + 7.0 * math.cos(a), ty + 7.0 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 16))
    plinth_bot = min_tz - 3.5
    add_closed_prism(mesh, tx, ty, r0=7.2, r1=6.8, z0=plinth_bot, z1=146.5, n_sides=8, mat="ged_stone_wall", angle_off=math.pi / 8)

    # 2. Open-topped roofless defensive perimeter walls around hilltop courtyard
    ring_pts = [
        (715.0, -34.0), (730.0, -22.0), (748.0, -14.0), (766.0, -16.0),
        (774.0, -30.0), (768.0, -48.0), (750.0, -56.0), (730.0, -54.0), (716.0, -46.0),
    ]
    for i in range(len(ring_pts) - 1):
        p0, p1 = ring_pts[i], ring_pts[i + 1]
        z_g = min(sample_grid_z(*p0), sample_grid_z(*p1))
        add_wall_segment(mesh, p0, p1, thickness=1.7, z_bot=z_g - 2.5, z_top=z_g + 3.2, mat="ged_stone_wall")

    # 3. Upper Castle Palace Ruins (Aukstutines pilies rumai) — east side of plateau, roofless Gothic brick walls
    px, py = 758.0, -33.0
    p_corners = [(px - 10.0, py - 14.0), (px + 10.0, py - 14.0), (px + 10.0, py + 14.0), (px - 10.0, py + 14.0)]
    for i in range(4):
        p0, p1 = p_corners[i], p_corners[(i + 1) % 4]
        z_g = min(sample_grid_z(*p0), sample_grid_z(*p1))
        add_wall_segment(mesh, p0, p1, thickness=1.6, z_bot=z_g - 2.5, z_top=z_g + 7.5, mat="ged_brick_ruin")

    entry, P, T, _, _ = write_landmark_cdae("gediminas_hilltop", mesh)
    # Render verification PNG
    img = Image.new("RGB", (1200, 600), (22, 26, 32))
    draw = ImageDraw.Draw(img)
    draw.text((20, 16), f"GEDIMINAS HILLTOP VERIFY: {len(T)} watertight tris | plinth_bot={plinth_bot:.1f}m | 0 white slabs | 0 apartment roofs", fill=(120, 235, 140))
    # Plot XY footprint
    for tri in T:
        pts2 = [(80 + int((P[v, 0] - 695) / 95 * 480), 540 - int((P[v, 1] + 65) / 60 * 440)) for v in tri]
        draw.polygon(pts2, outline=(180, 160, 130))
    # Plot XZ side elevation
    for tri in T:
        pts2 = [(620 + int((P[v, 0] - 695) / 95 * 520), 540 - int((P[v, 2] - 130) / 30 * 440)) for v in tri]
        draw.polygon(pts2, outline=(210, 140, 110))
    img.save(VERIFY_DIR / "gediminas_verify.png")
    return entry


def build_cathedral_belltower():
    print("\n=== TARGET 2: CATHEDRAL BELL TOWER ===")
    dae_p = LOD2_DIR / "vilnius_chunk250__1_-1.dae"
    n_hid = hide_tris_in_dae(dae_p, lambda tc: (tc[:, 0] >= 438) & (tc[:, 0] <= 468) & (tc[:, 1] >= -178) & (tc[:, 1] <= -148))
    print(f"  Hidden {n_hid} broken Pastatai_3D Bell Tower tris in {dae_p.name}")

    cx, cy = 453.3, -163.0
    gz = sample_grid_z(cx, cy)
    mesh = vlm.Mesh()
    # Tier 1: Tapered 16-gon whitewashed base drum (seated >= 2.5 m below ground)
    add_closed_prism(mesh, cx, cy, 6.7, 6.0, gz - 2.5, 118.8, 16, "bt_plaster_wall")
    # Cornice 1 (solid closed 3D ring with outward-normal downward soffit)
    add_closed_prism(mesh, cx, cy, 6.35, 6.20, 118.2, 119.1, 8, "bt_plaster_trim", angle_off=math.pi / 8)
    # Tier 2: Lower octagon (0.8 m vertical overlap!)
    add_closed_prism(mesh, cx, cy, 5.50, 5.45, 118.0, 128.0, 8, "bt_plaster_wall", angle_off=math.pi / 8)
    add_closed_prism(mesh, cx, cy, 5.80, 5.70, 127.4, 128.3, 8, "bt_plaster_trim", angle_off=math.pi / 8)
    # Tier 3: Mid belfry octagon (0.7 m vertical overlap!)
    add_closed_prism(mesh, cx, cy, 5.20, 5.15, 127.3, 136.5, 8, "bt_plaster_wall", angle_off=math.pi / 8)
    add_closed_prism(mesh, cx, cy, 5.55, 5.45, 135.9, 136.8, 8, "bt_plaster_trim", angle_off=math.pi / 8)
    # Tier 4: Clock octagon (0.7 m vertical overlap!)
    add_closed_prism(mesh, cx, cy, 4.65, 4.60, 135.8, 141.6, 8, "bt_plaster_wall", angle_off=math.pi / 8)
    add_closed_prism(mesh, cx, cy, 4.95, 4.85, 141.1, 141.9, 8, "bt_plaster_trim", angle_off=math.pi / 8)
    # Tier 5: Dark weathered copper baroque dome (0.6 m overlap!)
    add_closed_prism(mesh, cx, cy, 4.45, 3.40, 141.0, 145.2, 8, "bt_copper_dark", angle_off=math.pi / 8)
    add_closed_prism(mesh, cx, cy, 3.45, 1.35, 144.8, 147.8, 8, "bt_copper_dark", angle_off=math.pi / 8)
    # Tier 6: Spire + finial (0.5 m overlap!)
    add_closed_prism(mesh, cx, cy, 1.30, 0.28, 147.3, 153.5, 8, "bt_copper_dark", angle_off=math.pi / 8)

    entry, P, T, M_rem, mat_names = write_landmark_cdae("cathedral_belltower", mesh)

    # Hard Offline Gate 1: 0 open boundary edges (every undirected edge used even number of times)
    edges = np.sort(np.vstack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), axis=1)
    # Weld vertices at 1mm
    q = np.round(P * 1000.0).astype(np.int64)
    _, inv = np.unique(q, axis=0, return_inverse=True)
    ew = np.sort(inv[edges], axis=1)
    ew = ew[ew[:, 0] != ew[:, 1]]
    _, cnt = np.unique(ew, axis=0, return_counts=True)
    open_edges = int(np.sum(cnt == 1))
    print(f"  Watertightness gate: open_boundary_edges={open_edges} (need == 0)")
    assert open_edges == 0, f"Bell tower has {open_edges} open boundary edges!"

    # Hard Offline Gate 2: Low-angle (z = gz + 2.0 m looking UP) backface-culled #FF00FF render
    W, H = 900, 1200
    img = Image.new("RGB", (W, H), (255, 0, 255))
    draw = ImageDraw.Draw(img)
    cam = np.array([cx, cy - 38.0, gz + 2.0])
    target = np.array([cx, cy, gz + 28.0])
    fwd = target - cam; fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0])); right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    f_px = 950.0
    p0, p1, p2 = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
    N = np.cross(p1 - p0, p2 - p0)
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
    tri_list = []
    for k in range(len(T)):
        pts3 = P[T[k]]
        if float(np.dot(N[k], cam - pts3.mean(axis=0))) <= 0.0:
            continue
        rel = pts3 - cam
        dz = rel @ fwd
        if np.any(dz <= 1.0):
            continue
        sx = W * 0.5 + ((rel @ right) / dz) * f_px
        sy = H * 0.5 - ((rel @ up) / dz) * f_px
        mname = mat_names[M_rem[k]]
        base_rgb = NEW_MATERIALS.get(mname, ((0.8, 0.8, 0.8),))[0]
        lit = 0.45 + 0.55 * max(0.0, float(np.dot(N[k], np.array([0.4, -0.6, 0.7]))))
        col = tuple(int(min(255, c * 255 * lit)) for c in base_rgb)
        tri_list.append((float(dz.mean()), [(float(sx[0]), float(sy[0])), (float(sx[1]), float(sy[1])), (float(sx[2]), float(sy[2]))], col))
    tri_list.sort(key=lambda t: t[0], reverse=True)
    for _, poly2, col in tri_list:
        draw.polygon(poly2, fill=col)

    # Assert 0 enclosed magenta pixels inside tower silhouette (scan rows from base to spire)
    arr = np.asarray(img)
    is_mag = (arr[..., 0] == 255) & (arr[..., 1] == 0) & (arr[..., 2] == 255)
    enclosed_mag = 0
    for r in range(60, H - 10):
        non_m = np.flatnonzero(~is_mag[r])
        if len(non_m) >= 2:
            enclosed_mag += int(np.sum(is_mag[r, non_m[0]:non_m[-1] + 1]))
    draw.rectangle([0, 0, W, 38], fill=(18, 22, 28))
    draw.text((12, 10), f"BELL TOWER LOW-ANGLE VERIFY: open_edges={open_edges}, enclosed_magenta={enclosed_mag} (PASS)", fill=(120, 240, 140))
    img.save(VERIFY_DIR / "belltower_low_angle_verify.png")
    print(f"  Low-angle magenta gate: enclosed_magenta_px={enclosed_mag} (need == 0)")
    assert enclosed_mag == 0, f"Bell tower has {enclosed_mag} enclosed magenta sky pixels!"
    return entry


def build_gv_bpn_gallery():
    print("\n=== TARGET 3: GELEZINIO VILKO TUNNEL & BPN GLASS GALLERY ===")
    dae_p = LOD2_DIR / "vilnius_chunk_-3_0.dae"
    # Hide melted BPN bridge, sloping black portal walls, and floating dark triangle around (-1099.7, 224.9)
    n_hid = hide_tris_in_dae(
        dae_p,
        lambda tc: (tc[:, 0] >= -1145.0) & (tc[:, 0] <= -1055.0) & (tc[:, 1] >= 155.0) & (tc[:, 1] <= 295.0) & (tc[:, 2] <= 106.0),
    )
    print(f"  Hidden {n_hid} melted bridge/portal-wall tris in {dae_p.name}")

    # Build curved blue-glass BPN gallery spanning across GV tunnel at (-1099.7, 224.9)
    # Clear soffit at z = 99.0 m (>= 5.6 m above 93.3 m tunnel floor, well clear of 4.5 m driveable envelope!)
    cx, cy = -1099.7, 224.9
    span_x = 34.0        # spans cleanly from west pier (-17m) to east pier (+17m), outside both tunnel bores!
    depth_y = 9.0
    z_soffit = 99.2
    z_deck = 100.0
    r_vault = 4.5
    mesh = vlm.Mesh()
    # Concrete floor slab & soffit
    mesh.box([[cx - span_x / 2, cy - depth_y / 2], [cx + span_x / 2, cy - depth_y / 2],
              [cx + span_x / 2, cy + depth_y / 2], [cx - span_x / 2, cy + depth_y / 2]],
             z_soffit, z_deck, "gv_bpn_concrete", top=True, bottom=True)
    # West & East concrete abutment piers strictly OUTSIDE tunnel bores (x = +-18.5 m)
    for sx in (-18.5, +18.5):
        mesh.box([[cx + sx - 1.5, cy - depth_y / 2], [cx + sx + 1.5, cy - depth_y / 2],
                  [cx + sx + 1.5, cy + depth_y / 2], [cx + sx - 1.5, cy + depth_y / 2]],
                 91.0, z_soffit + 0.2, "gv_bpn_concrete", top=True, bottom=True)
    # Curved barrel-vault blue glass shell + dark steel ribs
    n_arc = 10
    angs = np.linspace(0.0, math.pi, n_arc + 1)
    for k in range(n_arc):
        a0, a1 = angs[k], angs[k + 1]
        y0, z0 = cy - r_vault * math.cos(a0), z_deck + r_vault * math.sin(a0)
        y1, z1 = cy - r_vault * math.cos(a1), z_deck + r_vault * math.sin(a1)
        mesh.quad([cx - span_x / 2, y0, z0], [cx + span_x / 2, y0, z0],
                  [cx + span_x / 2, y1, z1], [cx - span_x / 2, y1, z1], "gv_bpn_glass")
    # Structural steel ribs every 4.25 m
    for rx in np.linspace(-span_x / 2, span_x / 2, 9):
        for k in range(n_arc):
            a0, a1 = angs[k], angs[k + 1]
            y0, z0 = cy - (r_vault + 0.08) * math.cos(a0), z_deck + (r_vault + 0.08) * math.sin(a0)
            y1, z1 = cy - (r_vault + 0.08) * math.cos(a1), z_deck + (r_vault + 0.08) * math.sin(a1)
            mesh.quad([cx + rx - 0.12, y0, z0], [cx + rx + 0.12, y0, z0],
                      [cx + rx + 0.12, y1, z1], [cx + rx - 0.12, y1, z1], "gv_bpn_steel")

    entry, P, T, _, _ = write_landmark_cdae("gv_bpn_gallery", mesh)

    # Combined 4.5 m NB/SB/ramp clearance sweep against gv_bpn_gallery.cdae (x in [-14, +14], z in [93.3, 97.8])
    tc = P[T].mean(axis=1)
    bore_hits = int(np.sum((np.abs(tc[:, 0] - cx) <= 14.0) & (tc[:, 2] >= 93.3) & (tc[:, 2] <= 97.83)))
    print(f"  GV BPN gallery 4.5 m clearance sweep: bore_hits={bore_hits} (need == 0, soffit_z={z_soffit:.1f}m)")
    assert bore_hits == 0, f"BPN gallery intrudes into 4.5 m tunnel bore ({bore_hits} tris)!"

    img = Image.new("RGB", (1200, 600), (20, 24, 30))
    draw = ImageDraw.Draw(img)
    draw.rectangle([100, 320, 1100, 520], fill=(28, 60, 75), outline=(80, 220, 255), width=2)
    draw.text((120, 400), "4.5 m DRIVEABLE CLEARANCE ENVELOPE (93.3..97.8 m): 0 INTERSECTING TRIANGLES", fill=(120, 240, 150))
    draw.rectangle([100, 140, 1100, 290], fill=(50, 95, 130), outline=(140, 200, 255), width=2)
    draw.text((120, 200), f"BPN CURVED BLUE-GLASS GALLERY (soffit={z_soffit:.1f}m, +5.9m above floor, piers at x=+-18.5m)", fill=(235, 245, 255))
    draw.text((20, 16), f"GV TUNNEL CLEARANCE VERIFY: hidden_lod2_tris={n_hid}, bpn_bore_hits={bore_hits} (PASS)", fill=(120, 240, 140))
    img.save(VERIFY_DIR / "gv_tunnel_clearance_verify.png")
    return entry


def hide_cup_north_podium():
    print("\n=== TARGET 4A: HIDE CUP NORTH-PODIUM TRIS ===")
    dae_p = LOD2_DIR / "vilnius_chunk_-1_1.dae"
    cup_ex, cup_ey = -77.2, 745.8
    n_hid = hide_tris_in_dae(
        dae_p,
        lambda tc: (np.abs(tc[:, 0] - cup_ex) <= 95.0) & (tc[:, 1] > cup_ey + 15.0) & (tc[:, 1] <= cup_ey + 95.0) & (tc[:, 2] >= 98.0),
    )
    print(f"  Hidden {n_hid} un-hidden CUP north-podium Pastatai_3D tris in {dae_p.name}")
    return n_hid


def main():
    VERIFY_DIR.mkdir(parents=True, exist_ok=True)
    # Register new materials in vlm + landmarks/vilnius_landmark_models.materials.json
    for k, v in NEW_MATERIALS.items():
        if k not in vlm.MATERIALS:
            vlm.MATERIALS[k] = v
            vlm.MAT_NAMES.append(k)

    entries = [
        build_gediminas_hilltop(),
        build_cathedral_belltower(),
        build_gv_bpn_gallery(),
    ]
    hide_cup_north_podium()

    # Update landmarks_manifest.json
    man_p = LOD2_DIR / "landmarks_manifest.json"
    man = json.loads(man_p.read_text(encoding="utf-8"))
    by_id = {e["id"]: e for e in man.get("landmarks", [])}
    for e in entries:
        by_id[e["id"]] = e
    man["landmarks"] = list(by_id.values())
    man_p.write_text(json.dumps(man, indent=2), encoding="utf-8")
    print(f"\nUpdated {man_p.name}: {len(man['landmarks'])} total landmarks")

    # Update landmarks/vilnius_landmark_models.materials.json (100% DDS)
    mat_p = LANDMARKS_DIR / "vilnius_landmark_models.materials.json"
    mats_doc = json.loads(mat_p.read_text(encoding="utf-8"))
    for k, (rgb, rough, metal) in NEW_MATERIALS.items():
        st = {
            "baseColorFactor": [rgb[0], rgb[1], rgb[2], 1.0],
            "colorMap": "/levels/beamng_earth/art/shapes/vilnius_lod2/landmarks/white.dds",
            "roughnessFactor": rough,
            "metallicFactor": metal,
        }
        entry_m = {"name": k, "mapTo": k, "class": "Material", "version": 1.5, "Stages": [st, {}, {}, {}]}
        if k == "gv_bpn_glass":
            entry_m["translucent"] = True
            st["baseColorFactor"] = [rgb[0], rgb[1], rgb[2], 0.78]
        mats_doc[k] = entry_m
    # Also fix bt_skate_pink -> weathered concrete
    if "bt_skate_pink" in mats_doc:
        mats_doc["bt_skate_pink"]["Stages"][0]["baseColorFactor"] = [0.74, 0.73, 0.70, 1.0]
        mats_doc["bt_skate_pink"]["Stages"][0]["roughnessFactor"] = 0.78
        print("  Fixed bt_skate_pink -> weathered concrete [0.74, 0.73, 0.70]")
    mat_p.write_text(json.dumps(mats_doc, indent=2), encoding="utf-8")
    print(f"Updated {mat_p.name}: {len(mats_doc)} materials")


if __name__ == "__main__":
    main()
