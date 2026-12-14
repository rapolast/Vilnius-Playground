#!/usr/bin/env python3
"""
Single-Target Fix 2: Gediminas Hilltop (54.68695, 25.29097).
- Measures exact West Tower octagonal footprint from vilnius_chunk250__2_-1.dae.
- Samples West Tower red-brick color from vilnius_baked250__2_-1.color.dds and generates
  1024x1024 mipmapped PBR masonry DDS maps (albedo BC7, normal BC5, roughness BC4).
- Builds watertight, outward-normal West Tower foundation plinth, roofless Upper Castle Palace Ruins,
  and defensive perimeter retaining walls in ABSOLUTE Vilnius grid metres (X, Y, Z).
- Encodes landmarks/gediminas_hilltop.cdae via vilnius_landmark_models.encode_shape(vis, col).
- Runs offline hard gates and renders a real per-pixel float32 Z-buffer 2-panel preview PNG.
"""
import json
import math
import os
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

EARTH = Path(r"K:\SteamLibrary\steamapps\common\BeamNG.drive.earth")
REPO = EARTH / "BeamNG.Earth"
TEXCONV = EARTH / "tools" / "texconv.exe"
MOD = Path(r"K:\SteamLibrary\steamapps\common\beamNG.drive.mods\current\mods\unpacked\beamng_earth")
LOD2 = MOD / r"levels\beamng_earth\art\shapes\vilnius_lod2"
LM_DIR = LOD2 / "landmarks"
DAE_2_1 = LOD2 / "vilnius_chunk250__2_-1.dae"
SRC_ATLAS_DDS = LOD2 / r"textures\baked\vilnius_baked250__2_-1.color.dds"
OUT_PLOTS = REPO / "tmp" / "debug_plots" / "gediminas_fix"

sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "tools"))
import vilnius_landmark_models as vlm
import neris_corridor as nc

TEX_SIZE = 1024
MAT_NAME = "ged_masonry_tex"


def register_materials():
    if MAT_NAME not in vlm.MATERIALS:
        vlm.MATERIALS[MAT_NAME] = ([1.0, 1.0, 1.0, 1.0], 1.0, 0.0)
    if MAT_NAME not in vlm.MAT_NAMES:
        vlm.MAT_NAMES.append(MAT_NAME)


def sample_grid_z(gx: float, gy: float) -> float:
    lat = vlm.ORIGIN_LAT + math.degrees(gy / 6378137.0)
    lon = vlm.ORIGIN_LON + math.degrees(gx / (6378137.0 * math.cos(math.radians(vlm.ORIGIN_LAT))))
    z = nc.sample_localdem_z(lat, lon)
    return float(z) if math.isfinite(z) else 137.0


def measure_west_tower_and_brick_rgb():
    """Extract intact West Tower center, circumradius, orientation, and median brick RGB."""
    OUT_PLOTS.mkdir(parents=True, exist_ok=True)
    tree = ET.parse(str(DAE_2_1))
    root = tree.getroot()
    ns = {"c": "http://www.collada.org/2005/11/COLLADASchema"}

    float_arrays = {}
    for src in root.findall(".//c:source", ns):
        sid = src.attrib.get("id", "")
        fa = src.find("c:float_array", ns)
        if fa is not None and fa.text:
            float_arrays[sid] = np.fromstring(fa.text, sep=" ", dtype=np.float64)

    pts = []
    for sid, arr in float_arrays.items():
        if "positions" in sid:
            p = arr.reshape(-1, 3)
            m = (p[:, 0] >= 695.0) & (p[:, 0] <= 730.0) & (p[:, 1] >= -60.0) & (p[:, 1] <= -25.0) & (p[:, 2] >= 146.0)
            if m.any():
                pts.append(p[m])
    up = np.vstack(pts)
    tx = float(0.5 * (up[:, 0].min() + up[:, 0].max()))
    ty = float(0.5 * (up[:, 1].min() + up[:, 1].max()))
    r = np.hypot(up[:, 0] - tx, up[:, 1] - ty)
    r_tower = float(np.percentile(r, 92))
    # Fit octagonal corner orientation (maximize cos(8*(ang - off)) for outer corner vertices)
    outer = up[r >= np.percentile(r, 75)]
    angs = np.arctan2(outer[:, 1] - ty, outer[:, 0] - tx)
    best_off, best_score = 0.0, -1e9
    for k in range(36):
        off = k * (math.pi / 4.0) / 36.0
        score = float(np.sum(np.cos(8.0 * (angs - off))))
        if score > best_score:
            best_score, best_off = score, off
    print(f"[MEASURE] West Tower intact: center=({tx:.2f}, {ty:.2f}), R_tower={r_tower:.2f}m, angle_off={math.degrees(best_off):.1f}deg")

    # Decode vilnius_baked250__2_-1.color.dds to sample authentic West Tower brick RGB
    brick_rgb = np.array([152.0, 96.0, 74.0], dtype=np.float32)
    if SRC_ATLAS_DDS.exists() and TEXCONV.exists():
        cmd = [str(TEXCONV), "-ft", "png", "-y", "-o", str(OUT_PLOTS), str(SRC_ATLAS_DDS)]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode == 0:
            src_png = OUT_PLOTS / (SRC_ATLAS_DDS.stem + ".png")
            img = np.asarray(Image.open(src_png).convert("RGB"), dtype=np.float32)
            # Sample reddish-terracotta brick pixels from atlas
            r_c, g_c, b_c = img[:, :, 0], img[:, :, 1], img[:, :, 2]
            is_brick = (r_c > 105) & (r_c < 205) & (r_c > g_c + 18) & (g_c > b_c + 5)
            if is_brick.sum() > 200:
                brick_rgb = np.median(img[is_brick], axis=0)
            print(f"[MEASURE] Sampled West Tower brick RGB: {brick_rgb.round(1).tolist()}")

    return tx, ty, r_tower, best_off, up, brick_rgb


def bake_masonry_pbr_textures(brick_rgb: np.ndarray):
    """Generate 1024x1024 weathered Gothic red-brick (bottom half v in [0, 0.5]) + fieldstone/rubble (top half v in [0.5, 1.0]) DDS maps."""
    N = TEX_SIZE
    half = N // 2
    rng = np.random.default_rng(7502)

    albedo = np.zeros((N, N, 3), dtype=np.float32)
    rough = np.full((N, N), 228.0, dtype=np.float32)  # ~0.89 matte masonry
    height = np.full((N, N), 128.0, dtype=np.float32)

    # --- Top half in image (rows 0..half-1 -> v in [0.5, 1.0]): Medieval fieldstone / rubble plinth ---
    stone_base = np.array([138.0, 130.0, 118.0], dtype=np.float32)
    mortar_col = np.array([168.0, 162.0, 148.0], dtype=np.float32)
    albedo[0:half, :, :] = mortar_col
    height[0:half, :] = 92.0
    # Draw irregular coursed fieldstone blocks
    y = 4
    row_i = 0
    while y < half - 8:
        bh = int(rng.integers(24, 38))
        x = int((row_i % 2) * 18)
        while x < N - 6:
            bw = int(rng.integers(32, 62))
            x1 = min(N - 2, x + bw)
            y1 = min(half - 2, y + bh)
            tint = rng.uniform(0.76, 1.18)
            warm = rng.uniform(-10.0, 14.0)
            col = np.clip(stone_base * tint + np.array([warm, warm * 0.4, -warm * 0.3]), 65, 195)
            albedo[y + 3:y1 - 2, x + 3:x1 - 2, :] = col
            height[y + 3:y1 - 2, x + 3:x1 - 2] = rng.uniform(145.0, 185.0)
            rough[y + 3:y1 - 2, x + 3:x1 - 2] = rng.uniform(216.0, 240.0)
            x += bw + 4
        y += bh + 4
        row_i += 1

    # --- Bottom half in image (rows half..N-1 -> v in [0.0, 0.5]): Weathered Gothic red brick ---
    albedo[half:N, :, :] = mortar_col * 0.92
    height[half:N, :] = 96.0
    bh = 16
    bw = 38
    row_i = 0
    for y in range(half + 2, N - 4, bh + 3):
        x_off = (row_i % 2) * (bw // 2)
        for x in range(-x_off, N, bw + 3):
            x0, x1 = max(0, x + 2), min(N, x + bw)
            y0, y1 = max(half, y + 2), min(N, y + bh)
            if x1 <= x0 or y1 <= y0:
                continue
            tint = rng.uniform(0.78, 1.15)
            col = np.clip(brick_rgb * tint + rng.uniform(-8, 8, 3), 55, 210)
            albedo[y0:y1, x0:x1, :] = col
            height[y0:y1, x0:x1] = rng.uniform(150.0, 175.0)
            rough[y0:y1, x0:x1] = rng.uniform(215.0, 242.0)  # 0.84 - 0.95
        row_i += 1

    # Add organic weathering noise + subtle ground-contact grime near bottom of each band
    grain = rng.normal(0.0, 6.0, (N, N, 1)).astype(np.float32)
    low = np.asarray(Image.fromarray(np.clip(128 + rng.normal(0, 32, (64, 64)), 0, 255).astype(np.uint8)).resize((N, N), Image.BICUBIC), dtype=np.float32) - 128.0
    albedo = np.clip(albedo + grain + low[:, :, None] * 0.22, 0, 255)
    rough = np.clip(rough + low * 0.08, 214.0, 243.0)  # strictly 0.84 - 0.95

    # Tangent-space normal map from height
    gx = np.zeros_like(height)
    gy = np.zeros_like(height)
    gx[:, 1:-1] = (height[:, 2:] - height[:, :-2]) * 0.5
    gy[1:-1, :] = (height[2:, :] - height[:-2, :]) * 0.5
    s = 0.025
    nx, ny, nz = -gx * s, -gy * s, np.ones_like(height)
    inv_l = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz)
    nrm = np.stack([
        np.clip((nx * inv_l * 0.5 + 0.5) * 255.0, 0, 255),
        np.clip((ny * inv_l * 0.5 + 0.5) * 255.0, 0, 255),
        np.clip((nz * inv_l * 0.5 + 0.5) * 255.0, 0, 255),
    ], axis=-1).astype(np.uint8)

    p_alb = OUT_PLOTS / "gediminas_hilltop_albedo.png"
    p_nrm = OUT_PLOTS / "gediminas_hilltop_normal.png"
    p_rgh = OUT_PLOTS / "gediminas_hilltop_roughness.png"
    Image.fromarray(albedo.astype(np.uint8)).save(str(p_alb))
    Image.fromarray(nrm).save(str(p_nrm))
    Image.fromarray(rough.astype(np.uint8)).save(str(p_rgh))

    for src_p, fmt in [
        (p_alb, "BC7_UNORM_SRGB"),
        (p_nrm, "BC5_UNORM"),
        (p_rgh, "BC4_UNORM"),
    ]:
        cmd = [str(TEXCONV), "-f", fmt, "-m", "0", "-y", "-o", str(LM_DIR), str(src_p)]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"texconv failed for {src_p.name}: {r.stderr or r.stdout}")
        dds_p = LM_DIR / (src_p.stem + ".dds")
        assert dds_p.exists() and dds_p.stat().st_size > 0
        print(f"[DDS] Wrote {dds_p.name} ({dds_p.stat().st_size} bytes, {fmt})")

    return albedo.astype(np.uint8)


class ComponentTracker:
    def __init__(self, mesh: vlm.Mesh):
        self.mesh = mesh
        self.components = []

    def _emit_tri(self, p0, p1, p2, uv0, uv1, uv2, c_verts, c_tris):
        self.mesh._add([p0, p1, p2], [(0, 1, 2)], MAT_NAME, uv=[uv0, uv1, uv2])
        i0 = len(c_verts)
        c_verts.extend([p0, p1, p2])
        c_tris.append([i0, i0 + 1, i0 + 2])

    def add_closed_frustum(self, cx, cy, r_bot, r_top, z_bot, z_top, n_sides, angle_off, band="stone"):
        v0, v1 = (0.52, 0.98) if band == "stone" else (0.02, 0.48)
        angs = [angle_off + 2.0 * math.pi * i / n_sides for i in range(n_sides)]
        bot = [[cx + r_bot * math.cos(a), cy + r_bot * math.sin(a), z_bot] for a in angs]
        top = [[cx + r_top * math.cos(a), cy + r_top * math.sin(a), z_top] for a in angs]
        c_verts, c_tris = [], []
        for i in range(n_sides):
            j = (i + 1) % n_sides
            u0, u1 = (i / n_sides) * 2.0, ((i + 1) / n_sides) * 2.0
            self._emit_tri(bot[i], bot[j], top[j], (u0, v0), (u1, v0), (u1, v1), c_verts, c_tris)
            self._emit_tri(bot[i], top[j], top[i], (u0, v0), (u1, v1), (u0, v1), c_verts, c_tris)
        c_bot, c_top = [cx, cy, z_bot], [cx, cy, z_top]
        for i in range(n_sides):
            j = (i + 1) % n_sides
            self._emit_tri(c_bot, bot[j], bot[i], (0.5, v0), (0.5, v0), (0.5, v0), c_verts, c_tris)
            self._emit_tri(c_top, top[i], top[j], (0.5, v1), (0.5, v1), (0.5, v1), c_verts, c_tris)
        self.components.append((np.array(c_verts, dtype=np.float64), np.array(c_tris, dtype=np.int32)))

    def add_wall_segment(self, p0, p1, thickness: float, z_bot: float, z_top: float, band="brick"):
        v0, v1 = (0.52, 0.98) if band == "stone" else (0.02, 0.48)
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        L = math.hypot(dx, dy)
        if L < 0.2:
            return
        u_dir = np.array([dx / L, dy / L, 0.0])
        v_dir = np.array([-dy / L, dx / L, 0.0])
        w_dir = np.array([0.0, 0.0, 1.0])
        c = np.array([0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1]), 0.5 * (z_bot + z_top)])
        hu, hv, hw = 0.5 * L, 0.5 * thickness, 0.5 * (z_top - z_bot)
        u, v, w = u_dir * hu, v_dir * hv, w_dir * hw
        pts = [
            (c - u - v - w).tolist(), (c + u - v - w).tolist(),
            (c + u + v - w).tolist(), (c - u + v - w).tolist(),
            (c - u - v + w).tolist(), (c + u - v + w).tolist(),
            (c + u + v + w).tolist(), (c - u + v + w).tolist(),
        ]
        faces = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (2, 3, 7, 6), (0, 4, 7, 3), (1, 2, 6, 5)]
        u_rep = max(1.0, L / 6.0)
        c_verts, c_tris = [], []
        for a, b, d, e in faces:
            self._emit_tri(pts[a], pts[b], pts[d], (0.0, v0), (u_rep, v0), (u_rep, v1), c_verts, c_tris)
            self._emit_tri(pts[a], pts[d], pts[e], (0.0, v0), (u_rep, v1), (0.0, v1), c_verts, c_tris)
        self.components.append((np.array(c_verts, dtype=np.float64), np.array(c_tris, dtype=np.int32)))


def build_gediminas_meshes(tx, ty, r_tower, angle_off):
    vis = vlm.Mesh()
    col = vlm.Mesh()
    ct = ComponentTracker(vis)
    ct_col = ComponentTracker(col)

    # Sample terrain around West Tower
    tz_ring = [sample_grid_z(tx + (r_tower + 1.0) * math.cos(a), ty + (r_tower + 1.0) * math.sin(a))
               for a in np.linspace(0, 2 * math.pi, 16, endpoint=False)]
    min_tz = float(min(tz_ring))
    z_plinth_bot = min_tz - 3.5  # strictly <= min_local_terrain_z - 3.5 m

    # 1. Tightly fitted battered octagonal West Tower foundation plinth (zero oversized slab, >= 0.18 m radial clearance)
    r_top = r_tower + 0.18
    r_bot = r_tower + 1.15
    ct.add_closed_frustum(tx, ty, r_bot, r_top, z_plinth_bot, 144.6, n_sides=8, angle_off=angle_off, band="stone")
    ct.add_closed_frustum(tx, ty, r_top + 0.25, r_top + 0.18, 143.8, 144.6, n_sides=8, angle_off=angle_off, band="stone")
    ct_col.add_closed_frustum(tx, ty, r_bot, r_top, z_plinth_bot, 144.6, n_sides=8, angle_off=angle_off, band="stone")

    # 2. Open-topped Upper Castle Palace Ruins (eastern plateau ridge, roofless Gothic brick walls)
    palace_walls = [
        # (p0, p1, thickness, height_above_ground)
        ((736.0, -43.0), (760.0, -37.0), 1.6, 7.2),  # South palace wall
        ((760.0, -37.0), (755.0, -18.0), 1.6, 7.6),  # East gable ruin wall
        ((755.0, -18.0), (732.0, -24.0), 1.6, 6.8),  # North palace wall
        ((732.0, -24.0), (736.0, -43.0), 1.6, 6.2),  # West courtyard wall (lower ruin)
        # Interior dividing ruin wall
        ((746.0, -40.5), (742.5, -21.5), 1.3, 5.4),
    ]
    for p0, p1, th, h in palace_walls:
        z_g = min(sample_grid_z(*p0), sample_grid_z(*p1))
        ct.add_wall_segment(p0, p1, th, z_g - 2.5, z_g + h, band="brick")
        ct_col.add_wall_segment(p0, p1, th, z_g - 2.5, z_g + h, band="brick")

    # 3. Defensive Perimeter Retaining Walls following the hilltop ridge (leaving paths open)
    perim_walls = [
        ((715.0, -52.0), (736.0, -46.0), 1.6, 3.0),  # South-west retaining wall
        ((714.0, -34.0), (731.0, -23.0), 1.5, 2.8),  # North-west retaining wall
        ((736.0, -46.0), (762.0, -39.0), 1.5, 2.6),  # South-east outer terrace wall
    ]
    for p0, p1, th, h in perim_walls:
        z_g = min(sample_grid_z(*p0), sample_grid_z(*p1))
        ct.add_wall_segment(p0, p1, th, z_g - 2.5, z_g + h, band="stone")
        ct_col.add_wall_segment(p0, p1, th, z_g - 2.5, z_g + h, band="stone")

    return vis, col, ct, min_tz


def verify_watertight_and_colmesh(ct: ComponentTracker, P_vis: np.ndarray, P_col: np.ndarray):
    total_open = 0
    inward_comps = 0
    for ci, (verts, tris) in enumerate(ct.components):
        q = np.round(verts * 10000.0).astype(np.int64)
        _, inv = np.unique(q, axis=0, return_inverse=True)
        t_w = inv[tris]
        edge_counts = {}
        for a, b, c in t_w:
            if a == b or b == c or c == a:
                continue
            for u, v in ((a, b), (b, c), (c, a)):
                key = (min(u, v), max(u, v))
                edge_counts[key] = edge_counts.get(key, 0) + 1
        total_open += sum(1 for cnt in edge_counts.values() if cnt != 2)

        ctr = verts.mean(axis=0)
        p0, p1, p2 = verts[tris[:, 0]] - ctr, verts[tris[:, 1]] - ctr, verts[tris[:, 2]] - ctr
        vol = float(np.sum(np.einsum("ij,ij->i", p0, np.cross(p1, p2))) / 6.0)
        if vol <= 0.0:
            inward_comps += 1

    bbox_delta = float(max(
        np.max(np.abs(P_col.min(axis=0) - P_vis.min(axis=0))),
        np.max(np.abs(P_col.max(axis=0) - P_vis.max(axis=0))),
    ))
    print(f"[GATE] Watertightness: components={len(ct.components)}, open_boundary_edges={total_open}, inward_components={inward_comps}, col_bbox_delta={bbox_delta:.3f}m")
    assert total_open == 0
    assert inward_comps == 0
    assert bbox_delta <= 0.30, f"ColMesh bbox delta {bbox_delta:.3f}m > 0.30m!"


def render_zbuffer_preview(P, T, UV, albedo_img, tower_up):
    """Real per-pixel float32 Z-buffer rasterizer (vectorized NumPy per-triangle bbox)."""
    W, H = 760, 620
    AH, AW, _ = albedo_img.shape
    light = np.array([0.45, -0.60, 0.66])
    light /= np.linalg.norm(light)

    def rasterize(cam, target, f_px):
        fwd = target - cam
        fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
        right /= np.linalg.norm(right)
        up = np.cross(right, fwd)

        img = np.full((H, W, 3), [205, 225, 245], dtype=np.uint8)
        zbuf = np.full((H, W), np.inf, dtype=np.float32)

        # Project all vertices
        rel = P - cam[None, :]
        dz = rel @ fwd
        sx = W * 0.5 + ((rel @ right) / np.maximum(dz, 0.1)) * f_px
        sy = H * 0.5 - ((rel @ up) / np.maximum(dz, 0.1)) * f_px

        for ti in range(len(T)):
            i0, i1, i2 = T[ti]
            z0, z1, z2 = dz[i0], dz[i1], dz[i2]
            if z0 <= 1.0 or z1 <= 1.0 or z2 <= 1.0:
                continue
            v0, v1, v2 = P[i0], P[i1], P[i2]
            n = np.cross(v1 - v0, v2 - v0)
            nn = np.linalg.norm(n)
            if nn < 1e-8:
                continue
            n /= nn
            if np.dot(n, cam - (v0 + v1 + v2) / 3.0) <= 0.0:
                continue

            x0, y0 = sx[i0], sy[i0]
            x1, y1 = sx[i1], sy[i1]
            x2, y2 = sx[i2], sy[i2]
            xmin = max(0, int(math.floor(min(x0, x1, x2))))
            xmax = min(W - 1, int(math.ceil(max(x0, x1, x2))))
            ymin = max(0, int(math.floor(min(y0, y1, y2))))
            ymax = min(H - 1, int(math.ceil(max(y0, y1, y2))))
            if xmax < xmin or ymax < ymin:
                continue

            denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
            if abs(denom) < 1e-6:
                continue

            xs = np.arange(xmin, xmax + 1, dtype=np.float32)[None, :]
            ys = np.arange(ymin, ymax + 1, dtype=np.float32)[:, None]
            w0 = ((y1 - y2) * (xs - x2) + (x2 - x1) * (ys - y2)) / denom
            w1 = ((y2 - y0) * (xs - x2) + (x0 - x2) * (ys - y2)) / denom
            w2 = 1.0 - w0 - w1
            inside = (w0 >= 0.0) & (w1 >= 0.0) & (w2 >= 0.0)
            if not inside.any():
                continue

            z_pix = w0 * z0 + w1 * z1 + w2 * z2
            sub_z = zbuf[ymin:ymax + 1, xmin:xmax + 1]
            vis_m = inside & (z_pix < sub_z)
            if not vis_m.any():
                continue
            sub_z[vis_m] = z_pix[vis_m]

            # Sample albedo texture
            u_m = float(np.mean(UV[T[ti], 0])) % 1.0
            v_m = float(np.clip(np.mean(UV[T[ti], 1]), 0.0, 1.0))
            base_c = albedo_img[min(AH - 1, max(0, int((1.0 - v_m) * (AH - 1)))),
                                min(AW - 1, max(0, int(u_m * (AW - 1))))]
            shade = 0.42 + 0.58 * max(0.0, float(np.dot(n, light)))
            col = np.clip(base_c * shade, 0, 255).astype(np.uint8)
            sub_img = img[ymin:ymax + 1, xmin:xmax + 1]
            sub_img[vis_m] = col

        # Overlay intact photogrammetry West Tower vertices as dark terracotta dots
        trel = tower_up - cam[None, :]
        tdz = trel @ fwd
        ok = tdz > 1.0
        tsx = (W * 0.5 + ((trel[ok] @ right) / tdz[ok]) * f_px).astype(np.int32)
        tsy = (H * 0.5 - ((trel[ok] @ up) / tdz[ok]) * f_px).astype(np.int32)
        inb = (tsx >= 1) & (tsx < W - 1) & (tsy >= 1) & (tsy < H - 1)
        for px, py in zip(tsx[inb], tsy[inb]):
            img[py - 1:py + 2, px - 1:px + 2] = [168, 72, 48]
        return Image.fromarray(img)

    ctr = np.array([732.0, -35.0, 140.0])
    im1 = rasterize(np.array([665.0, -95.0, 158.0]), ctr, 680.0)
    im2 = rasterize(np.array([732.0, -115.0, 141.0]), ctr, 780.0)

    out = Image.new("RGB", (W * 2 + 20, H + 40), (240, 244, 248))
    out.paste(im1, (0, 40))
    out.paste(im2, (W + 20, 40))
    d = ImageDraw.Draw(out)
    d.text((12, 12), "Gediminas Hilltop — 3/4 Z-Buffer View (Plinth + Palace Ruins + Retaining Walls + Intact Tower Pts)", fill=(20, 25, 35))
    d.text((W + 32, 12), "South Elevation Z-Buffer View (Seated -3.5m / -2.5m below terrain)", fill=(20, 25, 35))
    p_out = OUT_PLOTS / "gediminas_preview.png"
    out.save(str(p_out))
    print(f"[PREVIEW] Real per-pixel Z-buffer render: {p_out}")
    return p_out


def update_materials_and_manifest(P: np.ndarray):
    mat_p = LM_DIR / "vilnius_landmark_models.materials.json"
    mats = json.loads(mat_p.read_text(encoding="utf-8"))
    base_vfs = "/levels/beamng_earth/art/shapes/vilnius_lod2/landmarks"
    mats[MAT_NAME] = {
        "name": MAT_NAME,
        "mapTo": MAT_NAME,
        "class": "Material",
        "persistentId": f"vilnius-lm-{MAT_NAME}",
        "version": 1.5,
        "Stages": [
            {
                "baseColorMap": f"{base_vfs}/gediminas_hilltop_albedo.dds",
                "normalMap": f"{base_vfs}/gediminas_hilltop_normal.dds",
                "roughnessMap": f"{base_vfs}/gediminas_hilltop_roughness.dds",
                "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                "roughnessFactor": 1.0,
                "metallicFactor": 0.0,
                "useAnisotropic": True,
            }
        ],
    }
    mat_p.write_text(json.dumps(mats, indent=2), encoding="utf-8")
    assert MAT_NAME in mats

    man_p = LOD2 / "landmarks_manifest.json"
    man = json.loads(man_p.read_text(encoding="utf-8"))
    lo = P[:, :2].min(0) - 5.0
    hi = P[:, :2].max(0) + 5.0
    size = float(max(hi - lo))
    entry = {
        "id": "gediminas_hilltop",
        "file": "landmarks/gediminas_hilltop.cdae",
        "origin_m": [round(float(lo[0]), 2), round(float(lo[1]), 2)],
        "size_m": round(size, 2),
        "collide": True,
        "version": 1,
    }
    by_id = {e["id"]: e for e in man.get("landmarks", [])}
    by_id["gediminas_hilltop"] = entry
    man["landmarks"] = list(by_id.values())
    man_p.write_text(json.dumps(man, indent=2), encoding="utf-8")
    print(f"[MANIFEST] Updated {man_p.name}: {entry}")


def main():
    t0 = time.time()
    register_materials()
    tx, ty, r_tower, angle_off, tower_up, brick_rgb = measure_west_tower_and_brick_rgb()
    albedo_img = bake_masonry_pbr_textures(brick_rgb)
    vis, col, ct, min_tz = build_gediminas_meshes(tx, ty, r_tower, angle_off)
    P, T, M, UV = vis.arrays()
    P_col, T_col, _, _ = col.arrays()

    # Bounds gate
    min_x, max_x = float(P[:, 0].min()), float(P[:, 0].max())
    min_y, max_y = float(P[:, 1].min()), float(P[:, 1].max())
    min_z, max_z = float(P[:, 2].min()), float(P[:, 2].max())
    print(f"[BOUNDS] X=[{min_x:.2f}, {max_x:.2f}], Y=[{min_y:.2f}, {max_y:.2f}], Z=[{min_z:.2f}, {max_z:.2f}] (min_tz={min_tz:.2f}m)")
    assert 695.0 <= min_x and max_x <= 775.0
    assert -65.0 <= min_y and max_y <= 5.0
    assert min_z <= min_tz - 2.5

    verify_watertight_and_colmesh(ct, P, P_col)

    data = vlm.encode_shape(vis, col)
    out_cdae = LM_DIR / "gediminas_hilltop.cdae"
    out_cdae.write_bytes(data)
    print(f"[CDAE] Wrote {out_cdae} ({len(data)} bytes, vis_tris={len(T)}, col_tris={len(T_col)})")

    update_materials_and_manifest(P)
    render_zbuffer_preview(P, T, UV, albedo_img, tower_up)
    print(f"\nALL GEDIMINAS GATES PASSED in {time.time() - t0:.2f}s.")


if __name__ == "__main__":
    main()
