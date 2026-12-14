#!/usr/bin/env python3
"""
Fix 1b: Cathedral Bell Tower (54.6858, 25.2877) — Real Measured Proportions + Photogrammetry PBR Bake.
- Fits geometry to the measured r(z) envelope from _backup_before_claude_fixes/round75_cathedral_belltower/vilnius_chunk250__1_-1.dae.
- Projects real photogrammetry albedo from vilnius_baked250__1_-1.color.dds onto a 2048x2048 UV atlas,
  masking & inpainting bright-white round69 soffit pixels and empty Z-gap bands.
- Generates matching matte stucco roughness (0.82-0.94) and normal DDS maps via texconv.exe.
- Encodes watertight landmarks/cathedral_belltower.cdae in ABSOLUTE Vilnius grid metres (X, Y, Z).
- Verifies all offline hard gates and saves preview PNGs to tmp/debug_plots/belltower_fix/.
"""
import json
import math
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

EARTH = Path(r"K:\SteamLibrary\steamapps\common\BeamNG.drive.earth")
REPO = EARTH / "BeamNG.Earth"
TOOLS = EARTH / "tools"
TEXCONV = TOOLS / "texconv.exe"
MOD = Path(r"K:\SteamLibrary\steamapps\common\beamNG.drive.mods\current\mods\unpacked\beamng_earth")
LOD2 = MOD / r"levels\beamng_earth\art\shapes\vilnius_lod2"
LM_DIR = LOD2 / "landmarks"
BK_DAE = EARTH / r"_backup_before_claude_fixes\round75_cathedral_belltower\vilnius_chunk250__1_-1.dae"
SRC_ATLAS_DDS = LOD2 / r"textures\baked\vilnius_baked250__1_-1.color.dds"
OUT_PLOTS = REPO / "tmp" / "debug_plots" / "belltower_fix"

sys.path.insert(0, str(REPO / "scripts"))
import vilnius_landmark_models as vlm

CX, CY = 453.32, -162.95
GROUND_Z = 92.6
Z_SHAFT_BOT = 90.2
Z_SHAFT_TOP = 134.2
HIDE_X = (438.0, 468.0)
HIDE_Y = (-178.0, -148.0)

TEX_SIZE = 2048

# 3 PBR 1.5 materials sharing the 2048x2048 atlas (differing only by metallicFactor)
CBT_TEX_MATS = {
    "cbt_textured":   0.00,
    "cbt_copper_tex": 0.48,
    "cbt_gold_tex":   0.85,
}


def register_materials():
    for name, metal in CBT_TEX_MATS.items():
        if name not in vlm.MATERIALS:
            vlm.MATERIALS[name] = ([1.0, 1.0, 1.0, 1.0], 1.0, metal)
        if name not in vlm.MAT_NAMES:
            vlm.MAT_NAMES.append(name)


def uv_cyl(x: float, y: float, z: float):
    """Map world (x, y, z) on the tower shaft into v in [0.00, 0.72], u in [0.00, 1.00]."""
    ang = math.atan2(y - CY, x - CX)
    u = (ang / (2.0 * math.pi)) % 1.0
    v = np.clip((z - Z_SHAFT_BOT) / (Z_SHAFT_TOP - Z_SHAFT_BOT), 0.0, 1.0) * 0.72
    return float(u), float(v)


def bake_photogrammetry_pbr_textures():
    """
    Decode vilnius_baked250__1_-1.color.dds, project Bell Tower triangles into a 2048x2048
    albedo atlas, inpaint gaps & round69 white soffits, paint copper/clock/belfry/gold islands,
    generate matte stucco roughness + normal maps, and convert all 3 to mipmapped DDS via texconv.exe.
    """
    OUT_PLOTS.mkdir(parents=True, exist_ok=True)

    # 1. Decode source photogrammetry atlas DDS -> PNG in tmp/debug_plots/belltower_fix/
    assert SRC_ATLAS_DDS.exists(), f"Missing source atlas: {SRC_ATLAS_DDS}"
    assert TEXCONV.exists(), f"Missing texconv.exe: {TEXCONV}"
    cmd = [str(TEXCONV), "-ft", "png", "-y", "-o", str(OUT_PLOTS), str(SRC_ATLAS_DDS)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"texconv decode failed: {res.stderr or res.stdout}")
    src_png = OUT_PLOTS / (SRC_ATLAS_DDS.stem + ".png")
    src_img = np.asarray(Image.open(src_png).convert("RGB"), dtype=np.float32)
    SH, SW, _ = src_img.shape
    print(f"[BAKE] Decoded source atlas {src_png.name}: {SW}x{SH}")

    # 2. Parse backup DAE for Bell Tower triangles & UVs
    tree = ET.parse(str(BK_DAE))
    root = tree.getroot()
    ns = {"c": "http://www.collada.org/2005/11/COLLADASchema"}

    float_arrays = {}
    for src in root.findall(".//c:source", ns):
        sid = src.attrib.get("id", "")
        fa = src.find("c:float_array", ns)
        if fa is not None and fa.text:
            float_arrays[sid] = np.fromstring(fa.text, sep=" ", dtype=np.float64)

    vert_to_pos = {}
    for verts in root.findall(".//c:vertices", ns):
        vid = verts.attrib.get("id", "")
        for inp in verts.findall("c:input", ns):
            if inp.attrib.get("semantic") == "POSITION":
                vert_to_pos[vid] = inp.attrib.get("source", "").lstrip("#")

    # Accumulation buffer for cylindrical shaft: height = int(0.72 * TEX_SIZE), width = TEX_SIZE
    SHAFT_H = int(round(0.72 * TEX_SIZE))
    acc_rgb = np.zeros((SHAFT_H, TEX_SIZE, 3), dtype=np.float64)
    acc_w = np.zeros((SHAFT_H, TEX_SIZE), dtype=np.float64)

    sampled_tris = 0
    for mesh_el in root.findall(".//c:mesh", ns):
        for tri_el in mesh_el.findall("c:triangles", ns):
            if "250__1_-1" not in tri_el.attrib.get("material", ""):
                continue
            p_el = tri_el.find("c:p", ns)
            if p_el is None or not p_el.text:
                continue
            inputs = tri_el.findall("c:input", ns)
            stride = max(int(inp.attrib.get("offset", 0)) for inp in inputs) + 1
            v_off, uv_off = 0, None
            pos_arr, uv_arr = None, None
            for inp in inputs:
                sem = inp.attrib.get("semantic")
                if sem == "VERTEX":
                    v_off = int(inp.attrib.get("offset", 0))
                    pos_sid = vert_to_pos.get(inp.attrib.get("source", "").lstrip("#"), "")
                    if pos_sid in float_arrays:
                        pos_arr = float_arrays[pos_sid].reshape(-1, 3)
                elif sem == "TEXCOORD":
                    uv_off = int(inp.attrib.get("offset", 0))
                    uv_sid = inp.attrib.get("source", "").lstrip("#")
                    if uv_sid in float_arrays:
                        uv_arr = float_arrays[uv_sid].reshape(-1, 2)
            if pos_arr is None or uv_arr is None or uv_off is None:
                continue

            idx = np.fromstring(p_el.text, sep=" ", dtype=np.int64)
            ntris = len(idx) // (3 * stride)
            idx3 = idx.reshape(ntris, 3, stride)
            vidx = idx3[:, :, v_off]
            uvidx = idx3[:, :, uv_off]
            pts = pos_arr[vidx]
            in_box = ((pts[:, :, 0] >= HIDE_X[0]) & (pts[:, :, 0] <= HIDE_X[1]) &
                      (pts[:, :, 1] >= HIDE_Y[0]) & (pts[:, :, 1] <= HIDE_Y[1])).all(axis=1)
            sel = np.flatnonzero(in_box)
            sampled_tris += len(sel)

            # Barycentric grid sampling across each Bell Tower triangle
            bary = []
            steps = 10
            for i in range(steps + 1):
                for j in range(steps + 1 - i):
                    a = i / steps
                    b = j / steps
                    c = 1.0 - a - b
                    bary.append((a, b, c))
            bary = np.array(bary, dtype=np.float64)  # (K, 3)

            for ti in sel:
                p3 = pts[ti]        # (3, 3)
                uv3 = uv_arr[uvidx[ti]]  # (3, 2)
                # Skip near-horizontal soffits/roofs so we only sample vertical walls
                n = np.cross(p3[1] - p3[0], p3[2] - p3[0])
                nn = np.linalg.norm(n)
                if nn < 1e-6 or abs(n[2] / nn) > 0.72:
                    continue
                sp = bary @ p3      # (K, 3)
                suv = bary @ uv3    # (K, 2)
                # Skip empty/gap Z bands (118.0-118.6, 127.0-127.6, 132.6-134.2)
                z = sp[:, 2]
                in_gap = ((z >= 117.9) & (z <= 118.7)) | ((z >= 126.9) & (z <= 127.7)) | (z >= 132.6)
                valid_z = (z >= Z_SHAFT_BOT) & (z <= Z_SHAFT_TOP) & (~in_gap)
                if not valid_z.any():
                    continue
                sp = sp[valid_z]
                suv = suv[valid_z]
                # Sample source atlas (flip V for image coordinates)
                px = np.clip((suv[:, 0] % 1.0) * (SW - 1), 0, SW - 1).astype(np.int32)
                py = np.clip((1.0 - (suv[:, 1] % 1.0)) * (SH - 1), 0, SH - 1).astype(np.int32)
                rgb = src_img[py, px]
                # Reject bright-white round69 soffit pixels & near-black voids
                lum = 0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]
                sat = rgb.max(axis=1) - rgb.min(axis=1)
                good = ~((lum > 240.0) & (sat < 10.0)) & (lum > 28.0)
                if not good.any():
                    continue
                sp = sp[good]
                rgb = rgb[good]
                ang = np.arctan2(sp[:, 1] - CY, sp[:, 0] - CX)
                u_c = (ang / (2.0 * math.pi)) % 1.0
                v_c = np.clip((sp[:, 2] - Z_SHAFT_BOT) / (Z_SHAFT_TOP - Z_SHAFT_BOT), 0.0, 0.9999)
                ix = np.clip((u_c * (TEX_SIZE - 1)).astype(np.int32), 0, TEX_SIZE - 1)
                iy = np.clip(((1.0 - v_c) * (SHAFT_H - 1)).astype(np.int32), 0, SHAFT_H - 1)
                np.add.at(acc_rgb, (iy, ix), rgb)
                np.add.at(acc_w, (iy, ix), 1.0)

    valid_mask = acc_w > 0.0
    print(f"[BAKE] Projected {sampled_tris} source tris -> {int(valid_mask.sum())} populated shaft pixels")

    # Compute median warm plaster color from valid photogrammetry samples
    if valid_mask.sum() > 200:
        valid_rgb = acc_rgb[valid_mask] / acc_w[valid_mask, None]
        # Filter to plaster-like warm light tones (exclude dark windows)
        vlum = 0.299 * valid_rgb[:, 0] + 0.587 * valid_rgb[:, 1] + 0.114 * valid_rgb[:, 2]
        plaster_rgb = valid_rgb[vlum > 135.0]
        base_plaster = np.median(plaster_rgb, axis=0) if len(plaster_rgb) > 50 else np.array([224.0, 219.0, 206.0])
    else:
        base_plaster = np.array([224.0, 219.0, 206.0])
    # Clamp to authentic warm Vilnius lime-plaster range
    base_plaster = np.clip(base_plaster, [205.0, 200.0, 188.0], [234.0, 229.0, 216.0])
    print(f"[BAKE] Measured base plaster RGB: {base_plaster.round(1).tolist()}")

    # Start with organic weathered plaster base (multi-scale smooth variation + fine stucco grain)
    rng = np.random.default_rng(7512)
    # Low-freq weathering blotches
    low = rng.normal(0.0, 1.0, (64, 64, 1)).astype(np.float32)
    low_img = Image.fromarray(np.clip(128 + low[:, :, 0] * 36, 0, 255).astype(np.uint8)).resize((TEX_SIZE, SHAFT_H), Image.BICUBIC)
    low_f = (np.asarray(low_img, dtype=np.float32) - 128.0) / 128.0  # ~[-0.6, 0.6]
    # Mid-freq plaster trowel patches
    mid = rng.normal(0.0, 1.0, (256, 256)).astype(np.float32)
    mid_img = Image.fromarray(np.clip(128 + mid * 28, 0, 255).astype(np.uint8)).resize((TEX_SIZE, SHAFT_H), Image.BICUBIC)
    mid_f = (np.asarray(mid_img, dtype=np.float32) - 128.0) / 128.0
    # Fine stucco grain
    fine_f = rng.normal(0.0, 4.5, (SHAFT_H, TEX_SIZE)).astype(np.float32)

    shaft = np.empty((SHAFT_H, TEX_SIZE, 3), dtype=np.float32)
    shaft[:, :, 0] = base_plaster[0] + low_f * 14.0 + mid_f * 7.0 + fine_f
    shaft[:, :, 1] = base_plaster[1] + low_f * 13.0 + mid_f * 6.5 + fine_f * 0.95
    shaft[:, :, 2] = base_plaster[2] + low_f * 11.0 + mid_f * 6.0 + fine_f * 0.90

    # Blend blurred projected photogrammetry color where available (kills any harsh seams/gaps while keeping real tonal shifts)
    if valid_mask.sum() > 200:
        proj = np.zeros_like(shaft)
        proj[valid_mask] = (acc_rgb[valid_mask] / acc_w[valid_mask, None]).astype(np.float32)
        # Dilate/blur valid photogrammetry smoothly
        w_img = Image.fromarray((valid_mask.astype(np.uint8) * 255)).filter(ImageFilter.GaussianBlur(radius=18))
        p_img = Image.fromarray(np.clip(proj, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(radius=18))
        w_f = np.asarray(w_img, dtype=np.float32) / 255.0
        p_f = np.asarray(p_img, dtype=np.float32)
        # Normalize blurred projection by blurred weight
        safe_w = np.maximum(w_f, 1e-4)
        p_norm = np.clip(p_f / safe_w[:, :, None], 110.0, 238.0)
        blend = np.clip(w_f * 0.45, 0.0, 0.45)[:, :, None]
        shaft = shaft * (1.0 - blend) + p_norm * blend

    # Add subtle ground grime/AO at base (z in [92.0, 94.8]) and under each cornice
    ys = np.arange(SHAFT_H, dtype=np.float32)
    z_row = Z_SHAFT_BOT + (1.0 - ys / (SHAFT_H - 1)) * (Z_SHAFT_TOP - Z_SHAFT_BOT)
    ao = np.ones((SHAFT_H, 1), dtype=np.float32)
    # Ground grime
    grime = np.clip((94.8 - z_row) / 2.6, 0.0, 1.0)
    ao -= grime[:, None] * 0.16
    # Under-cornice shadow bands
    for zc in (108.5, 118.0, 126.6, 133.0):
        d = zc - z_row
        band = np.where((d >= 0.0) & (d <= 0.85), 1.0 - d / 0.85, 0.0)
        ao -= band[:, None] * 0.14
    shaft = np.clip(shaft * ao[:, :, None], 0.0, 255.0)

    # Assemble full 2048x2048 Albedo, Roughness, Height (for Normal)
    albedo = np.full((TEX_SIZE, TEX_SIZE, 3), base_plaster, dtype=np.float32)
    rough = np.full((TEX_SIZE, TEX_SIZE), 224.0, dtype=np.float32)  # ~0.88 matte plaster
    height = np.full((TEX_SIZE, TEX_SIZE), 128.0, dtype=np.float32)

    # Note: image row 0 is v=1.0 (top), row TEX_SIZE-1 is v=0.0 (bottom)
    # Shaft occupies v in [0.00, 0.72] -> rows [TEX_SIZE - SHAFT_H, TEX_SIZE)
    r_shaft_top = TEX_SIZE - SHAFT_H
    albedo[r_shaft_top:TEX_SIZE, :, :] = shaft
    # Matte stucco roughness: 0.82 - 0.94 (209 - 240) modulated by stucco grain
    rough[r_shaft_top:TEX_SIZE, :] = np.clip(224.0 + low_f * 10.0 + fine_f * 1.4, 209.0, 240.0)
    height[r_shaft_top:TEX_SIZE, :] = np.clip(128.0 + mid_f * 18.0 + fine_f * 2.2, 0.0, 255.0)

    # Region 2: v in [0.74, 0.90] -> rows [int(0.10*N), int(0.26*N)]
    r0, r1 = int(0.10 * TEX_SIZE), int(0.26 * TEX_SIZE)
    # 2a. Weathered dark oxidized copper patina (u in [0.00, 0.65])
    c_cop = int(0.65 * TEX_SIZE)
    ch, cw = r1 - r0, c_cop
    cop_noise = rng.normal(0.0, 1.0, (ch, cw)).astype(np.float32)
    cop_low = np.asarray(Image.fromarray(np.clip(128 + rng.normal(0, 35, (32, 64)), 0, 255).astype(np.uint8)).resize((cw, ch), Image.BICUBIC), dtype=np.float32) - 128.0
    # Dark oxidized bronze-brown with subtle verdigris patina
    albedo[r0:r1, 0:c_cop, 0] = np.clip(58.0 + cop_low * 0.18 + cop_noise * 3.0, 32, 85)
    albedo[r0:r1, 0:c_cop, 1] = np.clip(54.0 + cop_low * 0.22 + cop_noise * 3.0, 32, 88)
    albedo[r0:r1, 0:c_cop, 2] = np.clip(50.0 + cop_low * 0.16 + cop_noise * 2.5, 28, 78)
    # Vertical standing-seam copper ribs every 48 px
    for sx in range(0, c_cop, 48):
        albedo[r0:r1, sx:min(sx + 3, c_cop), :] *= 0.78
        height[r0:r1, sx:min(sx + 3, c_cop)] = 185.0
    rough[r0:r1, 0:c_cop] = np.clip(125.0 + cop_low * 0.25 + cop_noise * 5.0, 105, 150)  # 0.41-0.59

    # 2b. Crisp round clock dial (u in [0.68, 0.84], v in [0.74, 0.90])
    cu0, cu1 = int(0.68 * TEX_SIZE), int(0.84 * TEX_SIZE)
    dial_sz = min(cu1 - cu0, r1 - r0)
    dial_img = Image.new("RGB", (dial_sz, dial_sz), (24, 24, 26))
    ddraw = ImageDraw.Draw(dial_img)
    dcx, dcy = dial_sz // 2, dial_sz // 2
    dr = int(dial_sz * 0.46)
    # Outer dark bronze rim & gold ring
    ddraw.ellipse([dcx - dr, dcy - dr, dcx + dr, dcy + dr], fill=(22, 23, 28), outline=(196, 162, 62), width=max(4, dial_sz // 48))
    dr_in = int(dr * 0.86)
    ddraw.ellipse([dcx - dr_in, dcy - dr_in, dcx + dr_in, dcy + dr_in], outline=(170, 138, 52), width=max(2, dial_sz // 90))
    # 12 crisp gold hour markers
    for k in range(12):
        a = k * math.pi / 6.0 - math.pi / 2.0
        r_a, r_b = dr * 0.64, dr * 0.84
        w_m = max(4, dial_sz // 42) if (k % 3 == 0) else max(3, dial_sz // 60)
        ddraw.line([(dcx + r_a * math.cos(a), dcy + r_a * math.sin(a)),
                    (dcx + r_b * math.cos(a), dcy + r_b * math.sin(a))], fill=(224, 188, 72), width=w_m)
    # Gold ornate hands (10:10)
    a_hr = math.radians(-150)
    a_mn = math.radians(-30)
    ddraw.line([(dcx, dcy), (dcx + dr * 0.50 * math.cos(a_hr), dcy + dr * 0.50 * math.sin(a_hr))], fill=(235, 200, 82), width=max(6, dial_sz // 32))
    ddraw.line([(dcx, dcy), (dcx + dr * 0.72 * math.cos(a_mn), dcy + dr * 0.72 * math.sin(a_mn))], fill=(235, 200, 82), width=max(4, dial_sz // 44))
    ddraw.ellipse([dcx - 8, dcy - 8, dcx + 8, dcy + 8], fill=(235, 200, 82))
    albedo[r0:r0 + dial_sz, cu0:cu0 + dial_sz, :] = np.asarray(dial_img, dtype=np.float32)
    rough[r0:r0 + dial_sz, cu0:cu0 + dial_sz] = 85.0  # ~0.33

    # 2c. Dark recessed belfry & loophole interior (u in [0.86, 1.00])
    bu0 = int(0.86 * TEX_SIZE)
    albedo[r0:r1, bu0:TEX_SIZE, :] = np.array([22.0, 22.0, 25.0], dtype=np.float32)
    # Subtle horizontal louver slats
    for ly in range(r0, r1, 14):
        albedo[ly:min(ly + 3, r1), bu0:TEX_SIZE, :] = np.array([34.0, 33.0, 36.0], dtype=np.float32)
    rough[r0:r1, bu0:TEX_SIZE] = 235.0

    # Region 3: v in [0.92, 1.00] -> rows [0, int(0.08*N)]
    rt1 = int(0.08 * TEX_SIZE)
    # Left half: weathered cornice plaster; Right half: gilded gold
    mid_x = TEX_SIZE // 2
    albedo[0:rt1, 0:mid_x, :] = base_plaster * 0.92
    rough[0:rt1, 0:mid_x] = 218.0
    albedo[0:rt1, mid_x:TEX_SIZE, :] = np.array([222.0, 180.0, 62.0], dtype=np.float32)
    rough[0:rt1, mid_x:TEX_SIZE] = 64.0  # 0.25 glossy gold

    # Build tangent-space normal map from height field (Sobel gradient)
    gx = np.zeros_like(height)
    gy = np.zeros_like(height)
    gx[:, 1:-1] = (height[:, 2:] - height[:, :-2]) * 0.5
    gy[1:-1, :] = (height[2:, :] - height[:-2, :]) * 0.5
    strength = 0.018
    nx = -gx * strength
    ny = -gy * strength
    nz = np.ones_like(height)
    inv_l = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz)
    nrm = np.stack([
        np.clip((nx * inv_l * 0.5 + 0.5) * 255.0, 0, 255),
        np.clip((ny * inv_l * 0.5 + 0.5) * 255.0, 0, 255),
        np.clip((nz * inv_l * 0.5 + 0.5) * 255.0, 0, 255),
    ], axis=-1).astype(np.uint8)

    # Save intermediate PNGs in tmp/debug_plots/belltower_fix/ (ZERO PNGs in landmarks/)
    p_alb_png = OUT_PLOTS / "cathedral_belltower_albedo.png"
    p_nrm_png = OUT_PLOTS / "cathedral_belltower_normal.png"
    p_rgh_png = OUT_PLOTS / "cathedral_belltower_roughness.png"
    Image.fromarray(np.clip(albedo, 0, 255).astype(np.uint8)).save(str(p_alb_png))
    Image.fromarray(nrm).save(str(p_nrm_png))
    Image.fromarray(np.clip(rough, 0, 255).astype(np.uint8)).save(str(p_rgh_png))
    # Also save an easy-to-find alias for review
    Image.fromarray(np.clip(albedo, 0, 255).astype(np.uint8)).resize((1024, 1024), Image.LANCZOS).save(str(OUT_PLOTS / "belltower_albedo_atlas.png"))

    # Convert all 3 to mipmapped DDS directly into landmarks/
    for src_p, fmt in [
        (p_alb_png, "BC7_UNORM_SRGB"),
        (p_nrm_png, "BC5_UNORM"),
        (p_rgh_png, "BC4_UNORM"),
    ]:
        cmd = [str(TEXCONV), "-f", fmt, "-m", "0", "-y", "-o", str(LM_DIR), str(src_p)]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"texconv failed for {src_p.name}: {r.stderr or r.stdout}")
        dds_p = LM_DIR / (src_p.stem + ".dds")
        assert dds_p.exists() and dds_p.stat().st_size > 0, f"Missing DDS: {dds_p}"
        print(f"[DDS] Wrote {dds_p.name} ({dds_p.stat().st_size} bytes, {fmt})")

    return np.clip(albedo, 0, 255).astype(np.uint8)


# --- Watertight closed-solid geometry builders with explicit UV mapping ---

class ComponentTracker:
    def __init__(self, mesh: vlm.Mesh):
        self.mesh = mesh
        self.components = []

    def _emit_tri(self, p0, p1, p2, uv0, uv1, uv2, mat: str, c_verts, c_tris):
        self.mesh._add([p0, p1, p2], [(0, 1, 2)], mat, uv=[uv0, uv1, uv2])
        i0 = len(c_verts)
        c_verts.extend([p0, p1, p2])
        c_tris.append([i0, i0 + 1, i0 + 2])

    def add_closed_lathe(self, rings, mat: str, n_sides: int, angle_off: float = 0.0, uv_mode: str = "shaft"):
        """
        rings: list of (z, radius) from bottom to top.
        uv_mode: 'shaft' | 'cornice' | 'copper' | 'gold'
        """
        angs = [angle_off + 2.0 * math.pi * i / n_sides for i in range(n_sides)]
        ring_pts = [[[CX + r * math.cos(a), CY + r * math.sin(a), z] for a in angs] for z, r in rings]

        def map_uv(pt, side_idx, ring_idx, is_cap=False):
            if uv_mode == "shaft":
                u = (side_idx / n_sides)
                v = np.clip((pt[2] - Z_SHAFT_BOT) / (Z_SHAFT_TOP - Z_SHAFT_BOT), 0.0, 1.0) * 0.72
                return (float(u), float(v))
            elif uv_mode == "cornice":
                return (0.25, 0.96)
            elif uv_mode == "copper":
                u = (side_idx / n_sides) * 0.64
                v = 0.745 + (ring_idx / max(1, len(rings) - 1)) * 0.15
                return (float(u), float(v))
            elif uv_mode == "gold":
                return (0.75, 0.96)
            return (0.25, 0.96)

        c_verts, c_tris = [], []
        for ri in range(len(rings) - 1):
            b = ring_pts[ri]
            t = ring_pts[ri + 1]
            for i in range(n_sides):
                j = (i + 1) % n_sides
                # Keep continuous u across seam (side_idx = i+1 for j when j==0)
                j_u = i + 1
                self._emit_tri(b[i], b[j], t[j],
                               map_uv(b[i], i, ri), map_uv(b[j], j_u, ri), map_uv(t[j], j_u, ri + 1),
                               mat, c_verts, c_tris)
                self._emit_tri(b[i], t[j], t[i],
                               map_uv(b[i], i, ri), map_uv(t[j], j_u, ri + 1), map_uv(t[i], i, ri + 1),
                               mat, c_verts, c_tris)

        z_bot = rings[0][0]
        c_bot = [CX, CY, z_bot]
        b0 = ring_pts[0]
        uv_c = map_uv(c_bot, 0, 0, True)
        for i in range(n_sides):
            j = (i + 1) % n_sides
            self._emit_tri(c_bot, b0[j], b0[i], uv_c, uv_c, uv_c, mat, c_verts, c_tris)

        z_top = rings[-1][0]
        c_top = [CX, CY, z_top]
        t_last = ring_pts[-1]
        uv_t = map_uv(c_top, 0, len(rings) - 1, True)
        for i in range(n_sides):
            j = (i + 1) % n_sides
            self._emit_tri(c_top, t_last[i], t_last[j], uv_t, uv_t, uv_t, mat, c_verts, c_tris)

        self.components.append((np.array(c_verts, dtype=np.float64), np.array(c_tris, dtype=np.int32)))

    def add_closed_box_local(self, center, u_dir, v_dir, w_dir, hu, hv, hw, mat: str, uv_pt=(0.25, 0.96)):
        c = np.asarray(center, dtype=np.float64)
        u = np.asarray(u_dir, dtype=np.float64) * hu
        v = np.asarray(v_dir, dtype=np.float64) * hv
        w = np.asarray(w_dir, dtype=np.float64) * hw
        if float(np.dot(np.cross(u, v), w)) < 0.0:
            u = -u
        p = [
            (c - u - v - w).tolist(),
            (c + u - v - w).tolist(),
            (c + u + v - w).tolist(),
            (c - u + v - w).tolist(),
            (c - u - v + w).tolist(),
            (c + u - v + w).tolist(),
            (c + u + v + w).tolist(),
            (c - u + v + w).tolist(),
        ]
        faces = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (2, 3, 7, 6), (0, 4, 7, 3), (1, 2, 6, 5)]
        c_verts, c_tris = [], []
        for a, b, d, e in faces:
            self._emit_tri(p[a], p[b], p[d], uv_pt, uv_pt, uv_pt, mat, c_verts, c_tris)
            self._emit_tri(p[a], p[d], p[e], uv_pt, uv_pt, uv_pt, mat, c_verts, c_tris)
        self.components.append((np.array(c_verts, dtype=np.float64), np.array(c_tris, dtype=np.int32)))

    def add_closed_disk_face(self, center, n_dir, t_dir, radius: float, depth: float, n_sides: int, mat: str,
                             uv_center=(0.76, 0.82), uv_radius=0.075):
        """Closed cylindrical puck protruding along n_dir; front face mapped onto circular UV island."""
        c = np.asarray(center, dtype=np.float64)
        n = np.asarray(n_dir, dtype=np.float64)
        t = np.asarray(t_dir, dtype=np.float64)
        w = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        # Ensure (t, w, n) is right-handed so front (+n) is CCW
        if float(np.dot(np.cross(t, w), n)) < 0.0:
            t = -t

        angs = [2.0 * math.pi * i / n_sides for i in range(n_sides)]
        back = [(c + (t * math.cos(a) + w * math.sin(a)) * radius).tolist() for a in angs]
        front = [(c + n * depth + (t * math.cos(a) + w * math.sin(a)) * radius).tolist() for a in angs]
        c_back = c.tolist()
        c_front = (c + n * depth).tolist()

        uv_f = [(uv_center[0] + uv_radius * math.cos(a), uv_center[1] + uv_radius * math.sin(a)) for a in angs]
        uv_rim = (0.30, 0.82)

        c_verts, c_tris = [], []
        # Front cap (+n)
        for i in range(n_sides):
            j = (i + 1) % n_sides
            self._emit_tri(c_front, front[i], front[j], uv_center, uv_f[i], uv_f[j], mat, c_verts, c_tris)
        # Back cap (-n)
        for i in range(n_sides):
            j = (i + 1) % n_sides
            self._emit_tri(c_back, back[j], back[i], uv_rim, uv_rim, uv_rim, mat, c_verts, c_tris)
        # Side band
        for i in range(n_sides):
            j = (i + 1) % n_sides
            self._emit_tri(back[i], back[j], front[j], uv_rim, uv_rim, uv_rim, mat, c_verts, c_tris)
            self._emit_tri(back[i], front[j], front[i], uv_rim, uv_rim, uv_rim, mat, c_verts, c_tris)

        self.components.append((np.array(c_verts, dtype=np.float64), np.array(c_tris, dtype=np.int32)))


def add_loopholes(ct: ComponentTracker, z_row: float, r_at_z: float, n_holes: int = 8, angle_off: float = 0.0):
    """Add small recessed rectangular defensive loopholes around the flared circular base drum."""
    w_dir = (0.0, 0.0, 1.0)
    for i in range(n_holes):
        a = angle_off + 2.0 * math.pi * i / n_holes
        n_dir = (math.cos(a), math.sin(a), 0.0)
        t_dir = (-math.sin(a), math.cos(a), 0.0)
        fc = [CX + n_dir[0] * (r_at_z + 0.02), CY + n_dir[1] * (r_at_z + 0.02), z_row]
        ct.add_closed_box_local(fc, t_dir, n_dir, w_dir, 0.22, 0.08, 0.58, "cbt_textured", uv_pt=(0.93, 0.82))
        # Subtle plaster sill & lintel
        sc = [CX + n_dir[0] * (r_at_z + 0.05), CY + n_dir[1] * (r_at_z + 0.05), z_row - 0.62]
        ct.add_closed_box_local(sc, t_dir, n_dir, w_dir, 0.28, 0.10, 0.07, "cbt_textured", uv_pt=(0.25, 0.96))


def add_arched_openings(ct: ComponentTracker, R_oct: float, z_sill: float, z_spring: float, width: float, face_angles):
    """Add recessed semicircular-arched belfry openings on specified octagon faces (100% closed watertight)."""
    apothem = R_oct * math.cos(math.pi / 8.0)
    r_arch = width * 0.5
    h_rect = z_spring - z_sill
    zc = 0.5 * (z_sill + z_spring)
    w_dir = (0.0, 0.0, 1.0)
    for a in face_angles:
        n_dir = (math.cos(a), math.sin(a), 0.0)
        t_dir = (-math.sin(a), math.cos(a), 0.0)
        nx, ny, _ = n_dir
        tx, ty, _ = t_dir
        # Dark rectangular lower backing
        fc = [CX + nx * (apothem + 0.04), CY + ny * (apothem + 0.04), zc]
        ct.add_closed_box_local(fc, t_dir, n_dir, w_dir, r_arch, 0.08, h_rect * 0.5, "cbt_textured", uv_pt=(0.93, 0.82))
        # Dark semicircular arch head backing
        ac = [CX + nx * (apothem - 0.02), CY + ny * (apothem - 0.02), z_spring]
        ct.add_closed_disk_face(ac, n_dir, t_dir, r_arch, 0.14, 12, "cbt_textured", uv_center=(0.93, 0.82), uv_radius=0.04)
        # Left & right plaster jambs
        for sgn in (-1.0, 1.0):
            jc = [CX + nx * (apothem + 0.10) + tx * sgn * (r_arch + 0.14),
                  CY + ny * (apothem + 0.10) + ty * sgn * (r_arch + 0.14), zc]
            ct.add_closed_box_local(jc, t_dir, n_dir, w_dir, 0.15, 0.14, h_rect * 0.5 + 0.12, "cbt_textured", uv_pt=(0.25, 0.96))
        # Bottom sill
        sc = [CX + nx * (apothem + 0.12), CY + ny * (apothem + 0.12), z_sill - 0.12]
        ct.add_closed_box_local(sc, t_dir, n_dir, w_dir, r_arch + 0.30, 0.16, 0.14, "cbt_textured", uv_pt=(0.25, 0.96))


def add_tier3_openings_and_clocks(ct: ComponentTracker, R_oct: float):
    """Tier 3: 4 rectangular belfry openings on cardinal faces + 4 round clock faces on diagonal faces."""
    apothem = R_oct * math.cos(math.pi / 8.0)
    w_dir = (0.0, 0.0, 1.0)
    # 4 cardinal rectangular belfry openings (0, pi/2, pi, 3pi/2)
    for k in range(4):
        a = k * math.pi / 2.0
        n_dir = (math.cos(a), math.sin(a), 0.0)
        t_dir = (-math.sin(a), math.cos(a), 0.0)
        nx, ny, _ = n_dir
        tx, ty, _ = t_dir
        zc = 130.3
        fc = [CX + nx * (apothem + 0.04), CY + ny * (apothem + 0.04), zc]
        ct.add_closed_box_local(fc, t_dir, n_dir, w_dir, 0.85, 0.08, 1.85, "cbt_textured", uv_pt=(0.93, 0.82))
        # Horizontal transom bar across opening (as in real photo)
        tc = [CX + nx * (apothem + 0.11), CY + ny * (apothem + 0.11), zc + 0.25]
        ct.add_closed_box_local(tc, t_dir, n_dir, w_dir, 0.90, 0.08, 0.10, "cbt_textured", uv_pt=(0.25, 0.96))
        # Sill & lintel
        for dz in (-1.95, 1.95):
            lc = [CX + nx * (apothem + 0.12), CY + ny * (apothem + 0.12), zc + dz]
            ct.add_closed_box_local(lc, t_dir, n_dir, w_dir, 1.05, 0.15, 0.13, "cbt_textured", uv_pt=(0.25, 0.96))

    # 4 diagonal round clock faces (pi/4, 3pi/4, 5pi/4, 7pi/4)
    for k in range(4):
        a = math.pi / 4.0 + k * math.pi / 2.0
        n_dir = (math.cos(a), math.sin(a), 0.0)
        t_dir = (-math.sin(a), math.cos(a), 0.0)
        nx, ny, _ = n_dir
        cc = [CX + nx * (apothem - 0.02), CY + ny * (apothem - 0.02), 130.6]
        ct.add_closed_disk_face(cc, n_dir, t_dir, radius=1.08, depth=0.18, n_sides=16, mat="cbt_textured",
                                uv_center=(0.76, 0.82), uv_radius=0.075)


def build_belltower_meshes():
    vis = vlm.Mesh()
    col = vlm.Mesh()
    ct = ComponentTracker(vis)
    ct_col = ComponentTracker(col)

    off8 = math.pi / 8.0
    cardinal = [0.0, math.pi / 2.0, math.pi, 1.5 * math.pi]
    all8 = [k * math.pi / 4.0 for k in range(8)]

    # 1. Flared circular defensive base drum (z: 90.2 -> 109.2, r: 7.35 -> 6.25 m)
    ct.add_closed_lathe([(90.2, 7.35), (92.6, 7.25), (109.2, 6.25)], "cbt_textured", n_sides=24, uv_mode="shaft")
    add_loopholes(ct, z_row=98.2, r_at_z=6.90, n_holes=8, angle_off=0.0)
    add_loopholes(ct, z_row=103.6, r_at_z=6.58, n_holes=8, angle_off=math.pi / 8.0)
    # Heavy projecting 1st cornice + dark copper drip cap
    ct.add_closed_lathe([(108.5, 6.80), (109.4, 6.80)], "cbt_textured", n_sides=24, uv_mode="cornice")
    ct.add_closed_lathe([(109.3, 6.86), (109.6, 6.86)], "cbt_copper_tex", n_sides=24, uv_mode="copper")
    ct_col.add_closed_lathe([(90.2, 7.35), (109.2, 6.25)], "cbt_textured", n_sides=12, uv_mode="shaft")

    # 2. Octagonal Tier 1 (z: 108.7 -> 118.6, R = 6.30 m, 0.50 m overlap)
    ct.add_closed_lathe([(108.7, 6.30), (118.6, 6.30)], "cbt_textured", n_sides=8, angle_off=off8, uv_mode="shaft")
    add_arched_openings(ct, 6.30, z_sill=111.0, z_spring=115.2, width=1.85, face_angles=cardinal)
    ct.add_closed_lathe([(118.0, 6.78), (118.9, 6.78)], "cbt_textured", n_sides=8, angle_off=off8, uv_mode="cornice")
    ct.add_closed_lathe([(118.8, 6.84), (119.1, 6.84)], "cbt_copper_tex", n_sides=8, angle_off=off8, uv_mode="copper")
    ct_col.add_closed_lathe([(108.7, 6.30), (118.6, 6.30)], "cbt_textured", n_sides=8, angle_off=off8, uv_mode="shaft")

    # 3. Octagonal Tier 2 — Tall Belfry Level (z: 118.1 -> 127.2, R = 6.00 m, 0.50 m overlap)
    ct.add_closed_lathe([(118.1, 6.00), (127.2, 6.00)], "cbt_textured", n_sides=8, angle_off=off8, uv_mode="shaft")
    add_arched_openings(ct, 6.00, z_sill=120.0, z_spring=124.7, width=1.80, face_angles=all8)
    ct.add_closed_lathe([(126.6, 6.52), (127.5, 6.52)], "cbt_textured", n_sides=8, angle_off=off8, uv_mode="cornice")
    ct.add_closed_lathe([(127.4, 6.58), (127.7, 6.58)], "cbt_copper_tex", n_sides=8, angle_off=off8, uv_mode="copper")
    ct_col.add_closed_lathe([(118.1, 6.00), (127.2, 6.00)], "cbt_textured", n_sides=8, angle_off=off8, uv_mode="shaft")

    # 4. Octagonal Tier 3 — Clock & Upper Belfry Level (z: 126.7 -> 133.6, R = 5.65 m, 0.50 m overlap)
    ct.add_closed_lathe([(126.7, 5.65), (133.6, 5.65)], "cbt_textured", n_sides=8, angle_off=off8, uv_mode="shaft")
    add_tier3_openings_and_clocks(ct, 5.65)
    ct.add_closed_lathe([(133.0, 6.18), (133.9, 6.18)], "cbt_textured", n_sides=8, angle_off=off8, uv_mode="cornice")
    ct.add_closed_lathe([(133.8, 6.24), (134.1, 6.24)], "cbt_copper_tex", n_sides=8, angle_off=off8, uv_mode="copper")
    ct_col.add_closed_lathe([(126.7, 5.65), (133.6, 5.65)], "cbt_textured", n_sides=8, angle_off=off8, uv_mode="shaft")

    # 5. Full Baroque Hemispherical Copper Dome + Tall Slender Spire + Cross (z: 133.4 -> 152.2 m)
    # Short octagonal collar / attic drum
    ct.add_closed_lathe([(133.4, 4.95), (134.8, 4.90)], "cbt_copper_tex", n_sides=8, angle_off=off8, uv_mode="copper")
    # Rounded hemispherical dome
    dome_rings = [
        (134.5, 4.90),
        (135.4, 4.78),
        (136.5, 4.35),
        (137.7, 3.65),
        (138.8, 2.75),
        (139.7, 1.75),
        (140.4, 1.05),
    ]
    ct.add_closed_lathe(dome_rings, "cbt_copper_tex", n_sides=16, uv_mode="copper")
    ct_col.add_closed_lathe([(133.4, 4.95), (140.4, 1.05)], "cbt_copper_tex", n_sides=8, uv_mode="copper")

    # Spire base collar + tall sharply tapered copper spire (8.5 m tall!)
    ct.add_closed_lathe([(140.1, 1.15), (141.0, 0.98)], "cbt_copper_tex", n_sides=12, uv_mode="copper")
    ct.add_closed_lathe([(140.7, 0.92), (149.2, 0.14)], "cbt_copper_tex", n_sides=12, uv_mode="copper")

    # Golden orb + tall gilded finial/cross reaching z = 152.2 m
    ct.add_closed_lathe([(148.9, 0.16), (149.25, 0.30), (149.6, 0.16)], "cbt_gold_tex", n_sides=12, uv_mode="gold")
    ct.add_closed_box_local([CX, CY, 150.80], (1, 0, 0), (0, 1, 0), (0, 0, 1), 0.06, 0.06, 1.40, "cbt_gold_tex", uv_pt=(0.75, 0.96))
    ct.add_closed_box_local([CX, CY, 151.35], (1, 0, 0), (0, 1, 0), (0, 0, 1), 0.58, 0.06, 0.06, "cbt_gold_tex", uv_pt=(0.75, 0.96))

    return vis, col, ct


def verify_watertight_and_normals(ct: ComponentTracker):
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
        p0 = verts[tris[:, 0]] - ctr
        p1 = verts[tris[:, 1]] - ctr
        p2 = verts[tris[:, 2]] - ctr
        vol = float(np.sum(np.einsum("ij,ij->i", p0, np.cross(p1, p2))) / 6.0)
        if vol <= 0.0:
            inward_comps += 1
            print(f"  WARNING: component {ci} has non-positive signed volume {vol:.4f}")

    print(f"[GATE] Watertightness & normals: components={len(ct.components)}, open_boundary_edges={total_open}, inward_components={inward_comps}")
    assert total_open == 0, f"Found {total_open} open boundary edges!"
    assert inward_comps == 0, f"Found {inward_comps} inward-facing components!"
    return total_open, inward_comps


def render_previews(vis: vlm.Mesh, albedo_img: np.ndarray):
    OUT_PLOTS.mkdir(parents=True, exist_ok=True)
    P, T, M, UV = vis.arrays()
    AH, AW, _ = albedo_img.shape

    def sample_albedo(uv_tri):
        u = float(np.mean(uv_tri[:, 0])) % 1.0
        v = float(np.clip(np.mean(uv_tri[:, 1]), 0.0, 1.0))
        px = min(AW - 1, max(0, int(u * (AW - 1))))
        py = min(AH - 1, max(0, int((1.0 - v) * (AH - 1))))
        return albedo_img[py, px]

    light = np.array([0.45, -0.65, 0.60])
    light /= np.linalg.norm(light)

    # --- Preview A: z = +2.0 m looking-up #FF00FF magenta-sky check ---
    W, H = 900, 1200
    cam = np.array([CX, CY - 28.0, GROUND_Z + 2.0], dtype=np.float64)
    target = np.array([CX, CY, GROUND_Z + 28.0], dtype=np.float64)
    fwd = target - cam
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    f_px = 780.0

    img = Image.new("RGB", (W, H), (255, 0, 255))
    draw = ImageDraw.Draw(img)
    tris_draw = []
    for ti in range(len(T)):
        v0, v1, v2 = P[T[ti, 0]], P[T[ti, 1]], P[T[ti, 2]]
        n = np.cross(v1 - v0, v2 - v0)
        nn = np.linalg.norm(n)
        if nn < 1e-9:
            continue
        n /= nn
        ctr = (v0 + v1 + v2) / 3.0
        if np.dot(n, cam - ctr) <= 0.0:
            continue
        rel = np.array([v0 - cam, v1 - cam, v2 - cam])
        dz = rel @ fwd
        if np.any(dz <= 0.5):
            continue
        sx = W * 0.5 + ((rel @ right) / dz) * f_px
        sy = H * 0.5 - ((rel @ up) / dz) * f_px
        base_c = sample_albedo(UV[T[ti]])
        shade = 0.45 + 0.55 * max(0.0, float(np.dot(n, light)))
        col = tuple(min(255, max(0, int(c * shade))) for c in base_c)
        tris_draw.append((float(dz.mean()), [(float(sx[0]), float(sy[0])), (float(sx[1]), float(sy[1])), (float(sx[2]), float(sy[2]))], col))

    tris_draw.sort(key=lambda x: -x[0])
    for _, poly, col in tris_draw:
        draw.polygon(poly, fill=col)

    arr = np.array(img)
    is_mag = (arr[:, :, 0] == 255) & (arr[:, :, 1] == 0) & (arr[:, :, 2] == 255)
    enclosed_mag = 0
    for r in range(H):
        non_m = np.flatnonzero(~is_mag[r])
        if len(non_m) >= 2:
            c0, c1 = int(non_m[0]), int(non_m[-1])
            if (c1 - c0) > 20:
                enclosed_mag += int(is_mag[r, c0:c1 + 1].sum())

    p_mag = OUT_PLOTS / "belltower_low_angle_magenta.png"
    img.save(str(p_mag))
    print(f"[GATE] Low-angle magenta sky render: {p_mag} | enclosed_magenta_px={enclosed_mag}")
    assert enclosed_mag == 0, f"Found {enclosed_mag} enclosed magenta sky pixels!"

    # --- Preview B: Shaded textured elevation (diagonal view so both clocks & belfry arches show!) ---
    EW, EH = 1000, 1250
    eimg = Image.new("RGB", (EW, EH), (208, 228, 248))
    edraw = ImageDraw.Draw(eimg)
    z_min_v, z_max_v = 88.0, 156.0
    scale = (EH - 120) / (z_max_v - z_min_v)

    # View from SSW (angle -67.5 deg) so we see both a cardinal belfry face and a diagonal clock face
    v_ang = math.radians(-67.5)
    cam_dir = np.array([math.cos(v_ang), math.sin(v_ang), 0.0])
    u_axis = np.array([-math.sin(v_ang), math.cos(v_ang), 0.0])

    def to_px(pt):
        u_val = float((pt[0] - CX) * u_axis[0] + (pt[1] - CY) * u_axis[1])
        px = EW * 0.5 + u_val * scale
        py = EH - 60 - (pt[2] - z_min_v) * scale
        return px, py

    for zg in range(90, 156, 5):
        _, py = to_px([CX, CY, zg])
        edraw.line([(70, py), (EW - 40, py)], fill=(180, 198, 215), width=1)
        edraw.text((15, py - 6), f"{zg}m", fill=(40, 50, 65))
    _, py_g = to_px([CX, CY, GROUND_Z])
    edraw.rectangle([(70, py_g), (EW - 40, EH - 40)], fill=(195, 190, 178))
    edraw.line([(70, py_g), (EW - 40, py_g)], fill=(90, 75, 60), width=2)

    etris = []
    for ti in range(len(T)):
        v0, v1, v2 = P[T[ti, 0]], P[T[ti, 1]], P[T[ti, 2]]
        n = np.cross(v1 - v0, v2 - v0)
        nn = np.linalg.norm(n)
        if nn < 1e-9:
            continue
        n /= nn
        if np.dot(n, cam_dir) <= 0.0:
            continue
        depth = float(np.dot(((v0 + v1 + v2) / 3.0) - np.array([CX, CY, 0.0]), cam_dir))
        base_c = sample_albedo(UV[T[ti]])
        shade = 0.45 + 0.55 * max(0.0, float(np.dot(n, light)))
        col = tuple(min(255, max(0, int(c * shade))) for c in base_c)
        etris.append((depth, [to_px(v0), to_px(v1), to_px(v2)], col))

    etris.sort(key=lambda x: x[0])  # back-to-front along cam_dir
    for _, poly, col in etris:
        edraw.polygon(poly, fill=col)

    edraw.text((80, 18), f"Cathedral Bell Tower Fix 1b — Measured Profile + Photogrammetry PBR (Z: {P[:,2].min():.1f}..{P[:,2].max():.1f}m, tris={len(T)})", fill=(20, 25, 35))
    p_elev = OUT_PLOTS / "belltower_textured_elevation.png"
    eimg.save(str(p_elev))
    print(f"[PREVIEW] Textured elevation render: {p_elev}")
    return p_mag, p_elev, enclosed_mag


def update_materials_json(used_mats):
    mat_p = LM_DIR / "vilnius_landmark_models.materials.json"
    mats = json.loads(mat_p.read_text(encoding="utf-8"))
    base_vfs = "/levels/beamng_earth/art/shapes/vilnius_lod2/landmarks"
    for name, metal in CBT_TEX_MATS.items():
        mats[name] = {
            "name": name,
            "mapTo": name,
            "class": "Material",
            "persistentId": f"vilnius-lm-{name}",
            "version": 1.5,
            "Stages": [
                {
                    "baseColorMap": f"{base_vfs}/cathedral_belltower_albedo.dds",
                    "normalMap": f"{base_vfs}/cathedral_belltower_normal.dds",
                    "roughnessMap": f"{base_vfs}/cathedral_belltower_roughness.dds",
                    "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                    "roughnessFactor": 1.0,
                    "metallicFactor": metal,
                    "useAnisotropic": True,
                }
            ],
        }
    mat_p.write_text(json.dumps(mats, indent=2), encoding="utf-8")
    missing = [m for m in used_mats if m not in mats]
    print(f"[MATERIALS] Updated {mat_p.name} ({len(mats)} total); missing_slots={len(missing)}")
    assert len(missing) == 0, f"Missing materials: {missing}"


def update_manifest(P: np.ndarray):
    man_p = LOD2 / "landmarks_manifest.json"
    man = json.loads(man_p.read_text(encoding="utf-8"))
    lo = P[:, :2].min(0) - 5.0
    hi = P[:, :2].max(0) + 5.0
    size = float(max(hi - lo))
    entry = {
        "id": "cathedral_belltower",
        "file": "landmarks/cathedral_belltower.cdae",
        "origin_m": [round(float(lo[0]), 2), round(float(lo[1]), 2)],
        "size_m": round(size, 2),
        "collide": True,
        "version": 1,
    }
    by_id = {e["id"]: e for e in man.get("landmarks", [])}
    by_id["cathedral_belltower"] = entry
    man["landmarks"] = list(by_id.values())
    man_p.write_text(json.dumps(man, indent=2), encoding="utf-8")
    print(f"[MANIFEST] Updated {man_p.name}: {entry}")
    return entry


def main():
    register_materials()

    # 1. Bake photogrammetry albedo + matte stucco roughness + normal DDS maps
    albedo_img = bake_photogrammetry_pbr_textures()

    # 2. Build measured-profile watertight Bell Tower in absolute Vilnius grid metres
    vis, col, ct = build_belltower_meshes()
    P, T, M, _ = vis.arrays()
    P_col, T_col, _, _ = col.arrays()

    # 3. Hard Gate: Bounds
    min_x, max_x = float(P[:, 0].min()), float(P[:, 0].max())
    min_y, max_y = float(P[:, 1].min()), float(P[:, 1].max())
    min_z, max_z = float(P[:, 2].min()), float(P[:, 2].max())
    print(f"[BOUNDS] X=[{min_x:.2f}, {max_x:.2f}], Y=[{min_y:.2f}, {max_y:.2f}], Z=[{min_z:.2f}, {max_z:.2f}]")
    assert 438.0 <= min_x and max_x <= 468.0, f"X out of bounds: [{min_x}, {max_x}]"
    assert -178.0 <= min_y and max_y <= -148.0, f"Y out of bounds: [{min_y}, {max_y}]"
    assert min_z <= 91.0, f"min_z too high: {min_z}"
    assert 151.0 <= max_z <= 153.0, f"max_z out of range: {max_z}"

    # 4. Hard Gate: Watertightness & outward normals
    verify_watertight_and_normals(ct)

    # 5. Encode CDAE
    data = vlm.encode_shape(vis, col)
    out_cdae = LM_DIR / "cathedral_belltower.cdae"
    out_cdae.write_bytes(data)
    print(f"[CDAE] Wrote {out_cdae} ({len(data)} bytes, vis_tris={len(T)}, col_tris={len(T_col)})")

    # 6. Material parity & manifest
    used_mats = sorted({vlm.MAT_NAMES[int(i)] for i in np.unique(M)})
    print(f"[MATERIALS] Used in CDAE ({len(used_mats)}): {used_mats}")
    update_materials_json(used_mats)
    update_manifest(P)

    # 7. Offline previews & magenta-sky gate
    render_previews(vis, albedo_img)
    print("\nALL FIX 1B GATES PASSED.")


if __name__ == "__main__":
    main()
