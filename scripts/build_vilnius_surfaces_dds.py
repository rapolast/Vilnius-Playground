#!/usr/bin/env python3
"""Headless generator for P1-B Vilnius District PBR DDS Surfaces, Transition Strips & KET Atlas.

Generates mathematically seamless (periodic/toroidal) 1024x1024 Albedo + Normal + Roughness
textures for 16 Vilnius district surface materials, 4 transition-strip decals (512x512), and
1 weathered 2048x2048 Lithuanian KET road-marking atlas, encodes all to mipmapped DDS via
texconv.exe (BC1 opaque, BC5 normals, BC7 alpha/detail), deletes all intermediate PNGs, and
writes + syncs main.materials.json to both repo and unpacked mod folders.
"""
from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[1]
TEXCONV = REPO_ROOT.parent / "tools" / "texconv.exe"
REPO_SURF_DIR = REPO_ROOT / "mod" / "beamng_earth" / "levels" / "beamng_earth" / "art" / "shapes" / "beamngEarth" / "vilnius_surfaces"
UNPACKED_SURF_DIR = Path(r"K:\SteamLibrary\steamapps\common\beamNG.drive.mods\current\mods\unpacked\beamng_earth\levels\beamng_earth\art\shapes\beamngEarth\vilnius_surfaces")
VFS_PREFIX = "/levels/beamng_earth/art/shapes/beamngEarth/vilnius_surfaces"


def _periodic_noise(n: int, seed: int, octaves=((4, 0.5), (12, 0.3), (32, 0.2))) -> np.ndarray:
    """Mathematically seamless 2D periodic noise in [0, 1] using FFT harmonics (0.0 wrap seam)."""
    rng = np.random.default_rng(seed)
    out = np.zeros((n, n), dtype=np.float32)
    yy, xx = np.mgrid[0:n, 0:n]
    tx = (2.0 * math.pi * xx / n).astype(np.float32)
    ty = (2.0 * math.pi * yy / n).astype(np.float32)
    for freq, amp in octaves:
        acc = np.zeros((n, n), dtype=np.float32)
        for _ in range(6):
            kx = int(rng.integers(-freq, freq + 1))
            ky = int(rng.integers(-freq, freq + 1))
            if kx == 0 and ky == 0:
                kx = 1
            ph = float(rng.uniform(0.0, 2.0 * math.pi))
            acc += np.cos(kx * tx + ky * ty + ph)
        out += amp * (acc / 6.0)
    fine = rng.normal(0.0, 0.08, (n, n)).astype(np.float32)
    out = out + fine
    lo, hi = float(out.min()), float(out.max())
    return (out - lo) / max(hi - lo, 1e-6)


def _height_to_normal(h: np.ndarray, strength: float = 2.5) -> np.ndarray:
    """Convert periodic heightfield h [0,1] to unit-length tangent-space normal RGB uint8 (Z > 0)."""
    dx = (np.roll(h, -1, axis=1) - np.roll(h, 1, axis=1)) * 0.5 * strength
    dy = (np.roll(h, -1, axis=0) - np.roll(h, 1, axis=0)) * 0.5 * strength
    nx = -dx
    ny = -dy
    nz = np.ones_like(h, dtype=np.float32)
    L = np.sqrt(nx * nx + ny * ny + nz * nz)
    nx /= L; ny /= L; nz /= L
    rgb = np.stack([(nx * 0.5 + 0.5), (ny * 0.5 + 0.5), (nz * 0.5 + 0.5)], axis=-1)
    return np.clip(rgb * 255.0, 0, 255).astype(np.uint8)


def _make_pbr_surface(name: str, cfg: dict, size: int = 1024) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Synthesize seamless Albedo (RGB), Normal (RGB), Roughness (L) for a Vilnius district material."""
    seed = abs(hash(name)) % (2 ** 31)
    kind = cfg["kind"]
    base_rgb = np.array(cfg["rgb"], dtype=np.float32)
    r_lo, r_hi = cfg["rough"]
    n_field = _periodic_noise(size, seed)
    h = n_field.copy()

    albedo = base_rgb[None, None, :] * (0.86 + 0.28 * n_field[:, :, None])
    rough = r_lo + (r_hi - r_lo) * np.clip((n_field - 0.15) / 0.70, 0.0, 1.0)

    yy, xx = np.mgrid[0:size, 0:size]
    if kind == "asphalt_sma":
        # Subtle studded-tire specular ruts along X
        rut = 0.5 * (1.0 - np.cos(4.0 * math.pi * yy / size))
        rough = np.clip(rough - 0.14 * rut, 0.44, 0.85)
        albedo *= (0.94 + 0.06 * (1.0 - rut[:, :, None]))
    elif kind == "asphalt_soviet_art":
        # Glossy black bitumen crack-seal snakes (roughness ~0.22)
        snake = np.abs(np.sin(2.0 * math.pi * xx / size + 1.8 * np.sin(2.0 * math.pi * yy / size)) - 0.25) < 0.018
        albedo[snake] = np.array([34.0, 35.0, 38.0], dtype=np.float32)
        rough[snake] = 0.22
        h[snake] += 0.08
    elif kind == "asphalt_kiemas":
        # Sun-faded oxidized asphalt + symmetric periodic alligator cracks
        cell = ((xx // 64) + (yy // 64)) % 2
        crack = ((xx % 64) < 1) | ((xx % 64) >= 63) | ((yy % 64) < 1) | ((yy % 64) >= 63)
        albedo = albedo * (0.95 + 0.08 * cell[:, :, None])
        albedo[crack] *= 0.62
        h[crack] -= 0.25
        rough[crack] = 0.94
    elif kind in ("cobble_granite", "paver_trinkeles"):
        # Interlocking rows with symmetric mortar/sand joints & polished tops (seamless wrap)
        bw, bh = (64, 32) if kind == "cobble_granite" else (64, 32)
        row = yy // bh
        xs = (xx + (row % 2) * (bw // 2)) % size
        gx = xs % bw
        gy = yy % bh
        joint = (gx < 2) | (gx >= bw - 2) | (gy < 2) | (gy >= bh - 2)
        tile_id = (row * 31 + (xs // bw) * 17) % 13
        tone = 0.88 + 0.22 * (tile_id / 12.0)
        albedo = albedo * tone[:, :, None]
        albedo[joint] = np.array([78.0, 74.0, 68.0], dtype=np.float32)
        h = np.where(joint, 0.15, 0.75 + 0.25 * n_field)
        rough = np.where(joint, 0.92, np.clip(rough, r_lo, r_hi))
    elif kind in ("walk_soviet_50", "concrete_slab", "concrete_ind"):
        # 50x50 cm Soviet slabs or yard slabs with symmetric wrap joints
        step = max(64, size // 2) if kind == "walk_soviet_50" else max(64, size // 4)
        gx, gy = xx % step, yy % step
        joint = (gx < 2) | (gx >= step - 2) | (gy < 2) | (gy >= step - 2)
        tid = ((xx // step) * 7 + (yy // step) * 13) % 9
        tone = 0.91 + 0.16 * (tid / 8.0)
        albedo = albedo * tone[:, :, None]
        albedo[joint] = np.array([92.0, 96.0, 78.0], dtype=np.float32)  # sand/moss joint
        h = np.where(joint, 0.2, 0.8 + 0.15 * n_field)
        rough = np.where(joint, 0.94, rough)
        if kind == "concrete_ind":
            oil = n_field < 0.18
            albedo[oil] *= 0.65
            rough[oil] = 0.35
    elif kind in ("curb_granite", "curb_precast"):
        # 1.0 m symmetric block joints along X
        step = max(64, size // 2)
        gx = xx % step
        joint = (gx < 3) | (gx >= step - 3)
        albedo[joint] *= 0.65
        h = np.where(joint, 0.2, 0.75 + 0.25 * n_field)
        rough = np.where(joint, 0.94, rough)
    elif kind == "boardwalk_wood":
        gy = yy % 64
        plank = (gy < 2) | (gy >= 62)
        albedo[plank] *= 0.55
        h = np.where(plank, 0.15, 0.75 + 0.25 * n_field)
        rough = np.where(plank, 0.95, rough)

    albedo_u8 = np.clip(albedo, 22, 232).astype(np.uint8)
    normal_u8 = _height_to_normal(h, strength=cfg.get("n_str", 2.4))
    rough_u8 = np.clip(rough * 255.0, 38, 248).astype(np.uint8)
    return albedo_u8, normal_u8, rough_u8


def _make_transition_strips(tmp_dir: Path) -> list[tuple[str, str]]:
    """Generate 4 seamless 512x512 transition-strip decals. Returns [(png_name, dds_fmt)]."""
    n = 512
    yy, xx = np.mgrid[0:n, 0:n]
    nf = _periodic_noise(n, 9901)
    out = []

    # 1. Bitumen cold-joint (glossy dark strip, roughness ~0.22)
    alb = np.clip(np.array([34, 35, 38], np.float32)[None, None, :] * (0.85 + 0.3 * nf[:, :, None]), 22, 65).astype(np.uint8)
    Image.fromarray(alb, "RGB").save(tmp_dir / "vilnius_trans_bitumen_joint_b.png")
    out.append(("vilnius_trans_bitumen_joint_b.png", "BC1_UNORM"))

    # 2. Granite header row (BC7)
    joint = (xx % 128) < 6
    gh = np.clip(np.array([128, 125, 120], np.float32)[None, None, :] * (0.85 + 0.3 * nf[:, :, None]), 30, 210).astype(np.uint8)
    gh[joint] = [65, 62, 58]
    Image.fromarray(gh, "RGB").save(tmp_dir / "vilnius_trans_granite_header_b.png")
    out.append(("vilnius_trans_granite_header_b.png", "BC7_UNORM"))

    # 3. Bridge steel/rubber expansion joint
    bj = np.full((n, n, 3), [74, 77, 82], dtype=np.uint8)
    rubber = (yy > 180) & (yy < 332)
    bj[rubber] = [36, 37, 40]
    Image.fromarray(bj, "RGB").save(tmp_dir / "vilnius_trans_bridge_joint_b.png")
    out.append(("vilnius_trans_bridge_joint_b.png", "BC1_UNORM"))

    # 4. Alpha-feathered organic grit/dust skirt (BC7 RGBA)
    edge = np.clip(1.0 - (yy / float(n)) + 0.22 * (nf - 0.5), 0.0, 1.0)
    grit_rgb = np.clip(np.array([138, 130, 114], np.float32)[None, None, :] * (0.85 + 0.3 * nf[:, :, None]), 40, 215).astype(np.uint8)
    grit_a = np.clip(edge * 255.0, 0, 255).astype(np.uint8)
    rgba = np.dstack([grit_rgb, grit_a])
    Image.fromarray(rgba, "RGBA").save(tmp_dir / "vilnius_trans_grit_skirt_b.png")
    out.append(("vilnius_trans_grit_skirt_b.png", "BC7_UNORM"))
    return out


def _make_ket_atlas(tmp_dir: Path) -> str:
    """Generate 2048x2048 weathered Lithuanian KET road marking atlas (RGBA -> BC7_UNORM)."""
    S = 2048
    img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    W = (232, 230, 224, 240)
    Y = (230, 188, 42, 240)
    R = (182, 62, 54, 230)

    # Row 0 (y=0..512): lines (1.1 solid, 1.5 dashed, 1.3 double solid, 1.7 guide dash, yellow curb)
    d.rectangle([60, 40, 120, 472], fill=W)                        # 1.1 solid
    for y0 in range(40, 460, 110):
        d.rectangle([240, y0, 300, y0 + 55], fill=W)               # 1.5 dashed
    d.rectangle([420, 40, 468, 472], fill=W)                       # 1.3 double solid
    d.rectangle([492, 40, 540, 472], fill=W)
    for y0 in range(40, 470, 64):
        d.rectangle([660, y0, 710, y0 + 32], fill=W)               # 1.7 intersection guide dash
    d.rectangle([820, 40, 880, 472], fill=Y)                       # yellow no-stopping curb line
    d.rectangle([1000, 180, 1460, 250], fill=W)                    # 1.12 stop line
    for x0 in range(1520, 1980, 72):                               # 1.13 yield shark-teeth
        d.polygon([(x0, 250), (x0 + 56, 250), (x0 + 28, 150)], fill=W)

    # Row 1 (y=512..1024): 1.14.1 zebra crosswalk, 1.14.3 red/white bike crossing, 1.16 hatched gore
    for x0 in range(40, 640, 96):
        d.rectangle([x0, 560, x0 + 52, 980], fill=W)
    d.rectangle([720, 580, 1320, 960], fill=R)
    for x0 in range(740, 1300, 80):
        d.rectangle([x0, 560, x0 + 40, 595], fill=W)
        d.rectangle([x0, 945, x0 + 40, 980], fill=W)
    for k in range(8):                                             # 1.16 hatched gore
        x0 = 1400 + k * 70
        d.polygon([(x0, 960), (x0 + 34, 960), (x0 + 114, 560), (x0 + 80, 560)], fill=W)

    # Row 2 (y=1024..1536): directional lane arrows (straight, left, right, combo, U-turn)
    def arrow_straight(cx, cy):
        d.rectangle([cx - 22, cy - 80, cx + 22, cy + 160], fill=W)
        d.polygon([(cx, cy - 175), (cx - 75, cy - 60), (cx + 75, cy - 60)], fill=W)

    def arrow_left(cx, cy):
        d.rectangle([cx - 10, cy - 20, cx + 34, cy + 160], fill=W)
        d.rectangle([cx - 110, cy - 20, cx + 34, cy + 24], fill=W)
        d.polygon([(cx - 180, cy + 2), (cx - 90, cy - 68), (cx - 90, cy + 72)], fill=W)

    def arrow_right(cx, cy):
        d.rectangle([cx - 34, cy - 20, cx + 10, cy + 160], fill=W)
        d.rectangle([cx - 34, cy - 20, cx + 110, cy + 24], fill=W)
        d.polygon([(cx + 180, cy + 2), (cx + 90, cy - 68), (cx + 90, cy + 72)], fill=W)

    arrow_straight(220, 1280)
    arrow_left(640, 1280)
    arrow_right(1060, 1280)
    arrow_straight(1480, 1280); arrow_left(1480, 1280)
    arrow_straight(1840, 1280); arrow_right(1840, 1280)

    # Row 3 (y=1536..2048): 'A' bus-lane text, 'STOP' text, courtyard parking-bay grid
    # Giant 'A'
    d.polygon([(220, 1590), (110, 1980), (165, 1980), (220, 1750), (275, 1980), (330, 1980)], fill=W)
    d.rectangle([155, 1830, 285, 1875], fill=W)
    # 'STOP' block letters
    d.rectangle([520, 1660, 1180, 1710], fill=W)
    d.rectangle([520, 1880, 1180, 1930], fill=W)
    d.rectangle([520, 1765, 1180, 1815], fill=W)
    # Courtyard parking bay grid
    for x0 in range(1320, 1980, 150):
        d.rectangle([x0, 1600, x0 + 18, 1980], fill=W)
    d.rectangle([1320, 1600, 1940, 1618], fill=W)

    # Bake subtle tire-track abrasion into alpha so markings never look like flat plastic
    arr = np.asarray(img, dtype=np.float32)
    wear = _periodic_noise(S, 7731, octaves=((6, 0.5), (24, 0.35), (64, 0.15)))
    alpha_mod = np.clip(0.76 + 0.32 * wear, 0.52, 1.0)
    arr[:, :, 3] = np.where(arr[:, :, 3] > 0, arr[:, :, 3] * alpha_mod, 0.0)
    out_png = tmp_dir / "vilnius_ket_markings_atlas.png"
    Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGBA").save(out_png)
    return out_png.name


SURFACE_SPECS = {
    "vilnius_asphalt_sma":          {"gm": "ASPHALT",     "rep": 4.0, "kind": "asphalt_sma",        "rgb": (64, 66, 70),    "rough": (0.48, 0.68), "alb_fmt": "BC1_UNORM"},
    "vilnius_asphalt_soviet_art":   {"gm": "ASPHALT",     "rep": 4.0, "kind": "asphalt_soviet_art", "rgb": (98, 100, 104),  "rough": (0.58, 0.78), "alb_fmt": "BC1_UNORM"},
    "vilnius_asphalt_weathered":    {"gm": "ASPHALT",     "rep": 4.0, "kind": "asphalt_sma",        "rgb": (88, 90, 93),    "rough": (0.60, 0.80), "alb_fmt": "BC1_UNORM"},
    "vilnius_cobble_granite":       {"gm": "COBBLESTONE", "rep": 2.0, "kind": "cobble_granite",     "rgb": (118, 114, 108), "rough": (0.28, 0.45), "alb_fmt": "BC7_UNORM"},
    "vilnius_paver_trinkeles":      {"gm": "COBBLESTONE", "rep": 2.0, "kind": "paver_trinkeles",    "rgb": (106, 108, 112), "rough": (0.55, 0.75), "alb_fmt": "BC7_UNORM"},
    "vilnius_asphalt_soviet_kiemas":{"gm": "ASPHALT",     "rep": 3.0, "kind": "asphalt_kiemas",     "rgb": (132, 132, 130), "rough": (0.76, 0.90), "alb_fmt": "BC1_UNORM"},
    "vilnius_concrete_yard_slab":   {"gm": "CONCRETE",    "rep": 2.0, "kind": "concrete_slab",      "rgb": (152, 150, 144), "rough": (0.78, 0.92), "alb_fmt": "BC1_UNORM"},
    "vilnius_concrete_industrial":  {"gm": "CONCRETE",    "rep": 3.0, "kind": "concrete_ind",       "rgb": (136, 135, 130), "rough": (0.72, 0.90), "alb_fmt": "BC1_UNORM"},
    "vilnius_gravel_skalda":        {"gm": "GRAVEL",      "rep": 2.0, "kind": "gravel",             "rgb": (146, 140, 128), "rough": (0.82, 0.95), "alb_fmt": "BC1_UNORM"},
    "vilnius_dirt_forest":          {"gm": "DIRT",        "rep": 3.0, "kind": "dirt",               "rgb": (104, 88, 70),   "rough": (0.84, 0.96), "alb_fmt": "BC1_UNORM"},
    "vilnius_boardwalk_wood":       {"gm": "WOOD",        "rep": 2.0, "kind": "boardwalk_wood",     "rgb": (124, 96, 68),   "rough": (0.70, 0.88), "alb_fmt": "BC1_UNORM"},
    "vilnius_curb_granite":         {"gm": "CONCRETE",    "rep": 1.0, "kind": "curb_granite",       "rgb": (130, 126, 120), "rough": (0.58, 0.76), "alb_fmt": "BC1_UNORM"},
    "vilnius_curb_precast":         {"gm": "CONCRETE",    "rep": 1.0, "kind": "curb_precast",       "rgb": (156, 154, 148), "rough": (0.74, 0.90), "alb_fmt": "BC1_UNORM"},
    "vilnius_walk_trinkeles":       {"gm": "CONCRETE",    "rep": 1.0, "kind": "paver_trinkeles",    "rgb": (134, 134, 132), "rough": (0.68, 0.84), "alb_fmt": "BC7_UNORM"},
    "vilnius_walk_soviet_50":       {"gm": "CONCRETE",    "rep": 0.5, "kind": "walk_soviet_50",     "rgb": (158, 156, 150), "rough": (0.78, 0.92), "alb_fmt": "BC7_UNORM"},
    "vilnius_bike_terracotta":      {"gm": "ASPHALT",     "rep": 2.0, "kind": "asphalt_sma",        "rgb": (142, 74, 62),   "rough": (0.62, 0.78), "alb_fmt": "BC1_UNORM"},
}


def _encode_dds(src_png: Path, out_dir: Path, fmt: str):
    res = subprocess.run(
        [str(TEXCONV), "-f", fmt, "-m", "0", "-y", "-o", str(out_dir), str(src_png)],
        capture_output=True, text=True,
    )
    if res.returncode != 0:
        raise RuntimeError(f"texconv failed on {src_png.name} ({fmt}): {res.stdout} {res.stderr}")


def main() -> int:
    REPO_SURF_DIR.mkdir(parents=True, exist_ok=True)
    UNPACKED_SURF_DIR.mkdir(parents=True, exist_ok=True)

    materials = {}
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        # 1. 16 District PBR surfaces (Albedo + Normal + Roughness)
        for name, cfg in SURFACE_SPECS.items():
            alb, nrm, rgh = _make_pbr_surface(name, cfg, size=1024)
            p_b = tmp / f"{name}_b.png"
            p_nm = tmp / f"{name}_nm.png"
            p_r = tmp / f"{name}_r.png"
            Image.fromarray(alb, "RGB").save(p_b)
            Image.fromarray(nrm, "RGB").save(p_nm)
            Image.fromarray(rgh, "L").save(p_r)
            _encode_dds(p_b, REPO_SURF_DIR, cfg["alb_fmt"])
            _encode_dds(p_nm, REPO_SURF_DIR, "BC5_UNORM")
            _encode_dds(p_r, REPO_SURF_DIR, "BC1_UNORM")
            materials[name] = {
                "name": name, "mapTo": name, "class": "Material",
                "persistentId": f"vilnius-p1b-{name}", "version": 1.5,
                "groundmodelName": cfg["gm"],
                "uvRepeatM": cfg["rep"],
                "Stages": [{
                    "baseColorMap": f"{VFS_PREFIX}/{name}_b.dds",
                    "normalMap": f"{VFS_PREFIX}/{name}_nm.dds",
                    "roughnessMap": f"{VFS_PREFIX}/{name}_r.dds",
                    "useAnisotropic": True,
                }, {}, {}, {}],
                "translucentBlendOp": "None",
            }

        # 2. 4 Transition-strip decals (zBias=2, non-colliding)
        for png_name, fmt in _make_transition_strips(tmp):
            _encode_dds(tmp / png_name, REPO_SURF_DIR, fmt)
            stem = png_name[:-6]  # strip _b.png
            is_alpha = "grit_skirt" in stem
            materials[stem] = {
                "name": stem, "mapTo": stem, "class": "Material",
                "persistentId": f"vilnius-p1b-{stem}", "version": 1.5,
                "zBias": 2,
                "translucent": is_alpha,
                "translucentBlendOp": "LerpAlpha" if is_alpha else "None",
                "Stages": [{
                    "baseColorMap": f"{VFS_PREFIX}/{stem}_b.dds",
                    "roughnessFactor": 0.22 if "bitumen" in stem else 0.72,
                    "useAnisotropic": True,
                }, {}, {}, {}],
            }

        # 3. 2048x2048 weathered KET marking atlas (BC7_UNORM, zBias=3)
        ket_png = _make_ket_atlas(tmp)
        _encode_dds(tmp / ket_png, REPO_SURF_DIR, "BC7_UNORM")
        materials["vilnius_ket_markings"] = {
            "name": "vilnius_ket_markings", "mapTo": "vilnius_ket_markings", "class": "Material",
            "persistentId": "vilnius-p1b-ket-markings", "version": 1.5,
            "zBias": 3, "translucent": True, "translucentBlendOp": "LerpAlpha",
            "Stages": [{
                "baseColorMap": f"{VFS_PREFIX}/vilnius_ket_markings_atlas.dds",
                "roughnessFactor": 0.68,
                "useAnisotropic": True,
            }, {}, {}, {}],
        }

    # Write main.materials.json and sync all DDS + JSON to unpacked mod (0 PNGs)
    mat_json = REPO_SURF_DIR / "main.materials.json"
    mat_json.write_text(json.dumps(materials, indent=2) + "\n", encoding="utf-8")
    for f in REPO_SURF_DIR.iterdir():
        if f.is_file() and f.suffix.lower() in (".dds", ".json"):
            shutil.copy2(f, UNPACKED_SURF_DIR / f.name)

    dds_files = list(UNPACKED_SURF_DIR.glob("*.dds"))
    vram_mb = sum(f.stat().st_size for f in dds_files) / 1048576.0
    print(f"Generated {len(materials)} materials, {len(dds_files)} mipmapped DDS files ({vram_mb:.1f} MB total, 0 PNGs)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
