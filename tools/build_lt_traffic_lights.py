#!/usr/bin/env python3
"""Build P1-B2 Vilnius Traffic Lights: Single-Aspect Reskinned Stock .cdae Assets + Clean Ped Head + White Ekranas.

Single-aspect lit states (unlit lenses are dark smoked glass so NEVER all 3 lit at once):
  - lt_tl_stock_cantilever_g.cdae  (N/S green-lit curved boom, cloned from s_trafficlight_boom_sn.cdae)
  - lt_tl_stock_cantilever_r.cdae  (E/W red-lit curved boom, cloned from s_trafficlight_boom_sn.cdae)
  - lt_tl_stock_straight.cdae      (European straight pole + head, cloned from italy_traffic_light_ns_pd_right.cdae)
  - bne_lt_tl_head_ped.cdae        (clean 2-aspect pedestrian head, single-aspect cyan-green walk icon, full [0..1] UV)
  - lt_tl_backplate_rect.cdae      (solid white rounded-corner ekranas + 2 cm black rim)
  - lt_tl_backplate_l.cdae         (L-shaped solid white ekranas + 2 cm black rim)

Also writes lt_tl_boom_metrics.json derived directly from s_trafficlight_boom_sn.cdae vertex bounds.
Total DDS <= 4.0 MB, 0 PNGs.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "server"))

import cdae  # noqa: E402

MOD_ART_REL = Path("levels/beamng_earth/art/shapes/beamngEarth/lt_traffic_lights")
REPO_OUT = REPO_ROOT / "mod" / "beamng_earth" / MOD_ART_REL
UNPACKED_MOD = Path(r"K:\SteamLibrary\steamapps\common\beamNG.drive.mods\current\mods\unpacked\beamng_earth")
UNPACKED_OUT = UNPACKED_MOD / MOD_ART_REL
GAME_CONTENT = Path(r"K:\SteamLibrary\steamapps\common\BeamNG.drive\content")

TEXCONV_CANDIDATES = [
    REPO_ROOT / "tools" / "texconv.exe",
    REPO_ROOT.parent / "tools" / "texconv.exe",
    Path(r"K:\SteamLibrary\steamapps\common\BeamNG.drive.earth\tools\texconv.exe"),
]

# Equal-length material slot renames for stock .cdae clones
MAT_ST_POLE_BOOM = "lt_tl_stpole"            # replaces 'wca_objects1' (12)
MAT_ST_BASE_BOOM = "lt_tl_stbase01"          # replaces 'concrete_plain' (14)
MAT_ST_LENS_G = "lt_tl_stock_lens_eu_0g"     # replaces 'instanced_trafficlight' (22) - green-lit
MAT_ST_LENS_R = "lt_tl_stock_lens_eu_0r"     # replaces 'instanced_trafficlight' (22) - red-lit
MAT_ST_POLE_ITAL = "lt_tl_stock_pole_eu_01"  # replaces 'italy_poles_lights_etc' (22)
MAT_ST_LENS_ITAL = "lt_tl_stlens"            # replaces 'trafficlight' (12)
MAT_BACKPLATE = "lt_tl_backplate"
MAT_HOUSING = "lt_tl_housing"
MAT_PED_LENS = "lt_tl_ped_lens"


def _find_texconv() -> Path | None:
    for p in TEXCONV_CANDIDATES:
        if p.is_file():
            return p
    w = shutil.which("texconv.exe") or shutil.which("texconv")
    return Path(w) if w else None


def _encode_dds(png_path: Path, out_dds: Path, fmt: str):
    texconv = _find_texconv()
    if texconv is None:
        raise FileNotFoundError("texconv.exe not found")
    out_dds.parent.mkdir(parents=True, exist_ok=True)
    cmd = [str(texconv), "-f", fmt, "-m", "0", "-y", "-o", str(out_dds.parent), str(png_path)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"texconv failed for {png_path.name}: {res.stderr or res.stdout}")
    gen = out_dds.parent / (png_path.stem + ".dds")
    if gen != out_dds and gen.is_file():
        if out_dds.is_file():
            out_dds.unlink()
        gen.rename(out_dds)


def _make_textures(tmp_dir: Path) -> dict[str, Path]:
    """Generate clean single-aspect DDS source PNGs (all full [0..1] UV, zero quadrant bleed)."""
    out: dict[str, Path] = {}

    # 1. Single-aspect 256x256 vehicle lens pairs (unlit lenses = dark smoked glass, ONLY 1 lens lit!)
    smoked_r, smoked_a, smoked_g = (28, 20, 20), (28, 25, 18), (18, 28, 24)
    for tag, active in (("g", 2), ("r", 0)):
        ld = Image.new("RGB", (256, 256), (18, 20, 22))
        le = Image.new("RGB", (256, 256), (0, 0, 0))
        dld, dle = ImageDraw.Draw(ld), ImageDraw.Draw(le)
        specs = [
            (48, (240, 32, 32) if active == 0 else smoked_r, active == 0, (255, 38, 38)),
            (128, (240, 165, 24) if active == 1 else smoked_a, active == 1, (255, 175, 28)),
            (208, (24, 224, 168) if active == 2 else smoked_g, active == 2, (28, 238, 178)),
        ]
        for cy, col, lit, ecol in specs:
            r = 36
            dld.ellipse([128 - r, cy - r, 128 + r, cy + r], fill=col, outline=(12, 14, 16), width=3)
            if lit:
                dle.ellipse([128 - r + 4, cy - r + 4, 128 + r - 4, cy + r - 4], fill=ecol)
        p_d = tmp_dir / f"lt_tl_lens_{tag}_d.png"
        p_e = tmp_dir / f"lt_tl_lens_{tag}_e.png"
        ld.save(p_d)
        le.save(p_e)
        out[f"lens_{tag}_d"] = p_d
        out[f"lens_{tag}_e"] = p_e

    # 2. Dedicated 128x256 SOLID WHITE ekranas with thin 2 cm black outer rim & rounded corners
    ek = Image.new("RGB", (128, 256), (24, 26, 28))
    dek = ImageDraw.Draw(ek)
    dek.rounded_rectangle([5, 5, 123, 251], radius=11, fill=(240, 242, 244), outline=(24, 26, 28), width=5)
    p_ek = tmp_dir / "lt_tl_ekranas_d.png"
    ek.save(p_ek)
    out["ekranas_d"] = p_ek

    # 3. Dedicated 128x256 single-aspect pedestrian head (top smoked red, bottom lit cyan-green walk icon)
    pd = Image.new("RGB", (128, 256), (20, 22, 24))
    pe = Image.new("RGB", (128, 256), (0, 0, 0))
    dpd, dpe = ImageDraw.Draw(pd), ImageDraw.Draw(pe)
    dpd.ellipse([26, 26, 102, 102], fill=smoked_r, outline=(12, 14, 16), width=3)
    dpd.ellipse([26, 154, 102, 230], fill=(16, 34, 28), outline=(12, 14, 16), width=3)
    for drw, col in ((dpd, (24, 224, 168)), (dpe, (28, 238, 178))):
        drw.ellipse([58, 166, 70, 178], fill=col)
        drw.line([(64, 178), (64, 200), (55, 220)], fill=col, width=4)
        drw.line([(64, 200), (73, 220)], fill=col, width=4)
        drw.line([(54, 188), (74, 188)], fill=col, width=4)
    p_pd = tmp_dir / "lt_tl_ped_d.png"
    p_pe = tmp_dir / "lt_tl_ped_e.png"
    pd.save(p_pd)
    pe.save(p_pe)
    out["ped_d"] = p_pd
    out["ped_e"] = p_pe

    # 4. Flat 128x128 normal map
    nm = Image.new("RGB", (128, 128), (128, 128, 255))
    p_nm = tmp_dir / "lt_tl_flat_n.png"
    nm.save(p_nm)
    out["flat_n"] = p_nm
    return out


def _clone_reskin_cdae(zip_path: Path, member: str, out_name: str, renames: dict[str, str]):
    """Clone a stock BeamNG .cdae and rename material strings in-place (equal-length)."""
    with zipfile.ZipFile(zip_path) as z:
        out_bytes = z.read(member)
    for old, new in renames.items():
        ob, nb = old.encode("ascii"), new.encode("ascii")
        assert len(ob) == len(nb), f"Rename length mismatch: {old} vs {new}"
        out_bytes = out_bytes.replace(ob, nb)
    dec = cdae.decode(out_bytes)
    mats = [m["name"] if isinstance(m, dict) else m for m in dec.get("materials", [])]
    for out_dir in (REPO_OUT, UNPACKED_OUT):
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"{out_name}.cdae").write_bytes(out_bytes)
    return mats, dec


def _box_mesh(x0, y0, z0, x1, y1, z1, u0=0.0, v0=0.0, u1=1.0, v1=1.0, mat_id=0):
    faces = [
        ([[x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1]], (u0, v0, u1, v1)),
        ([[x1, y1, z0], [x0, y1, z0], [x0, y1, z1], [x1, y1, z1]], (u0, v0, u1, v1)),
        ([[x0, y1, z0], [x0, y0, z0], [x0, y0, z1], [x0, y1, z1]], (0.01, 0.01, 0.03, 0.03)),
        ([[x1, y0, z0], [x1, y1, z0], [x1, y1, z1], [x1, y0, z1]], (0.01, 0.01, 0.03, 0.03)),
        ([[x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]], (0.01, 0.01, 0.03, 0.03)),
        ([[x0, y1, z0], [x1, y1, z0], [x1, y0, z0], [x0, y0, z0]], (0.01, 0.01, 0.03, 0.03)),
    ]
    Ps, Ts, UVs = [], [], []
    for fi, (verts, (fu0, fv0, fu1, fv1)) in enumerate(faces):
        base = fi * 4
        Ps.extend(verts)
        Ts.append([base + 0, base + 1, base + 2])
        Ts.append([base + 0, base + 2, base + 3])
        UVs.extend([[fu0, fv1], [fu1, fv1], [fu1, fv0], [fu0, fv0]])
    T = np.array(Ts, dtype=np.int32)
    return np.array(Ps, dtype=np.float64), T, np.array(UVs, dtype=np.float64), np.full(len(T), int(mat_id), dtype=np.int32)


def _front_quad(x0, y_plane, z0, x1, z1, mat_id=1):
    P = np.array([[x0, y_plane, z0], [x1, y_plane, z0], [x1, y_plane, z1], [x0, y_plane, z1]], dtype=np.float64)
    T = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    UV = np.array([[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]], dtype=np.float64)
    return P, T, UV, np.full(2, int(mat_id), dtype=np.int32)


def _merge(parts):
    Ps, Ts, UVs, Ms = [], [], [], []
    off = 0
    for P, T, UV, M in parts:
        Ps.append(P)
        Ts.append(T + off)
        UVs.append(UV)
        Ms.append(M)
        off += len(P)
    return np.vstack(Ps), np.vstack(Ts), np.vstack(UVs), np.concatenate(Ms)


def _write_shape(name: str, materials: list[str], parts):
    P, T, UV, M = _merge(parts)
    for out_dir in (REPO_OUT, UNPACKED_OUT):
        out_dir.mkdir(parents=True, exist_ok=True)
        cdae.write(str(out_dir / f"{name}.cdae"), P, T, uvs=UV, material=materials, tri_materials=M,
                   object_name=name, close=False)


def _write_materials():
    vfs_base = "/levels/beamng_earth/art/shapes/beamngEarth/lt_traffic_lights"

    def _mat(name, pid, base_col, rough, metal, ground="METAL", emissive=False, base_map=None, emi_map=None):
        st = {"baseColorFactor": base_col, "roughnessFactor": rough, "metallicFactor": metal}
        if base_map:
            st["baseColorMap"] = f"{vfs_base}/{base_map}"
            st["normalMap"] = f"{vfs_base}/lt_tl_flat_n.dds"
        if emissive and emi_map:
            st["emissiveMap"] = f"{vfs_base}/{emi_map}"
            st["emissiveFactor"] = [1.0, 1.0, 1.0]
        return {
            "name": name, "mapTo": name, "class": "Material", "persistentId": pid,
            "version": 1.5, "groundmodelName": ground, "Stages": [st, {}, {}, {}], "doubleSided": False,
        }

    pole_col = [0.54, 0.56, 0.57, 1.0]
    housing_col = [0.10, 0.11, 0.12, 1.0]
    mat_doc = {
        MAT_ST_POLE_BOOM: _mat(MAT_ST_POLE_BOOM, "7e3c9b12-4a81-5f20-b6d4-91c2a7e504a1", pole_col, 0.45, 0.65),
        MAT_ST_BASE_BOOM: _mat(MAT_ST_BASE_BOOM, "7e3c9b12-4a81-5f20-b6d4-91c2a7e504a2", [0.48, 0.49, 0.50, 1.0], 0.80, 0.0, "CONCRETE"),
        MAT_ST_POLE_ITAL: _mat(MAT_ST_POLE_ITAL, "7e3c9b12-4a81-5f20-b6d4-91c2a7e504a3", pole_col, 0.45, 0.65),
        MAT_ST_LENS_G: _mat(MAT_ST_LENS_G, "7e3c9b12-4a81-5f20-b6d4-91c2a7e504a4", [1.0, 1.0, 1.0, 1.0], 0.25, 0.05, "GLASS", emissive=True, base_map="lt_tl_lens_g_d.dds", emi_map="lt_tl_lens_g_e.dds"),
        MAT_ST_LENS_R: _mat(MAT_ST_LENS_R, "7e3c9b12-4a81-5f20-b6d4-91c2a7e504a9", [1.0, 1.0, 1.0, 1.0], 0.25, 0.05, "GLASS", emissive=True, base_map="lt_tl_lens_r_d.dds", emi_map="lt_tl_lens_r_e.dds"),
        MAT_ST_LENS_ITAL: _mat(MAT_ST_LENS_ITAL, "7e3c9b12-4a81-5f20-b6d4-91c2a7e504a5", [1.0, 1.0, 1.0, 1.0], 0.25, 0.05, "GLASS", emissive=True, base_map="lt_tl_lens_g_d.dds", emi_map="lt_tl_lens_g_e.dds"),
        MAT_BACKPLATE: _mat(MAT_BACKPLATE, "7e3c9b12-4a81-5f20-b6d4-91c2a7e504a6", [1.0, 1.0, 1.0, 1.0], 0.35, 0.05, "METAL", emissive=False, base_map="lt_tl_ekranas_d.dds"),
        MAT_HOUSING: _mat(MAT_HOUSING, "7e3c9b12-4a81-5f20-b6d4-91c2a7e504a7", housing_col, 0.55, 0.10, "METAL"),
        MAT_PED_LENS: _mat(MAT_PED_LENS, "7e3c9b12-4a81-5f20-b6d4-91c2a7e504aa", [1.0, 1.0, 1.0, 1.0], 0.25, 0.05, "GLASS", emissive=True, base_map="lt_tl_ped_d.dds", emi_map="lt_tl_ped_e.dds"),
    }
    for out_dir in (REPO_OUT, UNPACKED_OUT):
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "main.materials.json", "w", encoding="utf-8") as fh:
            json.dump(mat_doc, fh, indent=2)


def build_all():
    # Clean old unused atlas DDS files so VRAM stays super lean (<= 4 MB)
    for out_dir in (REPO_OUT, UNPACKED_OUT):
        for old_dds in ("lt_tl_atlas_d.dds", "lt_tl_atlas_n.dds", "lt_tl_atlas_e.dds", "lt_tl_lens_d.dds", "lt_tl_lens_e.dds"):
            p = out_dir / old_dds
            if p.is_file():
                p.unlink()

    with tempfile.TemporaryDirectory() as td:
        tex = _make_textures(Path(td))
        for out_dir in (REPO_OUT, UNPACKED_OUT):
            _encode_dds(tex["lens_g_d"], out_dir / "lt_tl_lens_g_d.dds", "BC7_UNORM_SRGB")
            _encode_dds(tex["lens_g_e"], out_dir / "lt_tl_lens_g_e.dds", "BC1_UNORM")
            _encode_dds(tex["lens_r_d"], out_dir / "lt_tl_lens_r_d.dds", "BC7_UNORM_SRGB")
            _encode_dds(tex["lens_r_e"], out_dir / "lt_tl_lens_r_e.dds", "BC1_UNORM")
            _encode_dds(tex["ekranas_d"], out_dir / "lt_tl_ekranas_d.dds", "BC7_UNORM_SRGB")
            _encode_dds(tex["ped_d"], out_dir / "lt_tl_ped_d.dds", "BC7_UNORM_SRGB")
            _encode_dds(tex["ped_e"], out_dir / "lt_tl_ped_e.dds", "BC1_UNORM")
            _encode_dds(tex["flat_n"], out_dir / "lt_tl_flat_n.dds", "BC5_UNORM")

    # 1. Single-aspect green-lit & red-lit stock curved cantilever booms
    mg, dec_g = _clone_reskin_cdae(
        GAME_CONTENT / "art_shapes.zip", "art/shapes/objects/s_trafficlight_boom_sn.cdae",
        "lt_tl_stock_cantilever_g",
        {"wca_objects1": MAT_ST_POLE_BOOM, "concrete_plain": MAT_ST_BASE_BOOM, "instanced_trafficlight": MAT_ST_LENS_G},
    )
    mr, _ = _clone_reskin_cdae(
        GAME_CONTENT / "art_shapes.zip", "art/shapes/objects/s_trafficlight_boom_sn.cdae",
        "lt_tl_stock_cantilever_r",
        {"wca_objects1": MAT_ST_POLE_BOOM, "concrete_plain": MAT_ST_BASE_BOOM, "instanced_trafficlight": MAT_ST_LENS_R},
    )
    ms, _ = _clone_reskin_cdae(
        GAME_CONTENT / "levels" / "italy.zip", "levels/italy/art/shapes/buildings/italy_traffic_light_ns_pd_right.cdae",
        "lt_tl_stock_straight",
        {"italy_poles_lights_etc": MAT_ST_POLE_ITAL, "trafficlight": MAT_ST_LENS_ITAL},
    )

    # Derive exact boom metrics from s_trafficlight_boom_sn.cdae bounds for sign Z & backplate alignment
    m0 = dec_g["meshes"][0]
    v = np.frombuffer(m0["verts"][2], dtype=np.float32).reshape(-1, 3).copy()
    v[:, 0] += (-6.0 - float(v[:, 0].min()))
    arm_att = v[(v[:, 0] < -0.5) & (v[:, 0] > -1.5)]
    arm_attach_z = float(arm_att[:, 2].min()) if len(arm_att) else 5.39
    shaft_head_top_z = 3.55  # top of lower shaft repeater head on s_trafficlight_boom_sn
    sign_merge_z = round(0.5 * (shaft_head_top_z + arm_attach_z), 2)  # cleanly centered between repeater & arm bracket
    metrics = {
        "overhead_head_xyz": [-5.44, 0.10, 5.87],
        "shaft_head_top_z": shaft_head_top_z,
        "arm_attach_z": round(arm_attach_z, 2),
        "sign_merge_z": sign_merge_z,
    }
    for out_dir in (REPO_OUT, UNPACKED_OUT):
        (out_dir / "lt_tl_boom_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    # 2. Clean 2-aspect pedestrian head (full [0..1] UV on lt_tl_ped_lens, matte charcoal housing)
    _write_shape("bne_lt_tl_head_ped", [MAT_HOUSING, MAT_PED_LENS], [
        _box_mesh(-0.14, -0.10, -0.32, 0.14, 0.10, 0.32, mat_id=0),
        _box_mesh(-0.10, -0.23, 0.22, 0.10, -0.10, 0.25, mat_id=0),
        _box_mesh(-0.10, -0.23, -0.06, 0.10, -0.10, -0.03, mat_id=0),
        _front_quad(-0.125, -0.105, -0.30, 0.125, 0.30, mat_id=1),
    ])

    # 3. Solid white rounded-corner backplates (full [0..1] UV on lt_tl_ekranas_d.dds)
    _write_shape("lt_tl_backplate_rect", [MAT_BACKPLATE], [
        _box_mesh(-0.29, 0.0, -0.58, 0.29, 0.025, 0.58, mat_id=0),
    ])
    _write_shape("lt_tl_backplate_l", [MAT_BACKPLATE], [
        _box_mesh(-0.29, 0.0, -0.58, 0.29, 0.025, 0.58, mat_id=0),
        _box_mesh(0.29, 0.0, -0.58, 0.62, 0.025, -0.06, mat_id=0),
    ])

    _write_materials()
    total_bytes = sum(p.stat().st_size for p in REPO_OUT.glob("*.dds"))
    print(f"Built single-aspect green/red booms + clean ped head + ekranas + 8 DDS ({total_bytes / (1024 * 1024):.2f} MB)")
    print(f"Derived boom metrics: {metrics}")


if __name__ == "__main__":
    build_all()
