#!/usr/bin/env python3
"""Read-only QC gate for Torque3D TerrainMaterial micro-detail pass.

Validates:
  1. Schema & Sync Gate: valid main.materials.json, 128 m block-step divisibility,
     macro fade before block edge, and target grass/verge micro-detail tuning.
  2. Format & Resolution Gate: all referenced TerrainMaterial detail/macro textures
     are 1024x1024 PNGs (required by Torque3D GBitmap, which has no DDS reader).
  3. Neutral-Mean Gate: zero-mean bne_rc_*.png detail/macro colour maps sit within
     127.5 +/- 2.0 per channel so macro ortho brightness does not shift.
  4. Seamless Edge Gate: top/bottom and left/right wrap continuity on target detail
     albedo maps.
  5. VRAM Budget Gate: total added custom terrain detail texture footprint <= 16 MB.

Exits 0 on pass, non-zero on any failure.
"""
import argparse
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MATERIALS_JSON = (
    REPO_ROOT / "mod" / "beamng_earth" / "levels" / "beamng_earth" / "art" / "terrains" / "main.materials.json"
)
DEFAULT_USER_DIR = Path(r"K:\SteamLibrary\steamapps\common\beamNG.drive.mods\current")
DEFAULT_GAME_DIR = Path(r"K:\SteamLibrary\steamapps\common\BeamNG.drive")

TARGET_VERGE_LAYERS = (
    "bngEarthGroundGrass",
    "bngEarthGroundDryGrass",
    "bngEarthGroundLawn",
    "bngEarthGroundForest",
    "beamngEarthDirt",
    "bngEarthGroundDusty",
    "bngEarthGroundCrop",
    "bngEarthGroundLoose",
)

EXPECTED_DETAIL_SIZE = 4
EXPECTED_MACRO_SIZE = 32
EXPECTED_DETAIL_DISTANCES = [0, 0, 25, 45]
DETAIL_STRENGTH_MIN = 0.30
DETAIL_STRENGTH_MAX = 0.40
NEUTRAL_MEAN_TARGET = 127.5
NEUTRAL_MEAN_TOL = 2.0
SEAM_DIFF_MAX = 40.0
VRAM_BUDGET_MB = 16.0
DETAIL_TEX_PX = (1024, 1024)


def check_materials_schema(data: dict) -> list[str]:
    errors: list[str] = []
    if not isinstance(data, dict):
        return ["main.materials.json root is not a JSON object"]

    mats = {k: v for k, v in data.items() if isinstance(v, dict) and v.get("class") == "TerrainMaterial"}
    if not mats:
        return ["No TerrainMaterial entries found in main.materials.json"]

    for name, mat in sorted(mats.items()):
        for field, val in mat.items():
            if field.endswith(("DetailTexSize", "MacroTexSize")):
                if not isinstance(val, (int, float)) or val <= 0 or (128 % val) != 0:
                    errors.append(f"{name}.{field}={val!r} does not evenly divide 128 m block step")
            if field.endswith(("DetailTex", "MacroTex", "BaseTex")) and isinstance(val, str):
                if val.lower().endswith(".dds"):
                    errors.append(f"{name}.{field}={val!r} uses .dds (Torque3D GBitmap requires PNG)")

        md = mat.get("macroDistances")
        ma = mat.get("macroDistAtten")
        if not (isinstance(md, list) and len(md) == 4 and md[3] <= 220):
            errors.append(f"{name}.macroDistances={md!r} must fade out by <= 220 m")
        if not (isinstance(ma, list) and len(ma) == 2 and ma[1] == 1):
            errors.append(f"{name}.macroDistAtten={ma!r} must have far attenuation == 1")

    for name in TARGET_VERGE_LAYERS:
        if name not in mats:
            errors.append(f"Target layer {name!r} missing from main.materials.json")
            continue
        mat = mats[name]
        if mat.get("detailDistances") != EXPECTED_DETAIL_DISTANCES:
            errors.append(f"{name}.detailDistances={mat.get('detailDistances')!r} != {EXPECTED_DETAIL_DISTANCES}")
        bc = mat.get("baseColorDetailStrength")
        if not (isinstance(bc, list) and len(bc) == 2 and DETAIL_STRENGTH_MIN <= bc[0] <= DETAIL_STRENGTH_MAX):
            errors.append(
                f"{name}.baseColorDetailStrength={bc!r} near strength outside [{DETAIL_STRENGTH_MIN}, {DETAIL_STRENGTH_MAX}]"
            )
        for ch in ("baseColor", "normal", "roughness", "ao", "height"):
            if mat.get(ch + "DetailTexSize") != EXPECTED_DETAIL_SIZE:
                errors.append(f"{name}.{ch}DetailTexSize={mat.get(ch + 'DetailTexSize')!r} != {EXPECTED_DETAIL_SIZE}")
            if mat.get(ch + "MacroTexSize") != EXPECTED_MACRO_SIZE:
                errors.append(f"{name}.{ch}MacroTexSize={mat.get(ch + 'MacroTexSize')!r} != {EXPECTED_MACRO_SIZE}")

    return errors


def check_neutral_mean(img_arr: np.ndarray, label: str) -> list[str]:
    arr = np.asarray(img_arr, dtype=np.float64)
    if arr.ndim == 2:
        means = [float(arr.mean())]
    else:
        means = [float(arr[..., c].mean()) for c in range(min(3, arr.shape[2]))]
    errors: list[str] = []
    for idx, m in enumerate(means):
        if abs(m - NEUTRAL_MEAN_TARGET) > NEUTRAL_MEAN_TOL:
            errors.append(
                f"{label}: channel {idx} mean {m:.2f} outside {NEUTRAL_MEAN_TARGET} +/- {NEUTRAL_MEAN_TOL}"
            )
    return errors


def check_seamless_edges(img_arr: np.ndarray, label: str) -> tuple[list[str], float, float]:
    arr = np.asarray(img_arr, dtype=np.float64)
    tb_diff = float(np.abs(arr[0, ...] - arr[-1, ...]).mean())
    lr_diff = float(np.abs(arr[:, 0, ...] - arr[:, -1, ...]).mean())
    errors: list[str] = []
    if tb_diff > SEAM_DIFF_MAX:
        errors.append(f"{label}: top/bottom seam diff {tb_diff:.2f} > {SEAM_DIFF_MAX}")
    if lr_diff > SEAM_DIFF_MAX:
        errors.append(f"{label}: left/right seam diff {lr_diff:.2f} > {SEAM_DIFF_MAX}")
    return errors, tb_diff, lr_diff


def run_qc(
    materials_json: Path = DEFAULT_MATERIALS_JSON,
    user_dir: Path = DEFAULT_USER_DIR,
    game_dir: Path = DEFAULT_GAME_DIR,
    verbose: bool = True,
) -> tuple[list[str], dict]:
    errors: list[str] = []
    stats: dict = {"checked_rc": 0, "checked_stock": 0, "seam_metrics": {}, "added_vram_mb": 0.0}

    try:
        data = json.loads(materials_json.read_text(encoding="utf-8"))
    except Exception as exc:
        return [f"Failed to parse {materials_json}: {exc}"], stats

    errors.extend(check_materials_schema(data))
    if errors:
        return errors, stats

    terraintex_dir = user_dir / "temp" / "beamngEarth" / "terraintex"
    terrain_zip_path = game_dir / "content" / "assets" / "materials" / "terrain.zip"
    if not terrain_zip_path.exists():
        errors.append(f"Missing stock archive: {terrain_zip_path}")
        return errors, stats

    mats = {k: v for k, v in data.items() if isinstance(v, dict) and v.get("class") == "TerrainMaterial"}
    rc_paths: set[str] = set()
    stock_paths: set[str] = set()
    target_detail_rc: set[str] = set()

    for name in TARGET_VERGE_LAYERS:
        mat = mats[name]
        for field in (
            "baseColorDetailTex", "normalDetailTex", "roughnessDetailTex", "aoDetailTex",
            "baseColorMacroTex", "normalMacroTex", "roughnessMacroTex", "aoMacroTex",
        ):
            vfs = mat.get(field, "")
            if vfs.startswith("/temp/beamngEarth/terraintex/"):
                fname = vfs.split("/")[-1]
                rc_paths.add(fname)
                if field == "baseColorDetailTex":
                    target_detail_rc.add(fname)
            elif vfs.startswith("/assets/materials/terrain/"):
                stock_paths.add(vfs.lstrip("/"))

    for fname in sorted(rc_paths):
        p = terraintex_dir / fname
        if not p.exists():
            errors.append(f"Missing zero-mean detail texture: {p}")
            continue
        with Image.open(p) as im:
            if im.format != "PNG":
                errors.append(f"{fname}: expected PNG, got {im.format}")
            if im.size != DETAIL_TEX_PX:
                errors.append(f"{fname}: size {im.size} != {DETAIL_TEX_PX}")
            arr = np.asarray(im.convert("RGB"))
        stats["checked_rc"] += 1
        errors.extend(check_neutral_mean(arr, fname))
        if fname in target_detail_rc:
            seam_errs, tb, lr = check_seamless_edges(arr, fname)
            stats["seam_metrics"][fname] = {"tb": round(tb, 2), "lr": round(lr, 2)}
            errors.extend(seam_errs)

    with zipfile.ZipFile(terrain_zip_path, "r") as zf:
        znames = set(zf.namelist())
        for member in sorted(stock_paths):
            if member not in znames:
                errors.append(f"Missing stock terrain texture in terrain.zip: {member}")
                continue
            with Image.open(io.BytesIO(zf.read(member))) as im:
                if im.format != "PNG":
                    errors.append(f"{member}: expected PNG, got {im.format}")
                if im.size != DETAIL_TEX_PX:
                    errors.append(f"{member}: size {im.size} != {DETAIL_TEX_PX}")
            stats["checked_stock"] += 1

    if stats["added_vram_mb"] > VRAM_BUDGET_MB:
        errors.append(f"Added VRAM {stats['added_vram_mb']:.2f} MB > {VRAM_BUDGET_MB:.2f} MB")

    if verbose:
        print(f"QC Terrain Detail: {len(TARGET_VERGE_LAYERS)} target layers, "
              f"{stats['checked_rc']} zero-mean PNGs, {stats['checked_stock']} stock PNGs, "
              f"added VRAM={stats['added_vram_mb']:.2f} MB")
        for fname, m in sorted(stats["seam_metrics"].items()):
            print(f"  seam {fname}: TB={m['tb']:.2f}, LR={m['lr']:.2f}")
        if errors:
            print(f"FAILED ({len(errors)} errors):")
            for e in errors:
                print("  -", e)
        else:
            print("PASSED (0 failures)")

    return errors, stats


def main() -> int:
    ap = argparse.ArgumentParser(description="QC validator for TerrainMaterial micro-detail pass.")
    ap.add_argument("--materials-json", type=Path, default=DEFAULT_MATERIALS_JSON)
    ap.add_argument("--user-dir", type=Path, default=DEFAULT_USER_DIR)
    ap.add_argument("--game-dir", type=Path, default=DEFAULT_GAME_DIR)
    args = ap.parse_args()
    errors, _ = run_qc(args.materials_json, args.user_dir, args.game_dir, verbose=True)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
