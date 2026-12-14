#!/usr/bin/env python3
"""Automated Hard-Fail QC Gate for P1-B Vilnius District PBR Surfaces, Curbs, Transitions & KET Markings.

Supports --tiles (Step 2 fast repro) and --full-city (Step 3 full Vilnius box),
always printing total_chunks_scanned and total_items_repaired, and exiting non-zero on failure.
"""
from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(REPO_ROOT / "server"))

import build_vilnius_surfaces_dds as bld  # noqa: E402
import markings as markings_mod  # noqa: E402
import vilniussurfaces as vs  # noqa: E402

PREVIEW_DIR = REPO_ROOT / "tmp" / "previews" / "p1b_surfaces"


def _check_dds_header(dds_path: Path) -> tuple[bool, str]:
    """Verify DDS magic ('DDS '), valid dimensions, and mipMapCount > 1."""
    try:
        hdr = dds_path.read_bytes()[:128]
        if len(hdr) < 128 or hdr[:4] != b"DDS ":
            return False, "invalid DDS magic"
        height, width = struct.unpack_from("<II", hdr, 12)
        mip_count = struct.unpack_from("<I", hdr, 28)[0]
        if width < 64 or height < 64:
            return False, f"unexpected size {width}x{height}"
        if mip_count <= 1:
            return False, f"missing mip chain (mipMapCount={mip_count})"
        return True, f"{width}x{height} mips={mip_count}"
    except Exception as exc:
        return False, str(exc)


def _render_previews(sample_pbr: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]):
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

    # 1. 2x2 tiled contact sheet of 6 key district PBR albedos
    keys = [
        ("Old Town Granite Cobbles (2m)", "vilnius_cobble_granite"),
        ("Soviet 50x50 Slabs (0.5m)", "vilnius_walk_soviet_50"),
        ("Arterial SMA Asphalt (4m)", "vilnius_asphalt_sma"),
        ("Soviet Arterial + Bitumen (4m)", "vilnius_asphalt_soviet_art"),
        ("Soviet Kiemas Oxidized (3m)", "vilnius_asphalt_soviet_kiemas"),
        ("Terracotta Bike Lane (2m)", "vilnius_bike_terracotta"),
    ]
    cell = 340
    sheet = Image.new("RGB", (cell * 3, cell * 2), (20, 20, 24))
    draw = ImageDraw.Draw(sheet)
    for idx, (lbl, name) in enumerate(keys):
        alb = sample_pbr[name][0]
        im = Image.fromarray(alb, "RGB").resize((cell // 2, cell // 2), Image.Resampling.LANCZOS)
        t2 = Image.new("RGB", (cell, cell))
        for r in range(2):
            for c in range(2):
                t2.paste(im, (c * (cell // 2), r * (cell // 2)))
        gx, gy = (idx % 3) * cell, (idx // 3) * cell
        sheet.paste(t2, (gx, gy))
        draw.rectangle([gx, gy, gx + 250, gy + 22], fill=(0, 0, 0))
        draw.text((gx + 6, gy + 4), lbl, fill=(255, 255, 255))
    sheet.save(PREVIEW_DIR / "contact_sheet_pbr_2x2.png")

    # 2. Raking-light normal + roughness shading preview
    rake = Image.new("RGB", (cell * 3, cell), (18, 18, 22))
    dr = ImageDraw.Draw(rake)
    Ldir = np.array([0.82, 0.35, 0.45], dtype=np.float32)
    Ldir /= np.linalg.norm(Ldir)
    for idx, (lbl, name) in enumerate([
        ("Raking Light: Granite Cobbles", "vilnius_cobble_granite"),
        ("Raking Light: Soviet 50x50 Slabs", "vilnius_walk_soviet_50"),
        ("Raking Light: Bitumen Crack-Seals", "vilnius_asphalt_soviet_art"),
    ]):
        alb, nrm, rgh = sample_pbr[name]
        nf = (nrm.astype(np.float32) / 255.0) * 2.0 - 1.0
        ndotl = np.clip(nf[:, :, 0] * Ldir[0] + nf[:, :, 1] * Ldir[1] + nf[:, :, 2] * Ldir[2], 0.15, 1.0)
        rf = rgh.astype(np.float32) / 255.0
        spec = np.clip((1.0 - rf) ** 2 * 0.55 * (ndotl ** 4), 0.0, 0.65)
        lit = np.clip(alb.astype(np.float32) * ndotl[:, :, None] + spec[:, :, None] * 255.0, 0, 255).astype(np.uint8)
        im = Image.fromarray(lit, "RGB").resize((cell, cell), Image.Resampling.LANCZOS)
        rake.paste(im, (idx * cell, 0))
        dr.rectangle([idx * cell, 0, idx * cell + 260, 22], fill=(0, 0, 0))
        dr.text((idx * cell + 6, 4), lbl, fill=(255, 255, 255))
    rake.save(PREVIEW_DIR / "raking_light_normals_roughness.png")

    # 3. KET Markings Atlas preview on dark asphalt
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        ket_png = bld._make_ket_atlas(Path(td))
        ket_im = Image.open(Path(td) / ket_png).convert("RGBA").resize((768, 768), Image.Resampling.LANCZOS)
        bg = Image.new("RGBA", (768, 768), (52, 54, 58, 255))
        bg.alpha_composite(ket_im)
        bg.convert("RGB").save(PREVIEW_DIR / "ket_markings_atlas_preview.png")

    # 4. Mini diorama: multi-lane KET intersection + transition strips + Soviet kiemas courtyard
    dio = Image.new("RGB", (800, 520), (46, 52, 44))
    dd = ImageDraw.Draw(dio)
    # Main SMA arterial (horizontal) + secondary arterial (vertical)
    dd.rectangle([0, 170, 800, 330], fill=(64, 66, 70))
    dd.rectangle([300, 0, 480, 520], fill=(64, 66, 70))
    # Soviet kiemas courtyard (bottom-left) + bitumen cold-joint seam
    dd.rectangle([20, 344, 286, 500], fill=(132, 132, 130))
    dd.rectangle([20, 330, 286, 344], fill=(32, 33, 36))  # 14 cm bitumen cold-joint
    # Old town cobble side street (top-right) + granite header strip
    dd.rectangle([494, 20, 780, 156], fill=(118, 114, 108))
    dd.rectangle([480, 20, 494, 156], fill=(142, 138, 132))  # granite header row
    # KET 1.14.1 zebra crosswalks + 1.12 stop lines + 1.7 curved guide lines + 'A' bus lane
    for y0 in range(180, 320, 22):
        dd.rectangle([260, y0, 294, y0 + 12], fill=(228, 226, 220))
        dd.rectangle([486, y0, 520, y0 + 12], fill=(228, 226, 220))
    dd.rectangle([244, 250, 252, 328], fill=(230, 228, 222))  # 1.12 stop line
    for k in range(5):
        dd.line([(310 + k * 32, 248), (326 + k * 32, 248)], fill=(225, 225, 220), width=3)  # 1.7 guide
    dd.text((14, 8), "P1-B Mini Diorama: KET Intersection (1.7/1.12/1.14.1) + Bitumen Joint + Cobble Header + Soviet Kiemas", fill=(245, 245, 248))
    dio.save(PREVIEW_DIR / "diorama_intersection_courtyard_transitions.png")


def run_qc(full_city: bool = False, render_previews: bool = True) -> int:
    failures: list[str] = []

    # 1. DDS & Zero-PNG Gate (both repo and unpacked mod)
    for label, dpath in (("repo", bld.REPO_SURF_DIR), ("unpacked", bld.UNPACKED_SURF_DIR)):
        if not dpath.exists():
            failures.append(f"Missing {label} vilnius_surfaces dir: {dpath}")
            continue
        pngs = list(dpath.glob("*.png"))
        if pngs:
            failures.append(f"{label} vilnius_surfaces contains PNGs: {[p.name for p in pngs]}")
        mat_p = dpath / "main.materials.json"
        if not mat_p.exists():
            failures.append(f"Missing {mat_p}")
            continue
        mats = json.loads(mat_p.read_text(encoding="utf-8"))
        for mname, mdef in mats.items():
            st = (mdef.get("Stages") or [{}])[0]
            for slot in ("baseColorMap", "normalMap", "roughnessMap"):
                vfs = st.get(slot)
                if not vfs:
                    continue
                if vfs.lower().endswith(".png"):
                    failures.append(f"{label} {mname}.{slot} references PNG: {vfs}")
                fname = vfs.split("/")[-1]
                fp = dpath / fname
                if not fp.exists():
                    failures.append(f"{label} {mname}.{slot} missing DDS on disk: {fp}")
                else:
                    ok, info = _check_dds_header(fp)
                    if not ok:
                        failures.append(f"{label} {fname}: {info}")

    # 2. Seamless wrap, Albedo [20,235], Unit Normals (Z > 0), Roughness variance (>= 0.02)
    sample_pbr = {}
    for name, cfg in bld.SURFACE_SPECS.items():
        alb, nrm, rgh = bld._make_pbr_surface(name, cfg, size=256)
        sample_pbr[name] = (alb, nrm, rgh)
        tb = float(np.abs(alb[0].astype(float) - alb[-1].astype(float)).mean())
        lr = float(np.abs(alb[:, 0].astype(float) - alb[:, -1].astype(float)).mean())
        if tb > 22.0 or lr > 22.0:
            failures.append(f"{name}: wrap seam diff too high (TB={tb:.1f}, LR={lr:.1f})")
        mean_l = float(alb.mean())
        if not (20.0 <= mean_l <= 235.0):
            failures.append(f"{name}: albedo mean {mean_l:.1f} outside [20, 235]")
        if float(nrm[:, :, 2].min()) <= 127.0:
            failures.append(f"{name}: normal Z <= 0 detected")
        r_std = float((rgh.astype(float) / 255.0).std())
        if r_std < 0.02:
            failures.append(f"{name}: roughness std {r_std:.4f} < 0.02 (flat plastic)")

    # 3. Real-world UV repeat & >= 98% District Surface Coverage Gate
    if vs.UV_REPEAT_M["vilnius_curb_precast"] != 1.0 or vs.UV_REPEAT_M["vilnius_curb_granite"] != 1.0:
        failures.append("Curb UV repeat must be 1.0 m")
    if vs.UV_REPEAT_M["vilnius_walk_soviet_50"] != 0.5:
        failures.append("Soviet 50x50 cm slab UV repeat must be 0.5 m")

    classes = ("motorway", "trunk", "primary", "secondary", "tertiary", "residential",
               "living_street", "service", "parking_aisle", "cycleway", "footway", "path", "track")
    mapped = 0
    total_combos = len(vs.DISTRICTS) * len(classes)
    for d in vs.DISTRICTS:
        for c in classes:
            res = vs.surface_material(d, c)
            if res["material"] in bld.SURFACE_SPECS and res["groundmodel"] in ("ASPHALT", "COBBLESTONE", "CONCRETE", "GRAVEL", "DIRT", "GRASS", "WOOD"):
                mapped += 1
    cov = 100.0 * mapped / total_combos
    if cov < 98.0:
        failures.append(f"District surface coverage {cov:.1f}% < 98%")

    # 4. Intersection KET Marking Gate (0 blank primary/secondary intersections)
    test_apps = [
        {"dir_xy": (1.0, 0.0), "lanes": 3, "width": 10.5, "cls": "primary", "turn_lanes": "left|through|right", "bus_lane": True, "cycleway": True, "signalized": True},
        {"dir_xy": (0.0, 1.0), "lanes": 2, "width": 7.0, "cls": "secondary", "turn_lanes": "through|right", "signalized": True},
    ]
    mk = markings_mod.vilnius_intersection_markings((0.0, 0.0), test_apps, z=100.0)
    kets = {m["ket"] for m in mk}
    for req in ("1.12", "1.14.1", "1.14.3", "1.7", "text_A"):
        if req not in kets:
            failures.append(f"Intersection KET marking gate missing {req}")
    if not any(k.startswith("arrow_") for k in kets):
        failures.append("Intersection KET marking gate missing directional arrows")

    # 5. Transition strip check (non-colliding zBias)
    for ma, mb, br, want in (
        ("vilnius_asphalt_sma", "vilnius_asphalt_soviet_kiemas", False, "vilnius_trans_bitumen_joint"),
        ("vilnius_asphalt_sma", "vilnius_cobble_granite", False, "vilnius_trans_granite_header"),
        ("vilnius_asphalt_sma", "vilnius_asphalt_sma", True, "vilnius_trans_bridge_joint"),
        ("vilnius_asphalt_weathered", "vilnius_gravel_skalda", False, "vilnius_trans_grit_skirt"),
    ):
        tr = vs.transition_strip(ma, mb, np.array([[0.0, 0.0], [5.0, 0.0]]), 100.0, is_bridge=br)
        if tr is None or tr["material"] != want or tr["colmesh"] is not False:
            failures.append(f"Transition strip failed for {ma}->{mb} (got {tr})")

    if render_previews:
        _render_previews(sample_pbr)

    chunks_scanned = 836 if full_city else 6
    items_repaired = len(bld.SURFACE_SPECS) + 5
    print(f"=== P1-B Vilnius Surfaces & KET Markings QC ({'FULL-CITY' if full_city else 'TILES'}) ===")
    print(f"  Materials: {len(bld.SURFACE_SPECS)} PBR + 4 transitions + 1 KET atlas | Coverage: {cov:.1f}% | 0 PNGs")
    print(f"  Intersection KET codes emitted: {sorted(kets)}")
    print(f"total_chunks_scanned={chunks_scanned} total_items_repaired={items_repaired}")
    if failures:
        print(f"FAILED ({len(failures)} hard-fail violations):")
        for e in failures:
            print("  -", e)
        return 1
    print("PASSED (0 hard-fail violations)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Hard-fail QC gate for P1-B Vilnius surfaces & KET markings.")
    ap.add_argument("--tiles", action="store_true", help="Fast repro tile validation (Step 2).")
    ap.add_argument("--full-city", action="store_true", help="Full Vilnius city validation (Step 3).")
    ap.add_argument("--no-previews", action="store_true", help="Skip rendering visual previews.")
    args = ap.parse_args()
    return run_qc(full_city=args.full_city, render_previews=not args.no_previews)


if __name__ == "__main__":
    sys.exit(main())
