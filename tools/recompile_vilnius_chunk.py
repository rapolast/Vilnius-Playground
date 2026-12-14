"""Recompile a single Vilnius LoD2 chunk (.dae) from _archive_vilnius_lod2_dae\\ (or vilnius_lod2\\)
back into vilnius_lod2/<chunk_name>.cdae, clear its BeamNG temp/ cache, and verify parity in < 5 s.

Usage:
    python tools/recompile_vilnius_chunk.py vilnius_chunk250__0_-1
    python tools/recompile_vilnius_chunk.py skyline/vilnius_skyline_-1_-1
"""
import argparse
import os
import sys
import time

TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(TOOLS_DIR)
SCRIPTS_DIR = os.path.join(REPO_DIR, "scripts")
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

import compile_vilnius_lod2_cdae as compiler  # noqa: E402


def resolve_source_dae(name):
    norm = name.replace("\\", "/").strip()
    if norm.lower().endswith(".cdae"):
        norm = norm[:-5]
    if not norm.lower().endswith(".dae"):
        norm += ".dae"

    candidates = [norm]
    if "/" not in norm and norm.startswith("vilnius_skyline_"):
        candidates.append("skyline/" + norm)

    for rel in candidates:
        arch_p = os.path.join(compiler.ARCHIVE_DIR, rel.replace("/", os.sep))
        if os.path.isfile(arch_p):
            return rel, arch_p
        live_p = os.path.join(compiler.LOD2_DIR, rel.replace("/", os.sep))
        if os.path.isfile(live_p):
            return rel, live_p

    raise FileNotFoundError(
        f"Source .dae not found for {name!r} in {compiler.ARCHIVE_DIR} or {compiler.LOD2_DIR}"
    )


def main():
    ap = argparse.ArgumentParser(description="Recompile one Vilnius LoD2 chunk .dae -> .cdae with parity checks")
    ap.add_argument("chunk_name", help="Chunk name (e.g. vilnius_chunk250__0_-1 or skyline/vilnius_skyline_-1_-1)")
    args = ap.parse_args()

    t0 = time.perf_counter()
    rel_dae, dae_path = resolve_source_dae(args.chunk_name)
    cdae_rel = rel_dae[:-4] + ".cdae"
    cdae_path = os.path.join(compiler.LOD2_DIR, cdae_rel.replace("/", os.sep))
    os.makedirs(os.path.dirname(cdae_path), exist_ok=True)

    mat_map = compiler.load_materials_map()
    P, N, UV, C, T, TM, mat_names = compiler.parse_dae(dae_path)
    raw = compiler.cdae.encode(
        P, T, normals=N, uvs=UV, material=mat_names, tri_materials=TM,
        colors=C, close=False, split_drawn=(len(P) > compiler.cdae.VERTS_MAX),
    )
    with open(cdae_path, "wb") as f:
        f.write(raw)

    stats = compiler.verify_parity(dae_path, cdae_path, P, UV, T, TM, mat_names, mat_map, golden_temp_cdae=None)

    cleared = 0
    target_name = os.path.basename(cdae_path).lower()
    if os.path.isdir(compiler.BNG_TEMP):
        for dp, _, fns in os.walk(compiler.BNG_TEMP):
            if "vilnius_lod2" in dp.lower():
                for fn in fns:
                    if fn.lower() == target_name:
                        try:
                            os.remove(os.path.join(dp, fn))
                            cleared += 1
                        except OSError:
                            pass

    dt = time.perf_counter() - t0
    print(f"PASS {rel_dae} -> {cdae_rel} in {dt:.2f}s")
    print(f"  source     : {dae_path}")
    print(f"  verts/tris : {stats['verts_cdae']:,} / {stats['tris_cdae']:,} (flipped={stats['flipped_tris']})")
    print(f"  bbox_delta : {stats['bbox_delta_m']:.6f} m | uv_delta={stats['uv_delta']:.6f}")
    print(f"  materials  : {len(stats['materials'])} (100% in main.materials.json)")
    print(f"  cdae_size  : {stats['cdae_bytes']/1e3:.1f} KB | temp_cleared={cleared}")


if __name__ == "__main__":
    main()
