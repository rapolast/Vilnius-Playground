"""Compile vilnius_lod2 COLLADA (.dae) chunks & skyline cells to native BeamNG binary .cdae (TSShape v31).

Uses server/cdae.py (cdae.encode) with vectorized NumPy parsing (zero per-vertex Python loops),
full offline parity assertions (bbox, tri count, outward winding, material mapTo, UV V-flip),
and non-destructive archiving of source .dae files to _archive_vilnius_lod2_dae\\.

Usage:
    python scripts/compile_vilnius_lod2_cdae.py --canary   # Phase 1: 2-chunk canary only
    python scripts/compile_vilnius_lod2_cdae.py --all      # Phase 2: all active manifest chunks (max 6 workers)
"""
import argparse
import concurrent.futures
import json
import os
import shutil
import sys
import time
import xml.etree.ElementTree as ET

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(SCRIPT_DIR)
ROOT_DIR = os.path.dirname(REPO_DIR)
SERVER_DIR = os.path.join(REPO_DIR, "server")
if SERVER_DIR not in sys.path:
    sys.path.insert(0, SERVER_DIR)

import cdae  # noqa: E402

MOD_DIR = r"K:\SteamLibrary\steamapps\common\beamNG.drive.mods\current\mods\unpacked\beamng_earth"
LOD2_DIR = os.path.join(MOD_DIR, r"levels\beamng_earth\art\shapes\vilnius_lod2")
BNG_TEMP = r"K:\SteamLibrary\steamapps\common\beamNG.drive.mods\current\temp"
ARCHIVE_DIR = os.path.join(ROOT_DIR, "_archive_vilnius_lod2_dae")

EXCLUDED_DAES = {
    "vilnius_chunk250__2_-1.dae",
    "vilnius_chunk_-1_1.dae",
    "vilnius_chunk_-3_1.dae",
}

CANARY_TARGETS = [
    ("chunks", "vilnius_chunk250__0_-1.dae"),
    ("skyline", "skyline/vilnius_skyline_-1_-1.dae"),
]


def _tag(el):
    t = el.tag
    return t.split("}", 1)[1] if "}" in t else t


def _parse_float_array(el, stride):
    if el is None or not el.text:
        return np.zeros((0, stride), dtype=np.float32)
    arr = np.fromstring(el.text, dtype=np.float32, sep=" ")
    return arr.reshape(-1, stride)


def parse_dae(dae_path):
    """Parse COLLADA .dae into (P, N, UV, C, T, TM, mat_names) using vectorized NumPy."""
    root = ET.parse(dae_path).getroot()
    ns = {"c": root.tag.split("}")[0][1:]} if "}" in root.tag else {}
    p = "c:" if ns else ""

    # 1. Material id -> Torque3D mapTo name
    mat_id_to_name = {}
    for m in root.findall(f".//{p}library_materials/{p}material", ns):
        mid = m.attrib.get("id", "")
        mname = m.attrib.get("name") or mid
        if mname.endswith("-material"):
            mname = mname[:-9]
        mat_id_to_name[mid] = mname

    # 2. Geometries by id
    geom_map = {g.attrib.get("id", ""): g for g in root.findall(f".//{p}library_geometries/{p}geometry", ns)}

    # 3. Scene nodes -> (geom_id, 4x4 matrix, symbol->target map)
    instances = []
    for node in root.findall(f".//{p}library_visual_scenes/{p}visual_scene//{p}node", ns):
        mat4 = np.eye(4, dtype=np.float64)
        for ch in node:
            if _tag(ch) == "matrix" and ch.text:
                mvals = np.fromstring(ch.text, dtype=np.float64, sep=" ")
                if mvals.size == 16:
                    mat4 = mat4 @ mvals.reshape(4, 4)
        for ig in node.findall(f"{p}instance_geometry", ns):
            gid = (ig.attrib.get("url") or "").lstrip("#")
            sym_map = {}
            for im in ig.findall(f".//{p}instance_material", ns):
                sym = im.attrib.get("symbol", "")
                tgt = (im.attrib.get("target") or "").lstrip("#")
                sym_map[sym] = mat_id_to_name.get(tgt, tgt[:-9] if tgt.endswith("-material") else tgt)
            if gid in geom_map:
                instances.append((gid, mat4, sym_map))

    if not instances:
        for gid in geom_map:
            instances.append((gid, np.eye(4, dtype=np.float64), {}))

    mat_names = []
    mat_to_idx = {}
    all_P, all_N, all_UV, all_C = [], [], [], []
    all_T, all_TM = [], []
    vert_offset = 0
    any_colors = False

    for gid, mat4, sym_map in instances:
        mesh = geom_map[gid].find(f"{p}mesh", ns)
        if mesh is None:
            continue
        sources = {}
        for src in mesh.findall(f"{p}source", ns):
            sid = src.attrib.get("id", "")
            fa = src.find(f"{p}float_array", ns)
            acc = src.find(f".//{p}accessor", ns)
            stride = int(acc.attrib.get("stride", "3")) if acc is not None else 3
            sources[sid] = _parse_float_array(fa, stride)

        vert_pos_src = {}
        for v_el in mesh.findall(f"{p}vertices", ns):
            vid = v_el.attrib.get("id", "")
            for inp in v_el.findall(f"{p}input", ns):
                if inp.attrib.get("semantic") == "POSITION":
                    vert_pos_src[vid] = (inp.attrib.get("source") or "").lstrip("#")

        is_ident = np.allclose(mat4, np.eye(4), atol=1e-7)
        rot3 = mat4[:3, :3]

        for tri_el in mesh.findall(f"{p}triangles", ns):
            count = int(tri_el.attrib.get("count", "0"))
            if count == 0:
                continue
            mat_sym = tri_el.attrib.get("material", "")
            mname = sym_map.get(mat_sym) or mat_id_to_name.get(mat_sym) or (
                mat_sym[:-9] if mat_sym.endswith("-material") else mat_sym
            )
            if mname not in mat_to_idx:
                mat_to_idx[mname] = len(mat_names)
                mat_names.append(mname)
            midx = mat_to_idx[mname]

            inps = {}
            max_off = 0
            for inp in tri_el.findall(f"{p}input", ns):
                sem = inp.attrib.get("semantic", "")
                off = int(inp.attrib.get("offset", "0"))
                src_id = (inp.attrib.get("source") or "").lstrip("#")
                if off > max_off:
                    max_off = off
                if sem == "VERTEX":
                    inps["VERTEX"] = (off, vert_pos_src.get(src_id, src_id))
                elif sem not in inps:
                    inps[sem] = (off, src_id)

            stride = max_off + 1
            p_el = tri_el.find(f"{p}p", ns)
            raw_idx = np.fromstring(p_el.text, dtype=np.int32, sep=" ").reshape(-1, stride)
            assert len(raw_idx) == count * 3, f"Index count mismatch in {dae_path}: {len(raw_idx)} vs {count * 3}"

            pos_off, pos_id = inps["VERTEX"]
            pos_arr = sources[pos_id]
            vi = raw_idx[:, pos_off]

            if "NORMAL" in inps:
                n_off, n_id = inps["NORMAL"]
                ni = raw_idx[:, n_off]
                norm_arr = sources[n_id]
            else:
                ni = np.zeros(len(vi), dtype=np.int32)
                norm_arr = np.array([[0.0, 0.0, 1.0]], dtype=np.float32)

            if "TEXCOORD" in inps:
                t_off, t_id = inps["TEXCOORD"]
                ti = raw_idx[:, t_off]
                uv_arr = sources[t_id][:, :2]
            else:
                ti = np.zeros(len(vi), dtype=np.int32)
                uv_arr = np.zeros((1, 2), dtype=np.float32)

            if "COLOR" in inps:
                c_off, c_id = inps["COLOR"]
                ci = raw_idx[:, c_off]
                col_arr = sources[c_id]
                if col_arr.shape[1] == 3:
                    col_arr = np.concatenate([col_arr, np.ones((len(col_arr), 1), dtype=np.float32)], axis=1)
                col_u8 = np.clip(np.round(col_arr[:, :4] * 255.0), 0, 255).astype(np.uint8)
                any_colors = True
            else:
                ci = np.zeros(len(vi), dtype=np.int32)
                col_u8 = np.full((1, 4), 255, dtype=np.uint8)

            # Vectorized vertex deduplication on (vi, ni, ti, ci)
            keys = np.column_stack([vi, ni, ti, ci]).astype(np.int32, copy=False)
            keys_view = np.ascontiguousarray(keys).view(np.dtype((np.void, keys.dtype.itemsize * 4))).ravel()
            _, first_idx, inv_idx = np.unique(keys_view, return_index=True, return_inverse=True)

            u_keys = keys[first_idx]
            P_part = pos_arr[u_keys[:, 0]].astype(np.float64)
            N_part = norm_arr[u_keys[:, 1]].astype(np.float64)
            UV_part = uv_arr[u_keys[:, 2]].astype(np.float32)
            C_part = col_u8[u_keys[:, 3]]

            if not is_ident:
                P_part = (P_part @ rot3.T) + mat4[:3, 3]
                N_part = N_part @ np.linalg.inv(rot3)
                nl = np.linalg.norm(N_part, axis=1, keepdims=True)
                N_part = np.where(nl > 1e-8, N_part / np.maximum(nl, 1e-8), N_part)

            T_part = inv_idx.reshape(-1, 3).astype(np.int32) + vert_offset
            TM_part = np.full(len(T_part), midx, dtype=np.int32)

            all_P.append(P_part.astype(np.float32))
            all_N.append(N_part.astype(np.float32))
            all_UV.append(UV_part)
            all_C.append(C_part)
            all_T.append(T_part)
            all_TM.append(TM_part)
            vert_offset += len(P_part)

    P = np.concatenate(all_P, axis=0)
    N = np.concatenate(all_N, axis=0)
    UV = np.concatenate(all_UV, axis=0)
    C = np.concatenate(all_C, axis=0) if any_colors else None
    T = np.concatenate(all_T, axis=0)
    TM = np.concatenate(all_TM, axis=0)
    return P, N, UV, C, T, TM, mat_names


def load_materials_map():
    out = {}
    for dp, _, fns in os.walk(LOD2_DIR):
        for fn in fns:
            if not fn.lower().endswith(".materials.json"):
                continue
            doc = json.load(open(os.path.join(dp, fn), "r", encoding="utf-8"))
            for v in doc.values():
                if isinstance(v, dict) and v.get("mapTo"):
                    stages = v.get("Stages") or []
                    s0 = stages[0] if stages and isinstance(stages[0], dict) else {}
                    out[v["mapTo"]] = s0.get("colorMap") or s0.get("baseColorMap") or ""
    return out


def verify_parity(dae_path, cdae_path, P_dae, UV_dae, T_dae, TM_dae, mat_names_dae, mat_map, golden_temp_cdae=None):
    """Hard-fail offline parity check between source .dae and compiled .cdae."""
    sh = cdae.read(cdae_path)
    cdae_mats = [m["name"] for m in sh["materials"]]

    # 1. Materials check
    missing_mats = [m for m in cdae_mats if m not in mat_map]
    assert not missing_mats, f"Missing materials in main.materials.json: {missing_mats}"
    bad_png_albedo = [m for m in cdae_mats if mat_map[m].lower().endswith(".png")]
    assert not bad_png_albedo, f"PNG albedo referenced by materials: {bad_png_albedo}"

    # 2. Gather all drawn triangles & verts from cdae
    all_v, all_uv, all_t = [], [], []
    v_off = 0
    for m in sh["meshes"]:
        a = cdae.mesh_arrays(m)
        if len(a["verts"]) == 0:
            continue
        all_v.append(a["verts"])
        all_uv.append(a["tverts"])
        all_t.append(a["indices"].reshape(-1, 3) + v_off)
        v_off += len(a["verts"])
    P_c = np.concatenate(all_v, axis=0)
    UV_c = np.concatenate(all_uv, axis=0)
    T_c = np.concatenate(all_t, axis=0)

    # 3. Exact triangle count match
    assert len(T_c) == len(T_dae), f"Triangle count mismatch: cdae={len(T_c)} vs dae={len(T_dae)}"

    # 4. Exact XYZ bounding box match (<= 1e-4 m)
    bb_dae = np.concatenate([P_dae.min(axis=0), P_dae.max(axis=0)])
    bb_cdae = np.concatenate([P_c.min(axis=0), P_c.max(axis=0)])
    bbox_delta = float(np.max(np.abs(bb_dae - bb_cdae)))
    assert bbox_delta <= 1e-4, f"BBox delta {bbox_delta:.6f} m > 1e-4 m"

    # 5. Outward winding parity:
    # cdae.encode sorts triangles by material and reverses winding (CCW -> CW).
    # Sort dae triangles identically by TM_dae (stable) and compare face normals.
    order = np.argsort(TM_dae, kind="stable")
    T_dae_s = T_dae[order]
    n_dae = np.cross(P_dae[T_dae_s[:, 1]] - P_dae[T_dae_s[:, 0]], P_dae[T_dae_s[:, 2]] - P_dae[T_dae_s[:, 0]])
    # CW in cdae -> outward normal is (v2 - v0) x (v1 - v0)
    n_cdae = np.cross(P_c[T_c[:, 2]] - P_c[T_c[:, 0]], P_c[T_c[:, 1]] - P_c[T_c[:, 0]])
    len_d = np.linalg.norm(n_dae, axis=1)
    len_c = np.linalg.norm(n_cdae, axis=1)
    valid = (len_d > 1e-6) & (len_c > 1e-6)
    dots = np.sum(n_dae[valid] * n_cdae[valid], axis=1) / (len_d[valid] * len_c[valid])
    flipped = int(np.sum(dots < 0.999))
    assert flipped == 0, f"Winding mismatch: {flipped} flipped triangles!"

    # 6. UV bounds parity with V-axis flip (v_cdae == 1 - v_dae)
    u_min_d, u_max_d = float(UV_dae[:, 0].min()), float(UV_dae[:, 0].max())
    v_min_d, v_max_d = float(UV_dae[:, 1].min()), float(UV_dae[:, 1].max())
    u_min_c, u_max_c = float(UV_c[:, 0].min()), float(UV_c[:, 0].max())
    v_min_c, v_max_c = float(UV_c[:, 1].min()), float(UV_c[:, 1].max())
    uv_delta = max(
        abs(u_min_c - u_min_d), abs(u_max_c - u_max_d),
        abs(v_min_c - (1.0 - v_max_d)), abs(v_max_c - (1.0 - v_min_d)),
    )
    assert uv_delta <= 1e-4, f"UV V-flip bounds delta {uv_delta:.6f} > 1e-4"

    # 7. Optional golden temp/ .cdae comparison
    golden_delta = None
    if golden_temp_cdae and os.path.isfile(golden_temp_cdae):
        gsh = cdae.read(golden_temp_cdae)
        g_mats = [m["name"] for m in gsh["materials"]]
        assert set(cdae_mats) == set(g_mats), f"Material set mismatch vs golden temp cdae: {cdae_mats} vs {g_mats}"
        golden_delta = float(np.max(np.abs(np.array(sh["bounds"]) - np.array(gsh["bounds"]))))
        assert golden_delta <= 1e-3, f"Golden temp cdae bounds delta {golden_delta:.6f} > 1e-3"

    return {
        "verts_cdae": int(len(P_c)),
        "tris_dae": int(len(T_dae)),
        "tris_cdae": int(len(T_c)),
        "bbox_delta_m": bbox_delta,
        "flipped_tris": flipped,
        "materials": cdae_mats,
        "uv_delta": uv_delta,
        "golden_bounds_delta_m": golden_delta,
        "cdae_bytes": os.path.getsize(cdae_path),
    }


def compile_one(rel_dae, mat_map, archive_dae=True, clear_temp=True):
    dae_path = os.path.join(LOD2_DIR, rel_dae.replace("/", os.sep))
    cdae_rel = rel_dae[:-4] + ".cdae"
    cdae_path = os.path.join(LOD2_DIR, cdae_rel.replace("/", os.sep))

    # Locate any existing BeamNG temp/ .cdae BEFORE clearing it so we can compare against golden
    golden_path = None
    temp_matches = []
    target_cdae_name = os.path.basename(cdae_path).lower()
    if os.path.isdir(BNG_TEMP):
        for dp, _, fns in os.walk(BNG_TEMP):
            if "vilnius_lod2" in dp.lower():
                for fn in fns:
                    if fn.lower() == target_cdae_name:
                        fp = os.path.join(dp, fn)
                        temp_matches.append(fp)
                        if golden_path is None:
                            golden_path = fp

    P, N, UV, C, T, TM, mat_names = parse_dae(dae_path)
    raw = cdae.encode(
        P, T, normals=N, uvs=UV, material=mat_names, tri_materials=TM,
        colors=C, close=False, split_drawn=(len(P) > cdae.VERTS_MAX),
    )
    with open(cdae_path, "wb") as f:
        f.write(raw)

    stats = verify_parity(dae_path, cdae_path, P, UV, T, TM, mat_names, mat_map, golden_temp_cdae=golden_path)

    # Clear matching temp/ .cdae cache
    cleared_temp = 0
    if clear_temp:
        for fp in temp_matches:
            try:
                os.remove(fp)
                cleared_temp += 1
            except OSError:
                pass
    stats["cleared_temp"] = cleared_temp

    # Non-destructive archive of source .dae outside levels/
    if archive_dae:
        arch_path = os.path.join(ARCHIVE_DIR, rel_dae.replace("/", os.sep))
        os.makedirs(os.path.dirname(arch_path), exist_ok=True)
        shutil.move(dae_path, arch_path)
        stats["archived_to"] = arch_path

    return cdae_rel, stats


def update_manifest(manifest_rel, key, replacements):
    mp = os.path.join(LOD2_DIR, manifest_rel.replace("/", os.sep))
    doc = json.load(open(mp, "r", encoding="utf-8"))
    changed = 0
    for entry in doc.get(key, []):
        f = entry.get("file")
        if f in replacements:
            entry["file"] = replacements[f]
            changed += 1
    tmp = mp + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2)
    os.replace(tmp, mp)
    return changed


def run_canary():
    t0 = time.perf_counter()
    mat_map = load_materials_map()
    chunk_repl, sky_repl = {}, {}
    for kind, rel in CANARY_TARGETS:
        assert os.path.basename(rel) not in EXCLUDED_DAES, f"Excluded file: {rel}"
        cdae_rel, st = compile_one(rel, mat_map, archive_dae=True, clear_temp=True)
        if kind == "chunks":
            chunk_repl[rel] = cdae_rel
        else:
            sky_repl[rel] = cdae_rel
        print(f"PASS [{kind}] {rel} -> {cdae_rel}")
        print(f"  verts={st['verts_cdae']:,}, tris={st['tris_cdae']:,}/{st['tris_dae']:,}, "
              f"bbox_delta={st['bbox_delta_m']:.6f}m, flipped={st['flipped_tris']}, "
              f"uv_delta={st['uv_delta']:.6f}, mats={len(st['materials'])}, "
              f"size={st['cdae_bytes']/1e3:.1f}KB, golden_delta={st['golden_bounds_delta_m']}, "
              f"cleared_temp={st['cleared_temp']}")

    n_c = update_manifest("chunks_manifest.json", "chunks", chunk_repl)
    n_s = update_manifest("skyline/skyline_manifest.json", "cells", sky_repl)
    print(f"Updated manifests: chunks_manifest.json ({n_c}), skyline_manifest.json ({n_s}) in {time.perf_counter()-t0:.2f}s")


def index_temp_cdaes():
    idx = {}
    if os.path.isdir(BNG_TEMP):
        for dp, _, fns in os.walk(BNG_TEMP):
            if "vilnius_lod2" in dp.lower():
                for fn in fns:
                    if fn.lower().endswith(".cdae"):
                        idx.setdefault(fn.lower(), []).append(os.path.join(dp, fn))
    return idx


def _compile_worker(task):
    kind, rel_dae, mat_map, temp_matches = task
    dae_path = os.path.join(LOD2_DIR, rel_dae.replace("/", os.sep))
    cdae_rel = rel_dae[:-4] + ".cdae"
    cdae_path = os.path.join(LOD2_DIR, cdae_rel.replace("/", os.sep))
    dae_bytes = os.path.getsize(dae_path)

    P, N, UV, C, T, TM, mat_names = parse_dae(dae_path)
    raw = cdae.encode(
        P, T, normals=N, uvs=UV, material=mat_names, tri_materials=TM,
        colors=C, close=False, split_drawn=(len(P) > cdae.VERTS_MAX),
    )
    with open(cdae_path, "wb") as f:
        f.write(raw)

    stats = verify_parity(dae_path, cdae_path, P, UV, T, TM, mat_names, mat_map, golden_temp_cdae=None)
    stats["dae_bytes"] = dae_bytes

    cleared = 0
    for fp in temp_matches:
        try:
            os.remove(fp)
            cleared += 1
        except OSError:
            pass
    stats["cleared_temp"] = cleared

    arch_path = os.path.join(ARCHIVE_DIR, rel_dae.replace("/", os.sep))
    os.makedirs(os.path.dirname(arch_path), exist_ok=True)
    shutil.move(dae_path, arch_path)
    return kind, rel_dae, cdae_rel, stats


def run_all(max_workers=6):
    t0 = time.perf_counter()
    mat_map = load_materials_map()
    temp_idx = index_temp_cdaes()

    tasks = []
    skipped_excl = []
    already_done = 0
    chunk_repl, sky_repl = {}, {}
    for kind, mrel, mkey in [
        ("chunks", "chunks_manifest.json", "chunks"),
        ("skyline", "skyline/skyline_manifest.json", "cells"),
    ]:
        mp = os.path.join(LOD2_DIR, mrel.replace("/", os.sep))
        doc = json.load(open(mp, "r", encoding="utf-8"))
        for entry in doc.get(mkey, []):
            f = entry.get("file", "")
            if not f.lower().endswith(".dae"):
                continue
            if os.path.basename(f) in EXCLUDED_DAES:
                skipped_excl.append(f)
                continue
            fp = os.path.join(LOD2_DIR, f.replace("/", os.sep))
            cdae_rel = f[:-4] + ".cdae"
            cdae_fp = os.path.join(LOD2_DIR, cdae_rel.replace("/", os.sep))
            arch_fp = os.path.join(ARCHIVE_DIR, f.replace("/", os.sep))
            if not os.path.isfile(fp):
                if os.path.isfile(cdae_fp) and os.path.isfile(arch_fp):
                    if kind == "chunks":
                        chunk_repl[f] = cdae_rel
                    else:
                        sky_repl[f] = cdae_rel
                    already_done += 1
                    continue
                raise FileNotFoundError(f"Missing manifest DAE: {fp}")
            tname = (os.path.basename(f)[:-4] + ".cdae").lower()
            tasks.append((kind, f, mat_map, temp_idx.get(tname, [])))

    print(f"Batch compiling {len(tasks)} active .dae files across {max_workers} workers "
          f"(resuming {already_done} already compiled, skipping {len(skipped_excl)} excluded)...", flush=True)
    tot_dae_b = tot_cdae_b = tot_tris = tot_flipped = tot_cleared = 0
    max_bbox = max_uv = 0.0

    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as ex:
        for done_i, (kind, rel_dae, cdae_rel, st) in enumerate(ex.map(_compile_worker, tasks), 1):
            if kind == "chunks":
                chunk_repl[rel_dae] = cdae_rel
            else:
                sky_repl[rel_dae] = cdae_rel
            tot_dae_b += st["dae_bytes"]
            tot_cdae_b += st["cdae_bytes"]
            tot_tris += st["tris_cdae"]
            tot_flipped += st["flipped_tris"]
            tot_cleared += st["cleared_temp"]
            if st["bbox_delta_m"] > max_bbox:
                max_bbox = st["bbox_delta_m"]
            if st["uv_delta"] > max_uv:
                max_uv = st["uv_delta"]
            if done_i % 200 == 0 or done_i == len(tasks):
                print(f"  [{done_i}/{len(tasks)}] elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    n_c = update_manifest("chunks_manifest.json", "chunks", chunk_repl)
    n_s = update_manifest("skyline/skyline_manifest.json", "cells", sky_repl)
    dt = time.perf_counter() - t0
    print(f"\n=== PHASE 2 COMPLETE ({dt:.2f}s) ===")
    print(f"  Compiled           : {len(tasks)} ({n_c} chunks + {n_s} skyline)")
    print(f"  Skipped (excluded) : {len(skipped_excl)} {skipped_excl}")
    print(f"  Size (.dae -> .cdae): {tot_dae_b/1e6:.1f} MB -> {tot_cdae_b/1e6:.1f} MB ({tot_dae_b/max(1,tot_cdae_b):.2f}x smaller)")
    print(f"  Total triangles    : {tot_tris:,} | flipped={tot_flipped}")
    print(f"  Max bbox delta     : {max_bbox:.6f} m | Max UV delta: {max_uv:.6f}")
    print(f"  Temp .cdae cleared : {tot_cleared}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--canary", action="store_true", help="Phase 1: compile 2 canary chunks only")
    ap.add_argument("--all", action="store_true", help="Phase 2: compile all active manifest chunks")
    ap.add_argument("--workers", type=int, default=6, help="Max worker processes (default 6)")
    args = ap.parse_args()
    if args.canary:
        run_canary()
    elif args.all:
        run_all(max_workers=min(6, max(1, args.workers)))
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
