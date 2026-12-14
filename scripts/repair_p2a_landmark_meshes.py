#!/usr/bin/env python3
"""Generic P2-A pipeline repair for baked Vilnius LoD2/landmark Collada (.dae) chunks.

Fixes two systemic defects without hardcoded building IDs or chunk hacks:
  1. Inverted wall winding: matches chunk triangles against Pastatai_3D outward-oriented
     source triangles (vilnius_orient.orient) and connected-component signed-volume
     orientation (never naive centroid-radial flipping, preserving concave recesses).
  2. Deleted upper-story cornice/ledge bands: restores non-ground-cap source faces
     (z_center > bldg_min_z + 0.5 m) deleted by the old normal.z < -0.5 bottom_faces
     filter, projecting clean world-space architectural UVs and hard-edge split normals.
  3. Strips degenerate zero-area triangles (area < 1e-6) and removes stale .cdae caches.

Usage:
    python scripts/repair_p2a_landmark_meshes.py --chunks vilnius_chunk250__1_-1.dae ...
    python scripts/repair_p2a_landmark_meshes.py --all
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import math
import os
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import vilnius_orient as vo  # noqa: E402
import vilnius_paths as vp  # noqa: E402

NS_URI = "http://www.collada.org/2005/11/COLLADASchema"
NS = {"c": NS_URI}
ET.register_namespace("", NS_URI)

MESHES_DIR = Path(vp.PASTATAI_DIR) / "meshes"
LOD2_OUT = Path(vp.LOD2_OUT)
CHUNK_RE = re.compile(r"^vilnius_chunk(?:(250)_)?_(-?\d+)_(-?\d+)\.dae$")
UV_SCALE_M = 3.0
DEGEN_AREA2_MIN = 2e-6  # 2 * area < 2e-6 => area < 1e-6 m^2


def _parse_chunk_key(fname: str):
    m = CHUNK_RE.match(fname)
    if not m:
        return None
    cs = 250.0 if m.group(1) == "250" else 500.0
    return cs, int(m.group(2)), int(m.group(3))


def _index_pastatai(meshes_dir: Path, wanted_keys: set[tuple[float, int, int]] | None = None):
    """Map (chunk_size, cx, cy) -> [(obj_filename, bid)] using building XY centroid."""
    per = collections.defaultdict(list)
    for fn in sorted(meshes_dir.glob("*.obj")):
        cur, sx, sy, n = None, 0.0, 0.0, 0
        base = fn.name

        def done():
            if cur and n:
                x, y = sx / n, sy / n
                for cs in (250.0, 500.0):
                    key = (cs, int(math.floor(x / cs)), int(math.floor(y / cs)))
                    if wanted_keys is None or key in wanted_keys:
                        per[key].append((base, cur))

        with open(fn, encoding="utf-8") as f:
            for line in f:
                if line.startswith("o "):
                    done()
                    cur, sx, sy, n = line[2:].strip(), 0.0, 0.0, 0
                elif line.startswith("v "):
                    p = line.split()
                    sx += float(p[1])
                    sy += float(p[2])
                    n += 1
        done()
    return per


_OBJ_CACHE: collections.OrderedDict = collections.OrderedDict()


def _load_obj_buildings(base: str) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    if base in _OBJ_CACHE:
        _OBJ_CACHE.move_to_end(base)
        return _OBJ_CACHE[base]
    allv, bl, cur = [], {}, None
    with open(MESHES_DIR / base, encoding="utf-8") as f:
        for line in f:
            if line.startswith("o "):
                cur = line[2:].strip()
                bl[cur] = []
            elif line.startswith("v "):
                p = line.split()
                allv.append((float(p[1]), float(p[2]), float(p[3])))
            elif line.startswith("f ") and cur is not None:
                ii = [int(p.split("/")[0]) - 1 for p in line.split()[1:]]
                for k in range(1, len(ii) - 1):
                    bl[cur].append((ii[0], ii[k], ii[k + 1]))
    allv = np.asarray(allv, dtype=np.float64)
    out = {}
    for bid, t in bl.items():
        if not t:
            continue
        t_arr = np.asarray(t, dtype=np.int64)
        used, inv = np.unique(t_arr, return_inverse=True)
        out[bid] = (allv[used], inv.reshape(-1, 3))
    _OBJ_CACHE[base] = out
    while len(_OBJ_CACHE) > 8:
        _OBJ_CACHE.popitem(last=False)
    return out


def _tri_xy_key(pts3: np.ndarray):
    return tuple(sorted((int(round(x * 10.0)), int(round(y * 10.0))) for x, y in pts3[:, :2]))


def _tri_xyz_key(pts3: np.ndarray):
    return tuple(sorted((int(round(x * 4.0)), int(round(y * 4.0)), int(round(z * 4.0))) for x, y, z in pts3))


def _world_uv(pts3: np.ndarray, normal: np.ndarray) -> np.ndarray:
    """Compute clean world-space architectural UVs for a restored triangle."""
    if abs(float(normal[2])) > 0.5:
        return np.column_stack([pts3[:, 0] / UV_SCALE_M, pts3[:, 1] / UV_SCALE_M])
    horiz = pts3[:, 0] if abs(float(normal[1])) >= abs(float(normal[0])) else pts3[:, 1]
    return np.column_stack([horiz / UV_SCALE_M, pts3[:, 2] / UV_SCALE_M])


def repair_chunk(dae_path: Path, src_items: list[tuple[str, str]], dry_run: bool = False) -> dict:
    tree = ET.parse(dae_path)
    root = tree.getroot()
    mesh = root.find(".//c:geometry/c:mesh", NS)
    if mesh is None:
        return {"file": dae_path.name, "skipped": True, "flipped": 0, "restored": 0, "degen": 0}

    # Locate position, normal, uv sources
    pos_el = norm_el = uv_el = None
    pos_id = norm_id = uv_id = ""
    for src in mesh.findall("c:source", NS):
        sid = src.attrib.get("id", "")
        sl = sid.lower()
        fa = src.find("c:float_array", NS)
        if fa is None or not fa.text:
            continue
        if "position" in sl and pos_el is None:
            pos_el, pos_id = src, sid
        elif "normal" in sl and norm_el is None:
            norm_el, norm_id = src, sid
        elif ("map" in sl or "uv" in sl or "texcoord" in sl) and uv_el is None:
            uv_el, uv_id = src, sid

    if pos_el is None:
        return {"file": dae_path.name, "skipped": True, "flipped": 0, "restored": 0, "degen": 0}

    pos = np.fromstring(pos_el.find("c:float_array", NS).text, sep=" ", dtype=np.float64).reshape(-1, 3)
    norms = (
        np.fromstring(norm_el.find("c:float_array", NS).text, sep=" ", dtype=np.float64).reshape(-1, 3)
        if norm_el is not None
        else np.zeros((1, 3), dtype=np.float64)
    )
    uvs = (
        np.fromstring(uv_el.find("c:float_array", NS).text, sep=" ", dtype=np.float64).reshape(-1, 2)
        if uv_el is not None
        else np.zeros((1, 2), dtype=np.float64)
    )

    # Parse all triangle/polylist groups
    tris_els = mesh.findall("c:triangles", NS) + mesh.findall("c:polylist", NS)
    groups = []
    existing_xy_keys: set = set()
    existing_xyz_keys: set = set()

    for te in tris_els:
        inps = te.findall("c:input", NS)
        stride = max((int(inp.attrib.get("offset", 0)) for inp in inps), default=0) + 1
        v_off = next((int(inp.attrib.get("offset", 0)) for inp in inps if inp.attrib.get("semantic") == "VERTEX"), 0)
        n_off = next((int(inp.attrib.get("offset", 0)) for inp in inps if inp.attrib.get("semantic") == "NORMAL"), None)
        t_off = next((int(inp.attrib.get("offset", 0)) for inp in inps if inp.attrib.get("semantic") == "TEXCOORD"), None)
        p_el = te.find("c:p", NS)
        if p_el is None or not p_el.text:
            continue
        raw = np.fromstring(p_el.text, sep=" ", dtype=np.int64).reshape(-1, 3, stride)
        groups.append({"el": te, "p_el": p_el, "mat": te.attrib.get("material", ""), "stride": stride,
                       "v_off": v_off, "n_off": n_off, "t_off": t_off, "raw": raw})
        vidx = raw[:, :, v_off]
        for tri_pts in pos[vidx]:
            existing_xy_keys.add(_tri_xy_key(tri_pts))
            existing_xyz_keys.add(_tri_xyz_key(tri_pts))

    # Build outward-oriented Pastatai_3D reference normals (ALL faces: walls + roofs/vaults)
    # & collect missing upper-story faces (above bldg_min_z + 0.5 m)
    src_wall_norms: dict = collections.defaultdict(list)
    src_all_norms: dict = collections.defaultdict(list)
    missing_faces: list[tuple[np.ndarray, np.ndarray, bool]] = []  # (pts3, normal, is_roof)

    # Estimate per-building Z offset between Pastatai_3D and baked chunk (DTM seating shift)
    chunk_z_by_xy: dict[tuple[int, int], float] = {}
    for g in groups:
        vidx = g["raw"][:, :, g["v_off"]]
        for pt in pos[vidx.ravel()[::3]]:
            k = (int(round(pt[0] / 4.0)), int(round(pt[1] / 4.0)))
            if k not in chunk_z_by_xy or pt[2] > chunk_z_by_xy[k]:
                chunk_z_by_xy[k] = float(pt[2])

    for base, bid in src_items:
        got = _load_obj_buildings(base).get(bid)
        if got is None:
            continue
        V, T = got
        T2 = np.asarray(vo.orient(V, T.tolist()), dtype=np.int64)
        P = V[T2]
        e1, e2 = P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]
        cr = np.cross(e1, e2)
        L = np.linalg.norm(cr, axis=1)
        valid = L >= DEGEN_AREA2_MIN
        if not valid.any():
            continue
        P = P[valid]
        N = cr[valid] / L[valid, None]
        bldg_min_z = float(V[:, 2].min())

        # Match DTM Z shift for this building using its highest vertices in chunk_z_by_xy
        top_idx = int(np.argmax(V[:, 2]))
        tk = (int(round(V[top_idx, 0] / 4.0)), int(round(V[top_idx, 1] / 4.0)))
        dz = (chunk_z_by_xy[tk] - float(V[top_idx, 2])) if tk in chunk_z_by_xy else 0.0
        if abs(dz) > 15.0:
            dz = 0.0

        for pts3, nvec in zip(P, N):
            pts_shifted = pts3.copy()
            pts_shifted[:, 2] += dz
            if abs(float(nvec[2])) < 0.5:
                src_wall_norms[_tri_xy_key(pts_shifted)].append(nvec)
            src_all_norms[_tri_xyz_key(pts_shifted)].append(nvec)
            # Check ONLY for deleted downward-facing upper-story cornice/ledge soffits (normal_z < -0.5,
            # above bldg_min_z + 0.5 m). Never restore vertical walls (avoids mosaic/duplicate walls).
            z_cent = float(pts3[:, 2].mean())
            if float(nvec[2]) < -0.5 and z_cent > bldg_min_z + 0.5:
                if _tri_xyz_key(pts_shifted) not in existing_xyz_keys:
                    # Only restore if this building's footprint actually exists in the baked chunk
                    if tk in chunk_z_by_xy:
                        missing_faces.append((pts_shifted, nvec, False))

    # 1. Flip inverted triangles (walls AND sloped roofs/vaults) & strip degenerate triangles
    flipped = 0
    removed_degen = 0
    new_norms_list = norms.tolist()

    for g in groups:
        raw = g["raw"]
        v_off, n_off = g["v_off"], g["n_off"]
        keep_rows = []
        for row in raw:
            pts3 = pos[row[:, v_off]]
            cr = np.cross(pts3[1] - pts3[0], pts3[2] - pts3[0])
            area2 = float(np.linalg.norm(cr))
            if area2 < DEGEN_AREA2_MIN:
                removed_degen += 1
                continue
            nvec = cr / area2
            ref_list = src_all_norms.get(_tri_xyz_key(pts3))
            if not ref_list and abs(float(nvec[2])) < 0.5:
                ref_list = src_wall_norms.get(_tri_xy_key(pts3))
            if ref_list and all(float(np.dot(nvec, rn)) < -0.5 for rn in ref_list):
                row = row.copy()
                row[1], row[2] = row[2].copy(), row[1].copy()
                if n_off is not None:
                    new_n = (-nvec).tolist()
                    ni = len(new_norms_list)
                    new_norms_list.append(new_n)
                    row[:, n_off] = ni
                flipped += 1
            keep_rows.append(row)
        g["raw"] = np.asarray(keep_rows, dtype=np.int64) if keep_rows else np.empty((0, 3, g["stride"]), dtype=np.int64)

    # 2. Restore strictly downward-facing upper cornice/ledge soffits onto groups[0] using nearest-vertex
    #    baked UV sampling (matches the exact adjacent stone/plaster color; NEVER planar 4 m _world_uv on
    #    vilnius_baked* chunk photo atlases).
    restored = 0
    if missing_faces and groups:
        tgt_g = groups[0]
        # Build spatial lookup of existing baked vertex UVs from tgt_g
        g_vidx = tgt_g["raw"][:, :, tgt_g["v_off"]].ravel() if len(tgt_g["raw"]) else np.empty(0, dtype=np.int64)
        g_tidx = tgt_g["raw"][:, :, tgt_g["t_off"]].ravel() if (len(tgt_g["raw"]) and tgt_g["t_off"] is not None) else np.empty(0, dtype=np.int64)
        if len(g_vidx) and len(g_tidx):
            ref_pos = pos[g_vidx]
            ref_uv = uvs[g_tidx]
        else:
            ref_pos = np.empty((0, 3), dtype=np.float64)
            ref_uv = np.empty((0, 2), dtype=np.float64)

        new_pos_list = pos.tolist()
        new_uv_list = uvs.tolist()
        add_rows: list[np.ndarray] = []

        for pts3, nvec, _is_roof in missing_faces:
            v0 = len(new_pos_list)
            new_pos_list.extend(pts3.tolist())
            ni = len(new_norms_list)
            new_norms_list.append(nvec.tolist())
            # Sample UV from nearest existing vertex on the same building/chunk so soffit matches adjacent stone
            if len(ref_pos):
                ctr = pts3.mean(axis=0)
                d2 = np.sum((ref_pos - ctr) ** 2, axis=1)
                best_uv = ref_uv[int(np.argmin(d2))]
                uv3 = np.array([best_uv, best_uv + np.array([0.0002, 0.0]), best_uv + np.array([0.0, 0.0002])], dtype=np.float64)
            else:
                uv3 = np.zeros((3, 2), dtype=np.float64)
            u0 = len(new_uv_list)
            new_uv_list.extend(uv3.tolist())

            row = np.zeros((3, tgt_g["stride"]), dtype=np.int64)
            for k in range(3):
                row[k, tgt_g["v_off"]] = v0 + k
                if tgt_g["n_off"] is not None:
                    row[k, tgt_g["n_off"]] = ni
                if tgt_g["t_off"] is not None:
                    row[k, tgt_g["t_off"]] = u0 + k
            add_rows.append(row)
            restored += 1

        if add_rows:
            pos = np.asarray(new_pos_list, dtype=np.float64)
            uvs = np.asarray(new_uv_list, dtype=np.float64)
            add_arr = np.asarray(add_rows, dtype=np.int64)
            tgt_g["raw"] = np.vstack([tgt_g["raw"], add_arr]) if len(tgt_g["raw"]) else add_arr

    # 3. Per-triangle external raycast pass on any open/non-manifold components in the final chunk
    #    (catches inverted panels on both Pastatai_3D and custom non-Pastatai_3D towers like Europa)
    all_vidx = [g["raw"][:, :, g["v_off"]] for g in groups if len(g["raw"])]
    if all_vidx:
        cat_tris = np.vstack(all_vidx)
        open_flips = vo.fix_open_component_winding(pos, cat_tris)
        if open_flips.any():
            off_f = 0
            for g in groups:
                cnt = len(g["raw"])
                if cnt == 0:
                    continue
                gf = open_flips[off_f : off_f + cnt]
                off_f += cnt
                if gf.any():
                    raw = g["raw"].copy()
                    v_off, n_off = g["v_off"], g["n_off"]
                    for ri in np.nonzero(gf)[0]:
                        row = raw[ri]
                        pts3 = pos[row[:, v_off]]
                        cr = np.cross(pts3[1] - pts3[0], pts3[2] - pts3[0])
                        area2 = float(np.linalg.norm(cr))
                        if area2 < DEGEN_AREA2_MIN:
                            continue
                        row[1], row[2] = row[2].copy(), row[1].copy()
                        if n_off is not None:
                            ni = len(new_norms_list)
                            new_norms_list.append((-cr / area2).tolist())
                            row[:, n_off] = ni
                        flipped += 1
                    g["raw"] = raw

    changed = (flipped > 0 or restored > 0 or removed_degen > 0)
    if changed and not dry_run:
        # Update position, normal, uv float_arrays and accessor counts
        def _write_src(src_el, arr, stride_k):
            if src_el is None:
                return
            fa = src_el.find("c:float_array", NS)
            flat = arr.reshape(-1)
            fa.attrib["count"] = str(len(flat))
            fa.text = " ".join(f"{x:.8g}" for x in flat)
            acc = src_el.find(".//c:accessor", NS)
            if acc is not None:
                acc.attrib["count"] = str(len(arr))

        _write_src(pos_el, pos, 3)
        _write_src(norm_el, np.asarray(new_norms_list, dtype=np.float64), 3)
        _write_src(uv_el, uvs, 2)

        for g in groups:
            te = g["el"]
            arr = g["raw"]
            te.attrib["count"] = str(len(arr))
            g["p_el"].text = " ".join(map(str, arr.reshape(-1).tolist()))
            vcount = te.find("c:vcount", NS)
            if vcount is not None:
                vcount.text = " ".join(["3"] * len(arr))

        tree.write(dae_path, encoding="utf-8", xml_declaration=True)
        # Remove stale .cdae so BeamNG reloads the repaired .dae
        cdae = dae_path.with_suffix(".cdae")
        if cdae.exists():
            cdae.unlink()

    return {"file": dae_path.name, "skipped": False, "flipped": flipped, "restored": restored, "degen": removed_degen}


def main() -> int:
    ap = argparse.ArgumentParser(description="Generic P2-A repair for Vilnius LoD2/landmark .dae chunks.")
    ap.add_argument("--chunks", nargs="*", default=[], help="Specific chunk .dae filenames to repair.")
    ap.add_argument("--all", action="store_true", help="Repair every chunk in chunks_manifest.json across Vilnius.")
    ap.add_argument("--dry-run", action="store_true", help="Report defects without modifying files.")
    args = ap.parse_args()

    if args.all:
        cm = json.loads((LOD2_OUT / "chunks_manifest.json").read_text(encoding="utf-8"))
        chunk_files = [c["file"] for c in cm.get("chunks", []) if (LOD2_OUT / c["file"]).exists()]
    elif args.chunks:
        chunk_files = list(args.chunks)
    else:
        chunk_files = ["vilnius_chunk250__1_-1.dae", "vilnius_chunk_-1_1.dae", "vilnius_chunk_-1_2.dae"]

    wanted_keys = {k for fn in chunk_files if (k := _parse_chunk_key(fn)) is not None}
    src_index = _index_pastatai(MESHES_DIR, wanted_keys=wanted_keys)

    total_scanned = 0
    total_repaired = 0
    tot_flip = tot_rest = tot_degen = 0
    for fn in chunk_files:
        p = LOD2_OUT / fn
        if not p.exists():
            print(f"SKIP missing: {fn}")
            continue
        key = _parse_chunk_key(fn)
        items = src_index.get(key, []) if key else []
        res = repair_chunk(p, items, dry_run=args.dry_run)
        total_scanned += 1
        if res["flipped"] or res["restored"] or res["degen"]:
            total_repaired += 1
        tot_flip += res["flipped"]
        tot_rest += res["restored"]
        tot_degen += res["degen"]
        print(f"  {fn:30s}: flipped={res['flipped']:4d} restored={res['restored']:4d} degen={res['degen']:3d}")

    print(f"total_chunks_scanned={total_scanned} total_items_repaired={total_repaired} "
          f"(flipped_tris={tot_flip}, restored_tris={tot_rest}, removed_degen={tot_degen})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
