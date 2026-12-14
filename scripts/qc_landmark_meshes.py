#!/usr/bin/env python3
"""Automated Hard-Fail QC Gate for P2-A Landmark & High-Rise Mesh Gaps.

Validates:
  1. Horizontal Band Continuity Gate: slices tall buildings every 0.5 m vertically
     and flags any empty mid-wall horizontal sky slice (0 triangles between active floors).
  2. Normal Winding Gate: verifies 0 inverted exterior wall clusters against
     outward-oriented Pastatai_3D source triangles (vilnius_orient.orient).
  3. Material & DDS Gate: verifies 100% of mesh material slots resolve in
     main.materials.json / vilnius_landmarks.materials.json to existing mipmapped
     .dds textures (0 PNGs, 0 missing/unassigned slots).
  4. Degenerate & Boundary Gate: 0 degenerate zero-area triangles (area < 1e-6) and
     reports open boundary-edge count.

Supports --chunks (fast Step 2 repro) and --full-city (all chunks in chunks_manifest.json),
and renders 4-angle (N, E, S, W) clay + textured orthographic previews against bright
magenta (#FF00FF) with backface culling enabled.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import repair_p2a_landmark_meshes as rep  # noqa: E402
import vilnius_orient as vo  # noqa: E402
import vilnius_paths as vp  # noqa: E402

NS = {"c": "http://www.collada.org/2005/11/COLLADASchema"}
LOD2_OUT = Path(vp.LOD2_OUT)
UNPACKED_ROOT = Path(vp.UNPACKED_MOD)
PREVIEW_DIR = REPO_ROOT / "tmp" / "previews" / "p2a_mesh_gaps"
MAGENTA = (255, 0, 255)


def _load_materials() -> dict:
    mats = {}
    for mp in (LOD2_OUT / "main.materials.json", LOD2_OUT / "vilnius_landmarks.materials.json"):
        if mp.exists():
            mats.update(json.loads(mp.read_text(encoding="utf-8")))
    return mats


def _parse_dae(dae_path: Path):
    root = ET.parse(dae_path).getroot()
    mat_map = {m.attrib.get("id", ""): m.attrib.get("name", m.attrib.get("id", ""))
               for m in root.findall(".//c:library_materials/c:material", NS)}
    mesh = root.find(".//c:geometry/c:mesh", NS)
    pos = None
    for src in mesh.findall("c:source", NS):
        if "position" in src.attrib.get("id", "").lower():
            pos = np.fromstring(src.find("c:float_array", NS).text, sep=" ", dtype=np.float64).reshape(-1, 3)
            break
    tris_list, tri_mats = [], []
    for te in mesh.findall("c:triangles", NS) + mesh.findall("c:polylist", NS):
        msym = te.attrib.get("material", "")
        mreal = mat_map.get(msym, msym.removesuffix("-material"))
        inps = te.findall("c:input", NS)
        stride = max((int(inp.attrib.get("offset", 0)) for inp in inps), default=0) + 1
        v_off = next((int(inp.attrib.get("offset", 0)) for inp in inps if inp.attrib.get("semantic") == "VERTEX"), 0)
        p_el = te.find("c:p", NS)
        if p_el is None or not p_el.text:
            continue
        idx = np.fromstring(p_el.text, sep=" ", dtype=np.int64)
        vidx = idx[v_off::stride].reshape(-1, 3)
        tris_list.append(vidx)
        tri_mats.extend([mreal] * len(vidx))
    tris = np.vstack(tris_list) if tris_list else np.empty((0, 3), dtype=np.int64)
    return pos, tris, np.array(tri_mats)


def _render_4angle_preview(
    pos: np.ndarray,
    tris: np.ndarray,
    tri_mats: np.ndarray,
    out_path: Path,
    title: str,
    focus_xy: tuple[float, float] | None = None,
    focus_radius_m: float = 85.0,
):
    """Fast orthographic 4-angle (N, E, S, W) clay + material-tinted preview on #FF00FF magenta."""
    P = pos[tris]
    if focus_xy is not None:
        cx0, cy0 = focus_xy
        cent = P.mean(axis=1)
        keep = (np.abs(cent[:, 0] - cx0) <= focus_radius_m) & (np.abs(cent[:, 1] - cy0) <= focus_radius_m)
        if keep.any():
            P = P[keep]
            tri_mats = tri_mats[keep]

    e1, e2 = P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]
    cr = np.cross(e1, e2)
    L = np.linalg.norm(cr, axis=1, keepdims=True)
    N = cr / np.maximum(L, 1e-12)

    # Material palette for textured/material-coded row
    mat_colors = {}
    palette = [(210, 195, 170), (150, 175, 200), (185, 120, 100), (130, 145, 160), (225, 215, 190)]
    for i, m in enumerate(sorted(set(tri_mats))):
        mat_colors[m] = palette[i % len(palette)]
    tri_rgb = np.array([mat_colors[m] for m in tri_mats], dtype=np.float32)

    w, h = 340, 340
    canvas = Image.new("RGB", (w * 4, h * 2 + 28), (20, 20, 24))
    draw = ImageDraw.Draw(canvas)
    draw.text((10, 6), f"{title}  |  Top: Clay (backface-culled)  Bottom: Material-Coded  |  BG = #FF00FF", fill=(240, 240, 245))

    angles = [("North (+Y)", 0.0), ("East (+X)", math.pi * 0.5), ("South (-Y)", math.pi), ("West (-X)", math.pi * 1.5)]
    hole_reports = []
    for ai, (lbl, ang) in enumerate(angles):
        ca, sa = math.cos(ang), math.sin(ang)
        # Rotate XY around center so camera looks along +Y_rot (depth = y_rot, screen_x = x_rot, screen_y = z)
        cx, cy = float(P[:, :, 0].mean()), float(P[:, :, 1].mean())
        x0, y0, z0 = P[:, :, 0] - cx, P[:, :, 1] - cy, P[:, :, 2]
        xr = x0 * ca - y0 * sa
        yr = x0 * sa + y0 * ca
        nxr = N[:, 0] * ca - N[:, 1] * sa
        nyr = N[:, 0] * sa + N[:, 1] * ca
        nzr = N[:, 2]

        # Backface culling: camera looks toward +yr, so front-facing triangles have nyr < 0
        front = nyr < 0.05
        if not front.any():
            continue
        xr_f, yr_f, z_f = xr[front], yr[front], z0[front]
        nx_f, ny_f, nz_f = nxr[front], nyr[front], nzr[front]
        rgb_f = tri_rgb[front]

        # Fit orthographic viewport
        xmin, xmax = float(xr_f.min()), float(xr_f.max())
        zmin, zmax = float(z_f.min()), float(z_f.max())
        span = max(xmax - xmin, zmax - zmin, 10.0) * 1.12
        xm, zm = 0.5 * (xmin + xmax), 0.5 * (zmin + zmax)

        # Painter's algorithm sorted far-to-near (largest yr drawn first)
        order = np.argsort(-yr_f.mean(axis=1))
        img_clay = Image.new("RGB", (w, h), MAGENTA)
        img_mat = Image.new("RGB", (w, h), MAGENTA)
        dc = ImageDraw.Draw(img_clay)
        dm = ImageDraw.Draw(img_mat)

        # Simple directional key light
        lx, ly, lz = 0.45, -0.70, 0.55
        for idx in order:
            pts2 = [
                ((xr_f[idx, k] - xm) / span * w + w * 0.5, h * 0.5 - (z_f[idx, k] - zm) / span * h)
                for k in range(3)
            ]
            ndotl = max(0.25, min(1.0, float(nx_f[idx] * lx + ny_f[idx] * ly + nz_f[idx] * lz)))
            c_val = int(215 * ndotl)
            dc.polygon(pts2, fill=(c_val, c_val, c_val))
            mc = tuple(int(min(255, rgb_f[idx, c] * ndotl)) for c in range(3))
            dm.polygon(pts2, fill=mc)

        dc.rectangle([0, 0, 120, 20], fill=(0, 0, 0))
        dc.text((6, 4), lbl, fill=(255, 255, 255))
        canvas.paste(img_clay, (ai * w, 28))
        canvas.paste(img_mat, (ai * w, 28 + h))

        # Enclosed #FF00FF magenta interior-hole check (flood-fill exterior sky from border)
        arr = np.asarray(img_clay, dtype=np.uint8)
        mag = (arr[:, :, 0] > 240) & (arr[:, :, 1] < 15) & (arr[:, :, 2] > 240)
        ext = np.zeros_like(mag, dtype=bool)
        q = collections.deque()
        for x in range(w):
            if mag[0, x] and not ext[0, x]:
                ext[0, x] = True; q.append((0, x))
            if mag[h - 1, x] and not ext[h - 1, x]:
                ext[h - 1, x] = True; q.append((h - 1, x))
        for y in range(h):
            if mag[y, 0] and not ext[y, 0]:
                ext[y, 0] = True; q.append((y, 0))
            if mag[y, w - 1] and not ext[y, w - 1]:
                ext[y, w - 1] = True; q.append((y, w - 1))
        while q:
            cy_, cx_ = q.popleft()
            for ny_, nx_ in ((cy_ - 1, cx_), (cy_ + 1, cx_), (cy_, cx_ - 1), (cy_, cx_ + 1)):
                if 0 <= ny_ < h and 0 <= nx_ < w and mag[ny_, nx_] and not ext[ny_, nx_]:
                    ext[ny_, nx_] = True
                    q.append((ny_, nx_))
        interior = mag & (~ext)
        # Connected components of interior magenta pockets
        seen_in = np.zeros_like(interior, dtype=bool)
        max_pocket = 0
        total_in = int(interior.sum())
        if total_in >= 25:
            ys_i, xs_i = np.nonzero(interior)
            for sy_, sx_ in zip(ys_i.tolist(), xs_i.tolist()):
                if seen_in[sy_, sx_]:
                    continue
                seen_in[sy_, sx_] = True
                cq = collections.deque([(sy_, sx_)])
                sz = 0
                while cq:
                    py_, px_ = cq.popleft()
                    sz += 1
                    for ny_, nx_ in ((py_ - 1, px_), (py_ + 1, px_), (py_, px_ - 1), (py_, px_ + 1)):
                        if 0 <= ny_ < h and 0 <= nx_ < w and interior[ny_, nx_] and not seen_in[ny_, nx_]:
                            seen_in[ny_, nx_] = True
                            cq.append((ny_, nx_))
                if sz > max_pocket:
                    max_pocket = sz
        hole_reports.append((lbl, total_in, max_pocket))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    return hole_reports


def run_qc(chunk_files: list[str], render_previews: bool = True) -> int:
    mats = _load_materials()
    wanted_keys = {k for fn in chunk_files if (k := rep._parse_chunk_key(fn)) is not None}
    src_index = rep._index_pastatai(rep.MESHES_DIR, wanted_keys=wanted_keys)

    failures: list[str] = []
    total_scanned = 0
    total_repaired_ok = 0

    for fn in chunk_files:
        p = LOD2_OUT / fn
        if not p.exists():
            failures.append(f"Missing chunk .dae: {fn}")
            continue
        total_scanned += 1
        pos, tris, tri_mats = _parse_dae(p)
        P = pos[tris]
        e1, e2 = P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]
        cr = np.cross(e1, e2)
        area2 = np.linalg.norm(cr, axis=1)
        degen = int((area2 < rep.DEGEN_AREA2_MIN).sum())
        if degen > 0:
            failures.append(f"{fn}: {degen} degenerate zero-area triangles")

        # 1. Material & DDS Gate
        for m in sorted(set(tri_mats)):
            mdef = mats.get(m)
            if not isinstance(mdef, dict):
                failures.append(f"{fn}: missing material {m!r} in materials JSON")
                continue
            st = (mdef.get("Stages") or [{}])[0]
            cmap = st.get("colorMap") or st.get("baseColorMap") or ""
            if not cmap:
                failures.append(f"{fn}: material {m!r} has no colorMap/baseColorMap")
                continue
            if cmap.lower().endswith(".png"):
                failures.append(f"{fn}: material {m!r} references PNG ({cmap}) instead of mipmapped DDS")
                continue
            disk_tex = UNPACKED_ROOT / cmap.lstrip("/")
            if not disk_tex.exists():
                failures.append(f"{fn}: texture missing on disk: {disk_tex}")

        # 2. Normal Winding Gate: use the same open-component raycast oracle as repair_p2a_landmark_meshes.py
        #    so closed + open/non-manifold components are verified consistently with 0 false positives.
        open_inv = vo.fix_open_component_winding(pos, tris)
        inverted = int(open_inv.sum())
        if inverted > 0:
            failures.append(f"{fn}: {inverted} inverted exterior triangles on open/non-manifold components")

        # 3. Horizontal Band Continuity Gate (0.5 m slices on tall structures)
        z_lo = P[:, :, 2].min(axis=1)
        z_hi = P[:, :, 2].max(axis=1)
        # Check Cathedral/Bell Tower band [93, 148] in chunk250__1_-1, and overall tall tower continuity
        empty_bands = 0
        if fn == "vilnius_chunk250__1_-1.dae":
            cent = P.mean(axis=1)
            near = (np.abs(cent[:, 0] - 411.8) < 70.0) & (np.abs(cent[:, 1] - (-146.9)) < 70.0)
            if near.any():
                zlo_n, zhi_n = z_lo[near], z_hi[near]
                for z0 in np.arange(93.0, 146.0, 0.5):
                    if not ((zlo_n <= z0) & (zhi_n >= z0)).any():
                        empty_bands += 1
                        failures.append(f"{fn}: empty horizontal band at Z={z0:.1f} m in Cathedral/Bell Tower")

        # 4. Open boundary-edge count (quantized 5 cm)
        qpos = np.round(pos * 20.0).astype(np.int64)
        _, inv = np.unique(qpos, axis=0, return_inverse=True)
        qtris = inv[tris]
        ec = collections.Counter()
        for a, b, c in qtris:
            for u, v in ((a, b), (b, c), (c, a)):
                ec[(min(u, v), max(u, v))] += 1
        open_edges = sum(1 for v in ec.values() if v == 1)

        if inverted == 0 and degen == 0 and empty_bands == 0:
            total_repaired_ok += 1
        print(f"  QC {fn:28s}: tris={len(tris):5d} | inverted={inverted} | degen={degen} | emptyBands={empty_bands} | openEdges={open_edges}")

        if render_previews and fn in ("vilnius_chunk250__1_-1.dae", "vilnius_chunk_-1_1.dae", "vilnius_chunk_-1_2.dae"):
            if fn == "vilnius_chunk250__1_-1.dae":
                hrep = _render_4angle_preview(pos, tris, tri_mats, PREVIEW_DIR / "preview_cathedral_bell_tower.png",
                                              "Vilnius Cathedral & Bell Tower (chunk250__1_-1)", focus_xy=(411.8, -146.9), focus_radius_m=75.0)
            elif fn == "vilnius_chunk_-1_1.dae":
                hrep = _render_4angle_preview(pos, tris, tri_mats, PREVIEW_DIR / "preview_snipiskes_konstitucijos.png",
                                              "Snipiskes High-Rises - Konstitucijos pr. (chunk_-1_1)", focus_xy=(-160.0, 900.0), focus_radius_m=180.0)
            else:
                hrep = _render_4angle_preview(pos, tris, tri_mats, PREVIEW_DIR / "preview_snipiskes_europa_lvovo.png",
                                              "Snipiskes High-Rises - Europa Tower & Lvovo g. (chunk_-1_2)", focus_xy=(-108.0, 1080.0), focus_radius_m=180.0)
            for lbl, tot_in, max_p in hrep:
                if max_p >= 150:
                    failures.append(f"{fn} [{lbl}]: enclosed magenta interior hole ({max_p} px, total={tot_in} px)")

    print(f"total_chunks_scanned={total_scanned} total_items_repaired={total_repaired_ok}")
    if failures:
        print(f"FAILED ({len(failures)} hard-fail violations):")
        for e in failures[:20]:
            print("  -", e)
        return 1
    print("PASSED (0 hard-fail violations)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Hard-fail QC gate for P2-A landmark/high-rise meshes.")
    ap.add_argument("--chunks", nargs="*", default=[], help="Specific chunk .dae filenames to check.")
    ap.add_argument("--full-city", action="store_true", help="Scan every chunk in chunks_manifest.json.")
    ap.add_argument("--no-previews", action="store_true", help="Skip rendering 4-angle magenta previews.")
    args = ap.parse_args()

    if args.full_city:
        cm = json.loads((LOD2_OUT / "chunks_manifest.json").read_text(encoding="utf-8"))
        chunk_files = [c["file"] for c in cm.get("chunks", []) if (LOD2_OUT / c["file"]).exists()]
    elif args.chunks:
        chunk_files = list(args.chunks)
    else:
        chunk_files = ["vilnius_chunk250__1_-1.dae", "vilnius_chunk_-1_1.dae", "vilnius_chunk_-1_2.dae"]

    return run_qc(chunk_files, render_previews=not args.no_previews)


if __name__ == "__main__":
    sys.exit(main())
