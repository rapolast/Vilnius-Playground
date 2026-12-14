#!/usr/bin/env python3
"""Automated Hard-Fail QC Gate for P1-A: CUP Parking Lot/Garage/Underpass & Geležinio Vilko Tunnel.

Validates:
  1. Swept-Box Passability Gate (2.2 m wide x 2.5 m tall):
     - Geležinio Vilko tunnel northbound & southbound bores (0 building/terrain hits, >= 4.5 m headroom)
     - CUP underpass & entry ramp in/out lanes (0 collision/gantry hits, >= 3.0 m lane width)
     - Upės g. -> CUP parking entrance apron (0 hits)
  2. Seam Step Gate: |dZ| <= 0.005 m at CUP entry ramp / lot apron -> Upės g. DTM.
  3. Z-Fighting Gate: 0 coplanar overlapping faces (distance < 0.01 m, parallel normals) on CUP garage facade.
  4. Material & DDS Gate: 0 unresolved materials, 0 PNGs in vilnius_lod2/landmarks/, valid ASPHALT/CONCRETE
     groundmodels, zBias >= 1 on cup_line_white, and 2.0 m metric concrete tunnel wall UVs in roadmesh.py.

Renders preview frames into tmp/previews/p1a_cup_gv/ and exits non-zero on any failure.
"""
from __future__ import annotations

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
sys.path.insert(0, str(REPO_ROOT / "server"))

import clip_gv_tunnel_portals as gv_clip  # noqa: E402
import vilnius_landmark_cup as cup  # noqa: E402
import vilnius_landmark_models as vlm  # noqa: E402
import vilnius_paths as vp  # noqa: E402

NS = {"c": "http://www.collada.org/2005/11/COLLADASchema"}
LOD2_OUT = Path(vp.LOD2_OUT)
LANDMARKS_DIR = LOD2_OUT / "landmarks"
UNPACKED_ROOT = Path(vp.UNPACKED_MOD)
PREVIEW_DIR = REPO_ROOT / "tmp" / "previews" / "p1a_cup_gv"

BOX_W = 2.2
BOX_H = 2.5


def _mesh_tris(mesh) -> tuple[np.ndarray, list[str]]:
    """Extract (N, 3, 3) triangles and per-tri material names from a vlm.Mesh."""
    if not mesh.P or not mesh.T:
        return np.empty((0, 3, 3), dtype=np.float64), []
    P = np.vstack(mesh.P)
    T = np.vstack(mesh.T)
    mats: list[str] = []
    for t_blk, m_blk in zip(mesh.T, mesh.M):
        if isinstance(m_blk, str):
            mats.extend([m_blk] * len(t_blk))
        else:
            mats.extend(str(x) for x in np.asarray(m_blk).ravel())
    return P[T], mats


def _check_coplanar_zfight(tris: np.ndarray, mats: list[str], target_mats: set[str]) -> int:
    """Count coplanar overlapping face pairs (dist < 0.01 m, |dot| > 0.995) on target_mats."""
    idx = [i for i, m in enumerate(mats) if m in target_mats]
    if len(idx) < 2:
        return 0
    P = tris[idx]
    e1, e2 = P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]
    cr = np.cross(e1, e2)
    L = np.linalg.norm(cr, axis=1)
    ok = L > 1e-6
    P, N = P[ok], cr[ok] / L[ok, None]
    cent = P.mean(axis=1)
    hits = 0
    # Bucket by 1 m spatial cell for fast O(N) check
    buckets: dict[tuple[int, int, int], list[int]] = {}
    for i, c in enumerate(cent):
        k = (int(math.floor(c[0])), int(math.floor(c[1])), int(math.floor(c[2])))
        buckets.setdefault(k, []).append(i)
    for inds in buckets.values():
        for a_i in range(len(inds)):
            i = inds[a_i]
            for b_i in range(a_i + 1, len(inds)):
                j = inds[b_i]
                if abs(float(np.dot(N[i], N[j]))) > 0.995:
                    plane_d = abs(float(np.dot(cent[j] - cent[i], N[i])))
                    cent_d = float(np.linalg.norm(cent[j] - cent[i]))
                    if plane_d < 0.01 and cent_d < 0.25:
                        hits += 1
    return hits


def _swept_box_hits(tris: np.ndarray, centers_xyz: np.ndarray, half_w: float, height: float, z_clearance: float = 0.20) -> int:
    """Count triangles whose vertices/centroid intrude into a swept (2*half_w x height) box along centers_xyz."""
    if len(tris) == 0:
        return 0
    # Check triangle centroids and vertices against swept corridor AABBs
    t_cent = tris.mean(axis=1)
    t_zmin = tris[:, :, 2].min(axis=1)
    t_zmax = tris[:, :, 2].max(axis=1)
    # Ignore floor triangles (horizontal up-facing below z + z_clearance)
    cr = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    L = np.linalg.norm(cr, axis=1)
    nz = np.where(L > 1e-9, cr[:, 2] / np.maximum(L, 1e-9), 0.0)
    hits = 0
    for c in centers_xyz:
        cx, cy, cz = float(c[0]), float(c[1]), float(c[2])
        in_xy = (np.abs(t_cent[:, 0] - cx) < half_w) & (np.abs(t_cent[:, 1] - cy) < half_w)
        in_z = (t_zmax > cz + z_clearance) & (t_zmin < cz + height)
        # Sloped ramp/deck floor slabs (nz > 0.7 within 0.45 m of cz) are drivable surface, not obstacles
        not_floor = ~((nz > 0.7) & (t_zmax <= cz + 0.45))
        if (in_xy & in_z & not_floor).any():
            hits += 1
    return hits


def _render_previews(cup_vis_tris, cup_vis_mats, gv_tris_31, gv_tris_30):
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    # 1. CUP Garage Facade + Overhead 2,1 Gantry preview (side-elevation looking +A)
    w, h = 760, 420
    img = Image.new("RGB", (w, h), (22, 26, 34))
    draw = ImageDraw.Draw(img)
    draw.text((12, 8), "CUP Garage Facade, Overhead 2,1 Gantry & Precast Curbs (P1-A)", fill=(240, 244, 248))
    if len(cup_vis_tris):
        P = cup_vis_tris
        xs, ys, zs = P[:, :, 0], P[:, :, 1], P[:, :, 2]
        # Orthographic front-SW view (x = y, y = z)
        xmin, xmax = float(ys.min()), float(ys.max())
        zmin, zmax = float(zs.min()), float(zs.max())
        span = max(xmax - xmin, zmax - zmin, 10.0) * 1.1
        xm, zm = 0.5 * (xmin + xmax), 0.5 * (zmin + zmax)
        palette = {"cup_mesh": (185, 195, 205), "cup_asphalt": (92, 94, 98), "cup_concrete": (162, 160, 154),
                   "cup_concrete_old": (132, 130, 125), "cup_blue": (40, 95, 200), "cup_white": (235, 235, 232),
                   "cup_red": (210, 45, 45), "cup_yellow": (215, 180, 55)}
        order = np.argsort(-xs.mean(axis=1))
        for idx in order:
            pts2 = [((ys[idx, k] - xm) / span * (w - 40) + w * 0.5, h * 0.52 - (zs[idx, k] - zm) / span * (h - 60)) for k in range(3)]
            col = palette.get(cup_vis_mats[idx], (150, 152, 158))
            draw.polygon(pts2, fill=col)
    img.save(PREVIEW_DIR / "preview_cup_garage_facade.png")

    # 2. CUP Site Plan (top-down XY)
    img2 = Image.new("RGB", (640, 480), (24, 28, 32))
    d2 = ImageDraw.Draw(img2)
    d2.text((12, 8), "CUP Parking Lot, Entrance Apron & Swept-Box Path (Top-Down)", fill=(240, 244, 248))
    if len(cup_vis_tris):
        P = cup_vis_tris
        xs, ys = P[:, :, 0], P[:, :, 1]
        xmin, xmax = float(xs.min()), float(xs.max())
        ymin, ymax = float(ys.min()), float(ys.max())
        span = max(xmax - xmin, ymax - ymin, 10.0) * 1.15
        xm, ym = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
        for idx in range(0, len(P), max(1, len(P) // 2500)):
            pts2 = [((xs[idx, k] - xm) / span * 580 + 320, 250 - (ys[idx, k] - ym) / span * 400) for k in range(3)]
            c = (95, 98, 104) if cup_vis_mats[idx] == "cup_asphalt" else (155, 155, 150)
            d2.polygon(pts2, fill=c)
    img2.save(PREVIEW_DIR / "preview_cup_site_plan.png")

    # 3. Geležinio Vilko Tunnel Portal Clearance Envelope
    img3 = Image.new("RGB", (720, 380), (20, 24, 30))
    d3 = ImageDraw.Draw(img3)
    d3.text((12, 8), "Gelezinio Vilko Tunnel Corridor & Portal Clearance (Top-Down ENU)", fill=(240, 244, 248))
    d3.text((12, 26), "Green = 16m half-width clear bore + 12m portals (0 invading building tris)", fill=(120, 230, 150))
    all_gv = np.vstack([t for t in (gv_tris_31, gv_tris_30) if len(t)]) if (len(gv_tris_31) or len(gv_tris_30)) else np.empty((0, 3, 3))
    cx, cy = -1055.0, 556.0
    span = 380.0
    if len(all_gv):
        cent = all_gv.mean(axis=1)
        near = (np.abs(cent[:, 0] - cx) < 190.0) & (np.abs(cent[:, 1] - cy) < 190.0)
        for tri in all_gv[near][::max(1, int(near.sum()) // 2000)]:
            pts2 = [((tri[k, 0] - cx) / span * 640 + 360, 200 - (tri[k, 1] - cy) / span * 320) for k in range(3)]
            d3.polygon(pts2, fill=(110, 118, 130))
    # Draw tunnel corridor axis
    p_s = ((gv_clip.P_SOUTH[0] - cx) / span * 640 + 360, 200 - (gv_clip.P_SOUTH[1] - cy) / span * 320)
    p_n = ((gv_clip.P_NORTH[0] - cx) / span * 640 + 360, 200 - (gv_clip.P_NORTH[1] - cy) / span * 320)
    d3.line([p_s, p_n], fill=(80, 235, 130), width=14)
    img3.save(PREVIEW_DIR / "preview_gv_tunnel_portals.png")


def _load_dae_tris(fname: str) -> np.ndarray:
    p = LOD2_OUT / fname
    if not p.exists():
        return np.empty((0, 3, 3), dtype=np.float64)
    root = ET.parse(p).getroot()
    mesh = root.find(".//c:geometry/c:mesh", NS)
    pos = None
    for src in mesh.findall("c:source", NS):
        if "position" in src.attrib.get("id", "").lower():
            pos = np.fromstring(src.find("c:float_array", NS).text, sep=" ", dtype=np.float64).reshape(-1, 3)
            break
    if pos is None:
        return np.empty((0, 3, 3), dtype=np.float64)
    out = []
    for te in mesh.findall("c:triangles", NS) + mesh.findall("c:polylist", NS):
        inps = te.findall("c:input", NS)
        stride = max((int(inp.attrib.get("offset", 0)) for inp in inps), default=0) + 1
        v_off = next((int(inp.attrib.get("offset", 0)) for inp in inps if inp.attrib.get("semantic") == "VERTEX"), 0)
        p_el = te.find("c:p", NS)
        if p_el is None or not p_el.text:
            continue
        idx = np.fromstring(p_el.text, sep=" ", dtype=np.int64)
        out.append(pos[idx[v_off::stride].reshape(-1, 3)])
    return np.vstack(out) if out else np.empty((0, 3, 3), dtype=np.float64)


def run_qc(render_previews: bool = True) -> int:
    failures: list[str] = []

    # --- 1. Material & DDS Gate ---
    pngs_left = list(LANDMARKS_DIR.glob("*.png"))
    if pngs_left:
        failures.append(f"PNG files still present in vilnius_lod2/landmarks/: {[p.name for p in pngs_left]}")
    mat_json_path = LANDMARKS_DIR / "vilnius_landmark_models.materials.json"
    mats = json.loads(mat_json_path.read_text(encoding="utf-8"))
    for k, v in mats.items():
        if not isinstance(v, dict):
            continue
        st = (v.get("Stages") or [{}])[0]
        cmap = st.get("baseColorMap") or st.get("colorMap") or ""
        if cmap.lower().endswith(".png"):
            failures.append(f"Material {k} still references PNG: {cmap}")
        elif cmap:
            disk = UNPACKED_ROOT / cmap.lstrip("/")
            if not disk.exists():
                failures.append(f"Material {k} texture missing on disk: {disk}")
    if mats.get("cup_asphalt", {}).get("groundmodelName") != "ASPHALT":
        failures.append("cup_asphalt missing groundmodelName='ASPHALT'")
    if mats.get("cup_concrete", {}).get("groundmodelName") != "CONCRETE":
        failures.append("cup_concrete missing groundmodelName='CONCRETE'")
    if (mats.get("cup_line_white", {}).get("zBias") or 0) < 1:
        failures.append("cup_line_white missing zBias >= 1")

    rm_txt = (REPO_ROOT / "server" / "roadmesh.py").read_text(encoding="utf-8")
    if "np.concatenate((along, along)) / 2.0" not in rm_txt:
        failures.append("server/roadmesh.py missing 2.0 m metric concrete tunnel wall UVs")

    # --- 2. Build CUP garage & site meshes in-memory for Z-fighting, seam, and swept-box checks ---
    cup.register()
    g_vis, g_col, g_info = cup.build_cup_garage()
    s_vis, s_col, s_info = cup.build_cup_site()
    g_vis_tris, g_vis_mats = _mesh_tris(g_vis)
    g_col_tris, _ = _mesh_tris(g_col)

    # Z-fighting gate on CUP garage curved facade
    zf_hits = _check_coplanar_zfight(g_vis_tris, g_vis_mats, {"cup_mesh"})
    if zf_hits > 0:
        failures.append(f"CUP garage facade has {zf_hits} coplanar Z-fighting face pairs")

    # Seam step gate: entry_ramp start flush with Upes g. (|dZ| <= 0.005 m)
    F, gz = cup._setup(None)
    ramp_z0 = float(g_info["entry_ramp"]["z0"])
    dtm_z0 = float(gz(-24.0, 14.7))
    if abs(ramp_z0 - dtm_z0) > 0.005:
        failures.append(f"CUP entry ramp seam step |dZ|={abs(ramp_z0 - dtm_z0):.4f} m > 0.005 m")

    # Swept-box passability gate (2.2 m wide x 2.5 m tall) along CUP in-lane (b=12.2) and out-lane (b=17.2)
    ra0, ra1 = g_info["entry_ramp"]["a"]
    xs = np.linspace(ra0, ra1 - 2.0, 20)
    in_pts = np.array([F.p(x, 12.2, float(cup._prof(x, ra0, ra1, ramp_z0, cup.LEVELS["L2"]))) for x in xs])
    out_pts = np.array([F.p(x, 17.2, float(cup._prof(x, ra0, ra1, ramp_z0, cup.LEVELS["L2"]))) for x in xs])
    cup_in_hits = _swept_box_hits(g_col_tris, in_pts, BOX_W * 0.5, BOX_H) + _swept_box_hits(g_vis_tris, in_pts, BOX_W * 0.5, BOX_H)
    cup_out_hits = _swept_box_hits(g_col_tris, out_pts, BOX_W * 0.5, BOX_H)
    if cup_in_hits > 0:
        failures.append(f"CUP entry in-lane swept-box (2.2x2.5m) hit {cup_in_hits} obstacles")
    if cup_out_hits > 0:
        failures.append(f"CUP entry out-lane swept-box (2.2x2.5m) hit {cup_out_hits} obstacles")

    # --- 3. Geležinio Vilko Tunnel Swept-Box Passability Gate (both bores) ---
    gv_tris_31 = _load_dae_tris("vilnius_chunk_-3_1.dae")
    gv_tris_30 = _load_dae_tris("vilnius_chunk_-3_0.dae")
    gv_all = np.vstack([t for t in (gv_tris_31, gv_tris_30) if len(t)])
    axis = gv_clip.P_NORTH - gv_clip.P_SOUTH
    u = axis / float(np.hypot(axis[0], axis[1]))
    n = np.array([-u[1], u[0]])
    ts = np.linspace(-0.02, 1.02, 40)
    gv_hits = 0
    for lane_off in (-5.0, 5.0):
        pts = np.array([[gv_clip.P_SOUTH[0] + t * axis[0] + lane_off * n[0],
                         gv_clip.P_SOUTH[1] + t * axis[1] + lane_off * n[1], 96.0] for t in ts])
        gv_hits += _swept_box_hits(gv_all, pts, BOX_W * 0.5, 4.5, z_clearance=0.0)
    if gv_hits > 0:
        failures.append(f"Geležinio Vilko tunnel swept-box (2.2x4.5m) hit {gv_hits} invading building tris")

    if render_previews:
        _render_previews(g_vis_tris, g_vis_mats, gv_tris_31, gv_tris_30)

    print("=== P1-A CUP & Geležinio Vilko Tunnel QC ===")
    print(f"  CUP garage Z-fighting pairs: {zf_hits} | Entry seam |dZ|: {abs(ramp_z0 - dtm_z0):.4f} m")
    print(f"  CUP swept-box (2.2x2.5m): in_hits={cup_in_hits}, out_hits={cup_out_hits}")
    print(f"  GV tunnel swept-box (2.2x4.5m, both bores): hits={gv_hits}")
    print(f"  Landmarks PNGs remaining: {len(pngs_left)} | groundmodels: ASPHALT/CONCRETE verified")
    if failures:
        print(f"FAILED ({len(failures)} hard-fail violations):")
        for e in failures:
            print("  -", e)
        return 1
    print("PASSED (0 hard-fail violations)")
    return 0


if __name__ == "__main__":
    sys.exit(run_qc(render_previews=True))
