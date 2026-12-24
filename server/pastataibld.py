"""Real-time 2-tier Vilnius LoD2/LoD3 building streamer (zero Blender, <500 MB RAM):
  - Tier 1 (instant / fallback): Pastatai_3D clean LoD2/LoD3 geometry (existing buildings only,
    Cathedral & Bell Tower included, z=0 clamped) with shared procedural PBR trim sheets.
  - Tier 2 (near street-level <=300m): Pure-Python/NumPy planar projection from Vilnius_mesh_2022
    with road-proximity texel priority, OpenCV TELEA inpaint, S-curve + contrast/sat correction,
    >25% per-building Tier-1 fallback, and BC1_UNORM_SRGB .color.dds via texconv.exe.
"""
import hashlib
import json
import logging
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import threading

import cv2
import numpy as np
from PIL import Image, ImageEnhance
from pyproj import Transformer

import staging
import vilniusmeasured

log = logging.getLogger("earthd.pastataibld")

ENV_STREAM = "BNE_VILNIUS_STREAM"
ENV_PASTATAI = "BNE_PASTATAI_DIR"
ENV_I3S = "BNE_FACADE_I3S_DIR"
ENV_TEXCONV = "BNE_TEXCONV_EXE"

CACHE_VERSION = 9  # 9: the meshes' local metres read as vilnius_classifier's equirectangular grid (they stood 2 m per km
# from the centre off to the east-west, and their photomesh bakes missed the photomesh there); 7: several atlases per tile (no dropped patches) + derived normal / specular maps; 8: 2x texel density
ATLAS_MAX = 2048      # one atlas' side at most ...
MAX_ATLASES = 6       # ... and this many per tile (each its own Material) before patches are dropped
ATLAS_FILL = 0.72     # shelf packing reaches about this much of an atlas' area
ENV_PBR = "BNE_VILNIUS_PBR_MAPS"            # "0": colour atlas only (no derived normal / specular maps)
ENV_NORMAL_FLIP_G = "BNE_VILNIUS_NORMAL_FLIP_G"  # "0": OpenGL-style green (+V up); default DirectX-style
# Bake density (px per metre of wall / roof). The Vilnius_mesh_2022 L-1 nodes hold ~14-20 px/m (measured on 25 nodes,
# 2026-12-07), so the old 5 / 2.5 px/m threw most of it away. BNE_VILNIUS_TEX_DENSITY scales all three (1.0 = these).
ENV_DENSITY = "BNE_VILNIUS_TEX_DENSITY"
PX_M_STREET_WALL = 10.0   # walls within 65 m of a road (what the driver sees)
PX_M_WALL = 6.0           # other walls
PX_M_ROOF = 5.0           # roofs
PATCH_MAX_PX = 512        # one wall / roof patch's side at most


def _density():
    try:
        return min(3.0, max(0.25, float(os.environ.get(ENV_DENSITY, "1.0"))))
    except ValueError:
        return 1.0


NORMAL_STRENGTH = 2.2  # height-from-luminance slope scale: subtle relief (mortar, window recesses, cornices)
MAX_VERTS_PART = 58000
MAX_PARTS = 4
FLOOR_H_M = 2.9
UV_HORIZ_M = 6.0

_SCRIPTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts")
if _SCRIPTS_DIR not in sys.path and os.path.isdir(_SCRIPTS_DIR):
    sys.path.insert(0, _SCRIPTS_DIR)

_LOCK = threading.Lock()
_STATE = None
_TO_3857 = None
_FROM_3857 = None
_BG_LOCK = threading.Lock()
_BG_EXEC = None
_BG_INFLIGHT = set()


def enabled():
    return os.environ.get(ENV_STREAM, "").strip() == "1"


def _get_state():
    global _STATE, _TO_3857, _FROM_3857
    with _LOCK:
        if _STATE is not None:
            return _STATE or None
        import vilnius_paths as vp
        p_dir = os.environ.get(ENV_PASTATAI, "").strip() or vp.PASTATAI_DIR
        i_dir = os.environ.get(ENV_I3S, "").strip() or vp.I3S_DIR
        texconv = os.environ.get(ENV_TEXCONV, "").strip() or vp.TEXCONV

        meta_path = os.path.join(p_dir, "metadata.json")
        meshes_dir = os.path.join(p_dir, "meshes")
        if not (os.path.isfile(meta_path) and os.path.isdir(meshes_dir)):
            log.warning("pastataibld: missing metadata.json or meshes/ in %s", p_dir)
            _STATE = False
            return None

        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)

        # Build fast building -> obj_file map by scanning 'o bld_...' headers once
        bld_to_obj = {}
        for fn in sorted(os.listdir(meshes_dir)):
            if not fn.endswith(".obj"):
                continue
            fp = os.path.join(meshes_dir, fn)
            with open(fp, "r", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("o "):
                        bld_to_obj[line[2:].strip()] = fp

        blds = []
        for bid, info in meta.items():
            fp = bld_to_obj.get(bid)
            if not fp:
                continue
            blds.append((bid, float(info["lat"]), float(info["lon"]), info, fp))

        lats = np.array([b[1] for b in blds], dtype=np.float64)
        lons = np.array([b[2] for b in blds], dtype=np.float64)

        i3s_aabb = np.zeros((0, 4), dtype=np.float64)
        i3s_center = np.zeros((0, 3), dtype=np.float64)
        i3s_gres = np.zeros(0, dtype=np.int64)
        i3s_tres = np.zeros(0, dtype=np.int64)
        dz_offset = 0.2931
        if os.path.isdir(i_dir):
            man_p = os.path.join(i_dir, "manifest.json")
            sidx_p = os.path.join(i_dir, "spatial_index.json")
            cal_p = os.path.join(i_dir, "calibration.json")
            if os.path.isfile(cal_p):
                with open(cal_p, encoding="utf-8") as f:
                    dz_offset = float(json.load(f).get("dz_offset_m", 0.2931))
            src_nodes = ()
            idx_p = os.path.join(i_dir, "manifest_index.npz")
            idx_ok = os.path.isfile(idx_p) and (
                not os.path.isfile(man_p) or os.path.getmtime(idx_p) >= os.path.getmtime(man_p) - 5.0)
            if idx_ok:          # (tools_vilnius_i3s.py index: the compact form of a city-wide manifest)
                try:
                    zi = np.load(idx_p, allow_pickle=False)
                    i3s_aabb = np.asarray(zi["aabb"], np.float64)
                    i3s_center = np.asarray(zi["center"], np.float64)
                    i3s_gres = np.asarray(zi["gres"], np.int64)
                    i3s_tres = np.asarray(zi["tres"], np.int64)
                except Exception as ex:
                    log.warning("pastataibld: %s unreadable (%s), reading manifest.json", idx_p, ex)
                    idx_ok = False
            if idx_ok:
                pass
            elif os.path.isfile(man_p):
                with open(man_p, encoding="utf-8") as f:
                    src_nodes = json.load(f).get("nodes", ())
            elif os.path.isfile(sidx_p):
                with open(sidx_p, encoding="utf-8") as f:
                    src_nodes = json.load(f).get("nodes", ())
            aabbs, centers, gids, tids = [], [], [], []
            for nd in src_nodes:
                oc = nd.get("obb_center") or (nd.get("obb") or {}).get("center")
                ab = nd.get("aabb_3857")
                if oc is not None and ab is not None:
                    aabbs.append((ab[0], ab[1], ab[3], ab[4]))
                    centers.append(oc)
                    gids.append(int(nd["geom_resource"]))
                    tids.append(int(nd["tex_resource"]))
            if aabbs:
                i3s_aabb = np.asarray(aabbs, dtype=np.float64)
                i3s_center = np.asarray(centers, dtype=np.float64)
                i3s_gres = np.asarray(gids, dtype=np.int64)
                i3s_tres = np.asarray(tids, dtype=np.int64)

        _TO_3857 = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)
        _FROM_3857 = Transformer.from_crs("EPSG:3857", "EPSG:4326", always_xy=True)
        _STATE = {
            "p_dir": p_dir,
            "i_dir": i_dir,
            "texconv": texconv if os.path.isfile(texconv) else None,
            "blds": blds,
            "lats": lats,
            "lons": lons,
            "i3s_count": len(i3s_gres),
            "i3s_aabb": i3s_aabb,
            "i3s_center": i3s_center,
            "i3s_gres": i3s_gres,
            "i3s_tres": i3s_tres,
            "dz": dz_offset,
        }
        log.info("pastataibld: indexed %d Pastatai_3D buildings, %d I3S nodes (compact)", len(blds), len(i3s_gres))
        if os.path.isdir(i_dir):
            _prune_soon(i_dir)
        return _STATE


def _parse_obj_subset(obj_path, want_bids):
    """Parse only requested buildings from one node_*.obj file, using a binary .npz sidecar when available."""
    npz_path = obj_path + ".npz"
    if os.path.isfile(npz_path):
        try:
            z = np.load(npz_path, allow_pickle=False)
            if int(z["v"]) == 1:
                all_v = z["verts"]
                bids = z["bids"]
                t_all = z["tris"]
                f_off = z["f_off"]
                bid_map = {str(b): i for i, b in enumerate(bids)}
                result = {}
                for bid in want_bids:
                    bi = bid_map.get(bid)
                    if bi is None:
                        continue
                    faces = t_all[int(f_off[bi]) : int(f_off[bi + 1])]
                    if len(faces) == 0:
                        continue
                    used, inv = np.unique(faces.ravel(), return_inverse=True)
                    result[bid] = (all_v[used], inv.reshape(-1, 3).astype(np.int64))
                return result
        except Exception:
            pass

    all_v = []
    cur_bid = None
    cur_f = []
    all_out = {}
    with open(obj_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("o "):
                if cur_bid is not None and cur_f:
                    all_out[cur_bid] = cur_f
                cur_bid = line[2:].strip()
                cur_f = []
            elif line.startswith("v "):
                p = line.split()
                all_v.append((float(p[1]), float(p[2]), float(p[3])))
            elif cur_f is not None and line.startswith("f "):
                ps = line.split()[1:]
                idx = [int(x.split("/")[0]) - 1 for x in ps]
                if len(idx) == 3:
                    cur_f.append((idx[0], idx[1], idx[2]))
                elif len(idx) > 3:
                    for k in range(1, len(idx) - 1):
                        cur_f.append((idx[0], idx[k], idx[k + 1]))
    if cur_bid is not None and cur_f:
        all_out[cur_bid] = cur_f

    verts_arr = np.asarray(all_v, dtype=np.float64) if all_v else np.zeros((0, 3), dtype=np.float64)
    if all_out:
        try:
            bids_list = list(all_out.keys())
            f_off = [0]
            t_chunks = []
            for b in bids_list:
                arr = np.asarray(all_out[b], dtype=np.int32)
                t_chunks.append(arr)
                f_off.append(f_off[-1] + len(arr))
            t_cat = np.vstack(t_chunks) if t_chunks else np.zeros((0, 3), dtype=np.int32)
            tmp_n = staging.tmp_for(npz_path) + ".npz"
            np.savez(
                tmp_n, v=np.array(1, dtype=np.int32), verts=verts_arr,
                bids=np.array(bids_list), tris=t_cat, f_off=np.asarray(f_off, dtype=np.int32),
            )
            staging.replace(tmp_n, npz_path)
        except Exception:
            pass

    result = {}
    for bid in want_bids:
        faces = all_out.get(bid)
        if not faces:
            continue
        f_arr = np.asarray(faces, dtype=np.int64)
        used, inv = np.unique(f_arr.ravel(), return_inverse=True)
        result[bid] = (verts_arr[used], inv.reshape(-1, 3).astype(np.int64))
    return result


def _decode_i3s_buffer0(raw_bytes, obb_center):
    vc, fc = struct.unpack_from("<II", raw_bytes, 0)
    expected = 8 + vc * 32 + fc * 16
    if len(raw_bytes) != expected:
        raise ValueError(f"Unexpected Buffer 0 length {len(raw_bytes)} != {expected}")
    pos = np.frombuffer(raw_bytes, dtype="<f4", count=vc * 3, offset=8).reshape(vc, 3).astype(np.float64)
    uv = np.frombuffer(raw_bytes, dtype="<f4", count=vc * 2, offset=8 + vc * 24).reshape(vc, 2).astype(np.float32)
    pos[:, 0] += float(obb_center[0])
    pos[:, 1] += float(obb_center[1])
    pos[:, 2] += float(obb_center[2])
    return pos, uv


# The photomesh download cache (i3s_dir/geom, /tex) has a cap: city-wide, every street driven adds its nodes (a
# central 3.5 km square was ~19 GB). Least recently used files go first (mtime, touched on use: NTFS keeps no atime).
ENV_I3S_CAP = "BNE_I3S_CACHE_GB"
I3S_CAP_GB_DEFAULT = 40.0
_PRUNE_EVERY = 400          # downloads between checks
_PRUNE_LOCK = threading.Lock()
_DL_COUNT = [0]


def _i3s_cap_bytes():
    try:
        return float(os.environ.get(ENV_I3S_CAP, I3S_CAP_GB_DEFAULT)) * (1024 ** 3)
    except ValueError:
        return I3S_CAP_GB_DEFAULT * (1024 ** 3)


def prune_i3s_cache(i_dir, cap_bytes=None):
    """Delete the least recently used geom/tex files until the two folders are under 90% of the cap.
    Returns (bytes before, bytes deleted)."""
    cap = _i3s_cap_bytes() if cap_bytes is None else float(cap_bytes)
    if cap <= 0 or not _PRUNE_LOCK.acquire(blocking=False):
        return 0, 0
    try:
        files = []
        for sub in ("geom", "tex"):
            d = os.path.join(i_dir, sub)
            if not os.path.isdir(d):
                continue
            with os.scandir(d) as it:
                for e in it:
                    if e.is_file():
                        st = e.stat()
                        files.append((st.st_mtime, st.st_size, e.path))
        total = sum(f[1] for f in files)
        if total <= cap:
            return total, 0
        files.sort()
        goal = total - 0.9 * cap
        freed = 0
        for _, size, path in files:
            if freed >= goal:
                break
            try:
                os.remove(path)
                freed += size
            except OSError:
                pass
        log.info("pastataibld: photomesh cache %.1f GB over its %.0f GB cap, freed %.1f GB",
                 total / 1024 ** 3, cap / 1024 ** 3, freed / 1024 ** 3)
        return total, freed
    finally:
        _PRUNE_LOCK.release()


def _prune_soon(i_dir):
    threading.Thread(target=prune_i3s_cache, args=(i_dir,), name="i3s_prune", daemon=True).start()


def _touch(path):
    try:
        os.utime(path, None)
    except OSError:
        pass


_I3S_BASE_URL = "https://opencity.idvilnius.lt/server/rest/services/3D/Vilnius_mesh_2022/SceneServer/layers/0/nodes"


def _ensure_i3s_resource(url, out_path):
    if os.path.isfile(out_path):
        return True
    import gzip
    import urllib.request
    import netfetch
    try:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        req = urllib.request.Request(url, headers={"User-Agent": "BeamNG.Earth/1.0", "Accept-Encoding": "gzip"})
        with urllib.request.urlopen(req, timeout=15, context=netfetch.windows_ssl_context()) as r:
            data = r.read()
            if data[:2] == b"\x1f\x8b":
                data = gzip.decompress(data)
        tmp = staging.tmp_for(out_path)
        with open(tmp, "wb") as f:
            f.write(data)
        staging.replace(tmp, out_path)
        _DL_COUNT[0] += 1
        if _DL_COUNT[0] % _PRUNE_EVERY == 0:
            _prune_soon(os.path.dirname(os.path.dirname(out_path)))
        return True
    except Exception as ex:
        log.debug("pastataibld fetch %s failed: %s", url, ex)
        return False


def _load_i3s_chunks(state, frame, x0, y0, box_3857):
    bx0, by0, bx1, by1 = box_3857
    g_dir = os.path.join(state["i_dir"], "geom")
    t_dir = os.path.join(state["i_dir"], "tex")
    dz = state["dz"]
    ab = state["i3s_aabb"]
    if len(ab) == 0:
        return []
    hits = np.flatnonzero((ab[:, 2] >= bx0) & (ab[:, 0] <= bx1) & (ab[:, 3] >= by0) & (ab[:, 1] <= by1))
    chunks = []
    for idx in hits:
        gid = int(state["i3s_gres"][idx])
        tid = int(state["i3s_tres"][idx])
        gp = os.path.join(g_dir, f"{gid}.bin")
        tp = os.path.join(t_dir, f"{tid}.jpg")
        if not _ensure_i3s_resource(f"{_I3S_BASE_URL}/{gid}/geometries/0", gp):
            continue
        if not _ensure_i3s_resource(f"{_I3S_BASE_URL}/{tid}/textures/0", tp):
            continue
        _touch(gp)
        _touch(tp)
        with open(gp, "rb") as f:
            pos_3857, uv_raw = _decode_i3s_buffer0(f.read(), state["i3s_center"][idx])
        lo, la = _FROM_3857.transform(pos_3857[:, 0], pos_3857[:, 1])
        e, n, u = frame.geodetic_to_enu(la, lo, pos_3857[:, 2] - dz)
        p_loc = np.column_stack((e - x0, n - y0, u)).astype(np.float32)
        ntri = len(p_loc) // 3
        p3 = p_loc[: ntri * 3].reshape(ntri, 3, 3)
        uv3 = uv_raw[: ntri * 3].reshape(ntri, 3, 2)
        fn = np.cross(p3[:, 1] - p3[:, 0], p3[:, 2] - p3[:, 0])
        fl = np.linalg.norm(fn, axis=1, keepdims=True)
        ok = fl[:, 0] > 1e-6
        p3, uv3, fn = p3[ok], uv3[ok], (fn[ok] / fl[ok]).astype(np.float32)
        tex = np.asarray(Image.open(tp).convert("RGB"), dtype=np.uint8)
        t_min, t_max = p3.min(axis=1), p3.max(axis=1)
        chunks.append({
            "p3": p3, "uv3": uv3, "fn": fn,
            "t_min": t_min, "t_max": t_max,
            "aabb_min": t_min.min(axis=0), "aabb_max": t_max.max(axis=0),
            "tex": tex,
        })
    return chunks


def _extract_building_patches(P, T, is_street_near):
    """Group co-planar triangles of one building into planar wall & roof patches."""
    v0, v1, v2 = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    areas = 0.5 * np.linalg.norm(cross, axis=1)
    valid = areas > 0.05
    normals = np.zeros_like(cross, dtype=np.float64)
    normals[valid] = cross[valid] / (2.0 * areas[valid, None])

    groups = {}
    for ti in np.where(valid)[0]:
        n = normals[ti]
        if n[2] < -0.5:
            continue  # skip underside floor
        is_roof = n[2] > 0.3
        d = float(np.dot(n, v0[ti]))
        key = (is_roof, round(n[0] * 6), round(n[1] * 6), round(n[2] * 6), round(d * 0.7))
        groups.setdefault(key, []).append(ti)

    patches = []
    for (is_roof, *_), tri_list in groups.items():
        ti_arr = np.array(tri_list, dtype=np.int64)
        area = float(areas[ti_arr].sum())
        if area < 2.0:
            continue
        n = normals[ti_arr].mean(axis=0)
        nl = float(np.linalg.norm(n))
        if nl < 1e-6:
            continue
        n /= nl
        up = np.array([0.0, 0.0, 1.0]) if abs(n[2]) < 0.85 else np.array([0.0, 1.0, 0.0])
        u_ax = np.cross(up, n)
        u_ax /= max(1e-8, float(np.linalg.norm(u_ax)))
        v_ax = np.cross(n, u_ax)
        pts = P[T[ti_arr].reshape(-1)]
        u_c = pts @ u_ax
        v_c = pts @ v_ax
        d_c = float(np.median(pts @ n))
        u_min, u_max = float(u_c.min()), float(u_c.max())
        v_min, v_max = float(v_c.min()), float(v_c.max())
        w_m, h_m = u_max - u_min, v_max - v_min
        if w_m < 0.8 or h_m < 0.8 or area < 1.5:
            continue
        patches.append({
            "tris": ti_arr, "is_roof": is_roof, "area": area,
            "n": n, "u_ax": u_ax, "v_ax": v_ax, "d": d_c,
            "u_min": u_min, "v_min": v_min, "w_m": w_m, "h_m": h_m,
            "px_per_m": _density() * (PX_M_ROOF if is_roof else (PX_M_STREET_WALL if is_street_near else PX_M_WALL)),
        })
    return patches


def _bake_patch(patch, i3s_chunks, pw, ph):
    """Fast barycentric planar rasterizer of I3S triangles onto one patch."""
    n, u_ax, v_ax, d = patch["n"], patch["u_ax"], patch["v_ax"], patch["d"]
    u_min, v_min, w_m, h_m = patch["u_min"], patch["v_min"], patch["w_m"], patch["h_m"]
    depth_tol = 4.0 if patch["is_roof"] else 2.5

    corners = np.array([
        n * d + u_ax * u_min + v_ax * v_min,
        n * d + u_ax * (u_min + w_m) + v_ax * v_min,
        n * d + u_ax * u_min + v_ax * (v_min + h_m),
        n * d + u_ax * (u_min + w_m) + v_ax * (v_min + h_m),
    ], dtype=np.float32)
    pmin = corners.min(axis=0) - depth_tol
    pmax = corners.max(axis=0) + depth_tol

    rgb_buf = np.zeros((ph, pw, 3), dtype=np.uint8)
    best_depth = np.full((ph, pw), 1e9, dtype=np.float32)
    hit_mask = np.zeros((ph, pw), dtype=bool)

    n32 = n.astype(np.float32)
    u32 = u_ax.astype(np.float32)
    v32 = v_ax.astype(np.float32)
    sx = np.float32(pw / w_m)
    sy = np.float32(ph / h_m)
    v_top = np.float32(v_min + h_m)

    for ch in i3s_chunks:
        if np.any(ch["aabb_max"] < pmin) or np.any(ch["aabb_min"] > pmax):
            continue
        sel = np.all(ch["t_max"] >= pmin, axis=1) & np.all(ch["t_min"] <= pmax, axis=1) & ((ch["fn"] @ n32) > 0.15)
        if not sel.any():
            continue
        p3 = ch["p3"][sel]
        uv3 = ch["uv3"][sel]
        tex = ch["tex"]
        th, tw = tex.shape[:2]

        du = (p3 @ u32 - u_min) * sx
        dv = (v_top - (p3 @ v32)) * sy
        dd = np.abs(p3 @ n32 - d)

        ok = (
            (dd.min(axis=1) <= depth_tol)
            & (du.max(axis=1) >= 0.0) & (du.min(axis=1) < pw)
            & (dv.max(axis=1) >= 0.0) & (dv.min(axis=1) < ph)
        )
        if not ok.any():
            continue
        du, dv, dd, uv3 = du[ok], dv[ok], dd[ok], uv3[ok]

        # Rasterize filled triangles via barycentric coordinates over each triangle's clamped pixel bbox
        x0, x1, x2 = du[:, 0], du[:, 1], du[:, 2]
        y0, y1, y2 = dv[:, 0], dv[:, 1], dv[:, 2]
        d0, d1, d2 = dd[:, 0], dd[:, 1], dd[:, 2]
        u0, u1, u2 = uv3[:, 0, 0], uv3[:, 1, 0], uv3[:, 2, 0]
        v0, v1, v2 = uv3[:, 0, 1], uv3[:, 1, 1], uv3[:, 2, 1]

        denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        valid_tri = np.abs(denom) > 1e-4
        if not valid_tri.any():
            continue

        ix_min = np.clip(np.floor(np.minimum(np.minimum(x0, x1), x2)).astype(np.int32), 0, pw - 1)
        ix_max = np.clip(np.ceil(np.maximum(np.maximum(x0, x1), x2)).astype(np.int32), 0, pw - 1)
        iy_min = np.clip(np.floor(np.minimum(np.minimum(y0, y1), y2)).astype(np.int32), 0, ph - 1)
        iy_max = np.clip(np.ceil(np.maximum(np.maximum(y0, y1), y2)).astype(np.int32), 0, ph - 1)

        tw1 = tw - 1
        th1 = th - 1

        # Fast vectorized 7-point splat for small/medium triangles (<= 4x4 px — ~98% of L-1 photogrammetry tris)
        small = valid_tri & ((ix_max - ix_min) <= 4) & ((iy_max - iy_min) <= 4)
        if small.any():
            x0s, x1s, x2s = x0[small], x1[small], x2[small]
            y0s, y1s, y2s = y0[small], y1[small], y2[small]
            d0s, d1s, d2s = d0[small], d1[small], d2[small]
            u0s, u1s, u2s = u0[small], u1[small], u2[small]
            v0s, v1s, v2s = v0[small], v1[small], v2[small]
            px_a = np.concatenate((
                np.clip(np.floor((x0s + x1s + x2s) / 3.0).astype(np.int32), 0, pw - 1),
                np.clip(np.floor(x0s).astype(np.int32), 0, pw - 1),
                np.clip(np.floor(x1s).astype(np.int32), 0, pw - 1),
                np.clip(np.floor(x2s).astype(np.int32), 0, pw - 1),
                np.clip(np.floor((x0s + x1s) * 0.5).astype(np.int32), 0, pw - 1),
                np.clip(np.floor((x1s + x2s) * 0.5).astype(np.int32), 0, pw - 1),
                np.clip(np.floor((x2s + x0s) * 0.5).astype(np.int32), 0, pw - 1),
            ))
            py_a = np.concatenate((
                np.clip(np.floor((y0s + y1s + y2s) / 3.0).astype(np.int32), 0, ph - 1),
                np.clip(np.floor(y0s).astype(np.int32), 0, ph - 1),
                np.clip(np.floor(y1s).astype(np.int32), 0, ph - 1),
                np.clip(np.floor(y2s).astype(np.int32), 0, ph - 1),
                np.clip(np.floor((y0s + y1s) * 0.5).astype(np.int32), 0, ph - 1),
                np.clip(np.floor((y1s + y2s) * 0.5).astype(np.int32), 0, ph - 1),
                np.clip(np.floor((y2s + y0s) * 0.5).astype(np.int32), 0, ph - 1),
            ))
            pd_a = np.concatenate(((d0s + d1s + d2s) / 3.0, d0s, d1s, d2s, (d0s + d1s) * 0.5, (d1s + d2s) * 0.5, (d2s + d0s) * 0.5))
            pu_a = np.concatenate(((u0s + u1s + u2s) / 3.0, u0s, u1s, u2s, (u0s + u1s) * 0.5, (u1s + u2s) * 0.5, (u2s + u0s) * 0.5))
            pv_a = np.concatenate(((v0s + v1s + v2s) / 3.0, v0s, v1s, v2s, (v0s + v1s) * 0.5, (v1s + v2s) * 0.5, (v2s + v0s) * 0.5))
            ok_s = (pd_a <= depth_tol) & (pd_a < best_depth[py_a, px_a])
            if ok_s.any():
                py_s, px_s = py_a[ok_s], px_a[ok_s]
                tx_s = np.clip((pu_a[ok_s] * tw1).astype(np.int32), 0, tw1)
                ty_s = np.clip((pv_a[ok_s] * th1).astype(np.int32), 0, th1)
                best_depth[py_s, px_s] = pd_a[ok_s]
                rgb_buf[py_s, px_s] = tex[ty_s, tx_s]
                hit_mask[py_s, px_s] = True

        # Exact barycentric rasterizer for larger triangles (> 4x4 px)
        idxs = np.flatnonzero(valid_tri & (~small))
        for i in idxs:
            xa, xb = int(ix_min[i]), int(ix_max[i]) + 1
            ya, yb = int(iy_min[i]), int(iy_max[i]) + 1
            if xa >= xb or ya >= yb:
                continue
            px = np.arange(xa, xb, dtype=np.float32)[None, :] + 0.5
            py = np.arange(ya, yb, dtype=np.float32)[:, None] + 0.5
            inv = 1.0 / denom[i]
            w0 = ((y1[i] - y2[i]) * (px - x2[i]) + (x2[i] - x1[i]) * (py - y2[i])) * inv
            w1 = ((y2[i] - y0[i]) * (px - x2[i]) + (x0[i] - x2[i]) * (py - y2[i])) * inv
            w2 = 1.0 - w0 - w1
            inside = (w0 >= -0.02) & (w1 >= -0.02) & (w2 >= -0.02)
            if not inside.any():
                continue
            dep = w0 * d0[i] + w1 * d1[i] + w2 * d2[i]
            sub_best = best_depth[ya:yb, xa:xb]
            better = inside & (dep <= depth_tol) & (dep < sub_best)
            if not better.any():
                continue
            tu = w0[better] * u0[i] + w1[better] * u1[i] + w2[better] * u2[i]
            tv = w0[better] * v0[i] + w1[better] * v1[i] + w2[better] * v2[i]
            tx = np.clip((tu * tw1).astype(np.int32), 0, tw1)
            ty = np.clip((tv * th1).astype(np.int32), 0, th1)
            sub_best[better] = dep[better]
            rgb_buf[ya:yb, xa:xb][better] = tex[ty, tx]
            hit_mask[ya:yb, xa:xb][better] = True

    cov = float(hit_mask.mean())
    if cov < 0.25:
        return None, cov
    # Fill unhit pixels with patch median before TELEA so edges/battlements never bleed pure black
    miss = (~hit_mask).astype(np.uint8) * 255
    if miss.any():
        rgb_buf[~hit_mask] = np.median(rgb_buf[hit_mask], axis=0).astype(np.uint8)
        bgr = cv2.cvtColor(rgb_buf, cv2.COLOR_RGB2BGR)
        bgr = cv2.inpaint(bgr, miss, 6, cv2.INPAINT_TELEA)
        rgb_buf = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return rgb_buf, cov


def _pack_shelf(sizes, atlas_size, gutter=4):
    order = sorted(sizes, key=lambda s: (-s[2], -s[1]))
    placed = {}
    x, y, row_h = gutter, gutter, 0
    for idx, pw, ph in order:
        if x + pw + gutter > atlas_size:
            x = gutter
            y += row_h + gutter
            row_h = 0
        if y + ph + gutter > atlas_size:
            continue
        placed[idx] = (x, y, pw, ph)
        x += pw + gutter
        row_h = max(row_h, ph)
    return placed


def _plan_atlases(sizes, gutter=4):
    """Pack patches (idx, pw, ph) into as few atlases as they need, each sized by the patches' area (1024 when they
    fit, else ATLAS_MAX), at most MAX_ATLASES. Returns ([atlas side, ...], {idx: (atlas k, x, y, pw, ph)}).
    Before (one atlas of 1024 / 2048 picked by patch count) a dense tile's overflow was silently dropped and its faces
    took a stretched copy of another face's texels."""
    remaining = list(sizes)
    sides, placed = [], {}
    while remaining and len(sides) < MAX_ATLASES:
        area = sum((pw + gutter) * (ph + gutter) for _, pw, ph in remaining)
        side = 1024 if area <= ATLAS_FILL * 1024 * 1024 else ATLAS_MAX
        got = _pack_shelf(remaining, side, gutter)
        if side < ATLAS_MAX and len(got) < len(remaining):
            side = ATLAS_MAX
            got = _pack_shelf(remaining, side, gutter)
        if not got:
            break
        k = len(sides)
        sides.append(side)
        for idx, (x, y, pw, ph) in got.items():
            placed[idx] = (k, x, y, pw, ph)
        remaining = [t for t in remaining if t[0] not in got]
    if remaining:
        log.info("pastataibld: %d patches did not fit %d atlases (their buildings use the trim sheets)", len(remaining), MAX_ATLASES)
    return sides, placed


def _pbr_enabled():
    return os.environ.get(ENV_PBR, "1").strip() != "0"


def _derive_normal_spec(atlas_rgb):
    """Tangent-space normal map and specular map (uint8 RGB each) derived from a photomesh colour atlas.
    Height is the blurred luminance (dark mortar, window recesses and shadowed cornice undersides sit lower), so
    low sun picks out relief that the colour alone shows flat. Specular is high on glass (dark, unsaturated texels:
    the photomesh's windows) and low on plaster, brick and roofing."""
    f = atlas_rgb.astype(np.float32) / 255.0
    lum = 0.2126 * f[..., 0] + 0.7152 * f[..., 1] + 0.0722 * f[..., 2]
    h = cv2.GaussianBlur(lum, (0, 0), 1.0)
    gx = cv2.Sobel(h, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(h, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    # texture V runs up the image (the atlas' UVs: v = 1 - row / side), so dh/dv = -gy
    nx = -NORMAL_STRENGTH * gx * 255.0 / 16.0
    ny = NORMAL_STRENGTH * gy * 255.0 / 16.0   # OpenGL-style (+V up)
    if os.environ.get(ENV_NORMAL_FLIP_G, "1").strip() != "0":
        ny = -ny                                # DirectX-style (green down), the default
    nz = np.ones_like(nx)
    inv = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz)
    normal = np.stack(((nx * inv) * 0.5 + 0.5, (ny * inv) * 0.5 + 0.5, (nz * inv) * 0.5 + 0.5), axis=-1)
    normal = np.clip(np.round(normal * 255.0), 0, 255).astype(np.uint8)

    mx = f.max(axis=-1)
    mn = f.min(axis=-1)
    sat = (mx - mn) / np.maximum(mx, 1e-3)
    dark = np.clip((0.50 - lum) / 0.30, 0.0, 1.0)
    grey = np.clip(1.0 - sat / 0.35, 0.0, 1.0)
    glass = cv2.GaussianBlur(dark * grey, (0, 0), 1.2)
    spec = np.clip(0.05 + 0.55 * glass, 0.0, 1.0)
    spec = np.clip(np.round(spec * 255.0), 0, 255).astype(np.uint8)
    return normal, np.repeat(spec[..., None], 3, axis=-1)


def _encode_dds(rgb, png_path, dds_out, texconv_exe, fmt="BC1_UNORM_SRGB", srgb=True):
    """rgb (uint8 RGB) to dds_out via texconv (fmt), else the built-in DXT1 encoder. texconv names its output after
    the PNG, so png_path must be dds_out's name with .png for .dds."""
    if texconv_exe and os.path.isfile(texconv_exe):
        Image.fromarray(rgb, mode="RGB").save(png_path, format="PNG")
        cmd = [texconv_exe, "-f", fmt, "-m", "0", "-y", "-o", os.path.dirname(dds_out), png_path]
        if srgb:
            cmd[1:1] = ["-srgb"]
        try:
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        finally:
            try:
                os.remove(png_path)
            except OSError:
                pass
        return True
    import imagery
    imagery.write_dds(dds_out, np.asarray(rgb, dtype=np.uint8), srgb=srgb)
    return True


def _postprocess_atlas(atlas_rgb):
    x = np.arange(256, dtype=np.float32) / 255.0
    lut = np.clip(np.round((x - 0.045 * np.sin(2.0 * np.pi * x)) * 255.0), 0, 255).astype(np.uint8)
    im = Image.fromarray(lut[atlas_rgb], mode="RGB")
    im = ImageEnhance.Contrast(im).enhance(1.18)
    im = ImageEnhance.Color(im).enhance(1.20)
    return np.asarray(im, dtype=np.uint8)


def _write_atlas_set(atlas_rgb, base_path, texconv_exe, pbr):
    """Write base_path + '.color.dds' (and '.normal.dds' / '.spec.dds' when pbr and texconv is there).
    Returns the kinds written."""
    kinds = ["color"]
    _encode_dds(_postprocess_atlas(atlas_rgb), base_path + ".color.png", base_path + ".color.dds", texconv_exe)
    if pbr and texconv_exe and os.path.isfile(texconv_exe):
        normal, spec = _derive_normal_spec(atlas_rgb)
        _encode_dds(normal, base_path + ".normal.png", base_path + ".normal.dds", texconv_exe, fmt="BC1_UNORM", srgb=False)
        _encode_dds(spec, base_path + ".spec.png", base_path + ".spec.dds", texconv_exe, fmt="BC1_UNORM", srgb=False)
        kinds += ["normal", "spec"]
    return kinds


def _atlas_mat(mat_name, k):
    return mat_name if k == 0 else f"{mat_name}_a{k}"


def _faces_entry(vfs_dir, names):
    """bld_faces' entry for one atlas: {"texture": colour[, "normal": ..., "spec": ...]} (revisit.SHAPE_RE packs each)."""
    e = {"texture": f"{vfs_dir}/{names['color']}"}
    if "normal" in names:
        e["normal"] = f"{vfs_dir}/{names['normal']}"
    if "spec" in names:
        e["spec"] = f"{vfs_dir}/{names['spec']}"
    return e


def _assemble_and_save(bld_geoms, placed, sides, mat_name, x0, y0, c_npz=None, stream_cache=None, extra_npz=None):
    """placed: {patch id: (atlas k, x, y, pw, ph)}; sides: each atlas' side (px); Materials _atlas_mat(mat_name, k)."""
    mats = [_atlas_mat(mat_name, k) for k in range(len(sides))] if placed else []
    mat_idx_map = {m: i for i, m in enumerate(mats)}
    out_P, out_UV, out_M, out_C = [], [], [], []

    for P, tris, cls, baked_patches in bld_geoms:
        tri_to_patch = {}
        placed_bld = [(p_id, p) for p_id, p in baked_patches if p_id in placed]
        if len(placed_bld) < len(baked_patches):
            placed_bld = []   # some of its patches did not fit any atlas: the whole building on the trim sheets
        for p_id, p in placed_bld:
            for ti in p["tris"]:
                tri_to_patch[int(ti)] = (p_id, p)

        v0, v1, v2 = P[tris[:, 0]], P[tris[:, 1]], P[tris[:, 2]]
        fn = np.cross(v1 - v0, v2 - v0)
        fl = np.linalg.norm(fn, axis=1, keepdims=True)
        fl = np.where(fl < 1e-8, 1.0, fl)
        fn = fn / fl

        tint = cls["tint"]
        c_fb = (int(tint[0] * 255), int(tint[1] * 255), int(tint[2] * 255), 255)
        c_wh = (255, 255, 255, 255)

        for ti in range(len(tris)):
            pts = P[tris[ti]]
            if placed_bld:
                # Commit entire building to 3d.vilnius photomesh (never mix Tier-1 & Tier-2 on one building)
                if ti in tri_to_patch:
                    p_id, p = tri_to_patch[ti]
                else:
                    is_r = fn[ti, 2] > 0.3
                    same_kind = [pp for pp in placed_bld if pp[1]["is_roof"] == is_r] or placed_bld
                    p_id, p = max(same_kind, key=lambda pp: float(np.dot(pp[1]["n"], fn[ti])))
                k, ax, ay, pw, ph = placed[p_id]
                atlas_size = float(sides[k])
                u_l = np.clip((pts @ p["u_ax"] - p["u_min"]) / p["w_m"], 0.0, 1.0)
                v_l = np.clip((p["v_min"] + p["h_m"] - (pts @ p["v_ax"])) / p["h_m"], 0.0, 1.0)
                u_a = (ax + 0.5 + u_l * max(1, pw - 1)) / atlas_size
                v_a = 1.0 - (ay + 0.5 + v_l * max(1, ph - 1)) / atlas_size
                out_P.append(pts)
                out_UV.append(np.column_stack((u_a, v_a)))
                out_M.append(k)
                out_C.append([c_wh, c_wh, c_wh])
            else:
                is_roof = fn[ti, 2] > 0.3
                mn = cls["roof_mat"] if is_roof else cls["wall_mat"]
                if mn not in mat_idx_map:
                    mat_idx_map[mn] = len(mats)
                    mats.append(mn)
                if is_roof:
                    uv_t = np.column_stack(((pts[:, 0] + x0) / UV_HORIZ_M, (pts[:, 1] + y0) / UV_HORIZ_M))
                else:
                    horiz = (pts[:, 0] + x0) if abs(fn[ti, 1]) >= abs(fn[ti, 0]) else (pts[:, 1] + y0)
                    uv_t = np.column_stack((horiz / UV_HORIZ_M, pts[:, 2] / FLOOR_H_M))
                out_P.append(pts)
                out_UV.append(uv_t)
                out_M.append(mat_idx_map[mn])
                out_C.append([c_fb, c_fb, c_fb])

    if not out_P:
        return None

    P_all = np.vstack(out_P).astype(np.float32)
    UV_all = np.vstack(out_UV).astype(np.float32)
    M_all = np.array(out_M, dtype=np.int64)
    C_all = np.array(out_C, dtype=np.uint8).reshape(-1, 4)
    n_tris = len(M_all)

    tris_per_part = MAX_VERTS_PART // 3
    meshes = []
    for s_i in range(0, n_tris, tris_per_part):
        if len(meshes) >= MAX_PARTS:
            break
        e_i = min(n_tris, s_i + tris_per_part)
        P_p = P_all[s_i * 3 : e_i * 3]
        UV_p = UV_all[s_i * 3 : e_i * 3]
        C_p = C_all[s_i * 3 : e_i * 3]
        M_p = M_all[s_i:e_i]
        T_p = np.arange((e_i - s_i) * 3, dtype=np.int64).reshape(-1, 3)
        meshes.append((P_p, UV_p, T_p, M_p, tuple(mats), C_p))

    if c_npz and stream_cache:
        try:
            os.makedirs(stream_cache, exist_ok=True)
            save_kw = {"n_parts": np.array(len(meshes), dtype=np.int64)}
            save_kw.update(extra_npz or {})
            for p_i, m in enumerate(meshes):
                save_kw[f"P_{p_i}"] = m[0]
                save_kw[f"UV_{p_i}"] = m[1]
                save_kw[f"T_{p_i}"] = m[2]
                save_kw[f"M_{p_i}"] = m[3]
                save_kw[f"mats_{p_i}"] = np.array(m[4])
                save_kw[f"C_{p_i}"] = m[5]
            tmp_n = staging.tmp_for(c_npz) + ".npz"
            np.savez(tmp_n, **save_kw)
            staging.replace(tmp_n, c_npz)
        except OSError as ex:
            log.debug("pastataibld cache write %s: %s", c_npz, ex)
    return meshes


def _bake_tier2_for_tile(state, frame, x0, y0, la_corners, lo_corners, bld_raw, road_pts, mat_name, tile_tag, key8, key16, stream_cache, c_dds, c_npz, out_dir=None, dds_name=None, vfs_dir=None):
    try:
        mx_c, my_c = _TO_3857.transform(lo_corners, la_corners)
        box_3857 = (float(mx_c.min()) - 25.0, float(my_c.min()) - 25.0, float(mx_c.max()) + 25.0, float(my_c.max()) + 25.0)
        i3s_chunks = _load_i3s_chunks(state, frame, x0, y0, box_3857) if state["i3s_count"] > 0 else []

        bld_geoms = []
        all_baked_patches = []
        sizes = []
        for P_out, P_bake, tris, cls, near_road in bld_raw:
            baked_patches = []
            if i3s_chunks:
                patches = _extract_building_patches(P_bake, tris, near_road)
                tot_a = sum(p["area"] for p in patches)
                hit_a = 0.0
                cand = []
                for p in patches:
                    pw = int(np.clip(round(p["w_m"] * p["px_per_m"]), 16, PATCH_MAX_PX))
                    ph = int(np.clip(round(p["h_m"] * p["px_per_m"]), 16, PATCH_MAX_PX))
                    rgb, cov = _bake_patch(p, i3s_chunks, pw, ph)
                    if rgb is not None:
                        if cov >= 0.45:
                            hit_a += p["area"]
                        cand.append((p, rgb, pw, ph))
                if tot_a > 0.0 and (hit_a / tot_a) >= 0.75:
                    for p, rgb, pw, ph in cand:
                        p_id = len(all_baked_patches)
                        all_baked_patches.append((p, rgb, pw, ph))
                        sizes.append((p_id, pw, ph))
                        baked_patches.append((p_id, p))
            bld_geoms.append((P_out, tris, cls, baked_patches))
        if i3s_chunks:
            del i3s_chunks
            import gc
            gc.collect()

        sides, placed = _plan_atlases(sizes, gutter=4) if sizes else ([], {})

        bld_faces = None
        extra = {}
        if placed:
            pbr = _pbr_enabled()
            work_dir = stream_cache or out_dir
            os.makedirs(work_dir, exist_ok=True)
            atlas_kinds = []
            for k, side in enumerate(sides):
                atlas = np.zeros((side, side, 3), dtype=np.uint8)
                for p_id, (pk, ax, ay, pw, ph) in placed.items():
                    if pk != k:
                        continue
                    _, rgb, _, _ = all_baked_patches[p_id]
                    atlas[ay : ay + ph, ax : ax + pw] = rgb
                    atlas[max(0, ay - 4) : ay, ax : ax + pw] = rgb[0:1]
                    atlas[ay + ph : min(side, ay + ph + 4), ax : ax + pw] = rgb[-1:]
                    atlas[ay : ay + ph, max(0, ax - 4) : ax] = rgb[:, 0:1]
                    atlas[ay : ay + ph, ax + pw : min(side, ax + pw + 4)] = rgb[:, -1:]
                kinds = _write_atlas_set(atlas, os.path.join(work_dir, f"{key16}_a{k}"), state["texconv"], pbr)
                atlas_kinds.append(kinds)
                del atlas
            extra = {"n_atlas": np.array(len(sides), dtype=np.int64),
                     "atlas_pbr": np.array([int("normal" in kk) for kk in atlas_kinds], dtype=np.int64)}
            if out_dir and vfs_dir and dds_name:
                bld_faces = _publish_atlases(work_dir, key16, atlas_kinds, out_dir, vfs_dir, dds_name, mat_name)

        meshes = _assemble_and_save(bld_geoms, placed, sides, mat_name, x0, y0, c_npz=c_npz, stream_cache=stream_cache,
                                    extra_npz=extra)
        log.info("pastataibld: baked %s (%d bldgs, %d/%d patches, atlases %s)", tile_tag, len(bld_geoms), len(placed),
                 len(sizes), "+".join(str(x) for x in sides) or "none")
        return meshes, bld_faces
    except Exception as ex:
        log.debug("pastataibld bg bake %s failed: %s", tile_tag, ex)
        return None, None
    finally:
        with _BG_LOCK:
            _BG_INFLIGHT.discard(key16)


def _publish_atlases(src_dir, key16, atlas_kinds, out_dir, vfs_dir, dds_name, mat_name):
    """Copy a tile's cached atlases (src_dir/{key16}_a{k}.{kind}.dds) into the session folder under the tile's own
    names and return bld_faces ({Material: {"texture", "normal"?, "spec"?}}), or None if the colour atlas is missing."""
    os.makedirs(out_dir, exist_ok=True)
    stem = dds_name[: -len(".color.dds")] if dds_name.endswith(".color.dds") else os.path.splitext(dds_name)[0]
    faces = {}
    for k, kinds in enumerate(atlas_kinds):
        names = {}
        for kind in kinds:
            src = os.path.join(src_dir, f"{key16}_a{k}.{kind}.dds")
            if not os.path.isfile(src):
                if kind == "color":
                    return None
                continue
            name = f"{stem}.{kind}.dds" if k == 0 else f"{stem}_a{k}.{kind}.dds"
            dst = os.path.join(out_dir, name)
            if os.path.abspath(src) != os.path.abspath(dst):
                shutil.copyfile(src, dst)
            names[kind] = name
        faces[_atlas_mat(mat_name, k)] = _faces_entry(vfs_dir, names)
    return faces or None


def _submit_bg_bake(key16, fn, *args):
    global _BG_EXEC
    with _BG_LOCK:
        if key16 in _BG_INFLIGHT:
            return
        _BG_INFLIGHT.add(key16)
        if _BG_EXEC is None:
            from concurrent.futures import ThreadPoolExecutor
            _BG_EXEC = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pastatai_bg")
    _BG_EXEC.submit(fn, *args)


_STATIC_CHUNKS_CACHE = {"path": None, "mtime": None, "boxes": []}
# The static chunk manifest lives where vilnius_batch_pipeline.py writes it (DEFAULT_OUT) and where vilniuslod2.lua
# reads it (/levels/beamng_earth/art/shapes/vilnius_lod2): under levels/beamng_earth/, not the mod's top-level art/.
def _manifest_default():
    import vilnius_paths as vp
    return os.path.join(vp.LOD2_OUT, "chunks_manifest.json")


def _static_manifest_path():
    env = os.environ.get("BNE_VILNIUS_CHUNKS_MANIFEST", "").strip()
    candidates = [env] if env else []
    candidates += [
        _manifest_default(),
        os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "mod", "beamng_earth", "levels",
                     "beamng_earth", "art", "shapes", "vilnius_lod2", "chunks_manifest.json"),
    ]
    for mp in candidates:
        if mp and os.path.isfile(mp):
            return mp
    return None


def _get_static_chunk_boxes():
    """Return [(x0, y0, x1, y1), ...] in vilnius_classifier local meters for active static chunks.
    Re-read when the manifest changes (activating zones or switching mode needs no server restart)."""
    mp = _static_manifest_path()
    if mp is None:
        return []
    try:
        mt = os.stat(mp).st_mtime_ns
    except OSError:
        return []
    c = _STATIC_CHUNKS_CACHE
    if c["path"] == mp and c["mtime"] == mt:
        return c["boxes"]
    boxes = []
    try:
        with open(mp, encoding="utf-8") as f:
            data = json.load(f)
        if not data.get("stream_mode", False):
            default_sz = float(data.get("chunk_size_m", 250))
            for ch in data.get("chunks", []):
                ox, oy = ch.get("origin_m", [0, 0])
                sz = float(ch.get("chunk_size_m", default_sz))
                boxes.append((float(ox), float(oy), float(ox) + sz, float(oy) + sz))
    except Exception as ex:
        log.warning("pastataibld: cannot read static chunk manifest %s: %s", mp, ex)
    c["path"], c["mtime"], c["boxes"] = mp, mt, boxes
    return boxes


def is_static_tile(frame, tx, ty):
    """Return True if BNE_VILNIUS_LOD2_STATIC=1 and tile (tx, ty) overlaps an active static chunk."""
    if os.environ.get("BNE_VILNIUS_LOD2_STATIC", "0").strip() != "1":
        return False
    import roads
    import vilnius_classifier as vc
    x0, y0, x1, y1 = roads.tile_bbox(tx, ty)
    la_corners, lo_corners, _ = frame.enu_to_geodetic(
        np.array([x0, x1, x0, x1]), np.array([y0, y0, y1, y1]), np.zeros(4)
    )
    lx0, ly0 = vc.latlon_to_local_m(float(la_corners.min()), float(lo_corners.min()))
    lx1, ly1 = vc.latlon_to_local_m(float(la_corners.max()), float(lo_corners.max()))
    t_minx, t_maxx = min(lx0, lx1), max(lx0, lx1)
    t_miny, t_maxy = min(ly0, ly1), max(ly0, ly1)
    for sx0, sy0, sx1, sy1 in _get_static_chunk_boxes():
        if t_maxx > sx0 and t_minx < sx1 and t_maxy > sy0 and t_miny < sy1:
            return True
    return False


# The OSM buildings and 3dmr.eu models the static chunks replace are left out (buildings.road_tile calls these): the
# Old Town box always, and every active chunk's square. Was in buildings.py; kept here so upstream files stay small.
STATIC_BBOX = (54.670, 25.258, 54.702, 25.298)     # (s, w, n, e)


def static_on():
    return os.environ.get("BNE_VILNIUS_LOD2_STATIC", "").strip() == "1"


def in_static_area(lat, lon):
    """Bool array: (lat, lon) arrays inside the Old Town box or an active static chunk."""
    import vilnius_classifier as vc
    lat = np.asarray(lat, dtype=np.float64)
    lon = np.asarray(lon, dtype=np.float64)
    s, w, n, e = STATIC_BBOX
    mask = (lat >= s) & (lat <= n) & (lon >= w) & (lon <= e)
    boxes = _get_static_chunk_boxes()
    if boxes:
        b = np.asarray(boxes, dtype=np.float64)
        r_earth = 6378137.0
        lx = np.radians(lon - vc.ORIGIN_LON) * r_earth * math.cos(math.radians(vc.ORIGIN_LAT))
        ly = np.radians(lat - vc.ORIGIN_LAT) * r_earth
        mask = mask | ((lx[:, None] >= b[None, :, 0]) & (lx[:, None] <= b[None, :, 2])
                       & (ly[:, None] >= b[None, :, 1]) & (ly[:, None] <= b[None, :, 3])).any(axis=1)
    return mask


# What the static chunks really hold (2026-12-23): the 3d.vilnius.lt data lacks about half of the city's buildings, so
# leaving out every OSM building inside a chunk's square left empty plots with invisible walls. The footprints come from
# scripts/vilnius_chunk_footprints.py (run it again after a bake that adds or removes buildings).
_FOOTPRINT_REL = ("data", "lithuania", "city", "vilnius_chunk_footprints.npz")
_FOOTPRINT_SQUARE_M = 500       # the file's grids: "i_j", 1 m cells
STATIC_COVER_FRAC = 0.25        # an OSM footprint this much under the chunks' roofs is the same building (left out)
_FOOTPRINTS = {"path": None, "mtime": None, "z": None, "grids": {}}


def _footprint_path():
    root = os.environ.get("BNE_VILNIUS_ROOT") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
    return os.environ.get("BNE_VILNIUS_FOOTPRINTS") or os.path.join(root, *_FOOTPRINT_REL)


def _footprints():
    """{"i_j": packed bits} of the static models' footprints, or None without the file."""
    c, p = _FOOTPRINTS, _footprint_path()
    try:
        mt = os.stat(p).st_mtime_ns
    except OSError:
        return None
    if c["path"] != p or c["mtime"] != mt:
        try:
            with np.load(p) as z:
                got = {k: z[k] for k in z.files}
        except Exception as ex:
            log.warning("pastataibld: cannot read %s: %s", p, ex)
            got = None
        c["path"], c["mtime"], c["z"] = p, mt, got
    return c["z"]


def footprint_key():
    """A short hash of the footprint file's content: '' without it or without static chunks (revisit.code_key)."""
    if not static_on():
        return ""
    try:
        with open(_footprint_path(), "rb") as f:
            return hashlib.sha1(f.read()).hexdigest()[:12]
    except OSError:
        return ""


def static_cover(ring):
    """The part (0..1) of a footprint (n, 2) in vilnius_classifier local metres that the static models' roofs cover, or
    None when that is not known (no footprint file)."""
    z = _footprints()
    if z is None or len(ring) < 3:
        return None
    ring = np.asarray(ring, dtype=np.float64)[:, :2]
    if vilniusmeasured.drawn_here(ring):        # (its fragment is out of the model: a neighbour's roof reaches over it)
        return 0.0
    x0, y0 = np.floor(ring.min(axis=0)).astype(int)
    x1, y1 = np.ceil(ring.max(axis=0)).astype(int) + 1
    sub = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    cv2.fillPoly(sub, [np.round(ring - (x0, y0) - 0.5).astype(np.int32)], 1)
    n, under, s = int(sub.sum()), 0, _FOOTPRINT_SQUARE_M
    for i in range(x0 // s, (x1 - 1) // s + 1):
        for j in range(y0 // s, (y1 - 1) // s + 1):
            bits = z.get("%d_%d" % (i, j))
            if bits is None:
                continue
            g = np.unpackbits(bits)[:s * s].reshape(s, s)
            ax, bx, ay, by = max(x0, i * s), min(x1, i * s + s), max(y0, j * s), min(y1, j * s + s)
            under += int((g[ay - j * s:by - j * s, ax - i * s:bx - i * s] & sub[ay - y0:by - y0, ax - x0:bx - x0]).sum())
    return under / n if n else 1.0


GUESS_MIN_M2 = 40.0             # a machine-detected outline smaller than this among the static models: a van, a shadow, a tree


def _is_guess(spec):
    """A machine-detected footprint (Microsoft's, Google's) that is no building we can trust: small, or without a height.
    (2026-12-23: 1,008 of the 1,107 in the centre were drawn, 691 of them under GUESS_MIN_M2: grey boxes in yards.)"""
    if not getattr(spec, "ml", False):
        return False
    ring = np.asarray(spec.ring, dtype=np.float64)[:, :2]
    x, y = ring[:, 0] - ring[0, 0], ring[:, 1] - ring[0, 1]
    a = 0.5 * abs(float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)))
    return bool(getattr(spec, "guess", False)) or a < GUESS_MIN_M2


def _static_items(frame, items, x0, y0):
    """Per item: is its centre in the static area?"""
    centers = np.array([it[0].ring.mean(axis=0)[:2] + (x0, y0) for it in items], dtype=np.float64)
    la_c, lo_c, _ = frame.enu_to_geodetic(centers[:, 0], centers[:, 1], np.zeros(len(centers)))
    return in_static_area(la_c, lo_c)


def drop_guesses(frame, items, x0, y0):
    """items without the static area's untrustworthy machine-detected footprints (_is_guess), for the drawn buildings
    and the colliders alike."""
    if not items or not static_on():
        return items
    weak = np.array([_is_guess(it[0]) for it in items])
    if not weak.any():
        return items
    weak &= _static_items(frame, items, x0, y0)
    return [it for it, k in zip(items, weak) if not k]


def exclude_static(frame, items, x0, y0):
    """road_tile_items' items without those the static chunks replace (all of them when static chunks are off): in the
    static area, the ones a static model stands on (static_cover), or every one when the footprints are not known. A
    building part goes with its building (Spec.whole): a tower or an overhang mapped as a part outside the model's
    outline was drawn on its own beside the Town Hall's model."""
    items = drop_guesses(frame, items, x0, y0)
    if not items or not static_on():
        return items
    keep = ~_static_items(frame, items, x0, y0)
    if _footprints() is not None:
        import vilnius_classifier as vc
        done = {}
        for i in np.flatnonzero(~keep):
            spec = items[i][0]
            whole = getattr(spec, "whole", None)
            ring = np.asarray(spec.ring if whole is None else whole, dtype=np.float64)[:, :2] + (x0, y0)
            k = ring.tobytes()
            if k not in done:
                la, lo, _ = frame.enu_to_geodetic(ring[:, 0], ring[:, 1], np.zeros(len(ring)))
                lx = np.radians(np.asarray(lo) - vc.ORIGIN_LON) * 6378137.0 * math.cos(math.radians(vc.ORIGIN_LAT))
                ly = np.radians(np.asarray(la) - vc.ORIGIN_LAT) * 6378137.0
                cover = static_cover(np.column_stack((lx, ly)))
                done[k] = cover is not None and cover < STATIC_COVER_FRAC
            keep[i] = done[k]
    return [it for it, k in zip(items, keep) if k]


def exclude_custom(frame, custom):
    """3dmr.eu custom models without those inside the static area (static chunks or live streaming on)."""
    if not custom or (not static_on() and not enabled()):
        return custom
    out = []
    for c in custom:
        if c.get("latlon"):
            la, lo = float(c["latlon"][0]), float(c["latlon"][1])
        else:
            la_a, lo_a, _ = frame.enu_to_geodetic(np.array([float(c["xy"][0])]), np.array([float(c["xy"][1])]),
                                                  np.zeros(1))
            la, lo = float(la_a[0]), float(lo_a[0])
        if not bool(in_static_area(np.array([la]), np.array([lo]))[0]):
            out.append(c)
    return out


# OSM buildings beside the Pastatai_3D ones (buildings.road_tile): a tile with Pastatai_3D buildings used to hide all its
# OSM buildings while their colliders stayed, so a building the dataset lacks (newer than it, or left out) was an
# invisible wall. Now only the OSM footprints a Pastatai_3D building covers are hidden.
COVER_RES_M = 0.5       # footprint raster cell
COVER_MARGIN_M = 40.0   # Pastatai_3D buildings centred this far past the tile still cover its OSM footprints
COVER_FRAC = 0.35       # an OSM footprint this much under Pastatai_3D roofs is the same building (hidden)
_COVER_CACHE = {}
_COVER_CACHE_MAX = 48


def _cover_mask(state, frame, tx, ty):
    """(mask uint8 [h, w], gx0, gy0): the tile's Pastatai_3D buildings' footprint (their triangles seen from above) on
    a COVER_RES_M grid in the tile's local frame, origin (gx0, gy0) tile-local m. None if no building is near."""
    import roads
    import vilnius_classifier as vc
    import geodesy

    x0, y0, x1, y1 = roads.tile_bbox(tx, ty)[:4]
    mg = COVER_MARGIN_M
    gx0, gy0, gx1, gy1 = -mg, -mg, (x1 - x0) + mg, (y1 - y0) + mg
    la_c, lo_c, _ = frame.enu_to_geodetic(
        np.array([x0 - mg, x1 + mg, x0 - mg, x1 + mg]), np.array([y0 - mg, y0 - mg, y1 + mg, y1 + mg]), np.zeros(4)
    )
    s, n = float(la_c.min()), float(la_c.max())
    w, e = float(lo_c.min()), float(lo_c.max())
    near = np.where((state["lats"] >= s) & (state["lats"] <= n) & (state["lons"] >= w) & (state["lons"] <= e))[0]
    if len(near) == 0:
        return None
    by_obj = {}
    for idx in near:
        bid, _, _, _, fp = state["blds"][int(idx)]
        by_obj.setdefault(fp, set()).add(bid)
    W = int(math.ceil((gx1 - gx0) / COVER_RES_M))
    H = int(math.ceil((gy1 - gy0) / COVER_RES_M))
    mask = np.zeros((H, W), dtype=np.uint8)
    polys = []
    for fp, want in by_obj.items():
        for _bid, (verts, tris) in _parse_obj_subset(fp, want).items():
            la_v, lo_v = vc.local_m_to_latlon(verts[:, 0], verts[:, 1])
            ev, nv, _ = frame.geodetic_to_enu(la_v, lo_v, np.zeros(len(verts)))
            px = (np.asarray(ev) - x0 - gx0) / COVER_RES_M
            py = (np.asarray(nv) - y0 - gy0) / COVER_RES_M
            pts = np.column_stack((px, py))[tris]               # (ntri, 3, 2)
            polys.append(np.round(pts).astype(np.int32))
    if not polys:
        return None
    # (each triangle on its own: one fillPoly over all of them fills by the even-odd rule, so a roof over its floor,
    # and walls over both, cancelled out and only slivers were left - 2026-12-09, Konstitucijos pr.: ~30% of the
    # Pastatai_3D footprints in the mask, so OSM copies of buildings the static chunks hold were drawn again)
    for tri in np.concatenate(polys):
        cv2.fillConvexPoly(mask, tri, 1)
    return mask, gx0, gy0


def uncovered_items(frame, tx, ty, items):
    """The OSM building items ([(Spec, gmin, gmax)], rings tile-local) of road tile (tx, ty) that no Pastatai_3D
    building covers (COVER_FRAC of their footprint), to be drawn beside build_tile()'s meshes."""
    if not items:
        return []
    state = _get_state()
    if not state:
        return list(items)
    ck = (repr(tx), repr(ty), round(float(getattr(frame, "lat0", 0.0)), 7), round(float(getattr(frame, "lon0", 0.0)), 7))
    got = _COVER_CACHE.get(ck)
    if got is None:
        try:
            got = _cover_mask(state, frame, tx, ty) or False
        except Exception as ex:
            log.debug("pastataibld cover mask %s: %s", ck, ex)
            got = False
        if len(_COVER_CACHE) >= _COVER_CACHE_MAX:
            _COVER_CACHE.pop(next(iter(_COVER_CACHE)))
        _COVER_CACHE[ck] = got
    if got is False:
        return list(items)
    mask, gx0, gy0 = got
    H, W = mask.shape
    keep = []
    for it in items:
        ring = np.asarray(it[0].ring, dtype=np.float64)[:, :2]
        if len(ring) < 3:
            continue
        pr = (ring - (gx0, gy0)) / COVER_RES_M
        bx0, by0 = np.floor(pr.min(axis=0)).astype(int)
        bx1, by1 = np.ceil(pr.max(axis=0)).astype(int) + 1
        cx0, cy0, cx1, cy1 = max(bx0, 0), max(by0, 0), min(bx1, W), min(by1, H)
        if cx0 >= cx1 or cy0 >= cy1:
            keep.append(it)
            continue
        sub = np.zeros((by1 - by0, bx1 - bx0), dtype=np.uint8)
        cv2.fillPoly(sub, [np.round(pr - (bx0, by0)).astype(np.int32)], 1)
        tot = int(sub.sum())
        if tot == 0:
            keep.append(it)
            continue
        under = int((sub[cy0 - by0 : cy1 - by0, cx0 - bx0 : cx1 - bx0] & mask[cy0:cy1, cx0:cx1]).sum())
        if under < COVER_FRAC * tot:
            keep.append(it)
    return keep


def _passage_boxes(s, w, n, e):
    """The road passages (scripts/vilnius_passages.py: tunnel mouths and covered roads under a building) near the tile
    (s, w, n, e in degrees) as boxes in vilnius_classifier's local metres; [] without a passages file."""
    try:
        import vilnius_passages as vp
        import vilnius_classifier as vc
    except Exception:
        return []
    lx0, ly0 = vc.latlon_to_local_m(s, w)
    lx1, ly1 = vc.latlon_to_local_m(n, e)
    try:
        return vp.boxes_local(vc.latlon_to_local_m, bbox=(min(lx0, lx1), min(ly0, ly1), max(lx0, lx1), max(ly0, ly1)),
                              margin=80.0)
    except Exception as ex:
        log.debug("pastataibld passages: %s", ex)
        return []


def _cut_passages(verts_loc, tris, boxes):
    """A building's (verts, tris) with the passages under it cut through (vilnius_passages.cut)."""
    import vilnius_passages as vp
    v = np.asarray(verts_loc, np.float64)
    if not len(v):
        return verts_loc, tris
    x0, y0 = v[:, 0].min(), v[:, 1].min()
    x1, y1 = v[:, 0].max(), v[:, 1].max()
    near = [b for b in boxes
            if max(b[0], b[2]) + b[4] + b[6] + b[7] >= x0 and min(b[0], b[2]) - b[4] - b[6] - b[7] <= x1
            and max(b[1], b[3]) + b[4] + b[6] + b[7] >= y0 and min(b[1], b[3]) - b[4] - b[6] - b[7] <= y1]
    if not near:
        return verts_loc, tris
    try:
        v2, t2, n_cut = vp.cut(v, np.asarray(tris, np.int64), near, float(v[:, 2].min()))
    except Exception as ex:
        log.warning("pastataibld passage cut: %s: %s", type(ex).__name__, ex)
        return verts_loc, tris
    if not n_cut:
        return verts_loc, tris
    return v2, np.asarray(t2, np.int32 if np.asarray(tris).dtype == np.int32 else np.int64)


def _tile_key(state, tx, ty, s, w, n, e):
    """(in_tile building indices, tile tag, passage boxes, key16) of a tile's streamed buildings (s, w, n, e: its
    bounds in degrees), or None when no Pastatai_3D building is centred in it. key16 names its cache files
    (facades_stream/<key16>.npz ...)."""
    in_tile = np.where(
        (state["lats"] >= s) & (state["lats"] <= n) & (state["lons"] >= w) & (state["lons"] <= e)
    )[0]
    if len(in_tile) == 0:
        return None
    tile_tag = re.sub(r"[^A-Za-z0-9_]", "_", f"{tx}" if ty is None else f"{tx}_{ty}")
    h = hashlib.sha256()
    passages = _passage_boxes(s, w, n, e)
    h.update(f"stream_v{CACHE_VERSION}:{tile_tag}:{len(in_tile)}:{state['dz']:.4f}:{_density():.2f}".encode())
    if passages:        # (the tile's buildings cut differently once the passages file changes)
        h.update(repr(passages).encode())
    for idx in in_tile[:64]:
        h.update(state["blds"][int(idx)][0].encode())
    return in_tile, tile_tag, passages, h.hexdigest()[:16]


def tile_cache_state(frame, tx, ty, cache_dir=None):
    """(key16, done) for a tile's streamed buildings: done when its Tier-2 bake is in facades_stream already; (None,
    True) when the tile has no Pastatai_3D building. For pre-warming (scripts/prewarm_vilnius_stream.py --city)."""
    state = _get_state()
    if not state:
        return None, True
    import roads
    x0, y0, x1, y1 = roads.tile_bbox(tx, ty)
    la, lo, _ = frame.enu_to_geodetic(np.array([x0, x1, x0, x1]), np.array([y0, y0, y1, y1]), np.zeros(4))
    got = _tile_key(state, tx, ty, float(la.min()), float(lo.min()), float(la.max()), float(lo.max()))
    if got is None:
        return None, True
    key16 = got[3]
    root = os.environ.get("BNGE_CACHE_DIR") or cache_dir
    return key16, bool(root) and os.path.isfile(os.path.join(root, "facades_stream", f"{key16}.npz"))


def build_tile(frame, tx, ty, ground, lines, out_dir, vfs_dir, cache_dir=None, sync_bake=None):
    """Build real-time 2-tier Pastatai_3D LoD2/LoD3 meshes for road tile (tx, ty).
    On cold tiles (sync_bake=False), returns instant Tier-1 PBR geometry (<50 ms) so earthd never stalls,
    while baking Tier-2 photomesh textures in a background thread pool into cache/facades_stream.
    """
    state = _get_state()
    if not state:
        return None, None
    if sync_bake is None:
        sync_bake = os.environ.get("BNE_VILNIUS_STREAM_SYNC", "0").strip() == "1"

    import roads
    import vilnius_classifier as vc

    x0, y0, x1, y1 = roads.tile_bbox(tx, ty)
    la_corners, lo_corners, _ = frame.enu_to_geodetic(
        np.array([x0, x1, x0, x1]), np.array([y0, y0, y1, y1]), np.zeros(4)
    )
    s, n = float(la_corners.min()), float(la_corners.max())
    w, e = float(lo_corners.min()), float(lo_corners.max())

    if os.environ.get("BNE_VILNIUS_LOD2_STATIC", "0").strip() == "1":
        lx0, ly0 = vc.latlon_to_local_m(s, w)
        lx1, ly1 = vc.latlon_to_local_m(n, e)
        t_minx, t_maxx = min(lx0, lx1), max(lx0, lx1)
        t_miny, t_maxy = min(ly0, ly1), max(ly0, ly1)
        for sx0, sy0, sx1, sy1 in _get_static_chunk_boxes():
            if t_maxx > sx0 and t_minx < sx1 and t_maxy > sy0 and t_miny < sy1:
                return None, None

    got = _tile_key(state, tx, ty, s, w, n, e)
    if got is None:
        return None, None
    in_tile, tile_tag, passages, key16 = got
    key8 = key16[:8]

    mat_name = f"bne_vstr_{tile_tag}_{key8}"
    dds_name = f"bldvstr_{tile_tag}_{key8}.color.dds"
    persist_root = os.environ.get("BNGE_CACHE_DIR") or cache_dir
    stream_cache = os.path.join(persist_root, "facades_stream") if persist_root else None
    c_dds = os.path.join(stream_cache, f"{key16}.color.dds") if stream_cache else None
    c_npz = os.path.join(stream_cache, f"{key16}.npz") if stream_cache else None

    if c_npz and os.path.isfile(c_npz):
        try:
            z = np.load(c_npz, allow_pickle=False)
            bld_faces = None
            n_atlas = int(z["n_atlas"]) if "n_atlas" in z else 0
            if n_atlas:
                pbr_flags = list(z["atlas_pbr"]) if "atlas_pbr" in z else [0] * n_atlas
                kinds = [["color", "normal", "spec"] if int(f) else ["color"] for f in pbr_flags]
                bld_faces = _publish_atlases(stream_cache, key16, kinds, out_dir, vfs_dir, dds_name, mat_name)
            n_parts = int(z["n_parts"])
            meshes = []
            for p_i in range(n_parts):
                mats_p = tuple(str(x) for x in z[f"mats_{p_i}"])
                C_p = z[f"C_{p_i}"] if f"C_{p_i}" in z else None
                meshes.append((z[f"P_{p_i}"], z[f"UV_{p_i}"], z[f"T_{p_i}"], z[f"M_{p_i}"], mats_p, C_p))
            return meshes, bld_faces
        except Exception as ex:
            log.debug("pastataibld cache read %s: %s", key16, ex)

    # Group requested buildings by source node_*.obj
    by_obj = {}
    bld_info_map = {}
    for idx in in_tile:
        bid, bla, blo, info, fp = state["blds"][int(idx)]
        by_obj.setdefault(fp, set()).add(bid)
        bld_info_map[bid] = (bla, blo, info)

    road_pts = None
    if lines:
        rlist = [np.asarray(ln, dtype=np.float64)[:, :2] for ln in lines if len(ln)]
        if rlist:
            road_pts = np.vstack(rlist)

    # Build seated tile-local geometry (fast: <50 ms): the meshes' local metres (vilnius_classifier's equirectangular
    # grid, not an ENU frame) back to degrees, then into the tile's own frame
    bld_raw = []
    for fp, want_bids in by_obj.items():
        parsed = _parse_obj_subset(fp, want_bids)
        for bid, (verts_loc, tris) in parsed.items():
            bla, blo, info = bld_info_map[bid]
            if passages:        # a road tunnel's mouth / a covered road under it: an arch cut through (vilnius_passages)
                verts_loc, tris = _cut_passages(verts_loc, tris, passages)
            la_v, lo_v = vc.local_m_to_latlon(verts_loc[:, 0], verts_loc[:, 1])
            gz_pts = np.asarray(ground(np.array([bla, la_v.min(), la_v.max()]), np.array([blo, lo_v.min(), lo_v.max()])), dtype=np.float64)
            gz = float(gz_pts.min())
            z_min = float(verts_loc[:, 2].min())
            # 2026-12-10: the lowest ground under the base corners too (3 samples missed the downhill side)
            base_m = verts_loc[:, 2] <= z_min + 0.35
            if base_m.any():
                gb = np.asarray(ground(np.asarray(la_v[base_m]), np.asarray(lo_v[base_m])), dtype=np.float64)
                gb = gb[np.isfinite(gb)]
                if gb.size:
                    gz_low = max(float(gb.min()), gz - 12.0)
                else:
                    gz_low = gz
            else:
                gz_low = gz
            # Bake at true unshifted Pastatai_3D elevation so textures match Vilnius_mesh_2022 on slopes
            eb, nb, ub = frame.geodetic_to_enu(la_v, lo_v, verts_loc[:, 2])
            P_bake = np.column_stack((eb - x0, nb - y0, ub))
            # Seat rendered mesh cleanly onto terrain with -1.5m skirt (clamp small shifts so hills stay aligned)
            dz_seat = gz - z_min
            z_seated = verts_loc[:, 2] + dz_seat
            z_seated = np.where(z_seated <= gz + 0.35, np.minimum(z_seated - 1.5, gz_low - 0.3), z_seated)
            e_v, n_v, u_v = frame.geodetic_to_enu(la_v, lo_v, z_seated)
            P_out = np.column_stack((e_v - x0, n_v - y0, u_v))

            near_road = True
            if road_pts is not None and len(road_pts):
                bc = P_out[:, :2].mean(axis=0) + (x0, y0)
                near_road = float(np.min(np.hypot(road_pts[:, 0] - bc[0], road_pts[:, 1] - bc[1]))) <= 65.0

            cls = vc.classify_building(
                bid, bla, blo, float(info.get("height_m", 10.0)),
                year=info.get("statybos_metai"), building_type=info.get("building_type", ""),
            )
            bld_raw.append((P_out, P_bake, tris, cls, near_road))

    if sync_bake:
        with _BG_LOCK:
            _BG_INFLIGHT.add(key16)
        return _bake_tier2_for_tile(
            state, frame, x0, y0, la_corners, lo_corners, bld_raw, road_pts,
            mat_name, tile_tag, key8, key16, stream_cache, c_dds, c_npz,
            out_dir=out_dir, dds_name=dds_name, vfs_dir=vfs_dir,
        )

    # Non-blocking live path: return instant Tier-1 PBR geometry and queue Tier-2 photomesh bake in background
    if stream_cache and state["i3s_count"] > 0:
        _submit_bg_bake(
            key16, _bake_tier2_for_tile,
            state, frame, x0, y0, la_corners, lo_corners, bld_raw, road_pts,
            mat_name, tile_tag, key8, key16, stream_cache, c_dds, c_npz,
        )
        try:
            import revisit
            revisit.fault("pastataibld_tier1")
        except Exception:
            pass

    tier1_geoms = [(P_out, tris, cls, ()) for P_out, _, tris, cls, _ in bld_raw]
    meshes = _assemble_and_save(tier1_geoms, {}, [], mat_name, x0, y0)
    return meshes, None


# ---------------------------------------------------------------------------------------------------------------------
# Generated look for plain Pastatai_3D buildings (the user, 2026-12-10: simple blocky buildings look better drawn by
# the generator than with the blurry photo bake; keep the building's own colour from the photo). The chunk bake with
# BNE_VILNIUS_LOOK_RULES=1 (scripts/vilnius_look_rules.py's rules) leaves such buildings out of its chunk and writes
# them to look_gen/<chunk>.json beside the chunk manifest: footprint (lat, lon), wall/eave heights, roof form, the
# photo's median wall and roof colour. The static tiles draw them with buildings.plan() (windows, doors, roof).
_GEN_CACHE = {"sig": None, "recs": [], "lat": None, "lon": None}


def _gen_dir():
    mp = _static_manifest_path()
    return os.path.join(os.path.dirname(mp), "look_gen") if mp else None


def _gen_files():
    d = _gen_dir()
    if not d or not os.path.isdir(d):
        return []
    return sorted(os.path.join(d, f) for f in os.listdir(d) if f.endswith(".json"))


def gen_key():
    """A short hash of the look_gen files (names, sizes, mtimes): '' when there are none (revisit.code_key)."""
    fs = _gen_files()
    if not fs:
        return ""
    h = hashlib.sha1()
    for f in fs:
        try:
            st = os.stat(f)
            h.update(f"{os.path.basename(f)}:{st.st_size}:{int(st.st_mtime)}".encode())
        except OSError:
            pass
    return h.hexdigest()[:12]


def _gen_records():
    if not static_on():
        return []
    sig = gen_key()
    c = _GEN_CACHE
    if sig == c["sig"]:
        return c["recs"]
    recs = []
    for f in _gen_files():
        try:
            with open(f, encoding="utf-8") as fh:
                recs.extend(json.load(fh).get("buildings", []))
        except Exception as ex:
            log.warning("pastataibld: cannot read %s: %s", f, ex)
    c.update(sig=sig, recs=recs, lat=np.array([r["lat"] for r in recs], np.float64),
             lon=np.array([r["lon"] for r in recs], np.float64))
    return recs


def gen_attrs(rec):
    """The buildings.plan() attributes of one look_gen record."""
    walls = max(2.5, float(rec["eave_z"]) - float(rec["ground_z"]))
    top = max(walls, float(rec["top_z"]) - float(rec["ground_z"]))
    floors = max(1, int(round(walls / 2.8)))
    a = {"class": "apartments" if floors >= 3 else "house", "num_floors": floors, "building_id": rec["bid"],
         "facade_color": rec.get("wall_hex"), "roof_color": rec.get("roof_hex")}
    if rec.get("pitched") and top - walls > 0.8:
        a.update(height=top, roof_shape=rec.get("roof_shape", "gabled"), roof_height=top - walls)
    else:
        a.update(height=top, roof_shape="flat")
    return {k: v for k, v in a.items() if v is not None}


def gen_style(rec):
    """The trim style (vilniustrim) of a look_gen record: "oldtown" in the Old Town district, "panel" for a plain
    flat-roofed block of 3+ floors elsewhere, None (the generator's own window sheet) for the rest."""
    import vilnius_classifier as vc
    walls = float(rec["eave_z"]) - float(rec["ground_z"])
    if vc.classify_district(float(rec["lat"]), float(rec["lon"])) == "senamiestis" and walls >= 5.0:
        return "oldtown"
    if not rec.get("pitched") and walls >= 8.0:
        return "panel"
    return None


def _gen_style(spec, rec, buildings):
    """Plain walls in the photo's colour with laid-over windows, and the trim style on top (vilniustrim)."""
    style = gen_style(rec)
    if style is None or spec.wall is True:
        return
    fc = buildings.parse_color(rec.get("wall_hex"))
    if fc is None:
        return
    spec.facade = buildings.custom_look(buildings.STUCCO, fc)
    spec.wall, spec.plain, spec.shop, spec.vstyle = True, False, False, style


def gen_items(frame, tx, ty, ground):
    """[(Spec, gmin, gmax)] of the look_gen buildings whose centre is in road tile (tx, ty), rings tile-local."""
    recs = _gen_records()
    if not recs:
        return []
    import roads
    import buildings
    x0, y0, x1, y1 = roads.tile_bbox(tx, ty)[:4]
    la_c, lo_c, _ = frame.enu_to_geodetic(np.array([x0, x1, x0, x1]), np.array([y0, y0, y1, y1]), np.zeros(4))
    c = _GEN_CACHE
    near = np.where((c["lat"] >= la_c.min()) & (c["lat"] <= la_c.max()) & (c["lon"] >= lo_c.min())
                    & (c["lon"] <= lo_c.max()))[0]
    out = []
    for i in near:
        r = recs[int(i)]
        ring_ll = np.asarray(r["ring"], np.float64)
        if len(ring_ll) < 3:
            continue
        e, n, _ = frame.geodetic_to_enu(ring_ll[:, 0], ring_ll[:, 1], np.zeros(len(ring_ll)))
        cx, cy = float(np.mean(e)), float(np.mean(n))
        if not (x0 <= cx < x1 and y0 <= cy < y1):
            continue
        ring = np.column_stack((np.asarray(e) - x0, np.asarray(n) - y0))
        if buildings._area2(ring) < 0:
            ring = ring[::-1].copy()
        try:
            gz = np.asarray(ground(ring_ll[:, 0], ring_ll[:, 1]), np.float64)
            if not np.isfinite(gz).all():
                continue
            # (heights above the ellipsoid -> the frame's up, as tile_buildings: the Earth's curvature)
            g = np.asarray(frame.geodetic_to_enu(ring_ll[:, 0], ring_ll[:, 1], gz)[2], np.float64)
            if buildings._area2(np.column_stack((np.asarray(e) - x0, np.asarray(n) - y0))) < 0:
                g = g[::-1].copy()
            spec = buildings.plan(ring, gen_attrs(r), 0, float(r["lat"]), float(r["lon"]))
            spec.gring = g
            _gen_style(spec, r, buildings)
            out.append((spec, float(g.min()), float(g.max())))
        except Exception as ex:
            log.debug("pastataibld gen %s: %s", r.get("bid"), ex)
    return out
