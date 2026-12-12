#!/usr/bin/env python3
"""Standalone, resumable, 16GB-RAM-safe CLI orchestrator for the Vilnius LoD2 +
2022 m. photomesh texture-transfer pipeline.

Strict guardrails:
  - data/lithuania/raw, terrarium, and terrarium_parts are strictly READ-ONLY.
  - Each chunk runs in a fresh, isolated Blender subprocess so OS reclaims all RAM.
"""
import argparse
import collections
import concurrent.futures
import ctypes
import ctypes.wintypes
import json
import logging
import math
import os
import signal
import subprocess
import sys
import threading
import time
import urllib.request

from pyproj import Transformer

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import ingest_vilnius_pastatai as ivp
import vilnius_classifier as vc

import vilnius_paths as vp  # noqa: E402

ROOT_DIR = vp.ROOT
DATA_LT = os.path.join(ROOT_DIR, "data", "lithuania")
TERRARIUM_DIRS = (
    os.path.join(DATA_LT, "terrarium"),
    os.path.join(DATA_LT, "terrarium_parts"),
)
PASTATAI_DIR = os.path.join(DATA_LT, "pastatai_3d")
I3S_DIR = os.path.join(DATA_LT, "i3s_vilnius")
BUILD_STATE_PATH = os.path.join(DATA_LT, "build_state.json")
LOG_PATH = os.path.join(ROOT_DIR, "logs", "vilnius_bake.log")
BLENDER_EXE = vp.blender_exe()
BAKE_SCRIPT = os.path.join(SCRIPT_DIR, "bake_vilnius_lod2_textures.py")
DEFAULT_OUT = vp.LOD2_OUT
I3S_BASE_URL = "https://opencity.idvilnius.lt/server/rest/services/3D/Vilnius_mesh_2022/SceneServer/layers/0"

# Old Town 250m BC7 zone bounds (WGS84 lat/lon)
OLD_TOWN_BBOX = (54.6745, 25.2740, 54.6885, 25.2990)

_STOP_REQUESTED = threading.Event()
import vilnius_progress as _vprog  # noqa: E402
BOARD = _vprog.NULL   # the live progress board while a batch runs (vilnius_progress.Board)
_FETCH_LOCK = threading.Lock()
_STATE_LOCK = threading.Lock()


class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.wintypes.DWORD),
        ("PageFaultCount", ctypes.wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def get_peak_ram_mb(proc):
    """Return peak working set (MB) of a Windows subprocess before handle closes."""
    try:
        import psutil  # type: ignore
        return round(psutil.Process(proc.pid).memory_info().peak_wset / (1024 * 1024), 1)
    except Exception:
        pass
    try:
        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        psapi = ctypes.WinDLL("psapi")
        if psapi.GetProcessMemoryInfo(int(proc._handle), ctypes.byref(pmc), pmc.cb):
            return round(pmc.PeakWorkingSetSize / (1024 * 1024), 1)
    except Exception:
        pass
    return 0.0


def setup_logging():
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    logger = logging.getLogger("vilnius_batch")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)-5s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(LOG_PATH, encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def tile_to_latlon_bounds(z, tx, ty):
    n = 1 << z
    lon_w = tx / n * 360.0 - 180.0
    lon_e = (tx + 1) / n * 360.0 - 180.0
    lat_n = math.degrees(math.atan(math.sinh(math.pi * (1.0 - 2.0 * ty / n))))
    lat_s = math.degrees(math.atan(math.sinh(math.pi * (1.0 - 2.0 * (ty + 1) / n))))
    return lat_s, lon_w, lat_n, lon_e


def local_m_to_latlon(x_m, y_m):
    r_earth = 6378137.0
    lat = vc.ORIGIN_LAT + math.degrees(y_m / r_earth)
    lon = vc.ORIGIN_LON + math.degrees(x_m / (r_earth * math.cos(math.radians(vc.ORIGIN_LAT))))
    return lat, lon


def classify_chunk_zone(lat, lon):
    s, w, n, e = OLD_TOWN_BBOX
    if s <= lat <= n and w <= lon <= e:
        return "old_town"
    if 54.6915 <= lat <= 54.7030 and 25.2660 <= lon <= 25.2920:
        return "snipiskes"
    if 54.6680 <= lat <= 54.6870 and 25.2520 <= lon <= 25.2740:
        return "naujamiestis"
    if 54.6720 <= lat <= 54.6880 and 25.2990 <= lon <= 25.3250:
        return "uzupis_rasos"
    if 54.6870 <= lat <= 54.7150 and 25.2350 <= lon <= 25.3100:
        return "zverynas_zirmunai"
    # Outer ring road / aplinkkelis quadrants
    if lon < 25.2350:
        return "aplinkkelis_west"
    if lat > 54.7150:
        return "aplinkkelis_north"
    if lon > 25.3100:
        return "aplinkkelis_east"
    return "aplinkkelis_south"


def scan_lidar_coverage():
    """Read-only scan of terrarium & terrarium_parts for highest-zoom LiDAR bounds."""
    tiles_by_z = collections.defaultdict(set)
    total_files = 0
    for root_dir in TERRARIUM_DIRS:
        if not os.path.isdir(root_dir):
            continue
        for cur, _, files in os.walk(root_dir):
            for fn in files:
                if not fn.endswith((".webp", ".png")):
                    continue
                parts = os.path.relpath(os.path.join(cur, fn), root_dir).split(os.sep)
                if len(parts) >= 3 and parts[-3].isdigit() and parts[-2].isdigit():
                    stem = os.path.splitext(parts[-1])[0]
                    if stem.isdigit():
                        tiles_by_z[int(parts[-3])].add((int(parts[-2]), int(stem)))
                        total_files += 1
    if not tiles_by_z:
        return {"total_files": 0, "max_zoom": 0, "tile_boxes_m": [], "lat_bounds": (0, 0), "lon_bounds": (0, 0)}

    max_z = max(tiles_by_z)
    boxes_m = []
    lats, lons = [], []
    for tx, ty in sorted(tiles_by_z[max_z]):
        la_s, lo_w, la_n, lo_e = tile_to_latlon_bounds(max_z, tx, ty)
        lats.extend([la_s, la_n])
        lons.extend([lo_w, lo_e])
        x0, y0 = vc.latlon_to_local_m(la_s, lo_w)
        x1, y1 = vc.latlon_to_local_m(la_n, lo_e)
        boxes_m.append((x0, y0, x1, y1))

    return {
        "total_files": total_files,
        "by_zoom": {z: len(s) for z, s in sorted(tiles_by_z.items())},
        "max_zoom": max_z,
        "tile_boxes_m": boxes_m,
        "lat_bounds": (min(lats), max(lats)),
        "lon_bounds": (min(lons), max(lons)),
    }


def load_cached_node_footprints():
    """Read-only scan of cached Pastatai_3D & Vilnius_mesh_2022 manifests to detect building/photomesh overlap."""
    p3d_boxes = []
    np_dir = os.path.join(PASTATAI_DIR, "nodepages")
    if os.path.isdir(np_dir):
        for fn in sorted(os.listdir(np_dir)):
            fp = os.path.join(np_dir, fn)
            if not fn.endswith(".json") or os.path.getsize(fp) == 0:
                continue
            try:
                with open(fp, encoding="utf-8") as f:
                    d = json.load(f)
                for nd in d.get("nodes", []):
                    if nd.get("children"):
                        continue
                    geom = nd.get("mesh", {}).get("geometry", {})
                    if geom.get("resource") is None or geom.get("vertexCount", 0) == 0:
                        continue
                    c = nd.get("obb", {}).get("center")
                    hs = nd.get("obb", {}).get("halfSize", [0.002, 0.002, 50.0])
                    if not c:
                        continue
                    lo, la = float(c[0]), float(c[1])
                    # obb.halfSize may be meters or degrees depending on I3S export; use generous 150m box
                    cx, cy = vc.latlon_to_local_m(la, lo)
                    p3d_boxes.append((cx - 180.0, cy - 180.0, cx + 180.0, cy + 180.0))
            except Exception:
                pass

    i3s_boxes = []
    man_path = os.path.join(I3S_DIR, "manifest.json")
    if os.path.isfile(man_path):
        from_3857 = Transformer.from_crs("EPSG:3857", "EPSG:4326", always_xy=True)
        with open(man_path, encoding="utf-8") as f:
            man = json.load(f)
        for nd in man.get("nodes", []):
            ab = nd.get("aabb_3857")
            if not ab:
                continue
            lo0, la0 = from_3857.transform(ab[0], ab[1])
            lo1, la1 = from_3857.transform(ab[3], ab[4])
            x0, y0 = vc.latlon_to_local_m(la0, lo0)
            x1, y1 = vc.latlon_to_local_m(la1, lo1)
            i3s_boxes.append((x0, y0, x1, y1))

    return p3d_boxes, i3s_boxes


def _any_intersects(box, boxes):
    x0, y0, x1, y1 = box
    for bx0, by0, bx1, by1 in boxes:
        if bx1 >= x0 and bx0 <= x1 and by1 >= y0 and by0 <= y1:
            return True
    return False


def discover_chunks(lidar, p3d_boxes, i3s_boxes):
    """Build deterministic chunk plan: 250m BC7 in old_town, 500m BC1 in outer city."""
    tile_boxes = lidar["tile_boxes_m"]
    if not tile_boxes:
        return []

    ot_s, ot_w, ot_n, ot_e = OLD_TOWN_BBOX
    ot_x0, ot_y0 = vc.latlon_to_local_m(ot_s, ot_w)
    ot_x1, ot_y1 = vc.latlon_to_local_m(ot_n, ot_e)

    # 1. Outer 500m grid covering all LiDAR tiles
    gx_min = min(int(math.floor(b[0] / 500.0)) for b in tile_boxes)
    gx_max = max(int(math.floor(b[2] / 500.0)) for b in tile_boxes)
    gy_min = min(int(math.floor(b[1] / 500.0)) for b in tile_boxes)
    gy_max = max(int(math.floor(b[3] / 500.0)) for b in tile_boxes)

    chunks = []
    seen_ids = set()

    for cx in range(gx_min, gx_max + 1):
        for cy in range(gy_min, gy_max + 1):
            cbox = (cx * 500.0, cy * 500.0, (cx + 1) * 500.0, (cy + 1) * 500.0)
            if not _any_intersects(cbox, tile_boxes):
                continue
            clat, clon = local_m_to_latlon((cx + 0.5) * 500.0, (cy + 0.5) * 500.0)
            zone = classify_chunk_zone(clat, clon)
            # If this 500m cell overlaps Old Town, subdivide into 4x 250m BC7 chunks
            if zone == "old_town" or _any_intersects(cbox, [(ot_x0, ot_y0, ot_x1, ot_y1)]):
                for sx in (cx * 2, cx * 2 + 1):
                    for sy in (cy * 2, cy * 2 + 1):
                        sbox = (sx * 250.0, sy * 250.0, (sx + 1) * 250.0, (sy + 1) * 250.0)
                        if not _any_intersects(sbox, tile_boxes):
                            continue
                        slat, slon = local_m_to_latlon((sx + 0.5) * 250.0, (sy + 0.5) * 250.0)
                        szone = "old_town" if (ot_s <= slat <= ot_n and ot_w <= slon <= ot_e) else classify_chunk_zone(slat, slon)
                        cid = f"250_{sx}_{sy}"
                        if cid in seen_ids:
                            continue
                        seen_ids.add(cid)
                        atlas_sz = 2048
                        chunks.append({
                            "id": cid,
                            "cx": sx,
                            "cy": sy,
                            "chunk_size": 250.0,
                            "dds_format": "BC1_UNORM_SRGB",
                            "atlas_size": atlas_sz,
                            "zone": szone,
                            "has_p3d": _any_intersects(sbox, p3d_boxes) if p3d_boxes else True,
                            "has_i3s": _any_intersects(sbox, i3s_boxes) if i3s_boxes else False,
                        })
            else:
                cid = f"500_{cx}_{cy}"
                seen_ids.add(cid)
                has_i3s = _any_intersects(cbox, i3s_boxes) if i3s_boxes else False
                atlas_sz = 2048 if has_i3s else 1024
                chunks.append({
                    "id": cid,
                    "cx": cx,
                    "cy": cy,
                    "chunk_size": 500.0,
                    "dds_format": "BC1_UNORM_SRGB",
                    "atlas_size": atlas_sz,
                    "zone": zone,
                    "has_p3d": _any_intersects(cbox, p3d_boxes) if p3d_boxes else True,
                    "has_i3s": has_i3s,
                })

    return chunks


PM_VERSION = 2          # [U] generation: near-building photomesh, 50% miss rule, wide fill, relief normal maps
PM_V2_SINCE = "2026-12-08T16:50"   # (the first v2 run's records carry no pm_v: they are the ones written since)


def _done_this_pass(out_dir, ch, rec):
    """Whether this chunk was baked by the current [U] generation (so [U] --upgrade-all does not start over)."""
    if rec.get("pm_v", 0) >= PM_VERSION or str(rec.get("updated_at", "")) >= PM_V2_SINCE:
        return True
    cx, cy, sz = ch["cx"], ch["cy"], ch["chunk_size"]
    tag = "250_" if abs(sz - 250.0) < 1.0 else ""
    return os.path.isfile(os.path.join(out_dir, "textures", "baked", f"vilnius_baked{tag}_{cx}_{cy}.normal.dds"))


def existing_chunk_dae(out_dir, ch):
    cx, cy, sz = ch["cx"], ch["cy"], ch["chunk_size"]
    if sz <= 250.0:
        for pat in (f"vilnius_chunk250__{cx}_{cy}.dae", f"vilnius_chunk250_{cx}_{cy}.dae"):
            p = os.path.join(out_dir, pat)
            if os.path.isfile(p):
                return p
        return os.path.join(out_dir, f"vilnius_chunk250__{cx}_{cy}.dae")
    p = os.path.join(out_dir, f"vilnius_chunk_{cx}_{cy}.dae")
    return p


def load_build_state():
    if os.path.isfile(BUILD_STATE_PATH):
        with open(BUILD_STATE_PATH, encoding="utf-8") as f:
            return json.load(f)
    return {"version": 1, "chunks": {}}


def save_build_state(state):
    with _STATE_LOCK:
        os.makedirs(os.path.dirname(BUILD_STATE_PATH), exist_ok=True)
        tmp = f"{BUILD_STATE_PATH}.tmp.{os.getpid()}"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2)
        os.replace(tmp, BUILD_STATE_PATH)


def ensure_chunk_inputs(ch, logger):
    """Fetch/cache intersecting Pastatai_3D and Vilnius_mesh_2022 nodes for this chunk."""
    cx, cy, sz = ch["cx"], ch["cy"], ch["chunk_size"]
    lat_s, lon_w = local_m_to_latlon(cx * sz - 15.0, cy * sz - 15.0)
    lat_n, lon_e = local_m_to_latlon((cx + 1) * sz + 15.0, (cy + 1) * sz + 15.0)

    BOARD.stage(ch.get("id"), "waiting for the other chunk's download")
    with _FETCH_LOCK:
        BOARD.stage(ch.get("id"), "reading Pastatai_3D buildings")
        # 1. Pastatai_3D (existing buildings only)
        np_dir = os.path.join(PASTATAI_DIR, "nodepages")
        nodes_dir = os.path.join(PASTATAI_DIR, "nodes")
        meshes_dir = os.path.join(PASTATAI_DIR, "meshes")
        meta_path = os.path.join(PASTATAI_DIR, "metadata.json")
        leaves, _ = ivp.walk_nodepages(np_dir, (lat_s, lon_w, lat_n, lon_e))
        existing_meta = {}
        if os.path.isfile(meta_path):
            with open(meta_path, encoding="utf-8") as f:
                existing_meta = json.load(f)
        updated_meta = False
        for nd in leaves:
            gid = nd["mesh"]["geometry"]["resource"]
            if not os.path.isfile(os.path.join(meshes_dir, f"node_{gid}.obj")):
                m = ivp.decode_and_write_node(nd, nodes_dir, meshes_dir, (lat_s, lon_w, lat_n, lon_e))
                if m:
                    existing_meta.update(m)
                    updated_meta = True
        if updated_meta:
            tmp = f"{meta_path}.tmp.{os.getpid()}"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(existing_meta, f, indent=2)
            os.replace(tmp, meta_path)

        # 2. Vilnius_mesh_2022 L-1 nodes (only where manifest covers this chunk)
        if not ch["has_i3s"]:
            return
        if _ensure_i3s_selected(ch, logger):
            return
        man_path = os.path.join(I3S_DIR, "manifest.json")
        sidx_path = os.path.join(I3S_DIR, "spatial_index.json")
        if os.path.isfile(man_path) and os.path.isfile(sidx_path):
            from_3857 = Transformer.from_crs("EPSG:3857", "EPSG:4326", always_xy=True)
            with open(man_path, encoding="utf-8") as f:
                man = json.load(f)
            with open(sidx_path, encoding="utf-8") as f:
                sidx = json.load(f)
            cached = {nd["node_index"]: nd for nd in sidx["nodes"]}
            x0_c, y0_c = cx * sz - 12.0, cy * sz - 12.0
            x1_c, y1_c = (cx + 1) * sz + 12.0, (cy + 1) * sz + 12.0
            changed = False
            for nd in man.get("nodes", []):
                ab = nd.get("aabb_3857")
                if not ab:
                    continue
                lo0, la0 = from_3857.transform(ab[0], ab[1])
                lo1, la1 = from_3857.transform(ab[3], ab[4])
                nx0, ny0 = vc.latlon_to_local_m(la0, lo0)
                nx1, ny1 = vc.latlon_to_local_m(la1, lo1)
                if nx1 < x0_c or nx0 > x1_c or ny1 < y0_c or ny0 > y1_c:
                    continue
                nid = nd["node_index"]
                g_res, t_res = nd["geom_resource"], nd["tex_resource"]
                gp = os.path.join(I3S_DIR, "geom", f"{g_res}.bin")
                tp = os.path.join(I3S_DIR, "tex", f"{t_res}.jpg")
                if nid in cached and os.path.isfile(gp) and os.path.isfile(tp):
                    continue
                os.makedirs(os.path.dirname(gp), exist_ok=True)
                os.makedirs(os.path.dirname(tp), exist_ok=True)
                gb = _dl_if_missing(f"{I3S_BASE_URL}/nodes/{g_res}/geometries/0", gp)
                tb = _dl_if_missing(f"{I3S_BASE_URL}/nodes/{t_res}/textures/0", tp)
                cached[nid] = {
                    "node_index": nid,
                    "geom_resource": g_res,
                    "tex_resource": t_res,
                    "vertex_count": nd.get("vertex_count", 0),
                    "obb_center": nd.get("obb_center") or nd.get("obb", {}).get("center"),
                    "obb_quaternion": nd.get("obb_quaternion") or nd.get("obb", {}).get("quaternion"),
                    "aabb_3857": ab,
                    "geom_bytes": gb,
                    "tex_bytes": tb,
                }
                changed = True
            if changed:
                sidx["nodes"] = [cached[k] for k in sorted(cached)]
                tmp = f"{sidx_path}.tmp.{os.getpid()}"
                with open(tmp, "w", encoding="utf-8") as f:
                    json.dump(sidx, f, indent=2)
                os.replace(tmp, sidx_path)


# 2026-12-08 (builder [U] speed): only the photomesh nodes that come near a building are fetched and baked
# (vilnius_i3s_select: ~19% of a chunk's nodes), several downloads at once, and the city index read from
# manifest_index.npz instead of the 190 MB manifest.json with a pyproj call per node. BNE_VILNIUS_I3S_ALL=1: as before.
DL_THREADS = max(1, min(8, int(os.environ.get("BNE_VILNIUS_DL_THREADS", "6") or 6)))
MIN_FREE_GB = float(os.environ.get("BNE_VILNIUS_MIN_FREE_GB", "15") or 15)
_SIDX_LOCK = threading.Lock()


def _free_gb(path):
    import shutil
    try:
        return shutil.disk_usage(path).free / 1e9
    except OSError:
        return 1e9


def _ensure_i3s_selected(ch, logger):
    """Fetch the chunk's building-touching photomesh nodes and write the chunk's node list for the bake.
    False when the selection can't be used (no manifest_index.npz, BNE_VILNIUS_I3S_ALL=1): the old path runs."""
    if os.environ.get("BNE_VILNIUS_I3S_ALL", "").strip() == "1":
        return False
    import vilnius_i3s_select as sel
    man = sel.manifest_local(I3S_DIR)
    if man is None:
        return False
    cx, cy, sz = ch["cx"], ch["cy"], ch["chunk_size"]
    bld = sel.building_boxes(PASTATAI_DIR)
    idx = sel.chunk_nodes(man, bld, cx, cy, sz)
    todo = []
    for j in idx:
        g, t = int(man["gres"][j]), int(man["tres"][j])
        gp = os.path.join(I3S_DIR, "geom", f"{g}.bin")
        tp = os.path.join(I3S_DIR, "tex", f"{t}.jpg")
        if not (os.path.isfile(gp) and os.path.isfile(tp)):
            todo.append((j, g, t, gp, tp))
    if todo:
        free = _free_gb(I3S_DIR)
        need = len(todo) * 1.7e-3
        if free - need < MIN_FREE_GB:
            raise RuntimeError(f"disk nearly full: {free:.0f} GB free, this chunk needs ~{need:.1f} GB "
                               f"(stop at {MIN_FREE_GB:.0f} GB free, BNE_VILNIUS_MIN_FREE_GB)")
        os.makedirs(os.path.join(I3S_DIR, "geom"), exist_ok=True)
        os.makedirs(os.path.join(I3S_DIR, "tex"), exist_ok=True)

        def fetch(item):
            j, g, t, gp, tp = item
            gb = _dl_if_missing(f"{I3S_BASE_URL}/nodes/{g}/geometries/0", gp)
            tb = _dl_if_missing(f"{I3S_BASE_URL}/nodes/{t}/textures/0", tp)
            return j, g, t, gb, tb

        got = []
        BOARD.stage(ch.get("id"), f"downloading photos 0/{len(todo)}")
        with concurrent.futures.ThreadPoolExecutor(max_workers=DL_THREADS) as dl:
            for r in dl.map(fetch, todo):
                got.append(r)
                BOARD.downloaded(r[3] + r[4])
                BOARD.stage(ch.get("id"), f"downloading photos {len(got)}/{len(todo)}")
        _add_to_spatial_index(man, got)
    sel.write_chunk_list(I3S_DIR, cx, cy, sz, [int(man["gres"][j]) for j in idx])
    return True


def _add_to_spatial_index(man, got):
    """New nodes into spatial_index.json (the bake reads its obb centres and boxes from it). Written compact:
    with indent=2 it grew past 100 MB and was rewritten after every chunk."""
    sidx_path = os.path.join(I3S_DIR, "spatial_index.json")
    with _SIDX_LOCK:
        sidx = {"nodes": []}
        if os.path.isfile(sidx_path):
            with open(sidx_path, encoding="utf-8") as f:
                sidx = json.load(f)
        have = {int(nd["geom_resource"]) for nd in sidx.get("nodes", [])}
        for j, g, t, gb, tb in got:
            if g in have:
                continue
            a = [float(v) for v in man["aabb"][j]]
            sidx.setdefault("nodes", []).append({
                "node_index": -g,             # (the npz index has no node ids; unique and apart from real ones)
                "geom_resource": g,
                "tex_resource": t,
                "vertex_count": 0,
                "obb_center": [float(v) for v in man["center"][j]],
                "aabb_3857": [a[0], a[1], 0.0, a[2], a[3], 0.0],
                "geom_bytes": gb,
                "tex_bytes": tb,
            })
            have.add(g)
        tmp = f"{sidx_path}.tmp.{os.getpid()}"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(sidx, f, separators=(",", ":"))
        os.replace(tmp, sidx_path)


def _dl_if_missing(url, dst, retries=4):
    if os.path.isfile(dst):
        return os.path.getsize(dst)
    for att in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "BeamNG.Earth-Vilnius/1.0"})
            with urllib.request.urlopen(req, timeout=30) as r:
                raw = r.read()
            tmp = f"{dst}.tmp.{os.getpid()}"
            with open(tmp, "wb") as f:
                f.write(raw)
            os.replace(tmp, dst)
            return len(raw)
        except Exception:
            if att + 1 == retries:
                raise
            time.sleep(1.0 * (2 ** att))
    return 0


def run_chunk_subprocess(ch, out_dir, logger, dds_format_override="", atlas_size_override=0):
    """Run one chunk in a fresh, isolated headless Blender subprocess (16GB RAM safe)."""
    ensure_chunk_inputs(ch, logger)
    fmt = dds_format_override.strip() or ch["dds_format"]
    atlas_sz = atlas_size_override if atlas_size_override > 0 else int(ch.get("atlas_size", 2048))
    cmd = [
        BLENDER_EXE,
        "--background",
        "--python",
        BAKE_SCRIPT,
        "--",
        "--chunk-size", str(int(ch["chunk_size"])),
        "--chunk-x", str(ch["cx"]),
        "--chunk-y", str(ch["cy"]),
        "--atlas-size", str(atlas_sz),
        "--dds-format", fmt,
        "--zone", ch["zone"],
        "--output-dir", out_dir,
    ]
    BOARD.stage(ch.get("id"), "Blender: starting")
    # its own process group on Windows: the console's Ctrl+C (stop after the current chunks) must not kill Blender
    flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) if os.name == "nt" else 0
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                            errors="replace", creationflags=flags)
    metrics = None
    lines_tail = collections.deque(maxlen=25)
    for line in proc.stdout:
        line_s = line.rstrip("\r\n")
        lines_tail.append(line_s)
        BOARD.blender_line(ch.get("id"), line_s)
        if line_s.startswith("[BAKE_METRICS] "):
            try:
                metrics = json.loads(line_s[len("[BAKE_METRICS] "):])
            except ValueError:
                pass
    rc = proc.wait()
    peak_mb = get_peak_ram_mb(proc)
    if rc != 0:
        raise RuntimeError(f"Blender exited with code {rc}. Tail:\n" + "\n".join(lines_tail))
    if metrics is None:
        metrics = {"status": "ok", "total_blds": 0, "baked_blds": 0, "fallback_blds": 0}
    metrics["peak_ram_mb"] = peak_mb
    return metrics


MANIFEST_TUNING = ("load_radius_m", "ahead_s", "ahead_max_m", "ahead_radius_m", "skyline_min_m", "skyline_far_m")


def activate_zones(zones_arg, out_dir, all_chunks, logger):
    """Write per-zone SimGroup manifests (items.level.json) and rebuild active chunks_manifest.json."""
    by_zone = collections.defaultdict(list)
    for ch in all_chunks:
        dae_p = existing_chunk_dae(out_dir, ch)
        if os.path.isfile(dae_p):
            by_zone[ch["zone"]].append({
                "chunk": [ch["cx"], ch["cy"]],
                "file": os.path.basename(dae_p),
                "origin_m": [ch["cx"] * ch["chunk_size"], ch["cy"] * ch["chunk_size"]],
                "chunk_size_m": ch["chunk_size"],
                "zone": ch["zone"],
            })

    if zones_arg.lower() == "all":
        active = sorted(by_zone.keys())
    else:
        req = [z.strip() for z in zones_arg.split(",") if z.strip()]
        active = [z for z in req if z in by_zone]
        missing = [z for z in req if z not in by_zone]
        if missing:
            logger.warning("Requested zones have no exported .dae chunks yet: %s", missing)

    zones_dir = os.path.join(out_dir, "zones")
    os.makedirs(zones_dir, exist_ok=True)
    active_chunks = []
    for zname, entries in sorted(by_zone.items()):
        zdir = os.path.join(zones_dir, zname)
        os.makedirs(zdir, exist_ok=True)
        with open(os.path.join(zdir, "manifest.json"), "w", encoding="utf-8") as f:
            json.dump({"zone": zname, "chunks": entries}, f, indent=2)
        # Nested BeamNG SimGroup items.level.json descriptor
        items_ndjson = [json.dumps({"name": f"BNE_VilniusLoD2_{zname}", "class": "SimGroup"})]
        for e in entries:
            items_ndjson.append(json.dumps({
                "class": "TSStatic",
                "__parent": f"BNE_VilniusLoD2_{zname}",
                "shapeName": f"/levels/beamng_earth/art/shapes/vilnius_lod2/{e['file']}",
                "collisionType": "None",
                "decalType": "None",
                "dynamicFields": {"zone": zname},
            }))
        with open(os.path.join(zdir, "items.level.json"), "w", encoding="utf-8") as f:
            f.write("\n".join(items_ndjson) + "\n")
        if zname in active:
            active_chunks.extend(entries)

    with open(os.path.join(out_dir, "active_zones.json"), "w", encoding="utf-8") as f:
        json.dump({"active_zones": active, "available_zones": sorted(by_zone.keys())}, f, indent=2)

    man_path = os.path.join(out_dir, "chunks_manifest.json")
    manifest = {"active_zones": active, "chunks": active_chunks}
    # Keep the building mode (--set-mode): dropping stream_mode would make vilniuslod2.lua spawn static chunks
    # in live mode again after every batch run or zone change.
    try:
        with open(man_path, encoding="utf-8") as f:
            prev = json.load(f)
        if "stream_mode" in prev:
            manifest["stream_mode"] = bool(prev["stream_mode"])
        for k in MANIFEST_TUNING:   # (the loader's radii, vilniuslod2.lua: hand-set ones survive a re-activation)
            if k in prev:
                manifest[k] = prev[k]
    except (OSError, ValueError):
        pass
    with open(man_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    logger.info("Activated zones %s -> %d active chunks in chunks_manifest.json", active, len(active_chunks))


def print_dry_run(lidar, all_chunks, selected, state, out_dir, logger):
    logger.info("=== VILNIUS BATCH PIPELINE DRY-RUN ===")
    logger.info(
        "LiDAR coverage (read-only): %d tiles %s, max_z=z%d, lat=[%.5f, %.5f], lon=[%.5f, %.5f]",
        lidar["total_files"], lidar.get("by_zoom"), lidar["max_zoom"],
        lidar["lat_bounds"][0], lidar["lat_bounds"][1], lidar["lon_bounds"][0], lidar["lon_bounds"][1],
    )
    zone_stats = collections.defaultdict(lambda: {"total": 0, "p3d": 0, "i3s": 0, "done": 0, "size_m": set(), "fmt": set()})
    for ch in selected:
        zs = zone_stats[ch["zone"]]
        zs["total"] += 1
        zs["p3d"] += int(ch["has_p3d"])
        zs["i3s"] += int(ch["has_i3s"])
        zs["size_m"].add(int(ch["chunk_size"]))
        zs["fmt"].add(ch["dds_format"])
        if state["chunks"].get(ch["id"], {}).get("status") in ("completed", "skipped") or os.path.isfile(existing_chunk_dae(out_dir, ch)):
            zs["done"] += 1

    est_disk_mb = 0.0
    est_vram_mb = 0.0
    for zname in sorted(zone_stats):
        zs = zone_stats[zname]
        is_bc7 = "BC7_UNORM_SRGB" in zs["fmt"]
        # 2048x2048 BC1 ~2.7 MB (vs 4096 BC7 ~21.3 MB); 2048 BC7 ~5.3 MB
        dds_mb = 5.3 if is_bc7 else 2.7
        n_tex = zs["i3s"]
        n_mesh = zs["p3d"]
        z_disk = n_tex * dds_mb + n_mesh * 1.5
        est_disk_mb += z_disk
        if n_tex > 0:
            est_vram_mb = max(est_vram_mb, min(n_tex, 16) * (dds_mb * 1.33))
        logger.info(
            "  zone=%-20s | grid=%-4s | fmt=%-14s | lidar_cells=%3d | with_buildings=%3d | with_photomesh=%3d | done=%3d | est_disk=%.1f MB",
            zname, "/".join(str(s) for s in sorted(zs["size_m"])) + "m", "/".join(sorted(zs["fmt"])),
            zs["total"], zs["p3d"], zs["i3s"], zs["done"], z_disk,
        )

    total_p3d = sum(1 for c in selected if c["has_p3d"])
    total_i3s = sum(1 for c in selected if c["has_i3s"])
    logger.info(
        "TOTAL SELECTED: %d LiDAR cells (%d with buildings, %d with 2022 photomesh) | Est. disk: %.2f GB | Est. active-zone VRAM: ~%.0f MB/zone",
        len(selected), total_p3d, total_i3s, est_disk_mb / 1024.0, est_vram_mb,
    )


def parse_args():
    p = argparse.ArgumentParser(description="Resumable Vilnius LoD2 + 2022m photomesh batch orchestrator")
    p.add_argument("--dry-run", action="store_true", help="Print coverage, zone breakdown, and estimates without running Blender")
    p.add_argument("--zones", default="all", help="Comma-separated zone names or 'all'")
    p.add_argument("--chunk", default="", help="Single chunk 'cx_cy' to process")
    p.add_argument("--chunk-size", type=int, default=0, help="Override chunk size (250 or 500) with --chunk")
    p.add_argument("--chunk-list", default="", help="a text file of chunk ids (250_4_-3 / 500_1_2, one per line)")
    p.add_argument("--force", action="store_true", help="Ignore build_state.json and overwrite existing outputs")
    p.add_argument("--retry-failed", action="store_true", help="Re-run only chunks marked failed in build_state.json")
    p.add_argument("--upgrade-photomesh", action="store_true",
                   help="Re-bake chunks baked with no photomesh (all buildings on plain materials) that the 2022 photomesh "
                        "covers now, nearest the centre first; resumable")
    p.add_argument("--limit", type=int, default=0, help="Process at most this many chunks (0 = all)")
    p.add_argument("--upgrade-all", action="store_true",
                   help="with --upgrade-photomesh: also re-bake the chunks that already have photo facades")
    p.add_argument("--workers", type=int, default=1, help="Parallel Blender subprocesses (default 1 for 16GB RAM safety)")
    p.add_argument("--atlas-size", type=int, default=0, help="Override atlas size (1024/2048/4096; 0=auto 2048/1024)")
    p.add_argument("--dds-format", default="", help="Override DDS format (BC1_UNORM_SRGB or BC7_UNORM_SRGB)")
    p.add_argument("--activate-zones", default="", help="Activate specific zones ('old_town,snipiskes' or 'all') and exit")
    p.add_argument("--toggle-mode", action="store_true", help="Toggle run_vilnius.bat & chunks_manifest.json between Live Stream and Static Baked Chunks")
    p.add_argument("--set-mode", choices=["live", "static", "hybrid"], default="", help="Set building mode: live, static, or hybrid (static + live around static)")
    p.add_argument("--output-dir", default=DEFAULT_OUT)
    p.add_argument("--look-rules", action="store_true",
                   help="Per-building look rules (vilnius_look_rules.py): plain buildings to the generator in their "
                        "photo colour (BNE_VILNIUS_LOOK_RULES=1 for the bake)")
    return p.parse_args()


def _run_bat():
    """The run_vilnius.bat the menus start: the one beside the calling .bat (BNE_VILNIUS_RUN_BAT), else the install
    folder's, else the repo's."""
    env = os.environ.get("BNE_VILNIUS_RUN_BAT", "").strip()
    if env and os.path.isfile(env):
        return env
    for d in (vp.ROOT, vp.EARTH_REPO):
        p = os.path.join(d, "run_vilnius.bat")
        if os.path.isfile(p):
            return p
    return os.path.join(vp.ROOT, "run_vilnius.bat")


def set_building_mode(mode, logger, out_dir=None):
    """Set run_vilnius.bat and chunks_manifest.json to live, static, or hybrid mode."""
    import re
    bat_path = _run_bat()
    with open(bat_path, encoding="utf-8") as f:
        txt = f.read()
    modes = {
        "live": ("1", "0", True, "LIVE STREAMING (streams everywhere, zero static chunks)"),
        "static": ("0", "1", False, "STATIC BAKED CHUNKS (loads active zones only)"),
        "hybrid": ("1", "1", False, "HYBRID (Static active zones + Live Stream around them)"),
    }
    ns, nl, stream_flag, label = modes[mode]
    txt = re.sub(r"BNE_VILNIUS_STREAM=[01]", f"BNE_VILNIUS_STREAM={ns}", txt)
    txt = re.sub(r"BNE_VILNIUS_LOD2_STATIC=[01]", f"BNE_VILNIUS_LOD2_STATIC={nl}", txt)
    with open(bat_path, "w", encoding="utf-8") as f:
        f.write(txt)

    # The manifest vilniuslod2.lua and the server read: the one activate_zones() writes in the output dir
    # (levels/beamng_earth/art/shapes/vilnius_lod2), not the mod's top-level art/ folder.
    manifests = [os.path.join(out_dir or DEFAULT_OUT, "chunks_manifest.json")]
    env_mp = os.environ.get("BNE_VILNIUS_CHUNKS_MANIFEST", "").strip()
    if env_mp and env_mp not in manifests:
        manifests.append(env_mp)
    found = False
    for mp in manifests:
        if os.path.isfile(mp):
            found = True
            with open(mp, encoding="utf-8") as f:
                data = json.load(f)
            data["stream_mode"] = stream_flag
            with open(mp, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
            logger.info("Set stream_mode=%s in %s", stream_flag, mp)
    if not found:
        logger.warning("No chunks_manifest.json in %s yet (build or activate zones first); only run_vilnius.bat changed",
                       manifests[0])

    logger.info("Switched building mode to: %s", label)


def toggle_building_mode(logger, out_dir=None):
    """Toggle run_vilnius.bat and chunks_manifest.json between Live Stream and Static Baked Chunks."""
    bat_path = _run_bat()
    with open(bat_path, encoding="utf-8") as f:
        txt = f.read()
    is_stream = "BNE_VILNIUS_STREAM=1" in txt
    set_building_mode("static" if is_stream else "live", logger, out_dir)


def main():
    args = parse_args()
    if args.look_rules:
        os.environ["BNE_VILNIUS_LOOK_RULES"] = "1"      # (the Blender bakes inherit it)
    logger = setup_logging()

    if args.set_mode:
        set_building_mode(args.set_mode, logger, args.output_dir)
        return

    if args.toggle_mode:
        toggle_building_mode(logger, args.output_dir)
        return

    def _sigint(_signum, _frame):
        _STOP_REQUESTED.set()
        logger.warning("Ctrl+C received — finishing active chunk and saving build_state.json...")

    signal.signal(signal.SIGINT, _sigint)

    lidar = scan_lidar_coverage()
    p3d_boxes, i3s_boxes = load_cached_node_footprints()
    all_chunks = discover_chunks(lidar, p3d_boxes, i3s_boxes)

    if args.activate_zones:
        activate_zones(args.activate_zones, args.output_dir, all_chunks, logger)
        return

    state = load_build_state()

    if args.chunk_list:
        with open(args.chunk_list, encoding="utf-8") as f:
            ids = {ln.strip() for ln in f if ln.strip() and not ln.startswith("#")}
        selected = [c for c in all_chunks if c["id"] in ids]
        logger.info("Chunk list %s: %d of %d ids found", args.chunk_list, len(selected), len(ids))
        args.chunk = args.chunk or "list"     # (as --chunk: the active zones stay as they are)
    elif args.chunk:
        parts = args.chunk.split("_")
        if len(parts) != 2:
            raise SystemExit(f"Invalid --chunk {args.chunk!r}, expected <cx>_<cy>")
        tx, ty = int(parts[0]), int(parts[1])
        selected = [
            c for c in all_chunks
            if c["cx"] == tx and c["cy"] == ty and (args.chunk_size == 0 or int(c["chunk_size"]) == args.chunk_size)
        ]
        if not selected:
            sz = float(args.chunk_size or 500)
            clat, clon = local_m_to_latlon((tx + 0.5) * sz, (ty + 0.5) * sz)
            selected = [{
                "id": f"{int(sz)}_{tx}_{ty}",
                "cx": tx,
                "cy": ty,
                "chunk_size": sz,
                "dds_format": args.dds_format.strip() or "BC1_UNORM_SRGB",
                "atlas_size": args.atlas_size or 2048,
                "zone": classify_chunk_zone(clat, clon),
                "has_p3d": True,
                "has_i3s": False,
            }]
    elif args.zones.lower() == "all":
        selected = all_chunks
    else:
        want = {z.strip() for z in args.zones.split(",") if z.strip()}
        selected = [c for c in all_chunks if c["zone"] in want]

    if args.dry_run:
        print_dry_run(lidar, all_chunks, selected, state, args.output_dir, logger)
        return

    queue = []
    for ch in selected:
        if not ch["has_p3d"] and not args.chunk:
            continue
        st = state["chunks"].get(ch["id"], {}).get("status")
        if args.retry_failed:
            if st == "failed":
                queue.append(ch)
            continue
        if args.upgrade_photomesh:
            rec = state["chunks"].get(ch["id"], {})
            # completed with every building plain (or, --upgrade-all, any completed chunk: the depth maps and the
            # 50% miss rule reach the photo-textured ones too), and chunks a stopped [U] left "failed"
            plain = rec.get("baked_blds", 0) == 0 and rec.get("total_blds", 0) > 0
            if st == "completed" and _done_this_pass(args.output_dir, ch, rec) and not args.force:
                continue        # re-baked by this [U] generation already (a stopped run resumes where it was)
            if (ch["has_i3s"] and os.path.isfile(existing_chunk_dae(args.output_dir, ch))
                    and ((st == "completed" and (plain or (args.upgrade_all and rec.get("total_blds", 0) > 0)))
                         or (st == "failed" and rec.get("upgrade_try")))):
                queue.append(ch)
            continue
        if not args.force:
            if st in ("completed", "skipped") and (st == "skipped" or os.path.isfile(existing_chunk_dae(args.output_dir, ch))):
                continue
        queue.append(ch)

    if args.upgrade_photomesh and os.environ.get("BNE_VILNIUS_I3S_ALL", "").strip() != "1":
        try:    # a chunk whose buildings no photomesh node reaches would only bake grey again (and stay queued)
            import vilnius_i3s_select as _sel
            _man = _sel.manifest_local(I3S_DIR)
            if _man is not None:
                _bld = _sel.building_boxes(PASTATAI_DIR)
                n0 = len(queue)
                queue = [c for c in queue if len(_sel.chunk_nodes(_man, _bld, c["cx"], c["cy"], c["chunk_size"]))]
                if n0 != len(queue):
                    logger.info("Upgrade: %d chunk(s) left out: no photomesh near their buildings", n0 - len(queue))
        except Exception as ex:  # noqa: BLE001
            logger.warning("Upgrade: node selection unavailable (%s); queue unchanged", ex)
    if args.upgrade_photomesh:      # (the centre outwards: what the player sees most improves first)
        queue.sort(key=lambda c: ((c["cx"] + 0.5) * c["chunk_size"]) ** 2 + ((c["cy"] + 0.5) * c["chunk_size"]) ** 2)
    if args.limit > 0:
        queue = queue[:args.limit]
    logger.info("Batch queue: %d chunk(s) to process (workers=%d)", len(queue), max(1, args.workers))
    if not queue:
        return

    t_batch0 = time.time()
    done_cnt = 0
    global BOARD
    title = ("photo facades [U]" if args.upgrade_photomesh else "chunk bake") + f"   {max(1, args.workers)} Blender(s)"
    BOARD = _vprog.Board(title, len(queue), I3S_DIR if os.path.isdir(I3S_DIR) else DATA_LT, max(1, args.workers))
    console_handlers = []
    if BOARD.enabled:
        console_handlers = [h for h in logger.handlers if type(h) is logging.StreamHandler]
        for h in console_handlers:
            logger.removeHandler(h)
        bh = _vprog.BoardHandler(BOARD)
        bh.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-5s | %(message)s", datefmt="%H:%M:%S"))
        logger.addHandler(bh)
        if os.environ.get("BNE_VILNIUS_I3S_ALL", "").strip() != "1":
            try:    # how many photo pieces this run still has to download (the Photos bar)
                import vilnius_i3s_select as _sel
                _man = _sel.manifest_local(I3S_DIR)
                if _man is not None:
                    _bld = _sel.building_boxes(PASTATAI_DIR)
                    need = set()
                    for c in queue:
                        if c.get("has_i3s"):
                            for j in _sel.chunk_nodes(_man, _bld, c["cx"], c["cy"], c["chunk_size"]):
                                g = int(_man["gres"][j])
                                if g not in need and not os.path.isfile(os.path.join(I3S_DIR, "geom", f"{g}.bin")):
                                    need.add(g)
                    BOARD.set_photos_total(len(need))
            except Exception:  # noqa: BLE001
                pass

    def process_one(idx, ch):
        if _STOP_REQUESTED.is_set():
            return None
        BOARD.start(ch["id"], ch["zone"])
        t0 = time.time()
        metrics = run_chunk_subprocess(ch, args.output_dir, logger, args.dds_format, args.atlas_size)
        elapsed = time.time() - t0
        return idx, ch, metrics, elapsed

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = {pool.submit(process_one, i, ch): (i, ch) for i, ch in enumerate(queue, 1)}
        for fut in concurrent.futures.as_completed(futs):
            i, ch = futs[fut]
            try:
                res = fut.result()
                if res is None:
                    continue
                _, ch, m, elapsed = res
                done_cnt += 1
                avg_s = (time.time() - t_batch0) / max(1, done_cnt)
                eta_min = (len(queue) - done_cnt) * avg_s / 60.0
                status = "skipped" if m.get("status") == "skipped" else "completed"
                state["chunks"][ch["id"]] = {
                    "status": status,
                    "zone": ch["zone"],
                    "chunk_size": ch["chunk_size"],
                    "dds_format": m.get("dds_format"),
                    "total_blds": m.get("total_blds", 0),
                    "baked_blds": m.get("baked_blds", 0),
                    "fallback_blds": m.get("fallback_blds", 0),
                    "peak_ram_mb": m.get("peak_ram_mb", 0.0),
                    "elapsed_s": round(elapsed, 2),
                    "pm_v": PM_VERSION,
                    "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                }
                save_build_state(state)
                BOARD.finish(ch["id"], m, elapsed)
                logger.info(
                    "[%d/%d] %s (%s) | total=%.0fs align=%.1fs bake=%.1fs(%s, %s nodes) inpaint=%.1fs dds=%.1fs dae=%.1fs | "
                    "baked=%d/%d fallback=%d (misses median %s) | peak_ram=%.0fMB | ETA=%.1fmin",
                    i, len(queue), ch["id"], ch["zone"], elapsed,
                    m.get("load_align_s", 0), m.get("cycles_bake_s", 0), m.get("device", "-"), m.get("photomesh_nodes", "-"),
                    m.get("inpaint_color_s", 0), m.get("texconv_dds_s", 0), m.get("dae_export_s", 0),
                    m.get("baked_blds", 0), m.get("total_blds", 0), m.get("fallback_blds", 0),
                    "-" if m.get("miss_median") is None else f"{m['miss_median']:.0%}",
                    m.get("peak_ram_mb", 0.0), eta_min,
                )
            except Exception as ex:
                state["chunks"][ch["id"]] = {
                    "status": "failed",
                    "upgrade_try": bool(args.upgrade_photomesh),
                    "zone": ch["zone"],
                    "error": str(ex),
                    "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                }
                save_build_state(state)
                BOARD.finish(ch["id"], failed=True)
                logger.error("[%d/%d] %s (%s) FAILED: %s", i, len(queue), ch["id"], ch["zone"], ex)

    BOARD.close()
    if BOARD.enabled:
        for h in [h for h in logger.handlers if isinstance(h, _vprog.BoardHandler)]:
            logger.removeHandler(h)
        for h in console_handlers:
            logger.addHandler(h)
    BOARD = _vprog.NULL

    zones = "all"
    if args.chunk or args.upgrade_photomesh:      # (chunks re-baked, vilnius_passages.py --rebake: the zones the user chose stay as they were)
        try:
            with open(os.path.join(args.output_dir, "active_zones.json"), encoding="utf-8") as f:
                zones = ",".join(json.load(f).get("active_zones", [])) or "all"
        except (OSError, ValueError):
            pass
    activate_zones(zones, args.output_dir, all_chunks, logger)


if __name__ == "__main__":
    main()
