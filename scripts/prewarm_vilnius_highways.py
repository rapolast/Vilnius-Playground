#!/usr/bin/env python3
"""Headless Vilnius Major Highways blockcache & Powerline-Cell Pre-Warmer.

Why this exists:
  BeamNG.Earth's Saved Areas ([W] -> [H]) pre-caches raw DEM/Overture/imagery
  and road geotiles, NOT the 128 m terrain blockcache (cache/blocks/). At
  150-210 mph (67-94 m/s) you cross a 128 m terrain block every 1.4-1.9 s,
  while live terrain builds take 3.5-9.2 s. Pre-warming cache/blocks/ along
  Vilnius's major highways drops live terrain_ready stalls to < 0.2 s.

Anchor architecture note:
  blockcache.py keys every terrain chunk & block on the anchor frame
  (lat0, lon0, 0.0) snapped to 0.01 deg (geodesy.SNAP_DEG). A single anchor
  covers a 15 km radius (30 km diameter) before rebasing. Default anchor
  54.69:25.28 (central Vilnius) covers all major Vilnius highways within 15 km.
  Pass --anchors 54.69:25.28,54.71:25.21,54.76:25.37 to pre-warm extra spawn
  anchors if you frequently teleport to those specific locations.

Powerline stall fix (zero revisit.code_key() bump):
  By default (unless --offline or --no-prefetch-powerlines), scans Vilnius z14
  infrastructure cells for long HV power_line features (such as the 212-cell
  330 kV line from Belarus) and pre-downloads their sampled external z14
  infrastructure cells into cache/mapdata/ once, eliminating 20 s road-tile
  stalls in powerlines._line_class().
"""
from __future__ import annotations

import argparse
import concurrent.futures
import glob
import json
import logging
import math
import multiprocessing
import os
import re
import shutil
import sys
import tempfile
import time
from typing import Dict, List, Sequence, Tuple

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(SCRIPT_DIR)
ROOT_DIR = os.path.dirname(REPO_DIR)
SERVER_DIR = os.path.join(REPO_DIR, "server")
USER_DIR = os.path.abspath(os.path.join(ROOT_DIR, "..", "beamNG.drive.mods", "current"))
GAME_DIR = os.path.abspath(os.path.join(ROOT_DIR, "..", "BeamNG.drive"))
RUN_BAT = os.path.join(ROOT_DIR, "run_vilnius.bat")

# Real-world Vilnius major highway & ring-road corridors (WGS84 lat, lon waypoints)
CORRIDORS: Dict[str, List[Tuple[float, float]]] = {
    "vakarinis_aplinkkelis": [
        (54.6710, 25.2110),  # Lazdynai / Oslo g.
        (54.6860, 25.2145),  # Karoliniškės
        (54.7025, 25.2175),  # Pilaitė
        (54.7180, 25.2205),  # Justiniškės
        (54.7315, 25.2270),  # Pašilaičiai
        (54.7395, 25.2295),  # Ukmergės g. junction
    ],
    "gelezinio_vilko": [
        (54.6615, 25.2635),  # Tūkstantmečio / A3
        (54.6760, 25.2625),  # Vingis south
        (54.6892, 25.2626),  # GV tunnel
        (54.6928, 25.2635),  # Goštauto
        (54.6978, 25.2720),  # Šeimyniškių
        (54.7115, 25.2765),  # Ozo
        (54.7250, 25.2750),  # Baltupiai
        (54.7495, 25.2785),  # Santariškės
    ],
    "ozo_kareiviu": [
        (54.7145, 25.2210),  # Buivydiškės / Vakarinis
        (54.7125, 25.2410),  # Šeškinė
        (54.7105, 25.2610),  # Akropolis
        (54.7115, 25.2765),  # Geležinio Vilko
        (54.7142, 25.2885),  # Kalvarijų
        (54.7175, 25.3025),  # Žirmūnai / Kareivių
        (54.7205, 25.3130),  # Valakampių tiltas
    ],
    "ukmerges_a2": [
        (54.6960, 25.2720),  # Konstitucijos pr.
        (54.7055, 25.2590),  # Šeškinė south
        (54.7140, 25.2490),  # Šeškinė
        (54.7275, 25.2375),  # Fabijoniškės
        (54.7395, 25.2295),  # Perkūnkiemis
        (54.7575, 25.2115),  # Bukiškis
        (54.7730, 25.1950),  # Avižieniai
    ],
    "savanoriu_a1": [
        (54.6728, 25.2528),  # Savanorių žiedas
        (54.6685, 25.2290),  # Lazdynai
        (54.6625, 25.1980),  # Paneriai
        (54.6585, 25.1695),  # Gariūnai
        (54.6650, 25.1340),  # A1 west
        (54.6710, 25.0980),  # Grigiškės
    ],
    "moletu_a14": [
        (54.7495, 25.2785),  # Santariškės
        (54.7630, 25.2735),  # Bajorai / Visoriai
        (54.7765, 25.2695),  # Didžioji Riešė
        (54.7985, 25.2650),  # Raudondvaris
    ],
    "a3_tukstantmecio_oslo": [
        (54.6695, 25.2342),  # Lazdynų tiltas
        (54.6655, 25.2490),  # Oslo g.
        (54.6615, 25.2635),  # Tūkstantmečio
        (54.6585, 25.2910),  # Liepkalnis
        (54.6510, 25.3130),  # Minsko pl.
        (54.6435, 25.3350),  # A3
        (54.6335, 25.3650),  # Nemėžis
    ],
    "nemencines_antakalnio": [
        (54.7120, 25.3110),  # Žirmūnai / Antakalnis
        (54.7240, 25.3270),  # Valakampiai
        (54.7355, 25.3440),  # Turniškės
        (54.7492, 25.3606),  # Nemenčinės pl. (powerline corridor)
        (54.7600, 25.3700),  # Nemenčinės pl. north
        (54.7450, 25.3550),  # Kairėnai
    ],
}

# Pre-cached Vilnius bboxes
VILNIUS_BBOX = (54.5704, 25.0155, 54.8130, 25.4817)              # s, w, n, e (Saved Areas)
VILNIUS_LOD2_BBOX = (54.5749, 25.0232, 54.8084, 25.4817)         # exact vilnius_lod2/chunks_manifest.json bounds
VILNIUS_LOD2_PLUS_5KM_BBOX = (54.5300, 24.9455, 54.8533, 25.5594)  # entire vilnius_lod2 + 5 km buffer
POWERLINES_BBOX = (54.4800, 24.8600, 54.9030, 25.6450)           # vilnius_lod2 + 10 km buffer for HV lines
BLOCK_SIZE = 512      # 512 x 2 m = 1024 m (--near-visual detail)
MAX_ANCHOR_DIST_M = 15500.0
WORKER_RAM_GB = 1.5   # peak RSS of one block worker on a cold Vilnius corridor build: 1.1 GB measured 2026-12-16, + headroom
RAM_RESERVE_GB = 3.0  # left free for the OS, the game or a browser while baking
MIN_PIECE = 4         # fewest contiguous blocks per build job: each job's first block computes all 64 chunks


def default_workers() -> int:
    """One block worker per physical core, fewer if free RAM cannot hold them.

    A block build is mostly single-threaded Python (grading, paint) with bursts of
    native kernels that already fan out over up to 8 threads each, so the SMT
    siblings are best left to those kernels rather than to more Python workers."""
    logical = os.cpu_count() or 4
    phys = max(1, logical // 2)
    avail_gb = None
    try:
        import psutil
        phys = psutil.cpu_count(logical=False) or phys
    except Exception:
        pass
    avail_gb = available_ram_gb()
    n = phys
    if avail_gb is not None:
        n = min(n, max(1, int((avail_gb - RAM_RESERVE_GB) // WORKER_RAM_GB)))
    return max(1, min(n, logical))


ROAD_WORKER_RAM_GB = 1.4   # RAM budget of one road geotile worker (prebuild_geo): lighter than a block worker
ROAD_TILE_PAD_M = 200.0    # a z17 tile farther than this from every mapped road, rail or waterway line is skipped
PLAN_CELL_SHIFT = 3        # z17 geotile -> its z14 map cell, the cell grading._Planner plans roads by (17 - 14)


def available_ram_gb():
    """Free physical RAM in GB: psutil when installed, else the Windows API (the project venv has no psutil,
    so the RAM caps silently did nothing there), else None."""
    try:
        import psutil
        return psutil.virtual_memory().available / 1e9
    except Exception:
        pass
    if os.name == "nt":
        try:
            import ctypes

            class _MemStat(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            st = _MemStat()
            st.dwLength = ctypes.sizeof(_MemStat)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                return st.ullAvailPhys / 1e9
        except Exception:
            pass
    return None


def default_road_workers() -> int:
    """Road geotile workers: up to one per logical CPU, capped by free RAM at ROAD_WORKER_RAM_GB a worker.

    A geotile build waits on shared plans and on disk far more than a block build does, so the
    SMT siblings are worth a worker each when the RAM is there (e.g. 10 on a 12-thread, 32 GB PC
    with LM Studio closed). RAM_RESERVE_GB stays free for the OS and the game."""
    logical = os.cpu_count() or 4
    avail_gb = available_ram_gb()
    if avail_gb is None:
        return default_workers()
    return max(1, min(logical, int(max(0.0, avail_gb - RAM_RESERVE_GB) // ROAD_WORKER_RAM_GB)))


def split_pieces(
    sections: Sequence[Tuple[str, Sequence[Tuple[float, float]]]], workers: int
) -> List[Tuple[str, List[Tuple[float, float]]]]:
    """Cut each section's ordered blocks into contiguous pieces of about total / (2 * workers) blocks.

    Pieces keep neighbours together (consecutive blocks at 256 m share most of their
    128 m chunks in the worker's ChunkCache), while giving every worker work and a
    short tail. Largest first, so the pool's last jobs are its smallest."""
    total = sum(len(b) for _, b in sections)
    if total == 0:
        return []
    piece = max(MIN_PIECE, int(math.ceil(total / float(2 * max(1, workers)))))
    out: List[Tuple[str, List[Tuple[float, float]]]] = []
    for name, blocks in sections:
        blocks = list(blocks)
        n = max(1, int(round(len(blocks) / float(piece))))
        for k in range(n):
            part = blocks[(k * len(blocks)) // n:((k + 1) * len(blocks)) // n]
            if part:
                out.append((name if n == 1 else f"{name}#{k + 1}", part))
    out.sort(key=lambda t: -len(t[1]))
    return out


def apply_live_env() -> None:
    """Load exact BNE_* / BNGE_* env vars from run_vilnius.bat + vilnius_earthd
    BEFORE importing any server/*.py module so blockcache._keys() matches live."""
    vars_map = {
        "ROOT": ROOT_DIR,
        "REPO": REPO_DIR,
        "HERE": ROOT_DIR,
        "USER_DIR": USER_DIR,
        "GAME_DIR": GAME_DIR,
    }
    set_re = re.compile(r'^\s*(?:if\s+.*?\s+)?set\s+"([A-Za-z0-9_]+)=(.*)"\s*$', re.IGNORECASE)
    if os.path.isfile(RUN_BAT):
        with open(RUN_BAT, "r", encoding="utf-8", errors="replace") as f:
            for raw in f:
                s = raw.strip()
                if not s or s.lower().startswith("rem ") or s.startswith("::"):
                    continue
                m = set_re.match(raw)
                if not m:
                    continue
                k, v = m.group(1), m.group(2)
                if not (k.startswith("BNE_") or k.startswith("BNGE_")):
                    continue
                # Expand %VAR% tokens
                for vk, vv in vars_map.items():
                    v = re.sub(rf"%{vk}%", lambda _: vv, v, flags=re.IGNORECASE)
                # Also expand any already-set env vars
                v = re.sub(r"%([A-Za-z0-9_]+)%", lambda mm: os.environ.get(mm.group(1), mm.group(0)), v)
                os.environ.setdefault(k, v)

    os.environ.setdefault("BNGE_CACHE_DIR", os.path.join(ROOT_DIR, "cache"))
    os.environ.setdefault("BNE_BEAMNG_USER_DIR", USER_DIR)
    if os.path.isfile(os.path.join(GAME_DIR, "content", "assets", "materials", "terrain.zip")):
        os.environ.setdefault("BNGEARTH_GAME_DIR", GAME_DIR)
    # Match blockcache.configure(80e9) -> 4000 MB ceiling, and allow headless RAM headroom
    os.environ["BNGE_BLOCKCACHE_MB"] = "12000"   # full 256 m all-lod2 bake without mid-run LRU eviction
    os.environ["BNGE_MAX_RAM_GB"] = "24"

    if SERVER_DIR not in sys.path:
        sys.path.insert(0, SERVER_DIR)

    import vilnius_earthd
    os.environ.setdefault("BNE_LT_SPEED_SEASON", vilnius_earthd.lt_speed_season())
    # earthd always writes its --bridge-profile (CLI default "curve", earthargs.py) into BNE_BRIDGE_PROFILE, and the
    # cache keys hash which BNE_* are set, not only their effect: without it here every tile is keyed apart from the game's.
    # Keep in step with earthargs.py's --bridge-profile default if that ever changes.
    os.environ.setdefault("BNE_BRIDGE_PROFILE", "curve")
    try:
        vilnius_earthd.apply_game_switches(argv=["--user-dir", USER_DIR])
    except Exception as exc:
        print(f"[warn] apply_game_switches: {exc}", file=sys.stderr)


def parse_anchors(spec: str) -> List[Tuple[float, float]]:
    out = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        sep = ":" if ":" in part else "/"
        la_s, lo_s = part.split(sep, 1)
        # Snap to 0.01 deg matching geodesy.SNAP_DEG
        la = round(float(la_s) * 100.0) / 100.0
        lo = round(float(lo_s) * 100.0) / 100.0
        out.append((la, lo))
    return out


def sample_corridor_blocks(
    anchor_lat: float,
    anchor_lon: float,
    corridor_names: Sequence[str],
    step_m: int = 128,
    stride: int = 1,
) -> Dict[str, List[Tuple[float, float]]]:
    """Return ordered deduplicated (cx, cy) block centers per corridor within 15.5 km."""
    import geodesy

    frame = geodesy.EnuFrame(anchor_lat, anchor_lon)
    grid_m = step_m * max(1, stride)
    seen = set()
    by_corridor: Dict[str, List[Tuple[float, float]]] = {}

    for name in corridor_names:
        pts = CORRIDORS[name]
        lats = np.array([p[0] for p in pts], dtype=np.float64)
        lons = np.array([p[1] for p in pts], dtype=np.float64)
        xs, ys, _ = frame.geodetic_to_enu(lats, lons, np.zeros_like(lats))
        blocks: List[Tuple[float, float]] = []
        for i in range(len(xs) - 1):
            x0, y0 = float(xs[i]), float(ys[i])
            x1, y1 = float(xs[i + 1]), float(ys[i + 1])
            seg_len = math.hypot(x1 - x0, y1 - y0)
            n_steps = max(1, int(math.ceil(seg_len / (grid_m * 0.75))))
            t = np.linspace(0.0, 1.0, n_steps + 1)
            sx = x0 + (x1 - x0) * t
            sy = y0 + (y1 - y0) * t
            gx = np.floor(sx / grid_m + 0.5) * grid_m
            gy = np.floor(sy / grid_m + 0.5) * grid_m
            for cx, cy in zip(gx.tolist(), gy.tolist()):
                if math.hypot(cx, cy) > MAX_ANCHOR_DIST_M:
                    continue
                key = (float(cx), float(cy))
                if key not in seen:
                    seen.add(key)
                    blocks.append(key)
        if blocks:
            by_corridor[name] = blocks
    return by_corridor


def sample_city_blocks(
    radius_km: float = 8.0,
    step_m: int = 128,
    stride: int = 4,
    n_bands: int = 4,
) -> Dict[str, List[Tuple[float, float]]]:
    """Return serpentine-ordered (cx, cy) block centers covering a square city grid
    of +-radius_km around the anchor (clamped to MAX_ANCHOR_DIST_M), split into
    horizontal bands for maximum ChunkCache reuse per worker."""
    grid_m = step_m * max(1, stride)
    r_m = min(float(radius_km) * 1000.0, MAX_ANCHOR_DIST_M)
    n_steps = int(math.floor(r_m / grid_m))
    coords = [float(k * grid_m) for k in range(-n_steps, n_steps + 1)]
    rows: List[List[Tuple[float, float]]] = []
    for r_idx, cy in enumerate(coords):
        row = [(cx, cy) for cx in coords if math.hypot(cx, cy) <= MAX_ANCHOR_DIST_M]
        if not row:
            continue
        if r_idx % 2 == 1:
            row.reverse()
        rows.append(row)

    n_bands = max(1, min(n_bands, len(rows)))
    by_band: Dict[str, List[Tuple[float, float]]] = {}
    for b in range(n_bands):
        i0 = (b * len(rows)) // n_bands
        i1 = ((b + 1) * len(rows)) // n_bands
        blks = [pt for r in rows[i0:i1] for pt in r]
        if blks:
            by_band[f"city_band_{b + 1}"] = blks
    return by_band


class _Tee:
    """Mirror stdout/stderr to both console and log file."""
    def __init__(self, stream, log_fp):
        self._stream = stream
        self._log = log_fp

    def write(self, data):
        self._stream.write(data)
        self._log.write(data)

    def flush(self):
        self._stream.flush()
        self._log.flush()


def scan_external_powerline_cells(cache_dir: str, offline: bool = False, dry_run: bool = False) -> Tuple[int, int]:
    """Find external z14 infrastructure cells referenced by HV power_line features
    touching Vilnius, and pre-fetch them into cache/mapdata/ once."""
    import mapcells
    import mapdata
    import powerlines

    s, w, n, e = POWERLINES_BBOX
    c_nw = mapcells.cell_of(n, w)
    c_se = mapcells.cell_of(s, e)
    vil_cells = [
        mapcells.CellKey(14, x, y)
        for x in range(min(c_nw.x, c_se.x), max(c_nw.x, c_se.x) + 1)
        for y in range(min(c_nw.y, c_se.y), max(c_nw.y, c_se.y) + 1)
    ]

    md_ro = mapdata.MapData(cache_dir)
    md_ro.offline = True
    ext_cells = set()
    seen_fids = set()

    for ck in vil_cells:
        try:
            f = md_ro.cell(ck, layers=("infrastructure",), kind="demand").layers.get("infrastructure")
        except Exception:
            continue
        if f is None or not len(f.kind) or f.attrs.get("class") is None:
            continue
        cls = f.attrs["class"].astype(str)
        tags = f.attrs.get("tags")
        for i in np.flatnonzero((cls == "power_line") & (f.kind == 2)):
            fid = str(f.ids[i])
            if fid in seen_fids:
                continue
            seen_fids.add(fid)
            t_str = str(tags[i]) if tags is not None else ""
            if powerlines.low_voltage(t_str):
                continue
            rings = [np.asarray(r, np.float64) for part in f.parts(i) for r in part if len(r)]
            if not rings:
                continue
            every = np.concatenate([r[:, :2] for r in rings])
            along = list(dict.fromkeys(mapcells.cell_of(float(q[1]), float(q[0])) for q in every))
            if len(along) > powerlines.CLASS_MAX_CELLS:
                along = [
                    along[int(round(k * (len(along) - 1) / (powerlines.CLASS_MAX_CELLS - 1)))]
                    for k in range(powerlines.CLASS_MAX_CELLS)
                ]
            for k in along:
                la, lo = k.center()
                if not (s <= la <= n and w <= lo <= e):
                    ext_cells.add(k)

    missing = [k for k in sorted(ext_cells, key=str) if not md_ro.has(k, "infrastructure")]
    if dry_run or offline or not missing:
        return len(ext_cells), len(missing)

    md_net = mapdata.MapData(cache_dir)
    fetched = 0
    t0 = time.perf_counter()
    print(f"[powerlines] Prefetching {len(missing)}/{len(ext_cells)} external z14 infrastructure cells...")
    for idx, k in enumerate(missing, 1):
        try:
            md_net.cell(k, layers=("infrastructure",), kind="demand")
            fetched += 1
        except Exception as exc:
            print(f"  [warn] cell {k}: {exc}")
        if idx % 25 == 0 or idx == len(missing):
            print(f"  [powerlines] {idx}/{len(missing)} fetched ({time.perf_counter() - t0:.1f}s)")
    return len(ext_cells), len(missing) - fetched


# --- Worker functions (run inside spawned child processes) ---
def _worker_init(cache_dir: str, offline: bool, roads_in_ground: bool) -> None:
    apply_live_env()
    import blockworker
    blockworker.init(
        cache_dir,
        offline,
        True,   # roads
        True,   # grading
        True,   # road_widths
        True,   # surface
        None,   # warm_q
        logging.WARNING,
        blockworker.AIRPORTS_POINTER,   # airports (1.11.4: a mode, not a bool)
        True,   # sea
        0,      # nice
        roads_in_ground,
        True,   # gas_stations
        "europe",
    )


def _probe_setup(aid: int, anchor_lat: float, anchor_lon: float):
    """(frame, blockcache setting, with_surface) of this worker's state at an anchor (sets the anchor up)."""
    import blockcache
    import blockworker
    import geodesy
    s = blockworker._s
    g, _chunks = s.anchor(aid, anchor_lat, anchor_lon)
    setting = blockcache.settings(
        g is not None,
        getattr(s, "md", None),
        s.widths,
        s.surface,
        getattr(s, "sea", None),
        s.airports,
        getattr(s, "lids", None),
    )
    return geodesy.EnuFrame(anchor_lat, anchor_lon), setting, s.surface is not None


def _probe_cached(frame, setting, ws: bool, hm_zoom: int, q: float, cx: float, cy: float) -> bool:
    """Whether block (cx, cy) is already whole in cache/blocks (its entry and every chunk); nothing is built."""
    import blockcache
    import blockworker
    import heightmap
    import revisit
    s = blockworker._s
    bc = blockcache.begin(
        s.cache_dir, frame, hm_zoom, cx, cy, BLOCK_SIZE, q,
        setting, getattr(s, "md", None), s.surface, heightmap.ChunkCache(), probe=True,
    )
    if bc is None:
        return False
    try:
        return bc._read(bc.block_key, None, bc.disk, ws) is not None
    finally:
        revisit.end(bc.scope)


def _worker_probe(
    task: Tuple[int, str, float, float, int, float, List[Tuple[float, float]]]
) -> List[Tuple[str, float, float, bool]]:
    """Phase 1: which of the task's blocks are already cached (cheap: keys + a disk lookup, no build)."""
    aid, name, anchor_lat, anchor_lon, hm_zoom, q, blocks = task
    frame, setting, ws = _probe_setup(aid, anchor_lat, anchor_lon)
    out = []
    for cname, cx, cy in blocks:
        try:
            hit = _probe_cached(frame, setting, ws, hm_zoom, q, cx, cy)
        except Exception:
            hit = False     # (a probe that fails builds: build() checks the cache itself anyway)
        out.append((cname, cx, cy, hit))
    return out


def _worker_run_corridor(
    task: Tuple[int, str, float, float, int, float, List[Tuple[float, float]], bool]
) -> List[Tuple[str, float, float, str, float]]:
    aid, corridor_name, anchor_lat, anchor_lon, hm_zoom, q, blocks, skip_cached = task
    import blockworker

    results = []
    tmp_dir = tempfile.mkdtemp(prefix=f"bnge_prewarm_{corridor_name}_")
    try:
        if skip_cached:
            frame, setting, ws = _probe_setup(aid, anchor_lat, anchor_lon)

        for idx, (cx, cy) in enumerate(blocks):
            t0 = time.perf_counter()
            if skip_cached and _probe_cached(frame, setting, ws, hm_zoom, q, cx, cy):
                results.append((corridor_name, cx, cy, "hit", time.perf_counter() - t0))
                continue

            name = f"hm_pre_{idx}.png"
            ter_name = f"hm_pre_{idx}.ter"
            blockworker.build(
                aid, anchor_lat, anchor_lon, hm_zoom, q,
                float(cx), float(cy), BLOCK_SIZE, tmp_dir, name,
                ter_name=ter_name, fuel_pads=None, provisional=False,
            )
            # Clean temporary outputs immediately; persistent chunks stay in cache/blocks/
            for p in glob.glob(os.path.join(tmp_dir, f"hm_pre_{idx}.*")):
                try:
                    os.remove(p)
                except OSError:
                    pass
            results.append((corridor_name, cx, cy, "built", time.perf_counter() - t0))
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    return results


def parse_bbox(spec: str) -> Tuple[float, float, float, float]:
    parts = [float(x.strip()) for x in spec.split(",")]
    if len(parts) != 4:
        raise ValueError(f"Expected s,w,n,e bbox, got {spec!r}")
    return (parts[0], parts[1], parts[2], parts[3])


def sample_road_geotiles(bbox: Tuple[float, float, float, float], n_bands: int = 4) -> List[Tuple[int, int]]:
    """Enumerate all z17 (geotiles.Z) (gx, gy) road geotiles covering bbox, sorted center-outward."""
    import geotiles
    s, w, n, e = bbox
    x0, y0 = geotiles.tile_of(n, w)
    x1, y1 = geotiles.tile_of(s, e)
    xmin, xmax = min(x0, x1), max(x0, x1)
    ymin, ymax = min(y0, y1), max(y0, y1)
    cx, cy = geotiles.tile_of(54.69, 25.28)
    tiles = [(gx, gy) for gy in range(ymin, ymax + 1) for gx in range(xmin, xmax + 1)]
    tiles.sort(key=lambda pt: (pt[0] - cx) ** 2 + (pt[1] - cy) ** 2)
    return tiles


def _lonlat_to_tile_f(lon: np.ndarray, lat: np.ndarray, z: int) -> Tuple[np.ndarray, np.ndarray]:
    """Fractional Web-Mercator (x, y) at zoom z (floor = geotiles.tile_of / mapcells.tile_xy)."""
    n = float(1 << z)
    lat_r = np.radians(np.clip(lat, -85.0511287798066, 85.0511287798066))
    x = (lon + 180.0) / 360.0 * n
    y = (1.0 - np.log(np.tan(lat_r) + 1.0 / np.cos(lat_r)) / math.pi) / 2.0 * n
    return x, y


def road_presence_filter(
    cache_dir: str, tiles: Sequence[Tuple[int, int]], pad_m: float = ROAD_TILE_PAD_M
) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]], Dict[str, float]]:
    """(kept, skipped, stats): tiles split by whether any mapped line of the cached "roads" layer (roads,
    rails, waterways: the z14 map cells' Overture lines) passes within pad_m of them.

    Read-only and offline: a map cell whose roads layer is not on disk keeps every tile of it (and those
    within pad_m), so nothing is skipped on missing data. Keys and tile contents are not touched: a skipped
    tile is only not built ahead (the game builds it on demand, as before the prewarmer existed)."""
    import geotiles
    import mapcells
    import mapdata
    t0 = time.perf_counter()
    stats: Dict[str, float] = {"cells": 0, "cells_missing": 0, "pad_tiles": 0}
    if not tiles:
        return [], [], stats
    z = geotiles.Z
    sh = z - mapcells.ZOOM
    arr = np.asarray(tiles, dtype=np.int64)
    lat_c = float(np.degrees(np.arctan(np.sinh(math.pi * (1.0 - 2.0 * (arr[:, 1].mean() + 0.5) / (1 << z))))))
    tile_m = mapcells.EARTH_CIRC * math.cos(math.radians(lat_c)) / float(1 << z)
    r = max(0, int(math.ceil(pad_m / tile_m)))     # square dilation of r tiles: covers the pad_m circle
    stats["pad_tiles"] = r
    x0, y0 = int(arr[:, 0].min()) - r, int(arr[:, 1].min()) - r
    x1, y1 = int(arr[:, 0].max()) + r, int(arr[:, 1].max()) + r
    W, H = x1 - x0 + 1, y1 - y0 + 1
    hit = np.zeros((H, W), dtype=bool)

    md = mapdata.MapData(cache_dir)
    md.offline = True
    for cy in range(y0 >> sh, (y1 >> sh) + 1):
        for cx in range(x0 >> sh, (x1 >> sh) + 1):
            stats["cells"] += 1
            key = mapcells.CellKey(mapcells.ZOOM, cx, cy)
            arrays = None
            try:
                if md.has(key, "roads"):
                    arrays, _hit = md.layer_arrays(key, "roads", kind="prefetch")
            except Exception:
                arrays = None
            ll = None if arrays is None else arrays.get("lonlat")
            off = None if arrays is None else arrays.get("coord_off")
            if ll is None or off is None:
                # no roads layer on disk: keep the whole cell, as if roads covered it
                stats["cells_missing"] += 1
                ty0, tx0 = (cy << sh) - y0, (cx << sh) - x0
                hit[max(0, ty0):max(0, ty0 + (1 << sh)), max(0, tx0):max(0, tx0 + (1 << sh))] = True
                continue
            ll = np.asarray(ll, dtype=np.float64)
            if not len(ll):
                continue
            fx, fy = _lonlat_to_tile_f(ll[:, 0], ll[:, 1], z)
            px, py = [fx], [fy]
            # densify each feature's consecutive vertices to <= 1/4 tile (~45 m) so long straight lines mark
            # every tile they cross; a step across two parts of one feature only marks more (conservative)
            same = np.ones(len(ll), dtype=bool)
            same[np.asarray(off, dtype=np.int64)[:-1].clip(0, len(ll) - 1)] = False   # first vertex of a feature
            seg = np.nonzero(same[1:])[0]
            if len(seg):
                ax, ay, bx, by = fx[seg], fy[seg], fx[seg + 1], fy[seg + 1]
                steps = np.ceil(np.hypot(bx - ax, by - ay) * 4.0).astype(np.int64)
                long = steps > 1
                if long.any():
                    rep = steps[long]
                    idx = np.repeat(np.arange(int(long.sum())), rep)
                    t = (np.arange(int(rep.sum())) - np.repeat(np.cumsum(rep) - rep, rep)) / np.repeat(rep, rep)
                    px.append(ax[long][idx] + (bx[long] - ax[long])[idx] * t)
                    py.append(ay[long][idx] + (by[long] - ay[long])[idx] * t)
            gx = np.floor(np.concatenate(px)).astype(np.int64) - x0
            gy = np.floor(np.concatenate(py)).astype(np.int64) - y0
            ok = (gx >= 0) & (gx < W) & (gy >= 0) & (gy < H)
            hit[gy[ok], gx[ok]] = True

    if r:
        pad = np.pad(hit, r)
        near = np.zeros_like(hit)
        for dy in range(2 * r + 1):
            for dx in range(2 * r + 1):
                near |= pad[dy:dy + H, dx:dx + W]
        hit = near
    keep = hit[arr[:, 1] - y0, arr[:, 0] - x0]
    kept = [t for t, k in zip(tiles, keep) if k]
    skipped = [t for t, k in zip(tiles, keep) if not k]
    stats["seconds"] = time.perf_counter() - t0
    return kept, skipped, stats


def group_tiles_by_plan_cell(
    tiles: Sequence[Tuple[int, int]], chunk_max: int = 64
) -> List[List[Tuple[int, int]]]:
    """Chunks of tiles, each holding whole z14 plan cells (64 z17 tiles each), so a worker plans a cell's
    roads once (plancache) and builds every geotile of it back to back. Cells keep the input's order (that
    of their first tile: center-outward from sample_road_geotiles); small cells share a chunk up to chunk_max."""
    cells: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
    for gx, gy in tiles:
        cells.setdefault((gx >> PLAN_CELL_SHIFT, gy >> PLAN_CELL_SHIFT), []).append((gx, gy))
    chunks: List[List[Tuple[int, int]]] = []
    cur: List[Tuple[int, int]] = []
    for members in cells.values():          # (dicts keep insertion order: first-seen = center-outward)
        members.sort(key=lambda t: (t[1], t[0]))
        if cur and len(cur) + len(members) > chunk_max:
            chunks.append(cur)
            cur = []
        while len(members) > chunk_max:
            chunks.append(members[:chunk_max])
            members = members[chunk_max:]
        cur.extend(members)
    if cur:
        chunks.append(cur)
    return chunks


def _prefetch_osm_fuel(cache_dir: str, tiles: Sequence[Tuple[int, int]], offline: bool, dry_run: bool) -> Tuple[int, int]:
    """Prefetch OpenStreetMap fuel cells required by gasstations.tile_sites so prebuild_geo never faults."""
    import areas
    import mapdata
    steps = areas.world_fuel_steps(tiles)
    if not steps:
        return 0, 0
    md = mapdata.MapData(cache_dir)
    md.offline = offline
    cached_fn = getattr(md, "osm_fuel_cached", None)
    fetch_fn = getattr(md, "osm_fuel_fetch", None)
    if cached_fn is None or fetch_fn is None:
        return len(steps), 0
    cells = [st[1:] for st in steps]
    missing = [ck for ck in cells if cached_fn(ck) is None]
    if not missing or dry_run or offline:
        return len(cells), len(missing)
    t0 = time.perf_counter()
    print(f"  [osm_fuel] Prefetching {len(missing)}/{len(cells)} uncached fuel cells...", flush=True)
    _osm_fuel_warm_index(md)
    errs: Dict[str, int] = {}
    first_err: List[str] = []
    def _fetch_one(ck):
        try:
            fetch_fn(ck, kind="demand")
        except Exception as e:      # (was silently dropped: 0/347 fetched with no reason in the log)
            name = type(e).__name__
            errs[name] = errs.get(name, 0) + 1
            if not first_err:
                first_err.append(f"{name}: {e}"[:300])
    for attempt in range(3):        # (a busy / rate-limited host turns cells away: asked again after a pause)
        todo = [ck for ck in missing if cached_fn(ck) is None]
        if not todo:
            break
        if attempt:
            print(f"  [osm_fuel] retry {attempt}: {len(todo)} cells, waiting 20 s...", flush=True)
            time.sleep(20)
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as tp:
            list(tp.map(_fetch_one, todo))
    rem = sum(1 for ck in missing if cached_fn(ck) is None)
    if errs:
        print(f"  [osm_fuel] errors: {errs}  first: {first_err[0] if first_err else ''}", flush=True)
    print(f"  [osm_fuel] {len(missing) - rem}/{len(missing)} fetched ({time.perf_counter() - t0:.1f}s)", flush=True)
    return len(cells), rem


def _osm_fuel_warm_index(md, tries: int = 6) -> bool:
    """The OSM POI file's version + row-group index read first, as the server does at its start (Server._osm_fuel_warm);
    without it every cell read had to do it itself and a busy host turned them all away."""
    warm = getattr(md, "osm_fuel_warm", None)
    if warm is None:
        return False
    for i in range(tries):
        try:
            t0 = time.perf_counter()
            warm(kind="demand")
            print(f"  [osm_fuel] POI file index read in {time.perf_counter() - t0:.1f}s", flush=True)
            return True
        except Exception as e:
            print(f"  [osm_fuel] POI file index (try {i + 1}/{tries}): {type(e).__name__}: {e}"[:300], flush=True)
            time.sleep(15)
    return False


def _run_stations_mode(cache_dir: str, bbox: Tuple[float, float, float, float], offline: bool, dry_run: bool,
                       workers: int = 2) -> int:
    """The in-game map's gas station + EV charger layers (and Nearest) pre-built headless for every z14 map cell of
    bbox: the cell's places layer (Overture), its OpenStreetMap fuel/charging rows, then the station index list the
    map reads (<cache>/mapdata/raw/stationindex), as the map's Pre-cache area / panning would build them."""
    import mapcells
    import mapdata
    import stationindex
    s, w, n, e = bbox
    keys = mapcells.cells_for_bbox(s, w, n, e)
    md = mapdata.MapData(cache_dir)
    md.offline = offline
    idx = stationindex.StationIndex(os.path.join(md.raw_dir, "stationindex"), md)
    print(f"  [stations] {len(keys)} map cells in bbox {bbox}", flush=True)
    if dry_run or not keys:
        return 0
    t0 = time.perf_counter()
    if not offline and getattr(mapdata, "OSM_FUEL", True):
        _osm_fuel_warm_index(md)
    stats = {"places_err": 0, "osm_err": 0, "osm_pending": 0, "fuel": 0, "ev": 0}
    first_err: List[str] = []
    lock = __import__("threading").Lock()

    def _one(key):
        try:
            md.cell(key, layers=("places",), kind="demand")
        except Exception as ex:
            with lock:
                stats["places_err"] += 1
                if not first_err:
                    first_err.append(f"places {type(ex).__name__}: {ex}"[:300])
        if not offline and md.osm_fuel_cached(key) is None:
            for attempt in range(3):
                try:
                    md.osm_fuel_fetch(key, kind="demand")
                    break
                except Exception as ex:
                    if attempt == 2:
                        with lock:
                            stats["osm_err"] += 1
                            if not first_err:
                                first_err.append(f"osm {type(ex).__name__}: {ex}"[:300])
                    else:
                        time.sleep(10)
        try:
            ent = idx._build(key)
            items = ent.get("items") or []
            with lock:
                stats["osm_pending"] += 1 if ent.get("osm_pending") else 0
                for it in items:
                    stats[it.get("kind", "fuel")] = stats.get(it.get("kind", "fuel"), 0) + 1
        except Exception as ex:
            with lock:
                if not first_err:
                    first_err.append(f"index {type(ex).__name__}: {ex}"[:300])

    done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as tp:
        for _ in tp.map(_one, keys):
            done += 1
            if done % 25 == 0 or done == len(keys):
                print(f"  [stations] {done}/{len(keys)} cells  fuel={stats['fuel']} ev={stats['ev']} "
                      f"({time.perf_counter() - t0:.0f}s)", flush=True)
    print(f"  [stations] done: {stats}  {('first error: ' + first_err[0]) if first_err else ''}", flush=True)
    return 0


_CARRY = []


def _carry(cache_dir):
    """This worker's carry-forward (vilnius_cache_reuse.Carry) or None: --reuse-unchanged, plan in VILNIUS_REUSE_PLAN."""
    if not _CARRY:
        plan = os.environ.get("VILNIUS_REUSE_PLAN", "")
        c = None
        if plan:
            try:
                sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
                import vilnius_cache_reuse
                c = vilnius_cache_reuse.Carry(cache_dir, json.loads(plan), os.environ.get("VILNIUS_REUSE_FLAG", ""))
            except Exception as exc:
                print(f"  [reuse] off in this worker: {type(exc).__name__}: {exc}", flush=True)
        _CARRY.append(c)
    return _CARRY[0]


def _worker_init_roads(cache_dir: str, offline: bool, roads_in_ground: bool) -> None:
    apply_live_env()
    import logging
    import blockworker
    blockworker.init(
        cache_dir, offline, True, True, True, True, None,
        logging.WARNING, blockworker.AIRPORTS_POINTER, True, 0, roads_in_ground, False, True,
    )


def _worker_run_roads(task) -> List[Tuple[int, int, str, float]]:
    chunk_name, cache_dir, gzoom, buried, lamp_region, tiles = task
    import blockworker
    import geotiles
    import revisit
    scratch = os.path.join(tempfile.gettempdir(), f"bne_prewarm_roads_{os.getpid()}")
    os.makedirs(scratch, exist_ok=True)
    out: List[Tuple[int, int, str, float]] = []
    try:
        for gx, gy in tiles:
            t0 = time.perf_counter()
            tile_key = geotiles.geobox(gx, gy).key
            k = blockworker._geo_content_key(
                tile_key, gzoom, True, False, False, True, buried, lamp_region, "LT",
                pole_profile=None, models_dir=os.path.dirname(scratch),
                de_junctions=False, towns_on=True, wear=None,
            )
            if revisit.has(cache_dir, "roadsg", k):
                out.append((gx, gy, "hit", time.perf_counter() - t0))
                continue
            carry, old = _carry(cache_dir), None
            if carry is not None and carry.on("roadsg"):
                old = carry.old_item("roadsg", lambda: blockworker._geo_content_key(
                    tile_key, gzoom, True, False, False, True, buried, lamp_region, "LT",
                    pole_profile=None, models_dir=os.path.dirname(scratch),
                    de_junctions=False, towns_on=True, wear=None,
                ))
                if old is not None and not carry.needs_check("roadsg") and carry.copy("roadsg", k, old):
                    out.append((gx, gy, "reused", time.perf_counter() - t0))
                    continue
            try:
                got = blockworker.prebuild_geo(
                    gx, gy, gzoom, scratch, True, False, False, True, buried, lamp_region, "LT",
                    "/temp/beamngEarth/areas_scratch", pole_profile=None,
                    wait_gaps=True, de_junctions=False, towns_on=True, wear=None,
                )
            except Exception as exc:
                # (e.g. dem.DemUnavailable under --offline: one tile's missing input used to end the whole run;
                # nothing was kept for it, so it is simply a miss, built on demand or by a later online run)
                print(f"  [roads] {gx},{gy}: {type(exc).__name__}: {exc}", flush=True)
                got = None
            if old is not None and got is not None and carry.needs_check("roadsg"):
                carry.check("roadsg", k, old)
            out.append((gx, gy, "built" if got is not None else "miss", time.perf_counter() - t0))
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    return out


def sample_farfin_tiles(
    alat: float,
    alon: float,
    bbox: Tuple[float, float, float, float],
    levels: Sequence[int],
    n_bands: int = 4,
) -> Dict[str, List[Tuple[int, int, int]]]:
    """Enumerate FarGrid (level, i, j) tiles intersecting bbox within MAX_ANCHOR_DIST_M of anchor."""
    import farfield
    import geodesy
    frame = geodesy.EnuFrame(alat, alon)
    s, w, n, e = bbox
    xs, ys, _ = frame.geodetic_to_enu(
        np.array([s, s, n, n], dtype=np.float64),
        np.array([w, e, w, e], dtype=np.float64),
        np.zeros(4, dtype=np.float64),
    )
    bx0, bx1 = float(np.min(xs)), float(np.max(xs))
    by0, by1 = float(np.min(ys)), float(np.max(ys))
    all_tiles: List[Tuple[int, int, int]] = []
    for lvl in levels:
        sz = float(farfield.level_size(lvl))
        ix0, ix1 = int(math.floor(bx0 / sz)), int(math.floor(bx1 / sz))
        iy0, iy1 = int(math.floor(by0 / sz)), int(math.floor(by1 / sz))
        for iy in range(iy0, iy1 + 1):
            cy = (iy + 0.5) * sz
            for ix in range(ix0, ix1 + 1):
                cx = (ix + 0.5) * sz
                if math.hypot(cx, cy) <= MAX_ANCHOR_DIST_M:
                    all_tiles.append((int(lvl), int(ix), int(iy)))
    if not all_tiles:
        return {}
    all_tiles.sort(key=lambda t: (math.hypot((t[1] + 0.5) * farfield.level_size(t[0]), (t[2] + 0.5) * farfield.level_size(t[0])), t[0]))
    n_bands = max(1, min(n_bands, len(all_tiles)))
    out: Dict[str, List[Tuple[int, int, int]]] = {}
    for b in range(n_bands):
        part = all_tiles[b::n_bands]
        if part:
            out[f"farfin_band_{b + 1}"] = part
    return out


def _worker_init_farfin(cache_dir: str, offline: bool) -> None:
    apply_live_env()
    import logging
    import blockworker
    blockworker.init(
        cache_dir, offline, True, True, True, True, None,
        logging.WARNING, blockworker.AIRPORTS_POINTER, True, 0, False, False, False,
    )


def _worker_run_farfin(task) -> List[Tuple[int, int, int, str, float]]:
    aid, band_name, cache_dir, alat, alon, hm_zoom, q, tiles = task
    import blockworker
    import farfield
    import imagery as imagerymod
    import revisit
    tmp_dir = tempfile.mkdtemp(prefix=f"bne_prewarm_far_{os.getpid()}_")
    im = imagerymod.Imagery(cache_dir)
    chain = [s.name for s in im.chain]
    out: List[Tuple[int, int, int, str, float]] = []
    try:
        for lvl, ix, iy in tiles:
            t0 = time.perf_counter()
            tile = farfield.Tile(lvl, ix, iy)
            px_tbl = farfield.TEX_DEFAULT.get(64, (256, 256, 256, 512))
            px = int(px_tbl[max(0, min(lvl + 1, len(px_tbl) - 1))])
            tex_path = os.path.join(tmp_dir, f"far_{lvl}_{ix}_{iy}.dds")
            tex = {
                "path": tex_path, "px": px, "mask": None,
                "chain": chain, "tone": 1.0, "leaf_on": im.leaf_on,
                "season_mode": im.season_mode, "pads": None, "keep_fin": 24, "snow": None,
            }
            layout = farfield.Layout(64, 1024, True, farfield.TEX_DEFAULT[64])
            k = blockworker._far_tile_key(alat, alon, tile, hm_zoom, q, hm_zoom, True, layout, tex)
            if revisit.has(cache_dir, "far", k):
                out.append((lvl, ix, iy, "hit", time.perf_counter() - t0))
                continue
            carry, old = _carry(cache_dir), None
            if carry is not None and carry.on("far"):
                old = carry.old_item("far", lambda: blockworker._far_tile_key(
                    alat, alon, tile, hm_zoom, q, hm_zoom, True, layout, tex))
                if old is not None and not carry.needs_check("far") and carry.copy("far", k, old):
                    out.append((lvl, ix, iy, "reused", time.perf_counter() - t0))
                    continue
            built, got = blockworker.far_tile(aid, alat, alon, tile, hm_zoom, q, hm_zoom, True, layout, tex)
            try:
                if os.path.exists(tex_path):
                    os.remove(tex_path)
            except OSError:
                pass
            if old is not None and got is not None and carry.needs_check("far"):
                carry.check("far", k, old)
            out.append((lvl, ix, iy, "built" if got is not None else "miss", time.perf_counter() - t0))
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    return out


def _run_roads_mode(args, cache_dir: str, workers: int, bbox: Tuple[float, float, float, float]) -> int:
    import dem as demmod
    import furniture as furnituremod
    import roads as roadsmod
    all_tiles = sample_road_geotiles(bbox, n_bands=workers)
    if args.limit > 0:
        all_tiles = all_tiles[:args.limit]
    pad_m = getattr(args, "road_pad_m", ROAD_TILE_PAD_M)
    if not getattr(args, "no_road_filter", False) and pad_m >= 0:
        n_in = len(all_tiles)
        all_tiles, skipped, fst = road_presence_filter(cache_dir, all_tiles, pad_m)
        print(f"  road filter: {len(skipped)}/{n_in} tiles farther than {pad_m:.0f} m from any mapped line skipped "
              f"({int(fst['cells'])} map cells read, {int(fst['cells_missing'])} not on disk kept whole, "
              f"{fst.get('seconds', 0.0):.1f}s)")
    if getattr(args, "workers", None) is None:
        workers = default_road_workers()
    total_tiles = len(all_tiles)
    gzoom = demmod.zoom_for(0.5 * (bbox[0] + bbox[2]), 1.25, demmod.FINE_ZOOM)
    buried = furnituremod.buried_share("LT")
    lamp_region = furnituremod.lamp_region("LT", None)
    print(f"Total planned road geotiles (bbox={bbox}, buried={buried}, lamps={lamp_region}): {total_tiles}")
    if total_tiles == 0:
        return 0
    fuel_tot, fuel_miss = _prefetch_osm_fuel(cache_dir, all_tiles, offline=args.offline, dry_run=args.dry_run)
    print(f"  osm_fuel  : {fuel_tot} cells ({fuel_miss} uncached)")
    if args.dry_run:
        return 0
    chunk_sz = 64
    chunks = group_tiles_by_plan_cell(all_tiles, chunk_sz)
    all_tasks = [
        (f"chunk_{i + 1}", cache_dir, gzoom, buried, lamp_region, tiles)
        for i, tiles in enumerate(chunks)
    ]
    workers = max(1, min(workers, len(all_tasks)))
    print(f"  schedule  : {len(all_tasks)} chunks grouped by z14 plan cell, {workers} workers")
    t_start = time.perf_counter()
    done, hits, built, misses = 0, 0, 0, 0
    reused_n = [0]
    ctx = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=workers, mp_context=ctx,
        initializer=_worker_init_roads, initargs=(cache_dir, args.offline, roadsmod.ROADS_IN_GROUND),
    ) as pool:
        futs = {pool.submit(_worker_run_roads, t): t[0] for t in all_tasks}
        for fut in concurrent.futures.as_completed(futs):
            cname = futs[fut]
            res = fut.result()
            c_h = sum(1 for r in res if r[2] in ("hit", "reused"))
            reused_n[0] += sum(1 for r in res if r[2] == "reused")
            c_b = sum(1 for r in res if r[2] == "built")
            c_m = sum(1 for r in res if r[2] == "miss")
            done += len(res); hits += c_h; built += c_b; misses += c_m
            elapsed = time.perf_counter() - t_start
            rate = done / max(0.01, elapsed)
            eta = (total_tiles - done) / max(0.01, rate)
            print(f"  [{done}/{total_tiles}] {cname:12s}: {c_h} hit, {c_b} built, {c_m} miss | elapsed {elapsed:.1f}s | ETA {eta:.0f}s", flush=True)
    print(f"\nRoads done in {time.perf_counter() - t_start:.1f}s: {hits} hits ({reused_n[0]} copied from the older generation), {built} newly built, {misses} incomplete -> revisit/roadsg")
    _reuse_flag_note()
    return 0


def _reuse_flag_note():
    flag = os.environ.get("VILNIUS_REUSE_FLAG", "")
    if flag and os.path.exists(flag):
        with open(flag, encoding="utf-8") as f:
            first = f.readline().strip()
        print(f"  reuse: turned OFF during the run: a freshly built tile was not byte-identical to its old copy "
              f"({first}). The rest were built new.")


def _plan_reuse(args, cache_dir):
    """--reuse-unchanged: which older generation's road / far tiles may be copied (vilnius_cache_reuse.plan_reuse),
    into VILNIUS_REUSE_PLAN for the workers. Also notes this run's generation for later runs."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import vilnius_cache_reuse
    vilnius_cache_reuse.record_generation("prewarm")
    os.environ.pop("VILNIUS_REUSE_PLAN", None)
    if not getattr(args, "reuse_unchanged", False):
        return
    print("  reuse     : checking what changed since older runs (Vilnius data, settings, server code per layer)")
    try:
        plan = vilnius_cache_reuse.plan_reuse()
    except Exception as exc:
        print(f"  reuse     : off ({type(exc).__name__}: {exc})")
        return
    if plan:
        flag = os.path.join(vilnius_cache_reuse.store_dir(), f"carry_off_{os.getpid()}.txt")
        if os.path.exists(flag):
            os.remove(flag)
        os.environ["VILNIUS_REUSE_PLAN"] = json.dumps(plan)
        os.environ["VILNIUS_REUSE_FLAG"] = flag


FARFIN_PIECE = 128


def _run_farfin_mode(args, cache_dir: str, anchors: Sequence[Tuple[float, float]], workers: int, bbox: Tuple[float, float, float, float]) -> int:
    import dem as demmod
    import earthd
    import geodesy
    import heightmap
    levels = [int(x.strip()) for x in args.levels.split(",") if x.strip()]
    dem_obj = demmod.Dem(cache_dir)
    all_tasks = []
    total_tiles = 0
    first_q = None
    for aid, (alat, alon) in enumerate(anchors, 1):
        hm_zoom = demmod.zoom_for(alat, 1.25, demmod.FINE_ZOOM)
        q = earthd.survey_q(geodesy.EnuFrame(alat, alon), dem_obj, BLOCK_SIZE * heightmap.SQUARE)
        if first_q is None:
            first_q = q
        by_band = sample_farfin_tiles(alat, alon, bbox, levels, n_bands=workers)
        print(f"\nAnchor #{aid} ({alat:.2f}, {alon:.2f}) levels={levels}:")
        for bname, tiles in by_band.items():
            if args.limit > 0:
                rem = args.limit - total_tiles
                if rem <= 0:
                    break
                tiles = tiles[:rem]
            total_tiles += len(tiles)
            print(f"  {bname:24s}: {len(tiles):4d} far tiles")
            # Pieces of FARFIN_PIECE tiles, not one task per band: a band reported only when all of it was done,
            # so a cold run printed nothing for ~6 min and looked hung in Vilnius Studio (2026-12-17).
            for k in range(0, len(tiles), FARFIN_PIECE):
                all_tasks.append((aid, f"{bname}.{k // FARFIN_PIECE + 1}", cache_dir, alat, alon, hm_zoom, q,
                                  tiles[k:k + FARFIN_PIECE]))
    print(f"\nTotal planned farfin tiles (bbox={bbox}): {total_tiles}")
    if args.dry_run or total_tiles == 0:
        return 0
    t_start = time.perf_counter()
    reused_n = [0]
    done, hits, built, misses = 0, 0, 0, 0
    ctx = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=workers, mp_context=ctx,
        initializer=_worker_init_farfin, initargs=(cache_dir, args.offline),
    ) as pool:
        futs = {pool.submit(_worker_run_farfin, t): t[1] for t in all_tasks}
        for fut in concurrent.futures.as_completed(futs):
            bname = futs[fut]
            res = fut.result()
            c_h = sum(1 for r in res if r[3] in ("hit", "reused"))
            reused_n[0] += sum(1 for r in res if r[3] == "reused")
            c_b = sum(1 for r in res if r[3] == "built")
            c_m = sum(1 for r in res if r[3] == "miss")
            done += len(res); hits += c_h; built += c_b; misses += c_m
            elapsed = time.perf_counter() - t_start
            eta = (total_tiles - done) / max(0.01, done / max(0.01, elapsed))
            print(f"  [{done}/{total_tiles}] {bname:24s}: {c_h} hit, {c_b} built, {c_m} miss | elapsed {elapsed:.1f}s | ETA {eta:.0f}s", flush=True)
    print(f"\nFarfin done in {time.perf_counter() - t_start:.1f}s: {hits} hits ({reused_n[0]} copied from the older generation), {built} newly built, {misses} incomplete -> revisit/far+farfin")
    _reuse_flag_note()
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Pre-warm Vilnius highways, road geotiles, farfin, or whole city into cache.")
    ap.add_argument("--mode", choices=("highways", "city", "powerlines", "roads", "farfin", "all-lod2", "stations"), default="highways",
                    help="highways=8 corridors, city=blockcache grid, powerlines=HV cells (+10km), roads=z17 geotiles, farfin=far tiles, all-lod2=full vilnius_lod2+5km")
    ap.add_argument("--anchors", default="54.69:25.28",
                    help="Comma-separated anchor lat:lon list (snapped to 0.01 deg; default 54.69:25.28)")
    ap.add_argument("--corridors", default="all",
                    help=f"Comma-separated corridor names or 'all' ({', '.join(CORRIDORS.keys())})")
    ap.add_argument("--radius-km", type=float, default=8.0,
                    help="City mode half-width in km (default 8.0 -> 16x16 km urban core; 12.0 -> 24x24 km metro)")
    ap.add_argument("--bbox", default="",
                    help="Optional s,w,n,e bbox for roads/farfin/all-lod2 (default: vilnius_lod2 + 5 km)")
    ap.add_argument("--levels", default="-1,0,1,2",
                    help="Comma-separated FarGrid levels for farfin mode (default: -1,0,1,2)")
    ap.add_argument("--workers", type=int, default=None,
                    help="Worker processes (default: one per physical core, capped by free RAM; roads mode: up to one "
                         f"per logical CPU at {ROAD_WORKER_RAM_GB} GB free RAM each; max = logical CPUs)")
    ap.add_argument("--no-road-filter", action="store_true",
                    help="Roads mode: build every z17 tile of the bbox, also those far from any mapped road")
    ap.add_argument("--road-pad-m", type=float, default=ROAD_TILE_PAD_M,
                    help=f"Roads mode: keep tiles within this many metres of a mapped line (default {ROAD_TILE_PAD_M:.0f})")
    ap.add_argument("--step-m", type=int, default=128, help="Block grid step in metres (default 128)")
    ap.add_argument("--stride", type=int, default=None,
                    help="Grid stride multiplier of --step-m (default: 2=256m matching follow.lua M.GRID_512=256)")
    ap.add_argument("--offline", action="store_true", help="Offline mode (no network fetches)")
    ap.add_argument("--no-prefetch-powerlines", action="store_true",
                    help="Skip prefetching external z14 powerline infrastructure cells")
    ap.add_argument("--no-skip-cached", action="store_true", help="Rebuild even if already in blockcache")
    ap.add_argument("--limit", type=int, default=0, help="Max total blocks to process (for smoke tests)")
    ap.add_argument("--log-file", default="", help="Optional path to mirror console output to a log file")
    ap.add_argument("--no-stations", action="store_true", help="Skip the map's gas station / EV charger layers (roads, all-lod2)")
    ap.add_argument("--dry-run", action="store_true", help="Print plan & powerline cell stats without building")
    ap.add_argument("--reuse-unchanged", action="store_true",
                    default=os.environ.get("VILNIUS_REUSE_UNCHANGED", "").strip().lower() in ("1", "on", "yes", "true"),
                    help="Roads/farfin: copy an older run's tiles to the new keys for layers no code change reaches "
                         "(scripts/vilnius_cache_reuse.py; a few tiles are rebuilt first and must match byte for byte)")
    args = ap.parse_args()

    log_fp = None
    orig_stdout, orig_stderr = sys.stdout, sys.stderr
    if args.log_file:
        os.makedirs(os.path.dirname(os.path.abspath(args.log_file)), exist_ok=True)
        log_fp = open(args.log_file, "w", encoding="utf-8", buffering=1)
        sys.stdout = _Tee(orig_stdout, log_fp)
        sys.stderr = _Tee(orig_stderr, log_fp)

    try:
        return _run(args)
    except BaseException:
        # Print the traceback while stderr still tees into --log-file; otherwise Python prints it only after
        # the finally below has restored stderr, and the log just stops with no reason (Studio runs, 2026-12-17).
        import traceback
        traceback.print_exc()
        sys.stderr.flush()
        raise SystemExit(1)
    finally:
        sys.stdout, sys.stderr = orig_stdout, orig_stderr
        if log_fp is not None:
            log_fp.flush()
            log_fp.close()


def _run(args) -> int:
    apply_live_env()

    import dem as demmod
    import earthd
    import geodesy
    import heightmap
    import revisit
    import roads as roadsmod

    cache_dir = os.environ["BNGE_CACHE_DIR"]
    # One server run for all workers, as earthd sets before its pools start: without BNGE_PLAN_RUN
    # plancache.for_grader() returns None, so every worker planned every road cell itself (a cold
    # worker's first block spent ~15 s of its ~20 s there) and no plans reached the revisit cache.
    # Both variables are in blockcache._ENV_IGNORED, so block keys and outputs are unchanged.
    import plancache
    import xproc
    if not os.environ.get(plancache.RUN_ENV):
        plancache.start_run(cache_dir)
    os.environ.setdefault(xproc.RUN_ENV, f"{os.getpid()}.{int(time.time())}")
    # The DEM answer ledger (1.11.4, demledger.py), as earthd starts it before its pools: with a BNE_MT_ENDPOINT token
    # and no ledger every tokened elevation read is faulted, so nothing that read them (road specs, plans) is kept
    # and the same cell's specs are rebuilt on every call: one z14 grading cell ran 20+ min without finishing.
    import demledger
    demledger.start_for_env()
    anchors = parse_anchors(args.anchors)
    stride = args.stride if args.stride is not None else 2
    workers = default_workers() if args.workers is None else max(1, min(os.cpu_count() or 6, args.workers))

    print(f"=== Vilnius Blockcache Pre-Warmer (mode={args.mode}) ===")
    print(f"  cache_dir : {cache_dir}")
    print(f"  code_key  : {revisit.code_key()}  switches_key: {revisit.switches_key()}")
    if not args.dry_run:
        _plan_reuse(args, cache_dir)
    if args.mode != "powerlines":
        print(f"  anchors   : {anchors}  (15 km radius each)")
        print(f"  grid      : step={args.step_m * max(1, stride)}m (stride={stride})  workers={workers}  offline={args.offline}")

    # 1. Powerlines external infrastructure cell prefetch
    if args.mode in ("powerlines", "all-lod2") or not args.no_prefetch_powerlines:
        ext_tot, ext_miss = scan_external_powerline_cells(cache_dir, offline=args.offline, dry_run=args.dry_run)
        print(f"  powerlines: {ext_tot} external z14 infrastructure cells ({ext_miss} uncached)")
    if args.mode == "powerlines":
        return 0

    bbox = parse_bbox(args.bbox) if args.bbox else VILNIUS_LOD2_BBOX
    if args.mode == "stations":
        return _run_stations_mode(cache_dir, bbox, args.offline, args.dry_run)
    if args.mode in ("roads", "all-lod2") and not args.no_stations:
        _run_stations_mode(cache_dir, bbox, args.offline, args.dry_run)
    if args.mode == "roads":
        return _run_roads_mode(args, cache_dir, workers, bbox)
    if args.mode == "farfin":
        return _run_farfin_mode(args, cache_dir, anchors, workers, bbox)
    if args.mode == "all-lod2":
        print("\n--- [1/3] Road Geotiles (vilnius_lod2 + 5 km) ---")
        _run_roads_mode(args, cache_dir, workers, bbox)
        print("\n--- [2/3] Far-Field Tiles (farfin L-1..L2) ---")
        _run_farfin_mode(args, cache_dir, anchors, workers, bbox)
        print("\n--- [3/3] Blockcache Grid (256 m, 15.5 km radius) ---")
        args.mode = "city"
        args.radius_km = 15.5

    if args.mode == "highways":
        if args.corridors.strip().lower() == "all":
            corridor_names = list(CORRIDORS.keys())
        else:
            corridor_names = [c.strip() for c in args.corridors.split(",") if c.strip()]
            bad = [c for c in corridor_names if c not in CORRIDORS]
            if bad:
                print(f"Unknown corridor(s): {bad}. Valid: {list(CORRIDORS.keys())}", file=sys.stderr)
                return 2

    # 2. Plan blocks per anchor & section
    dem_obj = demmod.Dem(cache_dir)
    all_tasks = []
    total_blocks = 0
    for aid, (alat, alon) in enumerate(anchors, 1):
        hm_zoom = demmod.zoom_for(alat, 1.25, demmod.FINE_ZOOM)
        q = earthd.survey_q(geodesy.EnuFrame(alat, alon), dem_obj, BLOCK_SIZE * heightmap.SQUARE)
        if args.mode == "city":
            by_corr = sample_city_blocks(radius_km=args.radius_km, step_m=args.step_m, stride=stride, n_bands=workers)
        else:
            by_corr = sample_corridor_blocks(alat, alon, corridor_names, step_m=args.step_m, stride=stride)
        print(f"\nAnchor #{aid} ({alat:.2f}, {alon:.2f}) hm_zoom=z{hm_zoom} q=1/{round(1/q)}:")
        for cname, blks in by_corr.items():
            if args.limit > 0:
                rem = args.limit - total_blocks
                if rem <= 0:
                    break
                blks = blks[:rem]
            total_blocks += len(blks)
            print(f"  {cname:24s}: {len(blks):4d} blocks")
            all_tasks.append((aid, cname, alat, alon, hm_zoom, q, blks, not args.no_skip_cached))

    print(f"\nTotal planned blocks: {total_blocks}")
    if args.dry_run or total_blocks == 0:
        return 0

    t_start = time.perf_counter()
    done_blocks = 0
    hits = 0
    built = 0
    skip_cached = not args.no_skip_cached
    ctx = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=workers,
        mp_context=ctx,
        initializer=_worker_init,
        initargs=(cache_dir, args.offline, roadsmod.ROADS_IN_GROUND),
    ) as pool:
        # Phase 1: find the blocks already cached (all workers, a few ms a block), so phase 2
        # spreads only the real builds evenly instead of one corridor per worker.
        def probe(aid, alat, alon, hm_zoom, q, flat):
            n_probe = max(1, min(workers, len(flat) // 16))   # (~16+ blocks a probe job: spawns aren't free)
            jobs = [
                (aid, f"probe_{k + 1}", alat, alon, hm_zoom, q,
                 flat[(k * len(flat)) // n_probe:((k + 1) * len(flat)) // n_probe])
                for k in range(n_probe)
            ]
            got = set()
            for res in pool.map(_worker_probe, jobs):
                got.update((c, cx, cy) for c, cx, cy, hit in res if hit)
            return got

        def pieces(aid, alat, alon, hm_zoom, q, todo):
            sections: Dict[str, List[Tuple[float, float]]] = {}
            for cname, cx, cy in todo:
                sections.setdefault(cname, []).append((cx, cy))
            return [(aid, pname, alat, alon, hm_zoom, q, blks, False)
                    for pname, blks in split_pieces(list(sections.items()), workers)]

        def run_builds(tasks):
            nonlocal_counts = [0, 0]
            futs = {pool.submit(_worker_run_corridor, t): t[1] for t in tasks}
            for fut in concurrent.futures.as_completed(futs):
                cname = futs[fut]
                res = fut.result()
                c_hits = sum(1 for r in res if r[3] == "hit")
                c_built = sum(1 for r in res if r[3] == "built")
                c_sec = sum(r[4] for r in res)
                nonlocal_counts[0] += len(res)
                nonlocal_counts[1] += c_built
                done = done_blocks + nonlocal_counts[0]
                elapsed = time.perf_counter() - t_start
                rate = done / max(0.01, elapsed)
                eta = (total_blocks - done) / max(0.01, rate)
                print(
                    f"  [{done}/{total_blocks}] {cname:24s}: "
                    f"{c_hits} hit, {c_built} built ({c_sec:.1f}s worker) | "
                    f"elapsed {elapsed:.1f}s | ETA {eta:.0f}s",
                    flush=True,
                )
            return nonlocal_counts

        build_tasks = []
        retry_of: Dict[int, tuple] = {}
        by_anchor: Dict[int, list] = {}
        for t in all_tasks:
            by_anchor.setdefault(t[0], []).append(t)
        for aid, tasks in by_anchor.items():
            _, _, alat, alon, hm_zoom, q, _, _ = tasks[0]
            flat = [(t[1], cx, cy) for t in tasks for cx, cy in t[6]]
            if skip_cached:
                t_probe = time.perf_counter()
                cached = probe(aid, alat, alon, hm_zoom, q, flat)
                todo = [b for b in flat if b not in cached]
                hits += len(cached)
                done_blocks += len(cached)
                print(f"  probe     : {len(cached)}/{len(flat)} already cached, {len(todo)} to build "
                      f"({time.perf_counter() - t_probe:.1f}s)", flush=True)
            else:
                todo = flat
            build_tasks += pieces(aid, alat, alon, hm_zoom, q, todo)
            retry_of[aid] = (alat, alon, hm_zoom, q, todo)

        n_done, n_built = run_builds(build_tasks)
        done_blocks += n_done
        built += n_built

        # Phase 3: a block whose build read something short (a plan cell another worker was
        # still making, a fetch that failed) is built but not kept. Rebuild those once: by then
        # the plans they waited on are in the shared run, and the rebuild keeps them.
        if skip_cached:
            retry_tasks, retry_n = [], 0
            for aid, (alat, alon, hm_zoom, q, todo) in retry_of.items():
                if not todo:
                    continue
                kept = probe(aid, alat, alon, hm_zoom, q, todo)
                again = [b for b in todo if b not in kept]
                retry_n += len(again)
                retry_tasks += pieces(aid, alat, alon, hm_zoom, q, again)
            if retry_n:
                print(f"  retry     : {retry_n} built block(s) were not kept (short inputs), building again", flush=True)
                total_blocks += retry_n
                n_done, n_built = run_builds(retry_tasks)
                done_blocks += n_done
                still = 0
                for aid, (alat, alon, hm_zoom, q, todo) in retry_of.items():
                    if todo:
                        still += len(todo) - len(probe(aid, alat, alon, hm_zoom, q, todo))
                if still:
                    print(f"  [warn] {still} block(s) still not kept: their inputs are missing or failing "
                          f"(run again online, or check beamng.log)", flush=True)

    total_s = time.perf_counter() - t_start
    print(f"\nDone in {total_s:.1f}s: {hits} cache hits, {built} newly built -> {os.path.join(cache_dir, 'blocks')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
