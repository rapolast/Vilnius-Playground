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
    os.environ["BNGE_BLOCKCACHE_MB"] = "4000"
    os.environ["BNGE_MAX_RAM_GB"] = "24"

    if SERVER_DIR not in sys.path:
        sys.path.insert(0, SERVER_DIR)

    import vilnius_earthd
    os.environ.setdefault("BNE_LT_SPEED_SEASON", vilnius_earthd.lt_speed_season())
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
        True,   # airports
        True,   # sea
        0,      # nice
        roads_in_ground,
        True,   # gas_stations
        "europe",
    )


def _worker_run_corridor(
    task: Tuple[int, str, float, float, int, float, List[Tuple[float, float]], bool]
) -> List[Tuple[str, float, float, str, float]]:
    aid, corridor_name, anchor_lat, anchor_lon, hm_zoom, q, blocks, skip_cached = task
    import blockcache
    import blockworker
    import geodesy
    import heightmap

    results = []
    tmp_dir = tempfile.mkdtemp(prefix=f"bnge_prewarm_{corridor_name}_")
    try:
        frame = geodesy.EnuFrame(anchor_lat, anchor_lon)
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
        ws = s.surface is not None

        for idx, (cx, cy) in enumerate(blocks):
            t0 = time.perf_counter()
            if skip_cached:
                bc = blockcache.begin(
                    s.cache_dir, frame, hm_zoom, cx, cy, BLOCK_SIZE, q,
                    setting, getattr(s, "md", None), s.surface, heightmap.ChunkCache(), probe=True,
                )
                if bc is not None:
                    try:
                        if bc._read(bc.block_key, None, bc.disk, ws) is not None:
                            results.append((corridor_name, cx, cy, "hit", time.perf_counter() - t0))
                            continue
                    finally:
                        import revisit
                        revisit.end(bc.scope)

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


def sample_road_geotiles(bbox: Tuple[float, float, float, float], n_bands: int = 4) -> Dict[str, List[Tuple[int, int]]]:
    """Enumerate all z17 (geotiles.Z) (gx, gy) road geotiles covering bbox, split into bands."""
    import geotiles
    s, w, n, e = bbox
    x0, y0 = geotiles.tile_of(n, w)
    x1, y1 = geotiles.tile_of(s, e)
    xmin, xmax = min(x0, x1), max(x0, x1)
    ymin, ymax = min(y0, y1), max(y0, y1)
    rows: List[List[Tuple[int, int]]] = []
    for r_idx, gy in enumerate(range(ymin, ymax + 1)):
        row = [(gx, gy) for gx in range(xmin, xmax + 1)]
        if r_idx % 2 == 1:
            row.reverse()
        rows.append(row)
    n_bands = max(1, min(n_bands, len(rows)))
    out: Dict[str, List[Tuple[int, int]]] = {}
    for b in range(n_bands):
        i0 = (b * len(rows)) // n_bands
        i1 = ((b + 1) * len(rows)) // n_bands
        tiles = [pt for r in rows[i0:i1] for pt in r]
        if tiles:
            out[f"roads_band_{b + 1}"] = tiles
    return out


def _worker_init_roads(cache_dir: str, offline: bool, roads_in_ground: bool) -> None:
    apply_live_env()
    import logging
    import blockworker
    blockworker.init(
        cache_dir, offline, True, True, True, True, None,
        logging.WARNING, True, True, 0, roads_in_ground, False, True,
    )


def _worker_run_roads(task) -> List[Tuple[int, int, str, float]]:
    band_name, cache_dir, gzoom, tiles = task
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
                tile_key, gzoom, True, False, False, True, 0.0, None, "LT",
                pole_profile=None, models_dir=os.path.dirname(scratch),
                de_junctions=False, towns_on=True, wear=None,
            )
            if revisit.has(cache_dir, "roadsg", k):
                out.append((gx, gy, "hit", time.perf_counter() - t0))
                continue
            got = blockworker.prebuild_geo(
                gx, gy, gzoom, scratch, True, False, False, True, 0.0, None, "LT",
                "/temp/beamngEarth/areas_scratch", pole_profile=None,
                wait_gaps=True, de_junctions=False, towns_on=True, wear=None,
            )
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
        logging.WARNING, True, True, 0, False, False, False,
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
            built, got = blockworker.far_tile(aid, alat, alon, tile, hm_zoom, q, hm_zoom, True, layout, tex)
            try:
                if os.path.exists(tex_path):
                    os.remove(tex_path)
            except OSError:
                pass
            out.append((lvl, ix, iy, "built" if got is not None else "miss", time.perf_counter() - t0))
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    return out


def _run_roads_mode(args, cache_dir: str, workers: int, bbox: Tuple[float, float, float, float]) -> int:
    import dem as demmod
    import roads as roadsmod
    by_band = sample_road_geotiles(bbox, n_bands=workers)
    gzoom = demmod.zoom_for(0.5 * (bbox[0] + bbox[2]), 1.25, demmod.FINE_ZOOM)
    all_tasks = []
    total_tiles = 0
    for bname, tiles in by_band.items():
        if args.limit > 0:
            rem = args.limit - total_tiles
            if rem <= 0:
                break
            tiles = tiles[:rem]
        total_tiles += len(tiles)
        print(f"  {bname:24s}: {len(tiles):4d} z17 road geotiles")
        all_tasks.append((bname, cache_dir, gzoom, tiles))
    print(f"\nTotal planned road geotiles (bbox={bbox}): {total_tiles}")
    if args.dry_run or total_tiles == 0:
        return 0
    t_start = time.perf_counter()
    done, hits, built, misses = 0, 0, 0, 0
    ctx = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=workers, mp_context=ctx,
        initializer=_worker_init_roads, initargs=(cache_dir, args.offline, roadsmod.ROADS_IN_GROUND),
    ) as pool:
        futs = {pool.submit(_worker_run_roads, t): t[0] for t in all_tasks}
        for fut in concurrent.futures.as_completed(futs):
            bname = futs[fut]
            res = fut.result()
            c_h = sum(1 for r in res if r[2] == "hit")
            c_b = sum(1 for r in res if r[2] == "built")
            c_m = sum(1 for r in res if r[2] == "miss")
            done += len(res); hits += c_h; built += c_b; misses += c_m
            elapsed = time.perf_counter() - t_start
            print(f"  [{done}/{total_tiles}] {bname:24s}: {c_h} hit, {c_b} built, {c_m} miss | elapsed {elapsed:.1f}s", flush=True)
    print(f"\nRoads done in {time.perf_counter() - t_start:.1f}s: {hits} hits, {built} newly built, {misses} incomplete -> revisit/roadsg")
    return 0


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
            all_tasks.append((aid, bname, cache_dir, alat, alon, hm_zoom, q, tiles))
    print(f"\nTotal planned farfin tiles (bbox={bbox}): {total_tiles}")
    if args.dry_run or total_tiles == 0:
        return 0
    t_start = time.perf_counter()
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
            c_h = sum(1 for r in res if r[3] == "hit")
            c_b = sum(1 for r in res if r[3] == "built")
            c_m = sum(1 for r in res if r[3] == "miss")
            done += len(res); hits += c_h; built += c_b; misses += c_m
            elapsed = time.perf_counter() - t_start
            print(f"  [{done}/{total_tiles}] {bname:24s}: {c_h} hit, {c_b} built, {c_m} miss | elapsed {elapsed:.1f}s", flush=True)
    print(f"\nFarfin done in {time.perf_counter() - t_start:.1f}s: {hits} hits, {built} newly built, {misses} incomplete -> revisit/far+farfin")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Pre-warm Vilnius highways, road geotiles, farfin, or whole city into cache.")
    ap.add_argument("--mode", choices=("highways", "city", "powerlines", "roads", "farfin", "all-lod2"), default="highways",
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
    ap.add_argument("--workers", type=int, default=4, help="Worker processes (1..6, default 4)")
    ap.add_argument("--step-m", type=int, default=128, help="Block grid step in metres (default 128)")
    ap.add_argument("--stride", type=int, default=None,
                    help="Grid stride multiplier of --step-m (default: 2=256m matching follow.lua M.GRID_512=256)")
    ap.add_argument("--offline", action="store_true", help="Offline mode (no network fetches)")
    ap.add_argument("--no-prefetch-powerlines", action="store_true",
                    help="Skip prefetching external z14 powerline infrastructure cells")
    ap.add_argument("--no-skip-cached", action="store_true", help="Rebuild even if already in blockcache")
    ap.add_argument("--limit", type=int, default=0, help="Max total blocks to process (for smoke tests)")
    ap.add_argument("--log-file", default="", help="Optional path to mirror console output to a log file")
    ap.add_argument("--dry-run", action="store_true", help="Print plan & powerline cell stats without building")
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
    anchors = parse_anchors(args.anchors)
    stride = args.stride if args.stride is not None else 2
    workers = max(1, min(6, args.workers))

    print(f"=== Vilnius Blockcache Pre-Warmer (mode={args.mode}) ===")
    print(f"  cache_dir : {cache_dir}")
    print(f"  code_key  : {revisit.code_key()}  switches_key: {revisit.switches_key()}")
    if args.mode != "powerlines":
        print(f"  anchors   : {anchors}  (15 km radius each)")
        print(f"  grid      : step={args.step_m * max(1, stride)}m (stride={stride})  workers={workers}  offline={args.offline}")

    # 1. Powerlines external infrastructure cell prefetch
    if args.mode in ("powerlines", "all-lod2") or not args.no_prefetch_powerlines:
        ext_tot, ext_miss = scan_external_powerline_cells(cache_dir, offline=args.offline, dry_run=args.dry_run)
        print(f"  powerlines: {ext_tot} external z14 infrastructure cells ({ext_miss} uncached)")
    if args.mode == "powerlines":
        return 0

    bbox = parse_bbox(args.bbox) if args.bbox else VILNIUS_LOD2_PLUS_5KM_BBOX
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
    ctx = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=workers,
        mp_context=ctx,
        initializer=_worker_init,
        initargs=(cache_dir, args.offline, roadsmod.ROADS_IN_GROUND),
    ) as pool:
        futs = {pool.submit(_worker_run_corridor, t): t[1] for t in all_tasks}
        for fut in concurrent.futures.as_completed(futs):
            cname = futs[fut]
            res = fut.result()
            c_hits = sum(1 for r in res if r[3] == "hit")
            c_built = sum(1 for r in res if r[3] == "built")
            c_sec = sum(r[4] for r in res)
            done_blocks += len(res)
            hits += c_hits
            built += c_built
            elapsed = time.perf_counter() - t_start
            rate = done_blocks / max(0.01, elapsed)
            eta = (total_blocks - done_blocks) / max(0.01, rate)
            print(
                f"  [{done_blocks}/{total_blocks}] {cname:24s}: "
                f"{c_hits} hit, {c_built} built ({c_sec:.1f}s worker) | "
                f"elapsed {elapsed:.1f}s | ETA {eta:.0f}s",
                flush=True,
            )

    total_s = time.perf_counter() - t_start
    print(f"\nDone in {total_s:.1f}s: {hits} cache hits, {built} newly built -> {os.path.join(cache_dir, 'blocks')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
