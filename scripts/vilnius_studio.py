"""Vilnius Studio: one window for the BeamNG.Earth Vilnius bake, build, QC, sync and launch work.

Run with the project venv (venv\\Scripts\\pythonw.exe), or launch_vilnius_studio.bat in the install root.

Everything the window offers is read from the codebase at start, not assumed:
- the pre-warmer's flags, modes and corridor names come from prewarm_vilnius_highways.py's own argparse (ast);
  each --mode only shows the flags that mode reads (MODE_FLAGS, checked against _run()).
- the cache badge compares the live revisit code_key / switches_key and blockcache code id (computed by the venv
  exactly as the pre-warmer does) with what cache/revisit/where/*.tsv, cache/blocks/*/*.latest.json and
  cache/revisit/generations.json hold.
- map pins and footprint come from the installed vilnius_lod2 chunks_manifest.json and landmarks_manifest.json;
  the green coverage comes from the revisit "where" sidecar (cached road geotiles carry their box there; terrain
  block files are content-hashed and carry no place).
- the Landmarks & Props list holds the known builders plus every scripts/qc_*.py, scripts/build_*.py and
  scripts/vilnius_sync_*.py found on disk.

Offline helpers only: nothing here edits server code, cache keys or BNE_*/BNGE_* variables of the GUI process.
"""
from __future__ import annotations

import ast
import base64
import collections
import ctypes
import datetime
import json
import math
import os
import queue
import re
import socket
import subprocess
import sys
import threading
import time
import tkinter as tk
from dataclasses import dataclass, field
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Callable

try:
    import winsound
except ImportError:  # (not Windows: no beeps)
    winsound = None


# =============================================================================
# Constants & Domain Metadata
# =============================================================================

APP_TITLE = "BeamNG.Earth — Vilnius Studio"
APP_VERSION = "2.0"

CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
DETACHED_PROCESS = getattr(subprocess, "DETACHED_PROCESS", 0)

# Fallbacks only: the real values are read from prewarm_vilnius_highways.py / chunks_manifest.json at start.
VILNIUS_LOD2_BBOX = (54.5749, 25.0232, 54.8084, 25.4817)
VILNIUS_CORE_BBOX = (54.6200, 25.1700, 54.7500, 25.3900)
VILNIUS_PLUS5_BBOX = (54.5300, 24.9455, 54.8533, 25.5594)
MAX_ANCHOR_DIST_M = 15500.0
DEFAULT_ANCHOR = "54.69:25.28"
DEFAULT_UNPACKED_MOD = r"K:\SteamLibrary\steamapps\common\beamNG.drive.mods\current\mods\unpacked\beamng_earth"
DEFAULT_BLENDER = r"C:\Program Files\Blender Foundation\Blender 3.2\blender.exe"
EARTHD_PORT = 20560                     # matches run_vilnius.bat --port (outside WinNAT 47607-48037)

# vilnius_landmark_models / vilniuslod2.lua grid origin (grid metres <-> lat/lon)
ORIGIN_LAT, ORIGIN_LON, R_EARTH = 54.687157, 25.279652, 6378137.0

# Viewport bounds for the interactive Vilnius map
MAP_BOUNDS = (54.525, 24.935, 54.855, 25.565)  # s, w, n, e

CORRIDORS = [
    ("vakarinis_aplinkkelis", "Vakarinis aplinkkelis (West Bypass)"),
    ("gelezinio_vilko", "Geležinio Vilko g. (Central Arterial)"),
    ("ozo_kareiviu", "Ozo / Kareivių g. (North Crosstown)"),
    ("ukmerges_a2", "Ukmergės g. / A2 (NW Highway)"),
    ("savanoriu_a1", "Savanorių pr. / A1 (SW Highway)"),
    ("moletu_a14", "Molėtų pl. / A14 (North Highway)"),
    ("a3_tukstantmecio_oslo", "A3 / Tūkstantmečio / Oslo g."),
    ("nemencines_antakalnio", "Nemenčinės pl. / Antakalnio g."),
]

# Schematic background only (river, corridor sketches, district names); bake areas and data overlays are real.
NERIS_RIVER = [
    (54.770, 25.360), (54.748, 25.322), (54.725, 25.308), (54.706, 25.304),
    (54.693, 25.288), (54.691, 25.268), (54.687, 25.245), (54.677, 25.236),
    (54.670, 25.222), (54.656, 25.195), (54.644, 25.158), (54.658, 25.125),
    (54.674, 25.095), (54.685, 25.050),
]

CORRIDOR_PATHS: dict[str, list[tuple[float, float]]] = {
    "vakarinis_aplinkkelis": [(54.648, 25.218), (54.674, 25.215), (54.702, 25.216), (54.726, 25.228)],
    "gelezinio_vilko": [(54.645, 25.265), (54.678, 25.262), (54.705, 25.268), (54.738, 25.276)],
    "ozo_kareiviu": [(54.712, 25.228), (54.714, 25.268), (54.716, 25.304), (54.716, 25.332)],
    "ukmerges_a2": [(54.700, 25.265), (54.724, 25.236), (54.756, 25.212), (54.798, 25.182)],
    "savanoriu_a1": [(54.676, 25.256), (54.661, 25.218), (54.646, 25.162), (54.664, 25.092), (54.675, 25.035)],
    "moletu_a14": [(54.738, 25.276), (54.772, 25.266), (54.805, 25.256)],
    "a3_tukstantmecio_oslo": [(54.663, 25.216), (54.663, 25.265), (54.661, 25.318), (54.640, 25.375), (54.618, 25.430)],
    "nemencines_antakalnio": [(54.693, 25.304), (54.720, 25.320), (54.752, 25.360), (54.782, 25.412)],
}

DISTRICT_LABELS = [
    (54.682, 25.286, "Senamiestis"),
    (54.702, 25.276, "Šnipiškės"),
    (54.672, 25.206, "Lazdynai"),
    (54.718, 25.298, "Žirmūnai"),
    (54.708, 25.326, "Antakalnis"),
    (54.735, 25.225, "Pašilaičiai"),
    (54.706, 25.182, "Pilaitė"),
    (54.642, 25.278, "Naujininkai"),
    (54.635, 25.390, "N. Vilnia"),
]

# Which pre-warmer flags each --mode actually reads (prewarm_vilnius_highways._run and its helpers):
#   highways : anchors, stride, corridors              (block grid along the corridors)
#   city     : anchors, stride, radius-km              (block grid +-radius around each anchor)
#   all-lod2 : bbox (roads + farfin), levels (farfin), anchors + stride (city part; radius forced to 15.5 km)
#   roads    : bbox                                    (z17 geotiles; anchor-independent)
#   farfin   : anchors, bbox, levels
#   powerlines: none (external z14 cells only)
#   stations : bbox                                    (the map's fuel / EV charger layers per z14 cell)
MODE_FLAGS: dict[str, set[str]] = {
    "highways": {"anchors", "stride", "corridors"},
    "city": {"anchors", "stride", "radius-km"},
    "all-lod2": {"anchors", "stride", "bbox", "levels"},
    "roads": {"bbox"},
    "farfin": {"anchors", "bbox", "levels"},
    "powerlines": set(),
    "stations": {"bbox"},
}
COMMON_FLAGS = {"mode", "workers", "log-file", "offline", "dry-run"}
STUDIO_FLAGS = sorted(COMMON_FLAGS | set().union(*MODE_FLAGS.values()))

BAKE_PRESETS = {
    "Core Urban Vilnius (14x14 km | Fast ~15-20m)": {
        "mode": "all-lod2",
        "stride": "2",
        "bbox": "54.6200,25.1700,54.7500,25.3900",
        "radius_km": "7",
        "levels": "-1,0,1,2",
        "corridors": [],
        "desc": "Road geotiles + farfin for the core box, then the 256 m block grid (15.5 km around the anchor).",
    },
    "Full Vilnius LoD2 (26x29 km | Full Metro)": {
        "mode": "all-lod2",
        "stride": "2",
        "bbox": "54.5749,25.0232,54.8084,25.4817",
        "radius_km": "12",
        "levels": "-1,0,1,2",
        "corridors": [],
        "desc": "Full vilnius_lod2 footprint (roads + farfin + 256 m stride-2 blocks). Best run unattended.",
    },
    "All 8 Major Highways (256 m blocks)": {
        "mode": "highways",
        "stride": "2",
        "bbox": "",
        "radius_km": "8",
        "levels": "-1,0,1,2",
        "corridors": [c[0] for c in CORRIDORS],
        "desc": "Every 256 m block (stride 2, the live follow.lua grid) along all 8 Vilnius highways & ring roads.",
    },
    "West & Ring Roads Only": {
        "mode": "highways",
        "stride": "2",
        "bbox": "",
        "radius_km": "8",
        "levels": "-1,0,1,2",
        "corridors": ["vakarinis_aplinkkelis", "savanoriu_a1", "ukmerges_a2", "a3_tukstantmecio_oslo"],
        "desc": "Vakarinis aplinkkelis, Savanorių/A1, Ukmergės/A2, and A3/Oslo corridors.",
    },
    "Central & North Arterials Only": {
        "mode": "highways",
        "stride": "2",
        "bbox": "",
        "radius_km": "8",
        "levels": "-1,0,1,2",
        "corridors": ["gelezinio_vilko", "ozo_kareiviu", "moletu_a14", "nemencines_antakalnio"],
        "desc": "Geležinio Vilko, Ozo/Kareivių, Molėtų/A14, and Nemenčinės/Antakalnio corridors.",
    },
    "Whole Urban City Blocks (16x16 km radius)": {
        "mode": "city",
        "stride": "2",
        "bbox": "",
        "radius_km": "8",
        "levels": "-1,0,1,2",
        "corridors": [],
        "desc": "Terrain & prop blocks within ±8 km around the anchor (no road geotile sweep).",
    },
    "Road Geotiles Only (Vilnius LoD2)": {
        "mode": "roads",
        "stride": "2",
        "bbox": "54.5749,25.0232,54.8084,25.4817",
        "radius_km": "8",
        "levels": "-1,0,1,2",
        "corridors": [],
        "desc": "Anchor-independent z17 road/building/sign geotiles for the box. Re-bake this after server/*.py edits.",
    },
    "Far-Field Tiles (farfin L-1..L2)": {
        "mode": "farfin",
        "stride": "2",
        "bbox": "54.5749,25.0232,54.8084,25.4817",
        "radius_km": "8",
        "levels": "-1,0,1,2",
        "corridors": [],
        "desc": "Anchor-local distant horizon shapes and textures.",
    },
    "HV Powerlines Only (~25s)": {
        "mode": "powerlines",
        "stride": "2",
        "bbox": "",
        "radius_km": "8",
        "levels": "-1,0,1,2",
        "corridors": [],
        "desc": "External z14 high-voltage powerline cells across vilnius_lod2 + 10 km.",
    },
}

# Road geotiles / farfin:  "[12/345] chunk_3 : 4 hit, 2 built, 0 miss | elapsed ..."
# Blocks:                  "[12/345] piece_2 : 4 hit, 2 built (8.1s worker) | elapsed ..."   (no miss field)
PROGRESS_RE = re.compile(
    r"\[(\d+)/(\d+)\]\s+(\S+)\s*:\s*(\d+)\s+hit,\s*(\d+)\s+built(?:\s*\([^)]*\))?(?:,\s*(\d+)\s+miss)?"
)
PROBE_RE = re.compile(r"probe\s*:\s*(\d+)/(\d+)\s+already cached")
STAGE_RE = re.compile(r"^---\s*(\[\d+/\d+\].*?)\s*---")
PLAN_RES = [
    ("blocks", re.compile(r"Total planned blocks:\s*(\d+)")),
    ("road geotiles", re.compile(r"Total planned road geotiles[^:]*:\s*(\d+)")),
    ("farfin tiles", re.compile(r"Total planned farfin tiles[^:]*:\s*(\d+)")),
    ("powerline cells", re.compile(r"powerlines:\s*(\d+)\s+external")),
]

# Mod sync: robocopy never copies these into the game's unpacked mod. A .png is excluded only when a .dds of the same
# name sits beside it (a texconv intermediate): terrain and UI .png files are real game assets and must still sync.
SYNC_EXCLUDE_DIRS = ["__pycache__", ".git", ".vs", ".idea", ".pytest_cache"]
SYNC_EXCLUDE_FILES = ["*.bak", "*.bak*", "*.pyc", "*.pyo", "*.tmp", "*.orig", "*.rej", "*.blend1",
                      "Thumbs.db", "desktop.ini", "*~"]


@dataclass
class AssetAction:
    key: str
    title: str
    category: str
    rel_script: str                    # relative to the BeamNG.Earth repo
    description: str
    affects_code_key: bool = False
    args: list[str] = field(default_factory=list)   # placeholders: {root} {repo} {mod} {mod_src}
    runner: str = "python"             # python | blender
    env: dict[str, str] = field(default_factory=dict)
    confirm: str = ""                  # asked before every run
    landmark_id: str = ""              # landmarks_manifest.json id it builds
    note: str = ""                     # shown under the description
    runnable: bool = True              # False: discovered script that needs args we can't guess


ASSET_ACTIONS: list[AssetAction] = [
    AssetAction("three_crosses", "Three Crosses Monument (Trys kryžiai)", "Hero Landmarks",
                "scripts/build_three_crosses.py",
                "Builds three_crosses.cdae + 4 DDS, checks them, then copies them into the unpacked mod.",
                landmark_id="three_crosses"),
    AssetAction("gediminas", "Gediminas Hilltop & Tower", "Hero Landmarks",
                "scripts/build_gediminas_hilltop.py",
                "Builds & encodes landmarks/gediminas_hilltop.cdae.", landmark_id="gediminas_hilltop"),
    AssetAction("belltower", "Cathedral Belltower", "Hero Landmarks",
                "scripts/build_cathedral_belltower.py",
                "Builds & encodes landmarks/cathedral_belltower.cdae + DDS.", landmark_id="cathedral_belltower"),
    AssetAction("pass2_lm", "Pass 2 Custom Landmarks", "Hero Landmarks",
                "scripts/build_pass2_landmarks.py",
                "Builds Pass 2 landmark .cdae meshes & updates chunk hides."),
    AssetAction("lt_props", "Lithuanian Street Props (.dae)", "Street Props & Mapillary",
                "tools/build_lt_props.py",
                "Procedural bne_ltp_* meshes (hydrants, JUDU meters, banners, signs, bins) into the mod source.",
                runner="blender",
                args=["--shapes", "{mod_src}/levels/beamng_earth/art/shapes/beamngEarth/lt_props",
                      "--previews", "{repo}/tmp/previews/street_props", "--keep-sheet"],
                confirm="Runs Blender headless with --keep-sheet. It needs Pillow for Python 3.10 on PYTHONPATH, "
                        "and the PNG sheets still need texconv to DDS afterwards. Continue?",
                note="Blender 3.2 (set in Settings); then texconv the sheets and run 'Sync Street Props'."),
    AssetAction("mapillary", "Mapillary Points & Signs Export", "Street Props & Mapillary",
                "scripts/fetch_vilnius_mapillary.py",
                "Refreshes the Vilnius Mapillary street features (network). Its data is in the road key.",
                affects_code_key=True),
    AssetAction("night_maps", "Night Window Maps (live chunks)", "LoD2 & Visuals",
                "scripts/vilnius_night_maps_live.py",
                "Per-chunk _e.dds window masks from the installed .cdae chunks (no Blender, no re-bake).",
                env={"BNE_VILNIUS_ROOT": "{root}"}),
    AssetAction("lod2_tex", "Bake Vilnius LoD2 Textures (one chunk)", "LoD2 & Visuals",
                "scripts/bake_vilnius_lod2_textures.py",
                "Cycles raycast facade bake of one chunk (script default chunk 3,-2).",
                runner="blender",
                confirm="This Blender bake rewrites the chunk's textures and drops hand fixes made after the last "
                        "bake (tunnel clips, embankment crops, cdae compile, 1024 atlases). Continue?",
                note="Blender; for night windows prefer 'Night Window Maps'."),
    AssetAction("map_coverage", "Map Coverage Outline", "LoD2 & Visuals",
                "scripts/build_map_coverage.py",
                "Rebuilds mapcoverage.js (the blue Vilnius outline on the world map) after zone/chunk changes."),
    AssetAction("sync_props", "Sync Street Props", "Official Mod Sync",
                "scripts/vilnius_sync_props.py",
                "Copies the street furniture kit + catalog into the unpacked mod (run_vilnius.bat does this too).",
                args=["--mod", "{mod}"]),
    AssetAction("sync_signs", "Sync KET Signs", "Official Mod Sync",
                "scripts/vilnius_sync_signs.py",
                "Copies the KET sign models + catalog into the unpacked mod.", args=["--mod", "{mod}"]),
    AssetAction("sync_ads", "Sync Billboards", "Official Mod Sync",
                "scripts/vilnius_sync_ads.py",
                "Copies the Vilnius billboard models + catalog into the unpacked mod.", args=["--mod", "{mod}"]),
    AssetAction("mod_check", "Vilnius Patch Check", "Official Mod Sync",
                "scripts/vilnius_mod_check.py",
                "Checks the Vilnius patches are still in BeamNG.Earth's files and keeps the hook files in the mod.",
                args=["--mod", "{mod}"]),
    AssetAction("qc_clearance", "QC: Road Assets Clearance", "Quality Control",
                "scripts/qc_road_assets_clearance.py",
                "Verifies zero carriageway clearance violations for props & signs."),
    AssetAction("qc_landmarks", "QC: Landmark Meshes", "Quality Control",
                "scripts/qc_landmark_meshes.py",
                "Verifies chunk .dae integrity, bounds, and material bindings.",
                args=["--no-previews"],
                note="Known: its default chunk list names .dae files that are .cdae now, so it can fail on those."),
]

QC_DEFAULT_KEYS = ("qc_clearance", "qc_landmarks")


# =============================================================================
# Codebase readers (ast / manifests / cache)
# =============================================================================

def _lit(node: ast.AST):
    try:
        return ast.literal_eval(node)
    except Exception:
        return None


def load_prewarm_spec(script: Path) -> dict:
    """The pre-warmer's real CLI: {flags: {name: {choices, type, default, action}}, corridors, lod2_bbox,
    max_anchor_dist_m}, read from its source with ast (nothing is imported or run)."""
    spec: dict = {"flags": {}, "corridors": [], "lod2_bbox": None, "max_anchor_dist_m": None, "ok": False}
    try:
        tree = ast.parse(script.read_text(encoding="utf-8", errors="replace"))
    except (OSError, SyntaxError) as exc:
        spec["error"] = f"{type(exc).__name__}: {exc}"
        return spec
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument":
            if not node.args or not isinstance(node.args[0], ast.Constant):
                continue
            name = str(node.args[0].value)
            if not name.startswith("--"):
                continue
            info = {}
            for kw in node.keywords:
                if kw.arg in ("choices", "default", "action"):
                    info[kw.arg] = _lit(kw.value)
                elif kw.arg == "type" and isinstance(kw.value, ast.Name):
                    info["type"] = kw.value.id
            spec["flags"][name[2:]] = info
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for t in targets:
                if not isinstance(t, ast.Name) or node.value is None:
                    continue
                if t.id == "CORRIDORS" and isinstance(node.value, ast.Dict):
                    spec["corridors"] = [_lit(k) for k in node.value.keys if k is not None]
                elif t.id == "VILNIUS_LOD2_BBOX":
                    spec["lod2_bbox"] = _lit(node.value)
                elif t.id == "MAX_ANCHOR_DIST_M":
                    spec["max_anchor_dist_m"] = _lit(node.value)
    spec["ok"] = bool(spec["flags"])
    return spec


def audit_prewarm_spec(spec: dict) -> list[str]:
    """Mismatches between the studio's flag model and the pre-warmer's argparse (empty list = all good)."""
    problems = []
    if not spec.get("ok"):
        return [f"could not read the pre-warmer's argparse ({spec.get('error', 'no add_argument found')})"]
    flags = spec["flags"]
    for f in STUDIO_FLAGS:
        if f not in flags:
            problems.append(f"--{f} is used by the studio but not defined by the pre-warmer")
    real_modes = set(flags.get("mode", {}).get("choices") or ())
    if real_modes and real_modes != set(MODE_FLAGS):
        problems.append(f"--mode choices differ: script {sorted(real_modes)} vs studio {sorted(MODE_FLAGS)}")
    for f in ("offline", "dry-run"):
        if f in flags and flags[f].get("action") != "store_true":
            problems.append(f"--{f} is no longer a store_true switch")
    real_c = set(spec.get("corridors") or ())
    ours = {c[0] for c in CORRIDORS}
    if real_c and real_c != ours:
        problems.append(f"corridor names differ: missing {sorted(real_c - ours)}, unknown {sorted(ours - real_c)}")
    return problems


def grid_to_latlon(x: float, y: float) -> tuple[float, float]:
    lat = ORIGIN_LAT + math.degrees(y / R_EARTH)
    lon = ORIGIN_LON + math.degrees(x / (R_EARTH * math.cos(math.radians(ORIGIN_LAT))))
    return lat, lon


def lod2_dir(mod_unpacked: Path) -> Path:
    return mod_unpacked / "levels" / "beamng_earth" / "art" / "shapes" / "vilnius_lod2"


def load_lod2_data(mod_unpacked: Path) -> dict:
    """Installed chunk footprint (lat/lon boxes + bounds) and landmark pins from the unpacked mod's manifests."""
    out: dict = {"chunks": [], "bounds": None, "landmarks": [], "zones": [], "errors": []}
    d = lod2_dir(mod_unpacked)
    try:
        cm = json.loads((d / "chunks_manifest.json").read_text(encoding="utf-8"))
        s = w = 99.0
        n = e = -99.0
        for c in cm.get("chunks", []):
            ox, oy = c.get("origin_m", [0.0, 0.0])
            size = float(c.get("chunk_size_m", 500.0))
            la0, lo0 = grid_to_latlon(ox, oy)
            la1, lo1 = grid_to_latlon(ox + size, oy + size)
            out["chunks"].append((la0, lo0, la1, lo1))
            s, w, n, e = min(s, la0), min(w, lo0), max(n, la1), max(e, lo1)
        if out["chunks"]:
            out["bounds"] = (round(s, 4), round(w, 4), round(n, 4), round(e, 4))
        out["zones"] = list(cm.get("active_zones", []))
    except (OSError, ValueError) as exc:
        out["errors"].append(f"chunks_manifest.json: {exc}")
    # The top-level manifest is the one vilniuslod2.lua reads; landmarks/landmarks_manifest.json is an older copy.
    for man in (d / "landmarks_manifest.json", d / "landmarks" / "landmarks_manifest.json"):
        try:
            lm = json.loads(man.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        for item in lm.get("landmarks", []):
            ox, oy = item.get("origin_m", [0.0, 0.0])[:2]
            lat, lon = grid_to_latlon(float(ox), float(oy))
            out["landmarks"].append({
                "id": item.get("id", "?"), "file": item.get("file", ""), "lat": lat, "lon": lon,
                "size_m": item.get("size_m"), "collide": item.get("collide"),
                "installed": (d / item.get("file", "")).is_file(),
            })
        out["landmark_manifest"] = str(man)
        break
    return out


def probe_live_keys(python_exe: Path, root: Path, timeout: float = 60.0) -> dict:
    """The keys a pre-warm run would use now: the venv imports the pre-warmer, applies its live env (run_vilnius.bat
    + game switches) and asks revisit / blockcache, exactly as _run() does before its pools start."""
    code = (
        "import sys, io, json, os, contextlib\n"
        "sys.path.insert(0, os.path.join('BeamNG.Earth', 'scripts'))\n"
        "buf = io.StringIO()\n"
        "with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):\n"
        "    import prewarm_vilnius_highways as p\n"
        "    p.apply_live_env()\n"
        "    import revisit, blockcache\n"
        "    out = {'code': revisit.code_key(), 'switches': revisit.switches_key(), 'block': blockcache._code_id(),\n"
        "           'names': sorted(k for k in os.environ if revisit.keyed_env(k))}\n"
        "print('@@KEYS@@' + json.dumps(out))\n"
    )
    try:
        res = subprocess.run([str(python_exe), "-c", code], cwd=str(root), capture_output=True, text=True,
                             encoding="utf-8", errors="replace", timeout=timeout, creationflags=CREATE_NO_WINDOW)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}
    for line in res.stdout.splitlines():
        if line.startswith("@@KEYS@@"):
            try:
                return json.loads(line[8:])
            except ValueError:
                break
    tail = (res.stderr or res.stdout).strip().splitlines()[-3:]
    return {"error": "key probe failed: " + " | ".join(tail)}


HEX16 = re.compile(r"^[0-9a-f]{16}$")


def scan_revisit_where(cache_dir: Path, cell_deg: tuple[float, float] = (0.004, 0.007)) -> dict:
    """Read cache/revisit/where/*.tsv (one line per cached item: code_key, settings, kind, key, anchor, box).
    Returns per-code road geotile counts, the newest road code and coverage cells {(iy, ix): code set}."""
    d = cache_dir / "revisit" / "where"
    by_code: collections.Counter = collections.Counter()
    newest: tuple[float, str] = (0.0, "")
    cells: dict[tuple[int, int], set] = {}
    files = 0
    try:
        names = [p for p in d.iterdir() if p.suffix == ".tsv"]
    except OSError:
        return {"by_code": by_code, "newest_code": "", "cells": cells, "files": 0, "cell_deg": cell_deg}
    dlat, dlon = cell_deg
    for p in names:
        try:
            mt = p.stat().st_mtime
            text = p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        files += 1
        last_code = ""
        for line in text.splitlines():
            parts = line.split("\t")
            if len(parts) != 10 or parts[2] != "roadsg" or not HEX16.match(parts[0]):
                continue
            code = parts[0]
            by_code[code] += 1
            last_code = code
            try:
                s, w, n, e = (float(v) for v in parts[6:10])
            except ValueError:
                continue
            cy, cx = int(((s + n) * 0.5) // dlat), int(((w + e) * 0.5) // dlon)
            cells.setdefault((cy, cx), set()).add(code)
        if last_code and mt >= newest[0]:
            newest = (mt, last_code)
    return {"by_code": by_code, "newest_code": newest[1], "newest_t": newest[0], "cells": cells,
            "files": files, "cell_deg": cell_deg}


def scan_block_codes(cache_dir: Path) -> dict:
    """cache/blocks/*/*.latest.json carry the terrain block cache's code id ("code"): count per id and the newest."""
    by_code: collections.Counter = collections.Counter()
    newest: tuple[float, str] = (0.0, "")
    root = cache_dir / "blocks"
    try:
        subs = [p for p in root.iterdir() if p.is_dir()]
    except OSError:
        return {"by_code": by_code, "newest_code": ""}
    for sub in subs:
        try:
            with os.scandir(sub) as it:
                for ent in it:
                    if not ent.name.endswith(".latest.json"):
                        continue
                    try:
                        with open(ent.path, "rb") as f:
                            head = f.read(200)
                        m = re.search(rb'"code":\s*"([0-9a-f]+)"', head)
                        if not m:
                            continue
                        code = m.group(1).decode()
                        by_code[code] += 1
                        mt = ent.stat().st_mtime
                        if mt >= newest[0]:
                            newest = (mt, code)
                    except OSError:
                        continue
        except OSError:
            continue
    return {"by_code": by_code, "newest_code": newest[1], "newest_t": newest[0]}


# What each cache folder is: BAKED = earthd/pre-warmer output (loads from disk, no build), SOURCE = data earthd
# downloads on first visit and keeps (photos, elevation, map vectors). Anything not baked is STREAMED: built live.
CACHE_FOLDER_TYPES = {
    "baked": ["blocks", "revisit", "plans", "roadz", "roadsurf", "roadwidth", "decisions", "vegetation",
              "facades_stream", "seacarve", "snowfield", "colormatch", "paintmaking", "turbines"],
    "source": ["imagery", "dem", "mapdata", "mapdata-mirror", "mapterhorn", "mtarchive", "airports", "globe",
               "cdn", "threedmr_cache", "pagesdata", "gravity", "areas", "addons"],
}
PHOTO_SOURCES = ("vilnius_2024", "lithuania")       # cache/imagery/<src>/17/<x>/<y>.*  (z17 ground photos)


def tile_center_latlon(z: int, x: int, y: int) -> tuple[float, float]:
    n = 1 << z
    lon = (x + 0.5) / n * 360.0 - 180.0
    lat = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * (y + 0.5) / n))))
    return lat, lon


def scan_photo_cells(cache_dir: Path, cell_deg: tuple[float, float] = (0.004, 0.007)) -> dict:
    """Cells whose z17 ground photos are already downloaded (cache/imagery/<src>/17/x/y)."""
    dlat, dlon = cell_deg
    cells: set[tuple[int, int]] = set()
    n_tiles = 0
    for src in PHOTO_SOURCES:
        zdir = cache_dir / "imagery" / src / "17"
        try:
            xs = [d for d in os.scandir(zdir) if d.is_dir() and d.name.isdigit()]
        except OSError:
            continue
        for xd in xs:
            x = int(xd.name)
            try:
                with os.scandir(xd.path) as it:
                    for ent in it:
                        stem = ent.name.split(".", 1)[0]
                        if not stem.isdigit():
                            continue
                        n_tiles += 1
                        lat, lon = tile_center_latlon(17, x, int(stem))
                        cells.add((int(lat // dlat), int(lon // dlon)))
            except OSError:
                continue
    return {"cells": cells, "tiles": n_tiles}


def classify_cells(where: dict | None, photos: dict | None, current_code: str) -> dict[tuple[int, int], str]:
    """Per map cell: loaded (road geotiles baked under the live key) / stale (baked under an older key: rebuilt
    live) / streamed (source photos on disk, nothing baked: built live) / downloadable is everything else."""
    out: dict[tuple[int, int], str] = {}
    if photos:
        for c in photos["cells"]:
            out[c] = "streamed"
    if where:
        for c, codes in where["cells"].items():
            out[c] = "loaded" if current_code in codes else "stale"
    return out


def cache_type_summary(cache_dir: Path) -> dict[str, list[tuple[str, int, int]]]:
    """{type: [(folder, files, bytes)]} for the top-level cache folders (type from CACHE_FOLDER_TYPES)."""
    res: dict[str, list] = {"baked": [], "source": [], "other": []}
    try:
        children = [c for c in cache_dir.iterdir() if c.is_dir()]
    except OSError:
        return res
    for child in children:
        nb = nf = 0
        for dp, _, fns in os.walk(child):
            for fn in fns:
                nf += 1
                try:
                    nb += os.stat(os.path.join(dp, fn)).st_size
                except OSError:
                    pass
        kind = next((k for k, names in CACHE_FOLDER_TYPES.items() if child.name in names), "other")
        res[kind].append((child.name, nf, nb))
    for v in res.values():
        v.sort(key=lambda t: -t[2])
    return res


def read_generations(cache_dir: Path) -> list[dict]:
    try:
        g = json.loads((cache_dir / "revisit" / "generations.json").read_text(encoding="utf-8"))
        return sorted((x for x in g if isinstance(x, dict)), key=lambda x: x.get("t", 0.0))
    except (OSError, ValueError):
        return []


def assess_freshness(keys: dict, where: dict, blocks: dict, gens: list[dict]) -> dict:
    """Green/amber verdict + per-layer lines for the tooltip."""
    if "error" in keys:
        return {"state": "unknown", "text": "Cache: key probe failed", "lines": [keys["error"]]}
    lines, stale = [], []
    code, block = keys["code"], keys["block"]
    n_road = where["by_code"].get(code, 0)
    road_total = sum(where["by_code"].values())
    newest_road = where.get("newest_code", "")
    if n_road and (newest_road == code or n_road >= where["by_code"].get(newest_road, 0)):
        lines.append(f"Road geotiles & plans: code_key {code} is current ({n_road:,} of {road_total:,} cached tiles).")
    else:
        stale.append("road geotiles")
        lines.append(f"Road geotiles & plans: live code_key {code} has {n_road:,} cached tiles (newest cache: "
                     f"{newest_road or 'none'}). A server/*.py edit in revisit.source_closure or a BNE_* switch "
                     f"rotated it: re-bake 'Road Geotiles Only' (or all-lod2).")
    n_blk = blocks["by_code"].get(block, 0)
    newest_blk = blocks.get("newest_code", "")
    # (current = the live code holds at least as many blocks as the most recently written code: a pre-warm whose
    # blocks were all cache hits rewrites no .latest.json, so "newest by file time" alone named an older server
    # start's code, e.g. one keyed by the random per-start elevation token before the 2026-12-17 fix)
    if n_blk and (newest_blk == block or n_blk >= blocks["by_code"].get(newest_blk, 0)):
        lines.append(f"Terrain blocks: block code {block[:16]} is current ({n_blk:,} entries).")
    else:
        stale.append("terrain blocks")
        lines.append(f"Terrain blocks: live block code {block[:16]} has {n_blk:,} entries (newest: "
                     f"{newest_blk[:16] or 'none'}). earthd.py or a BNGE_* variable changed: re-bake the block grid "
                     f"('Whole Urban City Blocks', highways or all-lod2).")
    if gens:
        last = gens[-1]
        when = datetime.datetime.fromtimestamp(last.get("t", 0)).strftime("%Y-%m-%d %H:%M")
        if last.get("switches") == keys.get("switches"):
            lines.append(f"Build switches: same as the last server start ({when}).")
        else:
            cur, old = set(keys.get("names", [])), set(last.get("names", []))
            diff = " ".join([f"+{n}" for n in sorted(cur - old)] + [f"-{n}" for n in sorted(old - cur)])
            lines.append(f"Build switches: switches_key {keys.get('switches')} differs from the last server start "
                         f"({when}: {last.get('switches')}). {diff or '(same names, other values)'}"
                         + ("" if diff else ": a start before the 2026-12-17 fixed-token patch keyed a random "
                                            "elevation token; the next server start should match. No re-bake needed for this."))
    if stale:
        return {"state": "stale", "text": "Server Changed — Re-Bake Needed", "lines": lines, "stale": stale}
    return {"state": "ok", "text": "Cache Valid", "lines": lines, "stale": []}


def newest_server_py_mtime(repo: Path) -> float:
    try:
        return max((p.stat().st_mtime for p in (repo / "server").glob("*.py")), default=0.0)
    except OSError:
        return 0.0


def debug_plot_dir_for(script: Path, repo: Path) -> Path | None:
    """The tmp/debug_plots/<name> folder a builder writes its previews to, read from its source."""
    try:
        src = script.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    m = re.search(r'"debug_plots"\s*/\s*"([^"]+)"', src)
    return repo / "tmp" / "debug_plots" / m.group(1) if m else None


def latest_png(folder: Path) -> Path | None:
    try:
        pngs = [p for p in folder.glob("*.png") if p.is_file()]
    except OSError:
        return None
    if not pngs:
        return None
    previews = [p for p in pngs if "preview" in p.name.lower()]
    pool = previews or pngs
    return max(pool, key=lambda p: p.stat().st_mtime)


def _script_facts(path: Path) -> dict:
    try:
        src = path.read_text(encoding="utf-8", errors="replace")
        doc = (ast.get_docstring(ast.parse(src)) or "").strip().splitlines()
    except (OSError, SyntaxError):
        return {"doc": "", "bpy": False, "required": []}
    return {
        "doc": doc[0][:140] if doc else "",
        "bpy": bool(re.search(r"^\s*import bpy", src, re.M)),
        "required": re.findall(r'add_argument\(\s*"(--[\w-]+)"[^)]*required=True', src),
    }


def discover_actions(repo: Path, known: set[str]) -> list[AssetAction]:
    """Every scripts/qc_*.py, scripts/build_*.py and scripts/vilnius_sync_*.py not already listed."""
    found: list[AssetAction] = []
    patterns = [("qc_*.py", "Discovered: QC Gates"), ("build_*.py", "Discovered: Builders"),
                ("vilnius_sync_*.py", "Official Mod Sync")]
    for pat, cat in patterns:
        for p in sorted((repo / "scripts").glob(pat)):
            rel = f"scripts/{p.name}"
            if rel in known or p.name == "qc_walks.py":      # (qc_walks.py is a helper module, not a gate)
                continue
            facts = _script_facts(p)
            act = AssetAction(p.stem, p.stem.replace("_", " "), cat, rel, facts["doc"] or "(no docstring)",
                              affects_code_key=False)
            if cat == "Official Mod Sync":
                act.args = ["--mod", "{mod}"]
            if facts["bpy"]:
                act.runner = "blender"
                act.note = "Blender script: runs headless with the Blender set in Settings."
            if facts["required"]:
                act.runnable = False
                act.note = f"Needs arguments: {' '.join(facts['required'])} (run it from a shell)."
            found.append(act)
    return found


# =============================================================================
# Windows System & Geo Utilities
# =============================================================================

class MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def enable_dpi_awareness() -> None:
    """Sharp fonts and canvas lines on QHD: call before tk.Tk(). Per-monitor v2, then system aware, then legacy."""
    try:
        ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
        return
    except Exception:
        pass
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
        return
    except Exception:
        pass
    try:
        ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass


def get_ram_info() -> tuple[float, float, int]:
    """Return (free_gb, total_gb, load_pct)."""
    stat = MEMORYSTATUSEX()
    stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
    return (
        stat.ullAvailPhys / (1024 ** 3),
        stat.ullTotalPhys / (1024 ** 3),
        int(stat.dwMemoryLoad),
    )


def check_running_apps() -> dict[str, bool]:
    """Lightweight check for processes that compete for RAM/file locks, plus the earthd port."""
    flags = {"beamng": False, "lmstudio": False, "earthd": False}
    try:
        out = subprocess.check_output(
            ["tasklist", "/FO", "CSV", "/NH"],
            text=True,
            errors="ignore",
            creationflags=CREATE_NO_WINDOW,
            timeout=3,
        ).lower()
        flags["beamng"] = "beamng.drive" in out
        flags["lmstudio"] = ("lm studio.exe" in out) or ("lms.exe" in out) or ("llama-server" in out)
    except Exception:
        pass
    flags["earthd"] = port_open(EARTHD_PORT)
    return flags


def port_open(port: int, host: str = "127.0.0.1", timeout: float = 0.25) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def find_earthd_pids() -> list[int]:
    """Python processes whose command line runs earthd.py / vilnius_earthd.py (the logged wrapper included)."""
    ps = ("Get-CimInstance Win32_Process | Where-Object { $_.Name -like 'python*' -and "
          "$_.CommandLine -match 'earthd\\.py' } | ForEach-Object { $_.ProcessId }")
    try:
        out = subprocess.check_output(["powershell", "-NoProfile", "-Command", ps], text=True, timeout=15,
                                      creationflags=CREATE_NO_WINDOW, errors="ignore")
    except Exception:
        return []
    return [int(x) for x in out.split() if x.strip().isdigit()]


def estimate_z17_tiles(bbox: tuple[float, float, float, float]) -> int:
    """Estimate Web Mercator z17 road geotile count for (s, w, n, e)."""
    s, w, n, e = bbox
    s, n = min(s, n), max(s, n)
    w, e = min(w, e), max(w, e)
    z_n = 1 << 17

    def lon2x(lon: float) -> int:
        return int(math.floor((lon + 180.0) / 360.0 * z_n))

    def lat2y(lat: float) -> int:
        lat_rad = math.radians(max(-85.05, min(85.05, lat)))
        return int(math.floor((1.0 - math.log(math.tan(lat_rad) + 1.0 / math.cos(lat_rad)) / math.pi) / 2.0 * z_n))

    dx = abs(lon2x(e) - lon2x(w)) + 1
    dy = abs(lat2y(s) - lat2y(n)) + 1
    return dx * dy


def count_city_blocks(radius_km: float, stride: int, step_m: int = 128, max_dist_m: float = MAX_ANCHOR_DIST_M) -> int:
    """Exactly sample_city_blocks()' count: a square grid of step*stride, clipped to the anchor circle."""
    grid_m = step_m * max(1, stride)
    r_m = min(float(radius_km) * 1000.0, max_dist_m)
    n_steps = int(math.floor(r_m / grid_m))
    coords = [k * grid_m for k in range(-n_steps, n_steps + 1)]
    return sum(1 for cy in coords for cx in coords if math.hypot(cx, cy) <= max_dist_m)


def parse_bbox_str(spec: str) -> tuple[float, float, float, float] | None:
    parts = [p.strip() for p in spec.split(",") if p.strip()]
    if len(parts) != 4:
        return None
    try:
        s, w, n, e = (float(p) for p in parts)
        if not (50.0 < s < 60.0 and 50.0 < n < 60.0 and 20.0 < w < 30.0 and 20.0 < e < 30.0):
            return None
        if s == n or w == e:
            return None
        return (min(s, n), min(w, e), max(s, n), max(w, e))
    except ValueError:
        return None


def parse_anchors_str(spec: str) -> list[tuple[float, float]] | None:
    """The pre-warmer's parse_anchors() rules (lat:lon or lat/lon, comma separated); None when malformed."""
    out = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        sep = ":" if ":" in part else "/"
        try:
            la_s, lo_s = part.split(sep, 1)
            la, lo = float(la_s), float(lo_s)
        except ValueError:
            return None
        if not (50.0 < la < 60.0 and 20.0 < lo < 30.0):
            return None
        out.append((la, lo))
    return out or None


def build_prewarm_cmd(python_exe: str, script: str, opts: dict) -> list[str]:
    """The pre-warmer command for opts; only the flags opts['mode'] reads are passed (MODE_FLAGS)."""
    mode = opts["mode"]
    used = MODE_FLAGS[mode]
    cmd = [python_exe, "-u", script, "--mode", mode]
    if opts.get("workers"):
        cmd += ["--workers", str(int(opts["workers"]))]
    if opts.get("log_file"):
        cmd += ["--log-file", str(opts["log_file"])]
    if "stride" in used:
        cmd += ["--stride", str(opts["stride"])]
    if "anchors" in used and opts.get("anchors", "").strip():
        cmd += ["--anchors", opts["anchors"].strip()]
    if "radius-km" in used and str(opts.get("radius_km", "")).strip():
        cmd += ["--radius-km", str(opts["radius_km"]).strip()]
    if "levels" in used and opts.get("levels", "").strip():
        cmd.append(f"--levels={opts['levels'].strip()}")   # (= form: "-1,0,.." would parse as an option)
    if "corridors" in used:
        sel = list(opts.get("corridors") or [])
        cmd += ["--corridors", "all" if (not sel or len(sel) == len(CORRIDORS)) else ",".join(sel)]
    if "bbox" in used and opts.get("bbox", "").strip():
        cmd += ["--bbox", opts["bbox"].strip()]
    if opts.get("offline"):
        cmd.append("--offline")
    if opts.get("dry_run"):
        cmd.append("--dry-run")
    if opts.get("reuse") and mode in ("roads", "farfin", "all-lod2"):
        cmd.append("--reuse-unchanged")
    return cmd


def validate_prewarm_opts(opts: dict) -> list[str]:
    """Reasons the run would fail or do something unintended (empty = launchable)."""
    errs = []
    mode = opts.get("mode")
    if mode not in MODE_FLAGS:
        return [f"unknown mode {mode!r}"]
    used = MODE_FLAGS[mode]
    if "anchors" in used and parse_anchors_str(opts.get("anchors", "")) is None:
        errs.append("Anchor(s) must be lat:lon[,lat:lon...] inside Lithuania, e.g. 54.69:25.28")
    if "bbox" in used and opts.get("bbox", "").strip() and parse_bbox_str(opts["bbox"]) is None:
        errs.append("BBox must be s,w,n,e in degrees (four numbers, non-empty box)")
    if "radius-km" in used:
        try:
            if float(opts.get("radius_km", "")) <= 0:
                raise ValueError
        except ValueError:
            errs.append("Radius km must be a positive number")
    if "levels" in used:
        try:
            lv = [int(x) for x in opts.get("levels", "").split(",") if x.strip()]
            if not lv:
                raise ValueError
        except ValueError:
            errs.append("Levels must be comma-separated integers, e.g. -1,0,1,2")
    if "stride" in used and str(opts.get("stride")) not in ("1", "2"):
        errs.append("Stride must be 1 or 2 (live requests the 256 m stride-2 grid)")
    if "corridors" in used:
        bad = [c for c in opts.get("corridors") or [] if c not in {x[0] for x in CORRIDORS}]
        if bad:
            errs.append(f"Unknown corridor(s): {bad}")
    return errs


def fmt_duration(seconds: float) -> str:
    s = max(0, int(round(seconds)))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    if h > 0:
        return f"{h}h {m:02d}m {sec:02d}s"
    if m > 0:
        return f"{m}m {sec:02d}s"
    return f"{sec}s"


def detect_root() -> Path:
    """The install root (venv, cache, logs, BeamNG.Earth\\): this file is BeamNG.Earth\\scripts\\vilnius_studio.py."""
    here = Path(__file__).resolve()
    for p in [here.parents[2], here.parents[1], Path.cwd()]:
        if (p / "BeamNG.Earth").is_dir() and ((p / "venv").is_dir() or (p / "cache").is_dir()):
            return p
    return here.parents[2]


def detect_beamng_exe(root: Path) -> Path | None:
    game = root.parent / "BeamNG.drive"
    for cand in (game / "BeamNG.drive.exe", game / "Bin64" / "BeamNG.drive.x64.exe"):
        if cand.is_file():
            return cand
    return None


def windows_toast(title: str, message: str) -> None:
    """A tray balloon through PowerShell (no extra packages); fire and forget."""
    def q(s: str) -> str:
        return s.replace("'", "''")
    ps = (
        "Add-Type -AssemblyName System.Windows.Forms; Add-Type -AssemblyName System.Drawing; "
        "$n = New-Object System.Windows.Forms.NotifyIcon; $n.Icon = [System.Drawing.SystemIcons]::Information; "
        f"$n.Visible = $true; $n.ShowBalloonTip(8000, '{q(title)}', '{q(message)}', "
        "[System.Windows.Forms.ToolTipIcon]::Info); Start-Sleep -Seconds 9; $n.Dispose()"
    )
    enc = base64.b64encode(ps.encode("utf-16-le")).decode()
    try:
        subprocess.Popen(["powershell", "-NoProfile", "-WindowStyle", "Hidden", "-EncodedCommand", enc],
                         creationflags=CREATE_NO_WINDOW)
    except OSError:
        pass


# =============================================================================
# Tooltip
# =============================================================================

class Tooltip:
    """Hover text for any widget; text may be a callable (evaluated on show)."""

    def __init__(self, widget: tk.Widget, text: str | Callable[[], str], wrap: int = 520):
        self.widget, self.text, self.wrap = widget, text, wrap
        self.tip: tk.Toplevel | None = None
        widget.bind("<Enter>", self.show, add="+")
        widget.bind("<Leave>", self.hide, add="+")

    def show(self, _e=None) -> None:
        txt = self.text() if callable(self.text) else self.text
        if not txt:
            return
        self.hide()
        x = self.widget.winfo_rootx() + 10
        y = self.widget.winfo_rooty() + self.widget.winfo_height() + 4
        self.tip = show_tip(self.widget, x, y, txt, self.wrap)

    def hide(self, _e=None) -> None:
        if self.tip is not None:
            self.tip.destroy()
            self.tip = None


def show_tip(master: tk.Widget, x: int, y: int, text: str, wrap: int = 520) -> tk.Toplevel:
    tip = tk.Toplevel(master)
    tip.wm_overrideredirect(True)
    tip.attributes("-topmost", True)
    tk.Label(tip, text=text, justify="left", bg="#1e293b", fg="#e2e8f0", font=("Segoe UI", 9),
             wraplength=wrap, padx=8, pady=5, relief="solid", bd=1).pack()
    tip.update_idletasks()
    sw = tip.winfo_screenwidth()
    x = min(x, sw - tip.winfo_reqwidth() - 8)
    tip.wm_geometry(f"+{x}+{y}")
    return tip


# =============================================================================
# Interactive Vilnius Map Widget
# =============================================================================

class VilniusMapCanvas(tk.Canvas):
    def __init__(self, master: tk.Widget, on_bbox_change: Callable[[tuple[float, float, float, float]], None], **kwargs):
        super().__init__(master, bg="#0c1016", highlightthickness=1, highlightbackground="#2b3342", **kwargs)
        self.on_bbox_change = on_bbox_change
        self.mode = "all-lod2"
        self.bbox: tuple[float, float, float, float] | None = VILNIUS_CORE_BBOX
        self.radius_km = 7.0
        self.anchors: list[tuple[float, float]] = [(54.69, 25.28)]
        self.active_corridors: set[str] = set()
        self._drag_start: tuple[float, float] | None = None
        self._drag_cur: tuple[float, float] | None = None

        # Real data overlays (set by the app from background scans)
        self.lod2_bounds: tuple[float, float, float, float] = VILNIUS_LOD2_BBOX
        self.chunks: list[tuple[float, float, float, float]] = []
        self.landmarks: list[dict] = []
        self.coverage: dict | None = None      # scan_revisit_where() result
        self.current_code = ""
        self.photos: dict | None = None        # scan_photo_cells() result
        self.show_coverage = tk.BooleanVar(value=True)
        self.show_landmarks = tk.BooleanVar(value=True)
        self._img: tk.PhotoImage | None = None
        self._img_key: tuple | None = None
        self._tip: tk.Toplevel | None = None

        self.bind("<Configure>", lambda _e: self.redraw())
        self.bind("<ButtonPress-1>", self._on_press)
        self.bind("<B1-Motion>", self._on_drag)
        self.bind("<ButtonRelease-1>", self._on_release)
        self.bind("<Leave>", lambda _e: self._hide_tip())

    def _pad(self) -> tuple[float, float, float, float]:
        w = max(200, self.winfo_width())
        h = max(160, self.winfo_height())
        return 18.0, 18.0, w - 18.0, h - 18.0

    def latlon_to_xy(self, lat: float, lon: float) -> tuple[float, float]:
        x0, y0, x1, y1 = self._pad()
        s, w, n, e = MAP_BOUNDS
        fx = (lon - w) / (e - w)
        fy = 1.0 - (lat - s) / (n - s)
        return x0 + fx * (x1 - x0), y0 + fy * (y1 - y0)

    def xy_to_latlon(self, x: float, y: float) -> tuple[float, float]:
        x0, y0, x1, y1 = self._pad()
        s, w, n, e = MAP_BOUNDS
        fx = max(0.0, min(1.0, (x - x0) / max(1.0, x1 - x0)))
        fy = max(0.0, min(1.0, (y - y0) / max(1.0, y1 - y0)))
        lon = w + fx * (e - w)
        lat = s + (1.0 - fy) * (n - s)
        return lat, lon

    def set_state(
        self,
        mode: str,
        bbox: tuple[float, float, float, float] | None,
        radius_km: float,
        anchors: list[tuple[float, float]],
        corridors: set[str],
    ) -> None:
        self.mode = mode
        self.bbox = bbox
        self.radius_km = radius_km
        self.anchors = anchors or [(54.69, 25.28)]
        self.active_corridors = corridors
        self.redraw()

    def set_data(self, lod2: dict | None = None, coverage: dict | None = None, current_code: str | None = None,
                 photos: dict | None = None) -> None:
        if photos is not None:
            self.photos = photos
        if lod2 is not None:
            self.chunks = lod2.get("chunks", [])
            self.landmarks = lod2.get("landmarks", [])
            if lod2.get("bounds"):
                self.lod2_bounds = lod2["bounds"]
        if coverage is not None:
            self.coverage = coverage
        if current_code is not None:
            self.current_code = current_code
        self._img_key = None
        self.redraw()

    def _on_press(self, event: tk.Event) -> None:
        if self.find_withtag("current") and "lm" in self.gettags("current"):
            return
        self._drag_start = (event.x, event.y)
        self._drag_cur = (event.x, event.y)

    def _on_drag(self, event: tk.Event) -> None:
        if self._drag_start is None:
            return
        self._drag_cur = (event.x, event.y)
        self.redraw()

    def _on_release(self, event: tk.Event) -> None:
        if self._drag_start is None:
            return
        x0, y0 = self._drag_start
        x1, y1 = event.x, event.y
        self._drag_start = None
        self._drag_cur = None
        if abs(x1 - x0) < 10 or abs(y1 - y0) < 10:
            self.redraw()
            return
        lat_a, lon_a = self.xy_to_latlon(x0, y0)
        lat_b, lon_b = self.xy_to_latlon(x1, y1)
        new_bbox = (
            round(min(lat_a, lat_b), 4),
            round(min(lon_a, lon_b), 4),
            round(max(lat_a, lat_b), 4),
            round(max(lon_a, lon_b), 4),
        )
        self.bbox = new_bbox
        self.on_bbox_change(new_bbox)
        self.redraw()

    # -- raster layer: installed chunk footprint + cached road geotile coverage (one PhotoImage, rebuilt on change)
    def _raster(self, w: int, h: int) -> tk.PhotoImage | None:
        key = (w, h, self.show_coverage.get(), id(self.coverage), id(self.photos), self.current_code, len(self.chunks))
        if key == self._img_key and self._img is not None:
            return self._img
        img = tk.PhotoImage(width=w, height=h)
        for la0, lo0, la1, lo1 in self.chunks:
            ax, ay = self.latlon_to_xy(la1, lo0)
            bx, by = self.latlon_to_xy(la0, lo1)
            img.put("#141b27", to=(max(0, int(ax)), max(0, int(ay)), min(w, int(bx) + 1), min(h, int(by) + 1)))
        if self.show_coverage.get() and self.coverage:
            dlat, dlon = self.coverage["cell_deg"]
            colors = {"loaded": "#15803d", "stale": "#6b4f12", "streamed": "#1e3a6e"}
            for (cy, cx), kind in classify_cells(self.coverage, self.photos, self.current_code).items():
                color = colors[kind]
                ax, ay = self.latlon_to_xy((cy + 1) * dlat, cx * dlon)
                bx, by = self.latlon_to_xy(cy * dlat, (cx + 1) * dlon)
                x0, y0, x1, y1 = int(ax), int(ay), int(math.ceil(bx)), int(math.ceil(by))
                if x1 <= 0 or y1 <= 0 or x0 >= w or y0 >= h:
                    continue
                img.put(color, to=(max(0, x0), max(0, y0), min(w, max(x0 + 1, x1)), min(h, max(y0 + 1, y1))))
        self._img, self._img_key = img, key
        return img

    def redraw(self) -> None:
        self.delete("all")
        s, w, n, e = MAP_BOUNDS
        cw, ch = max(200, self.winfo_width()), max(160, self.winfo_height())

        img = self._raster(cw, ch)
        if img is not None:
            self.create_image(0, 0, image=img, anchor="nw")

        # Subtle coordinate grid
        lat = 54.55
        while lat <= 54.851:
            ax, ay = self.latlon_to_xy(lat, w)
            bx, by = self.latlon_to_xy(lat, e)
            self.create_line(ax, ay, bx, by, fill="#161c26", width=1)
            lat += 0.05
        lon = 25.0
        while lon <= 25.551:
            ax, ay = self.latlon_to_xy(s, lon)
            bx, by = self.latlon_to_xy(n, lon)
            self.create_line(ax, ay, bx, by, fill="#161c26", width=1)
            lon += 0.10

        # Installed vilnius_lod2 bounds (from chunks_manifest.json)
        lb = self.lod2_bounds
        lx0, ly0 = self.latlon_to_xy(lb[2], lb[1])
        lx1, ly1 = self.latlon_to_xy(lb[0], lb[3])
        self.create_rectangle(lx0, ly0, lx1, ly1, outline="#334155", dash=(4, 4), width=1)
        self.create_text(lx0 + 4, ly0 + 4, text=f"vilnius_lod2 ({len(self.chunks)} chunks)", anchor="nw",
                         fill="#475569", font=("Segoe UI", 8))

        # Neris river (schematic)
        r_pts: list[float] = []
        for rlat, rlon in NERIS_RIVER:
            rx, ry = self.latlon_to_xy(rlat, rlon)
            r_pts.extend([rx, ry])
        self.create_line(*r_pts, fill="#1e3a5f", width=4, smooth=True)

        # Highway corridors (schematic)
        for cid, pts in CORRIDOR_PATHS.items():
            c_pts: list[float] = []
            for clat, clon in pts:
                cx, cy = self.latlon_to_xy(clat, clon)
                c_pts.extend([cx, cy])
            active = (self.mode == "highways") and (cid in self.active_corridors)
            self.create_line(*c_pts, fill="#f59e0b" if active else "#2a3444", width=3 if active else 1.5, smooth=True)

        # Active bake region overlay: what the selected mode really reads
        def circle_box(alat: float, alon: float, r_km: float, outline: str, fill: str) -> None:
            dlat = r_km / 111.32
            dlon = r_km / (111.32 * math.cos(math.radians(alat)))
            rx0, ry0 = self.latlon_to_xy(alat + dlat, alon - dlon)
            rx1, ry1 = self.latlon_to_xy(alat - dlat, alon + dlon)
            self.create_rectangle(rx0, ry0, rx1, ry1, outline=outline, fill=fill, stipple="gray12", width=2)

        if self.mode == "city":
            for alat, alon in self.anchors:
                circle_box(alat, alon, min(self.radius_km, MAX_ANCHOR_DIST_M / 1000.0), "#3b82f6", "#1d4ed8")
        elif self.mode == "powerlines":
            px0, py0 = self.latlon_to_xy(VILNIUS_PLUS5_BBOX[2], VILNIUS_PLUS5_BBOX[1])
            px1, py1 = self.latlon_to_xy(VILNIUS_PLUS5_BBOX[0], VILNIUS_PLUS5_BBOX[3])
            self.create_rectangle(px0, py0, px1, py1, outline="#a855f7", fill="#7e22ce", stipple="gray12", width=2)
        if self.mode == "all-lod2":
            for alat, alon in self.anchors:      # (its block grid: 15.5 km around each anchor)
                circle_box(alat, alon, MAX_ANCHOR_DIST_M / 1000.0, "#3b82f6", "#1d4ed8")
        if self.mode in ("all-lod2", "roads", "farfin", "stations"):
            box = self.bbox or self.lod2_bounds
            bx0, by0 = self.latlon_to_xy(box[2], box[1])
            bx1, by1 = self.latlon_to_xy(box[0], box[3])
            self.create_rectangle(bx0, by0, bx1, by1, outline="#22c55e", width=2)

        # Live drag rectangle
        if self._drag_start and self._drag_cur:
            self.create_rectangle(
                self._drag_start[0], self._drag_start[1],
                self._drag_cur[0], self._drag_cur[1],
                outline="#38bdf8", dash=(3, 2), width=2,
            )

        # District labels
        for dlat, dlon, dname in DISTRICT_LABELS:
            dx, dy = self.latlon_to_xy(dlat, dlon)
            self.create_text(dx, dy, text=dname, fill="#94a3b8", font=("Segoe UI", 8))

        # Installed landmark pins (landmarks_manifest.json) with hover tooltips
        if self.show_landmarks.get():
            for lm in self.landmarks:
                x, y = self.latlon_to_xy(lm["lat"], lm["lon"])
                col = "#facc15" if lm.get("installed") else "#f87171"
                tag = f"lm_{lm['id']}"
                self.create_polygon(x, y - 6, x + 5, y, x, y + 6, x - 5, y, fill=col, outline="#0c1016",
                                    width=1, tags=("lm", tag))
                self.tag_bind(tag, "<Enter>", lambda ev, d=lm: self._show_lm_tip(ev, d))
                self.tag_bind(tag, "<Leave>", lambda _ev: self._hide_tip())

        # Anchor pins
        for i, (alat, alon) in enumerate(self.anchors):
            ax, ay = self.latlon_to_xy(alat, alon)
            self.create_oval(ax - 5, ay - 5, ax + 5, ay + 5, fill="#ef4444", outline="#ffffff", width=1.5)
            if i == 0:
                self.create_text(ax + 8, ay - 8, text=f"Anchor ({alat:.2f}, {alon:.2f})", anchor="w",
                                 fill="#f8fafc", font=("Segoe UI", 8, "bold"))

        # Legend
        leg = "Drag to draw a bake BBox"
        if self.show_coverage.get() and self.coverage:
            leg += ("   ■ green LOADED (baked, live key)  ■ brown STALE (old key, rebuilt live)  "
                    "■ blue STREAMED (photos on disk, built live)  ■ grey DOWNLOADABLE (fetched on first visit)")
        self.create_text(10, ch - 8, text=leg, anchor="sw", fill="#64748b", font=("Segoe UI", 8, "italic"))

    def _show_lm_tip(self, ev: tk.Event, lm: dict) -> None:
        self._hide_tip()
        size = f"{lm['size_m']:.0f} m" if isinstance(lm.get("size_m"), (int, float)) else "?"
        txt = (f"{lm['id']}\n{lm['file']}  ({'installed' if lm.get('installed') else 'FILE MISSING'})\n"
               f"{lm['lat']:.5f}, {lm['lon']:.5f}   size {size}   collide {lm.get('collide')}")
        self._tip = show_tip(self, self.winfo_rootx() + ev.x + 12, self.winfo_rooty() + ev.y + 12, txt)

    def _hide_tip(self) -> None:
        if self._tip is not None:
            self._tip.destroy()
            self._tip = None


# =============================================================================
# Main Application
# =============================================================================

class VilniusStudioApp(tk.Tk):
    def __init__(self, start_monitors: bool = True) -> None:
        super().__init__()
        self.title(f"{APP_TITLE} v{APP_VERSION}")
        self.configure(bg="#0f1217")
        self._closing = False

        # Paths & persistent config
        self.root_dir = detect_root()
        self.repo_dir = self.root_dir / "BeamNG.Earth"
        self.config_path = self.root_dir / "logs" / "vilnius_studio_config.json"
        self.cfg = self._load_config()

        # HiDPI: Tk already sizes fonts by the monitor DPI once the process is DPI aware; scale our pixel sizes too.
        # The user's UI zoom (Settings) multiplies Tk's scaling, so every font and pixel size follows it.
        try:
            zoom = min(1.6, max(0.7, float(self.cfg.get("ui_zoom", 1.0))))
        except (TypeError, ValueError):
            zoom = 1.0
        try:
            base = float(self.tk.call("tk", "scaling"))
            self.tk.call("tk", "scaling", base * zoom)
            self.ui_scale = max(0.7, base * zoom / (96.0 / 72.0))
        except (tk.TclError, ValueError):
            self.ui_scale = 1.0

        geo = self.cfg.get("geometry")
        self.geometry(geo if isinstance(geo, str) and re.match(r"^\d+x\d+[+-]-?\d+[+-]-?\d+$", geo)
                      else f"{self.px(1280)}x{self.px(860)}")
        self.minsize(self.px(1060), self.px(720))
        if self.cfg.get("zoomed"):
            try:
                self.state("zoomed")
            except tk.TclError:
                pass

        # Codebase ground truth
        self.prewarm_script = self.repo_dir / "scripts" / "prewarm_vilnius_highways.py"
        self.prewarm_spec = load_prewarm_spec(self.prewarm_script)
        self.prewarm_problems = audit_prewarm_spec(self.prewarm_spec)
        global MAX_ANCHOR_DIST_M
        if isinstance(self.prewarm_spec.get("max_anchor_dist_m"), (int, float)):
            MAX_ANCHOR_DIST_M = float(self.prewarm_spec["max_anchor_dist_m"])
        known = {a.rel_script for a in ASSET_ACTIONS}
        self.actions: list[AssetAction] = ASSET_ACTIONS + discover_actions(self.repo_dir, known)

        # Runner state
        self.proc: subprocess.Popen | None = None
        self.task_queue: list[tuple[str, list[str], Path, dict | None]] = []
        self.current_task_name = ""
        self.current_task_kind = ""
        self.log_queue: queue.Queue[tuple[str, str]] = queue.Queue()
        self.ui_calls: queue.Queue = queue.Queue()
        self.start_ts = 0.0
        self.queue_start_ts: float | None = None
        self.queue_had_failure = False
        self.active_build_start_ts: float | None = None
        self.active_built_items = 0
        self.total_hits = 0
        self.total_built = 0
        self.total_miss = 0
        self.speed_samples: collections.deque = collections.deque(maxlen=600)   # (t, hits, built)
        self.speed_hist: collections.deque = collections.deque(maxlen=120)      # (scan/s, build/s) per tick
        self.auto_scroll_var = tk.BooleanVar(value=True)
        self.sys_flags = {"beamng": False, "lmstudio": False, "earthd": False}
        self.fresh: dict = {"state": "unknown", "text": "Cache: checking…", "lines": []}
        self.live_keys: dict = {}
        self.where_scan: dict | None = None
        self.lod2_data: dict = {}
        self._server_mtime = 0.0
        self._fresh_busy = False

        # UI Vars
        self.preset_var = tk.StringVar()
        self.mode_var = tk.StringVar(value="all-lod2")
        self.stride_var = tk.StringVar(value="2")
        self.anchor_var = tk.StringVar(value=self.cfg.get("default_anchor", DEFAULT_ANCHOR))
        self.bbox_var = tk.StringVar(value="54.6200,25.1700,54.7500,25.3900")
        self.radius_var = tk.StringVar(value="7")
        self.levels_var = tk.StringVar(value="-1,0,1,2")
        self.offline_var = tk.BooleanVar(value=False)
        self.dry_run_var = tk.BooleanVar(value=False)
        self.reuse_var = tk.BooleanVar(value=True)     # (--reuse-unchanged: roads / farfin / all-lod2)
        self.auto_workers_var = tk.BooleanVar(value=bool(self.cfg.get("auto_workers", True)))
        free_gb, _, _ = get_ram_info()
        rec_w = max(1, min(os.cpu_count() or 6, int(free_gb // float(self.cfg.get("ram_per_worker_gb", 1.4)))))
        self.workers_var = tk.IntVar(value=int(self.cfg.get("workers", rec_w)))
        self.corridor_vars: dict[str, tk.BooleanVar] = {c[0]: tk.BooleanVar(value=True) for c in CORRIDORS}
        self.batch_vars: dict[str, tk.BooleanVar] = {}

        # Settings vars
        self.var_root_dir = tk.StringVar(value=str(self.root_dir))
        self.var_python_exe = tk.StringVar(value=self.cfg.get("python_exe", str(self.root_dir / "venv" / "Scripts" / "python.exe")))
        self.var_unpacked_mod = tk.StringVar(value=self.cfg.get("unpacked_mod", DEFAULT_UNPACKED_MOD))
        self.var_ram_budget = tk.StringVar(value=str(self.cfg.get("ram_per_worker_gb", 1.4)))
        exe = detect_beamng_exe(self.root_dir)
        self.var_beamng_exe = tk.StringVar(value=self.cfg.get("beamng_exe", str(exe) if exe else ""))
        self.var_blender_exe = tk.StringVar(value=self.cfg.get("blender_exe", DEFAULT_BLENDER))
        self.var_blender_pypath = tk.StringVar(value=self.cfg.get("blender_pythonpath", ""))
        self.notify_var = tk.BooleanVar(value=bool(self.cfg.get("notify", True)))
        self.notify_min_var = tk.StringVar(value=str(self.cfg.get("notify_min_s", 90)))
        self.ui_zoom_var = tk.StringVar(value=str(self.cfg.get("ui_zoom", 1.0)))

        self._setup_styles()
        self._build_layout()

        preset = self.cfg.get("preset")
        self._apply_preset(preset if preset in BAKE_PRESETS else list(BAKE_PRESETS.keys())[0])
        if isinstance(self.cfg.get("bbox"), str) and self.cfg.get("preset") == self.preset_var.get():
            self.bbox_var.set(self.cfg["bbox"])
        self.map_canvas.show_coverage.set(bool(self.cfg.get("show_coverage", True)))
        self.map_canvas.show_landmarks.set(bool(self.cfg.get("show_landmarks", True)))
        self._sync_prewarm_ui()
        last = self.cfg.get("last_page", "dashboard")
        self._select_page(last if last in self.pages else "dashboard")

        if self.prewarm_problems:
            for p in self.prewarm_problems:
                self._log(f"[WARN] Pre-warmer CLI audit: {p}\n", "warn")
        else:
            n = len(self.prewarm_spec["flags"])
            self._log(f"[OK] Pre-warmer CLI audit: {len(STUDIO_FLAGS)} studio flags match its argparse "
                      f"({n} flags, modes {', '.join(sorted(MODE_FLAGS))}).\n", "ok")

        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.after(80, self._drain_log_queue)
        self.after(1000, self._speed_tick)
        if start_monitors:
            self._start_sys_monitor()
            self._load_map_data_async()
            self.refresh_freshness_async()
            self.after(20000, self._watch_server_sources)

    def px(self, v: float) -> int:
        return int(round(v * self.ui_scale))

    # -------------------------------------------------------------------------
    # Config & Path Helpers
    # -------------------------------------------------------------------------

    def _load_config(self) -> dict:
        if self.config_path.exists():
            try:
                data = json.loads(self.config_path.read_text(encoding="utf-8"))
                return data if isinstance(data, dict) else {}
            except Exception:
                pass
        return {}

    def _collect_config(self) -> dict:
        data = dict(self.cfg)       # (merge: keys from older/newer versions survive)
        try:
            ram = float(self.var_ram_budget.get() or 1.4)
        except ValueError:
            ram = 1.4
        try:
            nmin = int(float(self.notify_min_var.get() or 90))
        except ValueError:
            nmin = 90
        try:
            workers = int(self.workers_var.get())
        except (tk.TclError, ValueError):
            workers = 6
        try:
            zoom_v = min(1.6, max(0.7, float(self.ui_zoom_var.get() or 1.0)))
        except ValueError:
            zoom_v = 1.0
        zoomed = False
        try:
            zoomed = self.state() == "zoomed"
        except tk.TclError:
            pass
        data.update({
            "python_exe": self.var_python_exe.get().strip(),
            "unpacked_mod": self.var_unpacked_mod.get().strip(),
            "ram_per_worker_gb": ram,
            "default_anchor": self.anchor_var.get().strip() or DEFAULT_ANCHOR,
            "beamng_exe": self.var_beamng_exe.get().strip(),
            "blender_exe": self.var_blender_exe.get().strip(),
            "blender_pythonpath": self.var_blender_pypath.get().strip(),
            "notify": bool(self.notify_var.get()),
            "notify_min_s": nmin,
            "preset": self.preset_var.get(),
            "bbox": self.bbox_var.get().strip(),
            "workers": workers,
            "auto_workers": bool(self.auto_workers_var.get()),
            "last_page": getattr(self, "current_page", "dashboard"),
            "show_coverage": bool(self.map_canvas.show_coverage.get()),
            "show_landmarks": bool(self.map_canvas.show_landmarks.get()),
            "zoomed": zoomed,
            "ui_zoom": zoom_v,
        })
        if not zoomed:
            data["geometry"] = self.geometry()
        return data

    def _save_config(self, quiet: bool = False) -> None:
        try:
            data = self._collect_config()
            self.config_path.parent.mkdir(parents=True, exist_ok=True)
            self.config_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
            self.cfg = data
            if not quiet:
                self._log("[OK] Settings saved to logs/vilnius_studio_config.json\n", "ok")
        except Exception as exc:
            if not quiet:
                self._log(f"[ERR] Could not save settings: {exc}\n", "err")

    @property
    def python_exe(self) -> Path:
        return Path(self.var_python_exe.get().strip())

    @property
    def mod_source_dir(self) -> Path:
        return Path(self.var_root_dir.get().strip()) / "BeamNG.Earth" / "mod" / "beamng_earth"

    @property
    def mod_unpacked_dir(self) -> Path:
        return Path(self.var_unpacked_mod.get().strip())

    @property
    def cache_dir(self) -> Path:
        return Path(self.var_root_dir.get().strip()) / "cache"

    @property
    def logs_dir(self) -> Path:
        return Path(self.var_root_dir.get().strip()) / "logs"

    @property
    def repo(self) -> Path:
        return Path(self.var_root_dir.get().strip()) / "BeamNG.Earth"

    # -------------------------------------------------------------------------
    # Theme & Styles
    # -------------------------------------------------------------------------

    def _setup_styles(self) -> None:
        s = ttk.Style(self)
        s.theme_use("clam")

        bg = "#0f1217"
        side = "#131720"
        card = "#171c26"
        field_bg = "#202736"
        fg = "#e5e9f0"
        dim = "#8b95a5"
        border = "#283142"

        s.configure(".", background=bg, foreground=fg, font=("Segoe UI", 10))
        s.configure("TFrame", background=bg)
        s.configure("Side.TFrame", background=side)
        s.configure("Card.TFrame", background=card, relief="flat")
        s.configure("Topbar.TFrame", background="#141923")
        s.configure("TLabelframe", background=card, foreground="#93a3b8", bordercolor=border, relief="solid")
        s.configure("TLabelframe.Label", background=card, foreground="#93a3b8", font=("Segoe UI", 9, "bold"))

        s.configure("TLabel", background=card, foreground=fg)
        s.configure("Bg.TLabel", background=bg, foreground=fg)
        s.configure("Side.TLabel", background=side, foreground=fg)
        s.configure("Top.TLabel", background="#141923", foreground=fg)
        s.configure("Title.TLabel", background=bg, foreground="#f8fafc", font=("Segoe UI", 15, "bold"))
        s.configure("Sub.TLabel", background=bg, foreground=dim, font=("Segoe UI", 9))
        s.configure("CardTitle.TLabel", background=card, foreground="#f8fafc", font=("Segoe UI", 10, "bold"))
        s.configure("Dim.TLabel", background=card, foreground=dim, font=("Segoe UI", 9))
        s.configure("Warn.TLabel", background=card, foreground="#fbbf24", font=("Segoe UI", 9))

        s.configure("TCheckbutton", background=card, foreground=fg)
        s.map("TCheckbutton", background=[("active", card)], foreground=[("disabled", "#4b5563")])
        s.configure("TEntry", fieldbackground=field_bg, foreground=fg, insertcolor="#ffffff", bordercolor=border)
        s.map("TEntry", fieldbackground=[("disabled", "#161b25")], foreground=[("disabled", "#4b5563")])
        s.configure("TCombobox", fieldbackground=field_bg, background=field_bg, foreground=fg, arrowcolor=fg, bordercolor=border)
        s.map("TCombobox", fieldbackground=[("readonly", field_bg), ("disabled", "#161b25")],
              foreground=[("readonly", fg), ("disabled", "#4b5563")])

        s.configure("Nav.TButton", background=side, foreground="#cbd5e1", anchor="w", padding=(14, 10), font=("Segoe UI", 10))
        s.map("Nav.TButton", background=[("active", "#1d2433")], foreground=[("active", "#ffffff")])
        s.configure("NavActive.TButton", background="#1e293b", foreground="#38bdf8", anchor="w", padding=(14, 10), font=("Segoe UI", 10, "bold"))
        s.map("NavActive.TButton", background=[("active", "#253349")])
        s.configure("Primary.TButton", background="#2563eb", foreground="#ffffff", font=("Segoe UI", 10, "bold"), padding=(12, 7))
        s.map("Primary.TButton", background=[("active", "#1d4ed8"), ("disabled", "#263042")], foreground=[("disabled", "#64748b")])
        s.configure("Success.TButton", background="#16a34a", foreground="#ffffff", font=("Segoe UI", 10, "bold"), padding=(12, 7))
        s.map("Success.TButton", background=[("active", "#15803d"), ("disabled", "#263042")])
        s.configure("Danger.TButton", background="#dc2626", foreground="#ffffff", font=("Segoe UI", 10, "bold"), padding=(12, 7))
        s.map("Danger.TButton", background=[("active", "#b91c1c"), ("disabled", "#263042")], foreground=[("disabled", "#64748b")])
        s.configure("TButton", background="#232b3b", foreground=fg, padding=(10, 6))
        s.map("TButton", background=[("active", "#2f3a4f"), ("disabled", "#1b212d")], foreground=[("disabled", "#64748b")])

        s.configure("Horizontal.TProgressbar", troughcolor="#1e2533", background="#22c55e", thickness=14, bordercolor="#283142")

    # -------------------------------------------------------------------------
    # Main Shell Layout (Top Status Bar + Left Sidebar + Pages + Bottom Console)
    # -------------------------------------------------------------------------

    def _badge(self, parent: tk.Widget, text: str) -> tk.Label:
        lbl = tk.Label(parent, text=text, bg="#1e293b", fg="#cbd5e1", font=("Segoe UI", 9, "bold"), padx=9, pady=2)
        lbl.pack(side=tk.RIGHT, padx=(6, 0))
        return lbl

    def _build_layout(self) -> None:
        top = ttk.Frame(self, style="Topbar.TFrame", padding=(14, 8))
        top.pack(fill=tk.X)

        ttk.Label(top, text="VILNIUS STUDIO", style="Top.TLabel", font=("Segoe UI", 11, "bold"), foreground="#38bdf8").pack(side=tk.LEFT)
        ttk.Label(top, text="  |  BeamNG.Earth Control Center", style="Top.TLabel", foreground="#64748b", font=("Segoe UI", 9)).pack(side=tk.LEFT)

        self.badge_ram = self._badge(top, "RAM: ...")
        self.badge_lm = self._badge(top, "LM Studio: ...")
        self.badge_beam = self._badge(top, "BeamNG: ...")
        self.badge_earthd = self._badge(top, "earthd: ...")
        self.badge_cache = self._badge(top, "Cache: checking…")
        self.badge_cache.configure(cursor="hand2")
        self.badge_cache.bind("<Button-1>", lambda _e: self.refresh_freshness_async(force=True))
        Tooltip(self.badge_cache, lambda: "\n".join(
            [self.fresh.get("text", "")] + [f"• {ln}" for ln in self.fresh.get("lines", [])] + ["(click to re-check)"]))

        v_pane = tk.PanedWindow(self, orient=tk.VERTICAL, bg="#0f1217", sashwidth=5, sashrelief="flat", bd=0)
        v_pane.pack(fill=tk.BOTH, expand=True)

        upper = ttk.Frame(v_pane)
        v_pane.add(upper, stretch="always", minsize=self.px(380))

        sidebar = ttk.Frame(upper, style="Side.TFrame", width=self.px(215))
        sidebar.pack(side=tk.LEFT, fill=tk.Y)
        sidebar.pack_propagate(False)

        ttk.Label(sidebar, text="WORKFLOW", style="Side.TLabel", foreground="#64748b", font=("Segoe UI", 8, "bold")).pack(anchor="w", padx=14, pady=(14, 6))

        self.nav_buttons: dict[str, ttk.Button] = {}
        nav_items = [
            ("dashboard", "  1. Mission Control"),
            ("prewarmer", "  2. City Pre-Warmer"),
            ("assets", "  3. Landmarks & Props"),
            ("qcsync", "  4. QC, Sync & Cache"),
            ("settings", "  5. Paths & Settings"),
        ]
        for key, label in nav_items:
            btn = ttk.Button(sidebar, text=label, style="Nav.TButton", command=lambda k=key: self._select_page(k))
            btn.pack(fill=tk.X, padx=6, pady=2)
            self.nav_buttons[key] = btn

        ttk.Separator(sidebar, orient=tk.HORIZONTAL).pack(fill=tk.X, padx=12, pady=14)
        ttk.Label(sidebar, text="QUICK FOLDERS", style="Side.TLabel", foreground="#64748b", font=("Segoe UI", 8, "bold")).pack(anchor="w", padx=14, pady=(0, 6))
        for lbl, fn in [
            ("Open cache\\blocks", lambda: self._open_path(self.cache_dir / "blocks")),
            ("Open logs\\", lambda: self._open_path(self.logs_dir)),
            ("Open debug_plots", lambda: self._open_path(self.repo / "tmp" / "debug_plots")),
            ("Open Mod Source", lambda: self._open_path(self.mod_source_dir)),
            ("Open Unpacked Mod", lambda: self._open_path(self.mod_unpacked_dir)),
        ]:
            ttk.Button(sidebar, text=f"  {lbl}", style="Nav.TButton", command=fn).pack(fill=tk.X, padx=6, pady=1)

        self.page_host = ttk.Frame(upper, padding=(16, 12))
        self.page_host.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.pages: dict[str, ttk.Frame] = {}
        self._build_dashboard_page()
        self._build_prewarmer_page()
        self._build_assets_page()
        self._build_qcsync_page()
        self._build_settings_page()

        dock = ttk.Frame(v_pane, padding=(12, 8))
        v_pane.add(dock, stretch="never", minsize=self.px(210), height=self.px(240))
        self._build_runner_dock(dock)

    def _select_page(self, key: str) -> None:
        self.current_page = key
        for k, frame in self.pages.items():
            if k == key:
                frame.pack(fill=tk.BOTH, expand=True)
            else:
                frame.pack_forget()
        for k, btn in self.nav_buttons.items():
            btn.configure(style="NavActive.TButton" if k == key else "Nav.TButton")
        if key == "prewarmer":
            self.after(40, self.map_canvas.redraw)

    # -------------------------------------------------------------------------
    # Page 1: Mission Control (Dashboard)
    # -------------------------------------------------------------------------

    def _build_dashboard_page(self) -> None:
        page = ttk.Frame(self.page_host)
        self.pages["dashboard"] = page

        ttk.Label(page, text="Mission Control", style="Title.TLabel").pack(anchor="w")
        ttk.Label(
            page,
            text="Recommended order: 1) Build Props/Landmarks  →  2) Run QC & Sync Mod  →  3) Pre-Warm City Cache  →  4) Launch BeamNG.drive",
            style="Sub.TLabel",
        ).pack(anchor="w", pady=(2, 12))

        cards_grid = ttk.Frame(page)
        cards_grid.pack(fill=tk.X, pady=(0, 8))
        for i in range(3):
            cards_grid.columnconfigure(i, weight=1, uniform="dash")

        def make_card(parent, r, c, title, desc, btn_text, btn_style, cmd, tag_text="", tag_bg="#1e293b", tag_fg="#94a3b8"):
            f = ttk.Frame(parent, style="Card.TFrame", padding=12)
            f.grid(row=r, column=c, sticky="nsew", padx=5, pady=5)
            hdr = ttk.Frame(f, style="Card.TFrame")
            hdr.pack(fill=tk.X)
            ttk.Label(hdr, text=title, style="CardTitle.TLabel").pack(side=tk.LEFT)
            if tag_text:
                tk.Label(hdr, text=tag_text, bg=tag_bg, fg=tag_fg, font=("Segoe UI", 8, "bold"), padx=6, pady=1).pack(side=tk.RIGHT)
            ttk.Label(f, text=desc, style="Dim.TLabel", wraplength=self.px(260), justify="left").pack(anchor="w", pady=(6, 10), fill=tk.X)
            ttk.Button(f, text=btn_text, style=btn_style, command=cmd).pack(anchor="w")
            return f

        make_card(cards_grid, 0, 0, "Quick Play Bake (Core Urban)",
                  "Road geotiles + farfin for central Vilnius, then the 256 m block grid around the anchor.",
                  "▶ Bake Core Urban", "Primary.TButton",
                  lambda: self._quick_preset_run("Core Urban Vilnius (14x14 km | Fast ~15-20m)"),
                  "~15–20m", "#14532d", "#86efac")
        make_card(cards_grid, 0, 1, "Full Vilnius LoD2 Metro",
                  "The whole vilnius_lod2 footprint (roads + farfin + stride-2 blocks). Best left unattended.",
                  "▶ Bake Full Metro", "TButton",
                  lambda: self._quick_preset_run("Full Vilnius LoD2 (26x29 km | Full Metro)"),
                  "~40–70m", "#78350f", "#fde68a")
        make_card(cards_grid, 0, 2, "All 8 Major Highways",
                  "Every 256 m block on Vakarinis, Geležinio Vilko, A1, A2, A3, Ozo, Molėtų & Nemenčinės.",
                  "▶ Bake Highways", "TButton",
                  lambda: self._quick_preset_run("All 8 Major Highways (256 m blocks)"),
                  "~1–2m warm", "#1e3a8a", "#93c5fd")
        make_card(cards_grid, 1, 0, "Run Full QC Suite",
                  "Road asset carriageway clearance and landmark mesh integrity gates.",
                  "✓ Run All QC", "TButton", self._run_all_qc, "SAFE", "#1e293b", "#38bdf8")
        make_card(cards_grid, 1, 1, "Sync Mod → Unpacked",
                  "Robocopy of the mod source into the game's unpacked mod (never .bak*, __pycache__ or PNG "
                  "intermediates that have a DDS).",
                  "⇄ Sync Now", "Success.TButton", lambda: self._run_mod_sync(dry_run=False), "DEPLOY", "#14532d", "#86efac")
        make_card(cards_grid, 1, 2, "Full Pre-Drive Pipeline",
                  "Queues: QC Clearance → QC Landmarks → Sync Mod → Core Urban Bake in one automated sequence.",
                  "⚡ Run Pipeline", "Primary.TButton", self._run_pre_drive_pipeline, "AUTO", "#4c1d95", "#ddd6fe")

        # Launch & Runtime card
        lr = ttk.LabelFrame(page, text="LAUNCH & RUNTIME", padding=10)
        lr.pack(fill=tk.X, pady=(4, 8))
        row1 = ttk.Frame(lr, style="Card.TFrame")
        row1.pack(fill=tk.X)
        ttk.Button(row1, text="🚗 Launch BeamNG.drive", style="Primary.TButton", command=self._launch_beamng).pack(side=tk.LEFT)
        self.rt_game_lbl = ttk.Label(row1, text="", style="Dim.TLabel")
        self.rt_game_lbl.pack(side=tk.LEFT, padx=(10, 0))
        row2 = ttk.Frame(lr, style="Card.TFrame")
        row2.pack(fill=tk.X, pady=(8, 0))
        self.rt_earthd_lbl = tk.Label(row2, text="earthd: checking…", bg="#1e293b", fg="#cbd5e1",
                                      font=("Segoe UI", 9, "bold"), padx=8, pady=2)
        self.rt_earthd_lbl.pack(side=tk.LEFT)
        ttk.Button(row2, text="Start Server (run_vilnius.bat)", command=self._start_earthd).pack(side=tk.LEFT, padx=(8, 4))
        ttk.Button(row2, text="Stop Server", command=self._stop_earthd).pack(side=tk.LEFT, padx=4)
        ttk.Button(row2, text="Open Latest Server Log", command=self._open_latest_server_log).pack(side=tk.LEFT, padx=4)

        # Traffic mod card (hwTraffic, DeRamp/beamng-earth-traffic; scripts/vilnius_hwtraffic.py, round_vilnius_traffic)
        tf = ttk.LabelFrame(page, text="TRAFFIC MOD (hwTraffic: tiered kinematic + physics traffic)", padding=10)
        tf.pack(fill=tk.X, pady=(4, 8))
        trow = ttk.Frame(tf, style="Card.TFrame")
        trow.pack(fill=tk.X)
        self.traffic_lbl = tk.Label(trow, text="hwTraffic: checking…", bg="#1e293b", fg="#cbd5e1",
                                    font=("Segoe UI", 9, "bold"), padx=8, pady=2)
        self.traffic_lbl.pack(side=tk.LEFT)
        ttk.Button(trow, text="Apply Vilnius 6-Core Preset", style="Primary.TButton",
                   command=self._apply_traffic_preset).pack(side=tk.LEFT, padx=(8, 4))
        ttk.Button(trow, text="Re-check", command=self._refresh_traffic_status_async).pack(side=tk.LEFT, padx=4)
        Tooltip(self.traffic_lbl, lambda: getattr(self, "_traffic_tip", ""))
        ttk.Label(tf, text="Preset: 5 physics cars on highways (+1 hidden standby), max 6 with city traffic, kinematic "
                           "cars to 6 km (8 km lights at night), EU car pool, FPS guard 60 fps. Close BeamNG first.",
                  style="Dim.TLabel", wraplength=self.px(900), justify="left").pack(anchor="w", pady=(6, 0))
        self._refresh_traffic_status_async()

        info = ttk.LabelFrame(page, text="ENVIRONMENT & CACHE STATUS", padding=10)
        info.pack(fill=tk.BOTH, expand=True, pady=(4, 0))

        self.dash_status_lbl = ttk.Label(info, text="Scanning workspace...", style="Dim.TLabel", justify="left")
        self.dash_status_lbl.pack(anchor="w", fill=tk.X)

        btn_row = ttk.Frame(info, style="Card.TFrame")
        btn_row.pack(anchor="w", pady=(8, 0))
        ttk.Button(btn_row, text="Refresh Cache Stats", command=self._scan_cache_stats_async).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(btn_row, text="Re-check Cache Keys", command=lambda: self.refresh_freshness_async(force=True)).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(btn_row, text="Compile-Check All Python Files", command=self._run_py_compile_sweep).pack(side=tk.LEFT)

        self._scan_cache_stats_async()

    # -------------------------------------------------------------------------
    # Page 2: City Pre-Warmer (Interactive Map + Full Options)
    # -------------------------------------------------------------------------

    def _build_prewarmer_page(self) -> None:
        page = ttk.Frame(self.page_host)
        self.pages["prewarmer"] = page

        hdr = ttk.Frame(page)
        hdr.pack(fill=tk.X, pady=(0, 8))
        ttk.Label(hdr, text="City Pre-Warmer", style="Title.TLabel").pack(side=tk.LEFT)
        ttk.Button(hdr, text="Copy CLI Command", command=self._copy_prewarm_cli).pack(side=tk.RIGHT, padx=(6, 0))
        ttk.Button(hdr, text="Exact Plan (dry-run)", command=self._exact_plan_async).pack(side=tk.RIGHT, padx=(6, 0))
        ttk.Button(hdr, text="▶ Start Configured Bake", style="Primary.TButton", command=self._start_configured_bake).pack(side=tk.RIGHT)
        ttk.Button(hdr, text="▶ Pre-cached Areas (headless)", command=self._start_headless_areas).pack(side=tk.RIGHT, padx=(0, 6))

        body = ttk.Frame(page)
        body.pack(fill=tk.BOTH, expand=True)
        body.columnconfigure(0, weight=5)
        body.columnconfigure(1, weight=6)
        body.rowconfigure(0, weight=1)

        left = ttk.LabelFrame(body, text="INTERACTIVE VILNIUS COVERAGE MAP", padding=8)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 8))

        toggles = ttk.Frame(left, style="Card.TFrame")
        toggles.pack(fill=tk.X, pady=(0, 4))
        self.map_canvas = VilniusMapCanvas(left, on_bbox_change=self._on_map_bbox_drawn,
                                           width=self.px(380), height=self.px(300))
        ttk.Checkbutton(toggles, text="Show Cached Coverage", variable=self.map_canvas.show_coverage,
                        command=self.map_canvas.redraw).pack(side=tk.LEFT)
        ttk.Checkbutton(toggles, text="Show Landmarks", variable=self.map_canvas.show_landmarks,
                        command=self.map_canvas.redraw).pack(side=tk.LEFT, padx=(10, 0))
        self.map_status_lbl = ttk.Label(toggles, text="loading map data…", style="Dim.TLabel")
        self.map_status_lbl.pack(side=tk.RIGHT)
        self.map_canvas.pack(fill=tk.BOTH, expand=True)

        self.est_label = ttk.Label(left, text="Estimate: —", style="Dim.TLabel", justify="left", wraplength=self.px(460))
        self.est_label.pack(anchor="w", pady=(6, 0))

        right = ttk.Frame(body)
        right.grid(row=0, column=1, sticky="nsew")

        p_box = ttk.LabelFrame(right, text="1. PRESET & MODE", padding=8)
        p_box.pack(fill=tk.X, pady=(0, 8))

        ttk.Label(p_box, text="Preset:").grid(row=0, column=0, sticky="w", padx=(0, 6), pady=3)
        cb_preset = ttk.Combobox(p_box, textvariable=self.preset_var, values=list(BAKE_PRESETS.keys()), state="readonly")
        cb_preset.grid(row=0, column=1, columnspan=3, sticky="we", pady=3)
        cb_preset.bind("<<ComboboxSelected>>", lambda _e: self._apply_preset(self.preset_var.get()))

        self.preset_desc_lbl = ttk.Label(p_box, text="", style="Dim.TLabel", wraplength=self.px(440))
        self.preset_desc_lbl.grid(row=1, column=0, columnspan=4, sticky="w", pady=(2, 6))

        ttk.Label(p_box, text="Mode:").grid(row=2, column=0, sticky="w", padx=(0, 6), pady=3)
        modes = list(self.prewarm_spec.get("flags", {}).get("mode", {}).get("choices") or MODE_FLAGS.keys())
        cb_mode = ttk.Combobox(p_box, textvariable=self.mode_var, values=[m for m in modes if m in MODE_FLAGS],
                               state="readonly", width=14)
        cb_mode.grid(row=2, column=1, sticky="w", pady=3)
        cb_mode.bind("<<ComboboxSelected>>", lambda _e: self._sync_prewarm_ui())

        ttk.Label(p_box, text="Stride:").grid(row=2, column=2, sticky="e", padx=(10, 6), pady=3)
        self.cb_stride = ttk.Combobox(p_box, textvariable=self.stride_var, values=["2", "1"], state="readonly", width=8)
        self.cb_stride.grid(row=2, column=3, sticky="w", pady=3)
        self.cb_stride.bind("<<ComboboxSelected>>", lambda _e: self._sync_prewarm_ui())
        Tooltip(self.cb_stride, "Block grid = 128 m × stride. Keep 2: live requests blocks on the 256 m grid "
                                "(follow.lua GRID_512) keyed on the exact centre. Stride 1 builds 4× the blocks, "
                                "3 of 4 never requested.")
        p_box.columnconfigure(1, weight=1)

        a_box = ttk.LabelFrame(right, text="2. AREA, ANCHOR & CORRIDORS", padding=8)
        a_box.pack(fill=tk.X, pady=(0, 8))

        ttk.Label(a_box, text="Anchor(s):").grid(row=0, column=0, sticky="w", padx=(0, 6), pady=3)
        self.ent_anc = ttk.Entry(a_box, textvariable=self.anchor_var, width=18)
        self.ent_anc.grid(row=0, column=1, sticky="w", pady=3)
        self.ent_anc.bind("<KeyRelease>", lambda _e: self._sync_prewarm_ui())

        ttk.Label(a_box, text="Radius km:").grid(row=0, column=2, sticky="e", padx=(8, 6), pady=3)
        self.ent_rad = ttk.Entry(a_box, textvariable=self.radius_var, width=8)
        self.ent_rad.grid(row=0, column=3, sticky="w", pady=3)
        self.ent_rad.bind("<KeyRelease>", lambda _e: self._sync_prewarm_ui())

        ttk.Label(a_box, text="BBox (s,w,n,e):").grid(row=1, column=0, sticky="w", padx=(0, 6), pady=3)
        self.ent_bbox = ttk.Entry(a_box, textvariable=self.bbox_var)
        self.ent_bbox.grid(row=1, column=1, columnspan=2, sticky="we", pady=3)
        self.ent_bbox.bind("<KeyRelease>", lambda _e: self._sync_prewarm_ui())

        bbox_btns = ttk.Frame(a_box, style="Card.TFrame")
        bbox_btns.grid(row=1, column=3, sticky="e", padx=(6, 0))
        self.btn_core = ttk.Button(bbox_btns, text="Core", width=5, command=lambda: self._set_bbox_tuple(VILNIUS_CORE_BBOX))
        self.btn_core.pack(side=tk.LEFT, padx=1)
        self.btn_lod2 = ttk.Button(bbox_btns, text="LoD2", width=5, command=lambda: self._set_bbox_tuple(self.map_canvas.lod2_bounds))
        self.btn_lod2.pack(side=tk.LEFT, padx=1)

        ttk.Label(a_box, text="Levels (farfin):").grid(row=2, column=0, sticky="w", padx=(0, 6), pady=3)
        self.ent_levels = ttk.Entry(a_box, textvariable=self.levels_var, width=14)
        self.ent_levels.grid(row=2, column=1, sticky="w", pady=3)
        self.ent_levels.bind("<KeyRelease>", lambda _e: self._sync_prewarm_ui())

        corr_frame = ttk.Frame(a_box, style="Card.TFrame")
        corr_frame.grid(row=3, column=0, columnspan=4, sticky="we", pady=(6, 0))
        self.corr_checks: list[ttk.Checkbutton] = []
        for idx, (cid, cname) in enumerate(CORRIDORS):
            cb = ttk.Checkbutton(corr_frame, text=cname, variable=self.corridor_vars[cid], command=self._sync_prewarm_ui)
            cb.grid(row=idx // 2, column=idx % 2, sticky="w", padx=(0, 10), pady=1)
            self.corr_checks.append(cb)
        a_box.columnconfigure(1, weight=1)
        self.mode_hint_lbl = ttk.Label(a_box, text="", style="Dim.TLabel", wraplength=self.px(460))
        self.mode_hint_lbl.grid(row=4, column=0, columnspan=4, sticky="w", pady=(6, 0))

        perf = ttk.LabelFrame(right, text="3. PERFORMANCE & FLAGS", padding=8)
        perf.pack(fill=tk.X)

        ttk.Checkbutton(perf, text="Auto workers (script default)", variable=self.auto_workers_var,
                        command=self._sync_prewarm_ui).grid(row=0, column=0, columnspan=2, sticky="w", pady=3)
        ttk.Label(perf, text="Workers:").grid(row=0, column=2, sticky="e", padx=(8, 6), pady=3)
        self.w_spin = tk.Spinbox(
            perf, from_=1, to=max(16, os.cpu_count() or 16), textvariable=self.workers_var, width=5,
            bg="#202736", fg="#e5e9f0", insertbackground="#ffffff", relief="flat",
            disabledbackground="#161b25", disabledforeground="#4b5563",
            command=self._sync_prewarm_ui,
        )
        self.w_spin.grid(row=0, column=3, sticky="w", pady=3)
        self.w_spin.bind("<KeyRelease>", lambda _e: self._sync_prewarm_ui())
        self.btn_auto_ram = ttk.Button(perf, text="Auto-RAM", command=self._auto_set_workers)
        self.btn_auto_ram.grid(row=0, column=4, sticky="w", padx=6)
        Tooltip(self.w_spin, "Auto lets the pre-warmer pick: one per physical core capped by free RAM for blocks, "
                             "(free GB − 3) / 1.4 for road geotiles.")

        ttk.Checkbutton(perf, text="Dry Run (--dry-run)", variable=self.dry_run_var, command=self._sync_prewarm_ui).grid(row=1, column=0, columnspan=2, sticky="w")
        ttk.Checkbutton(perf, text="Offline (--offline)", variable=self.offline_var, command=self._sync_prewarm_ui).grid(row=1, column=2, columnspan=3, sticky="w")
        ttk.Checkbutton(perf, text="Reuse unchanged tiles (--reuse-unchanged: copy road/far tiles no code change reaches)",
                        variable=self.reuse_var, command=self._sync_prewarm_ui).grid(row=2, column=0, columnspan=5, sticky="w")

        self.flag_warn_lbl = ttk.Label(perf, text="", style="Warn.TLabel", wraplength=self.px(480))
        self.flag_warn_lbl.grid(row=3, column=0, columnspan=5, sticky="w", pady=(4, 0))
        self.cli_preview_lbl = ttk.Label(perf, text="", style="Dim.TLabel", font=("Consolas", 8), wraplength=self.px(480))
        self.cli_preview_lbl.grid(row=4, column=0, columnspan=5, sticky="w", pady=(6, 0))

    # -------------------------------------------------------------------------
    # Page 3: Landmarks, Props & Batch Queue
    # -------------------------------------------------------------------------

    def _build_assets_page(self) -> None:
        page = ttk.Frame(self.page_host)
        self.pages["assets"] = page

        hdr = ttk.Frame(page)
        hdr.pack(fill=tk.X, pady=(0, 8))
        ttk.Label(hdr, text="Landmarks, Props & Build Pipeline", style="Title.TLabel").pack(side=tk.LEFT)
        ttk.Button(hdr, text="▶ Run Checked Batch Queue", style="Primary.TButton", command=self._run_checked_assets).pack(side=tk.RIGHT)

        ttk.Label(
            page,
            text="Check items to queue them. Badges: CACHE-SAFE / DATA·RE-BAKE (changes the road code_key) / BLENDER / "
                 "NEEDS ARGS. Scripts found on disk are listed under 'Discovered'.",
            style="Sub.TLabel",
        ).pack(anchor="w", pady=(0, 8))

        canvas = tk.Canvas(page, bg="#0f1217", highlightthickness=0)
        vsb = ttk.Scrollbar(page, orient=tk.VERTICAL, command=canvas.yview)
        inner = ttk.Frame(canvas)
        inner.bind("<Configure>", lambda _e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas_win = canvas.create_window((0, 0), window=inner, anchor="nw")
        canvas.bind("<Configure>", lambda e: canvas.itemconfigure(canvas_win, width=e.width))
        canvas.configure(yscrollcommand=vsb.set)
        canvas.bind("<Enter>", lambda _e: canvas.bind_all("<MouseWheel>", lambda ev: canvas.yview_scroll(int(-ev.delta / 120), "units")))
        canvas.bind("<Leave>", lambda _e: canvas.unbind_all("<MouseWheel>"))

        vsb.pack(side=tk.RIGHT, fill=tk.Y)
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        categories: dict[str, list[AssetAction]] = {}
        for act in self.actions:
            categories.setdefault(act.category, []).append(act)

        repo = self.repo
        for cat_name, items in categories.items():
            box = ttk.LabelFrame(inner, text=cat_name.upper(), padding=8)
            box.pack(fill=tk.X, pady=(0, 8))

            for act in items:
                script_path = repo / act.rel_script
                exists = script_path.exists()
                can_run = exists and act.runnable
                var = tk.BooleanVar(value=False)
                self.batch_vars[act.key] = var

                row = ttk.Frame(box, style="Card.TFrame", padding=(4, 5))
                row.pack(fill=tk.X)

                cb = ttk.Checkbutton(row, variable=var)
                cb.pack(side=tk.LEFT, padx=(0, 6))
                if not can_run:
                    cb.configure(state=tk.DISABLED)

                text_col = ttk.Frame(row, style="Card.TFrame")
                text_col.pack(side=tk.LEFT, fill=tk.X, expand=True)

                title_row = ttk.Frame(text_col, style="Card.TFrame")
                title_row.pack(anchor="w")
                ttk.Label(title_row, text=act.title, style="CardTitle.TLabel").pack(side=tk.LEFT)

                def badge(txt, bg, fg):
                    tk.Label(title_row, text=txt, bg=bg, fg=fg, font=("Segoe UI", 7, "bold"), padx=5).pack(side=tk.LEFT, padx=(6, 0))
                if not exists:
                    badge("MISSING", "#450a0a", "#fca5a5")
                elif not act.runnable:
                    badge("NEEDS ARGS", "#450a0a", "#fca5a5")
                elif act.affects_code_key:
                    badge("DATA / RE-BAKE", "#78350f", "#fde68a")
                else:
                    badge("CACHE-SAFE", "#14532d", "#86efac")
                if act.runner == "blender":
                    badge("BLENDER", "#1e3a8a", "#93c5fd")

                ttk.Label(text_col, text=f"{act.description}  ({act.rel_script})", style="Dim.TLabel",
                          wraplength=self.px(720), justify="left").pack(anchor="w")
                if act.note:
                    ttk.Label(text_col, text=act.note, style="Warn.TLabel", wraplength=self.px(720), justify="left").pack(anchor="w")

                btns = ttk.Frame(row, style="Card.TFrame")
                btns.pack(side=tk.RIGHT)
                b_run = ttk.Button(btns, text="▶ Run", width=7, command=lambda a=act: self._run_asset_action(a))
                b_run.pack(side=tk.LEFT, padx=2)
                b_chk = ttk.Button(btns, text="Syntax", width=7, command=lambda a=act: self._syntax_check_action(a))
                b_chk.pack(side=tk.LEFT, padx=2)
                plot_dir = debug_plot_dir_for(script_path, repo) if exists else None
                if plot_dir is not None or act.landmark_id:
                    b_plot = ttk.Button(btns, text="Debug Plot", width=10,
                                        command=lambda a=act, d=plot_dir: self._view_debug_plot(a, d))
                    b_plot.pack(side=tk.LEFT, padx=2)
                    Tooltip(b_plot, lambda d=plot_dir, a=act: self._plot_tip(a, d))
                if not can_run:
                    b_run.configure(state=tk.DISABLED)
                if not exists:
                    b_chk.configure(state=tk.DISABLED)

    # -------------------------------------------------------------------------
    # Page 4: QC, Sync & Cache Maintenance
    # -------------------------------------------------------------------------

    def _build_qcsync_page(self) -> None:
        page = ttk.Frame(self.page_host)
        self.pages["qcsync"] = page

        ttk.Label(page, text="QC, Deployment Sync & Maintenance", style="Title.TLabel").pack(anchor="w")
        ttk.Label(page, text="Safely verify scripts, sync mod files into BeamNG.drive unpacked mods, and manage cache hygiene.", style="Sub.TLabel").pack(anchor="w", pady=(2, 12))

        sync_box = ttk.LabelFrame(page, text="MOD DEPLOYMENT (ROBOCOPY SYNC)", padding=10)
        sync_box.pack(fill=tk.X, pady=(0, 10))

        self.sync_src_lbl = ttk.Label(sync_box, text="", style="Dim.TLabel")
        self.sync_src_lbl.pack(anchor="w")
        self.sync_dst_lbl = ttk.Label(sync_box, text="", style="Dim.TLabel")
        self.sync_dst_lbl.pack(anchor="w", pady=(2, 2))
        ttk.Label(sync_box, text="Never copied: " + " ".join(SYNC_EXCLUDE_FILES) + "  ·  dirs " + " ".join(SYNC_EXCLUDE_DIRS)
                  + "  ·  any .png that has a .dds of the same name beside it (texconv intermediate). "
                    "Copy only (/E /XO): nothing in the unpacked mod is ever deleted.",
                  style="Dim.TLabel", wraplength=self.px(820), justify="left").pack(anchor="w", pady=(0, 8))
        self._refresh_sync_labels()

        srow = ttk.Frame(sync_box, style="Card.TFrame")
        srow.pack(anchor="w")
        ttk.Button(srow, text="Preview Changes (Dry-Run)", command=lambda: self._run_mod_sync(dry_run=True)).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Button(srow, text="⇄ Sync Mod → Unpacked", style="Success.TButton", command=lambda: self._run_mod_sync(dry_run=False)).pack(side=tk.LEFT)

        qc_box = ttk.LabelFrame(page, text="QUALITY CONTROL & VALIDATION", padding=10)
        qc_box.pack(fill=tk.X, pady=(0, 10))
        qrow = ttk.Frame(qc_box, style="Card.TFrame")
        qrow.pack(anchor="w")
        ttk.Button(qrow, text="Run Road Clearance QC", command=lambda: self._run_action_by_key("qc_clearance")).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Button(qrow, text="Run Landmark Meshes QC", command=lambda: self._run_action_by_key("qc_landmarks")).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Button(qrow, text="py_compile All Project Scripts", command=self._run_py_compile_sweep).pack(side=tk.LEFT)

        maint_box = ttk.LabelFrame(page, text="CACHE, CLEANUP & GIT HYGIENE", padding=10)
        maint_box.pack(fill=tk.X)
        mrow = ttk.Frame(maint_box, style="Card.TFrame")
        mrow.pack(anchor="w")
        ttk.Button(mrow, text="Scan Cache Disk Usage", command=self._scan_cache_stats_async).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Button(mrow, text="Clean .bak_* Temp Files in scripts/", command=self._clean_temp_baks).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Button(mrow, text="Modified Files (git status)", command=self._show_git_status).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Button(mrow, text="Open _backup_before_claude_fixes", command=lambda: self._open_path(Path(self.var_root_dir.get()) / "_backup_before_claude_fixes")).pack(side=tk.LEFT)

    def _refresh_sync_labels(self) -> None:
        self.sync_src_lbl.configure(text=f"Source :  {self.mod_source_dir}")
        self.sync_dst_lbl.configure(text=f"Target :  {self.mod_unpacked_dir}")

    # -------------------------------------------------------------------------
    # Page 5: Paths & Settings
    # -------------------------------------------------------------------------

    def _build_settings_page(self) -> None:
        page = ttk.Frame(self.page_host)
        self.pages["settings"] = page

        ttk.Label(page, text="Paths & Studio Settings", style="Title.TLabel").pack(anchor="w")
        ttk.Label(page, text="Saved to logs/vilnius_studio_config.json (window size, last tab, preset, BBox and workers are saved on exit too).", style="Sub.TLabel").pack(anchor="w", pady=(2, 12))

        box = ttk.LabelFrame(page, text="WORKSPACE PATHS", padding=12)
        box.pack(fill=tk.X)

        rows = [
            ("Project Root:", self.var_root_dir, True),
            ("Python venv (.exe):", self.var_python_exe, False),
            ("Unpacked Mod Folder:", self.var_unpacked_mod, True),
            ("BeamNG.drive .exe:", self.var_beamng_exe, False),
            ("Blender .exe:", self.var_blender_exe, False),
            ("Blender PYTHONPATH (Pillow py3.10):", self.var_blender_pypath, True),
            ("RAM Budget / Worker (GB):", self.var_ram_budget, None),
        ]
        for idx, (lbl, var, is_dir) in enumerate(rows):
            ttk.Label(box, text=lbl).grid(row=idx, column=0, sticky="w", padx=(0, 10), pady=5)
            ttk.Entry(box, textvariable=var, width=64).grid(row=idx, column=1, sticky="we", pady=5)
            if is_dir is True:
                ttk.Button(box, text="Browse...", command=lambda v=var: self._browse_dir(v)).grid(row=idx, column=2, padx=(8, 0), pady=5)
            elif is_dir is False:
                ttk.Button(box, text="Browse...", command=lambda v=var: self._browse_file(v)).grid(row=idx, column=2, padx=(8, 0), pady=5)
        box.columnconfigure(1, weight=1)

        abox = ttk.LabelFrame(page, text="APPEARANCE", padding=12)
        abox.pack(fill=tk.X, pady=(10, 0))
        ttk.Label(abox, text="UI zoom (fonts + layout, 0.7–1.6; applies on next start):").grid(row=0, column=0, sticky="w")
        ttk.Combobox(abox, textvariable=self.ui_zoom_var, values=["0.8", "0.9", "1.0", "1.1", "1.25", "1.4", "1.6"],
                     width=6).grid(row=0, column=1, sticky="w", padx=(8, 0))

        nbox = ttk.LabelFrame(page, text="NOTIFICATIONS", padding=12)
        nbox.pack(fill=tk.X, pady=(10, 0))
        ttk.Checkbutton(nbox, text="Beep + Windows tray notification when a long bake / pipeline finishes or fails",
                        variable=self.notify_var).grid(row=0, column=0, columnspan=3, sticky="w")
        ttk.Label(nbox, text="Only for runs longer than (s):").grid(row=1, column=0, sticky="w", pady=(6, 0))
        ttk.Entry(nbox, textvariable=self.notify_min_var, width=8).grid(row=1, column=1, sticky="w", padx=(8, 0), pady=(6, 0))
        ttk.Button(nbox, text="Test", command=lambda: self._notify("Vilnius Studio", "Test notification", ok=True, force=True)).grid(row=1, column=2, padx=(8, 0), pady=(6, 0))

        def save():
            self._save_config()
            self._refresh_sync_labels()
            self._load_map_data_async()
        ttk.Button(page, text="Save Settings", style="Primary.TButton", command=save).pack(anchor="w", pady=12)

    # -------------------------------------------------------------------------
    # Persistent Bottom Runner & Live Telemetry Dock
    # -------------------------------------------------------------------------

    def _build_runner_dock(self, parent: ttk.Frame) -> None:
        top = ttk.Frame(parent)
        top.pack(fill=tk.X, pady=(0, 4))

        self.stage_var = tk.StringVar(value="Idle — ready")
        ttk.Label(top, textvariable=self.stage_var, style="Bg.TLabel", font=("Segoe UI", 10, "bold"), foreground="#38bdf8").pack(side=tk.LEFT)

        self.stop_btn = ttk.Button(top, text="■ Stop & Kill Tree", style="Danger.TButton", command=self.stop_all, state=tk.DISABLED)
        self.stop_btn.pack(side=tk.RIGHT, padx=(6, 0))
        ttk.Button(top, text="Clear Log", command=self._clear_console).pack(side=tk.RIGHT, padx=(6, 0))
        ttk.Checkbutton(top, text="Auto-scroll", variable=self.auto_scroll_var).pack(side=tk.RIGHT, padx=(6, 0))
        self.spark = tk.Canvas(top, width=self.px(200), height=self.px(26), bg="#090b0f", highlightthickness=1,
                               highlightbackground="#283142")
        self.spark.pack(side=tk.RIGHT, padx=(6, 0))
        Tooltip(self.spark, "Rolling speed over the last 20 s: blue = cache-hit scan speed (items found already "
                            "cached), green = true build speed (items built). Last 2 minutes shown.")

        self.pbar = ttk.Progressbar(parent, mode="determinate", maximum=100)
        self.pbar.pack(fill=tk.X, pady=(2, 4))

        self.stats_var = tk.StringVar(value="Progress: 0/0  |  Hit: 0  |  Built: 0  |  Miss: 0  |  Scan: —  |  Build: —  |  ETA: —")
        ttk.Label(parent, textvariable=self.stats_var, style="Sub.TLabel").pack(anchor="w", pady=(0, 4))

        cframe = ttk.Frame(parent)
        cframe.pack(fill=tk.BOTH, expand=True)

        self.console = tk.Text(cframe, bg="#090b0f", fg="#d0d7de", insertbackground="#ffffff", font=("Consolas", 9),
                               wrap=tk.NONE, relief="flat", borderwidth=0)
        self.console.tag_config("ok", foreground="#4ade80")
        self.console.tag_config("err", foreground="#f87171")
        self.console.tag_config("warn", foreground="#fbbf24")
        self.console.tag_config("stage", foreground="#38bdf8", font=("Consolas", 9, "bold"))
        self.console.tag_config("gui", foreground="#c084fc")

        vsb = ttk.Scrollbar(cframe, orient=tk.VERTICAL, command=self.console.yview)
        hsb = ttk.Scrollbar(cframe, orient=tk.HORIZONTAL, command=self.console.xview)
        self.console.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set)
        vsb.pack(side=tk.RIGHT, fill=tk.Y)
        hsb.pack(side=tk.BOTTOM, fill=tk.X)
        self.console.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

    # -------------------------------------------------------------------------
    # Pre-Warmer UI Logic
    # -------------------------------------------------------------------------

    def _apply_preset(self, name: str) -> None:
        p = BAKE_PRESETS[name]
        self.preset_var.set(name)
        self.mode_var.set(p["mode"])
        self.stride_var.set(p["stride"])
        self.bbox_var.set(p["bbox"])
        self.radius_var.set(p["radius_km"])
        self.levels_var.set(p["levels"])
        self.preset_desc_lbl.configure(text=p["desc"])
        chosen = set(p["corridors"])
        for cid, var in self.corridor_vars.items():
            var.set(cid in chosen if chosen else True)
        self._sync_prewarm_ui()

    def _set_bbox_tuple(self, box: tuple[float, float, float, float]) -> None:
        self.bbox_var.set(f"{box[0]:.4f},{box[1]:.4f},{box[2]:.4f},{box[3]:.4f}")
        self._sync_prewarm_ui()

    def _on_map_bbox_drawn(self, box: tuple[float, float, float, float]) -> None:
        if "bbox" not in MODE_FLAGS.get(self.mode_var.get(), set()):
            self.mode_var.set("all-lod2")
            self._log("[GUI] Drawn BBox: switched mode to all-lod2 (the current mode ignores --bbox).\n", "gui")
        self._set_bbox_tuple(box)

    def _auto_set_workers(self) -> None:
        free_gb, _, _ = get_ram_info()
        try:
            budget = max(0.8, float(self.var_ram_budget.get() or 1.4))
        except ValueError:
            budget = 1.4
        rec = max(1, min(os.cpu_count() or 6, int(free_gb // budget)))
        self.auto_workers_var.set(False)
        self.workers_var.set(rec)
        self._sync_prewarm_ui()

    def _parse_anchor(self) -> tuple[float, float]:
        a = parse_anchors_str(self.anchor_var.get())
        return a[0] if a else (54.69, 25.28)

    def _prewarm_opts(self, log_file: Path | None = None, dry_run: bool | None = None) -> dict:
        try:
            workers = int(self.workers_var.get())
        except (tk.TclError, ValueError):
            workers = 0
        return {
            "mode": self.mode_var.get(),
            "stride": self.stride_var.get(),
            "anchors": self.anchor_var.get(),
            "radius_km": self.radius_var.get(),
            "levels": self.levels_var.get(),
            "corridors": [cid for cid, v in self.corridor_vars.items() if v.get()],
            "bbox": self.bbox_var.get(),
            "workers": None if self.auto_workers_var.get() else max(1, workers),
            "offline": self.offline_var.get(),
            "dry_run": self.dry_run_var.get() if dry_run is None else dry_run,
            "reuse": self.reuse_var.get(),
            "log_file": str(log_file or (self.logs_dir / "prewarm_highways.log")),
        }

    def _build_prewarm_cmd(self) -> list[str]:
        return build_prewarm_cmd(str(self.python_exe), str(self.prewarm_script), self._prewarm_opts())

    def _sync_prewarm_ui(self) -> None:
        mode = self.mode_var.get()
        used = MODE_FLAGS.get(mode, set())

        # Only the flags this mode reads are editable; the rest are disabled (and never passed).
        def en(widget, on: bool, readonly: bool = False) -> None:
            try:
                widget.configure(state=("readonly" if readonly else tk.NORMAL) if on else tk.DISABLED)
            except tk.TclError:
                pass
        en(self.cb_stride, "stride" in used, readonly=True)
        en(self.ent_anc, "anchors" in used)
        en(self.ent_rad, "radius-km" in used)
        en(self.ent_bbox, "bbox" in used)
        en(self.btn_core, "bbox" in used)
        en(self.btn_lod2, "bbox" in used)
        en(self.ent_levels, "levels" in used)
        for cb in self.corr_checks:
            en(cb, "corridors" in used)
        auto = self.auto_workers_var.get()
        en(self.w_spin, not auto)
        hints = {
            "all-lod2": "all-lod2: BBox → road geotiles + farfin, Levels → farfin, Anchor + Stride → block grid "
                        "(radius fixed at 15.5 km by the script).",
            "city": "city: Anchor + Radius + Stride → block grid (radius capped at 15.5 km). BBox/Levels unused.",
            "highways": "highways: Anchor + Corridors + Stride. BBox/Radius/Levels unused.",
            "roads": "roads: BBox only (z17 geotiles are anchor-independent).",
            "farfin": "farfin: Anchor + BBox + Levels.",
            "powerlines": "powerlines: no area flags (external z14 cells over vilnius_lod2 + 10 km).",
        }
        self.mode_hint_lbl.configure(text=hints.get(mode, ""))

        bbox = parse_bbox_str(self.bbox_var.get())
        try:
            rad = float(self.radius_var.get() or 7.0)
        except ValueError:
            rad = 7.0
        anchors = parse_anchors_str(self.anchor_var.get()) or [(54.69, 25.28)]
        active_c = {cid for cid, v in self.corridor_vars.items() if v.get()}
        self.map_canvas.set_state(mode, bbox, rad, anchors, active_c)

        # Warnings for legal-but-costly combinations
        warns = []
        opts = self._prewarm_opts()
        errs = validate_prewarm_opts(opts)
        if self.offline_var.get() and mode in ("roads", "all-lod2"):
            warns.append("Offline road geotiles fail where z15 DEM tiles aren't cached (most of Vilnius).")
        if "stride" in used and self.stride_var.get() != "2":
            warns.append("Stride 1 builds 4× the blocks; live only requests the stride-2 (256 m) grid.")
        self.flag_warn_lbl.configure(text="  ".join(["⚠ " + w for w in errs + warns]),
                                     foreground="#f87171" if errs else "#fbbf24")

        # Estimate scope & duration (exact counts for the grid modes; "Exact Plan" asks the script itself)
        try:
            w = max(1, int(self.workers_var.get() or 6)) if not auto else 6
        except (tk.TclError, ValueError):
            w = 6
        scale = min(1.55, max(0.35, (w / 6.0) ** 0.6))
        stride = 2 if self.stride_var.get() != "1" else 1
        n_anc = len(anchors)
        wtxt = "auto" if auto else str(w)
        if mode in ("all-lod2", "roads"):
            eff_box = bbox or self.map_canvas.lod2_bounds
            gt = estimate_z17_tiles(eff_box)
            road_sec = gt / (4.45 * scale)
            if mode == "all-lod2":
                blks = count_city_blocks(MAX_ANCHOR_DIST_M / 1000.0, stride) * n_anc
                blk_sec = blks / (5.5 * scale)
                est = (f"Est. scope: ~{gt:,} road geotiles + {blks:,} blocks (15.5 km grid, stride {stride})"
                       f"  |  cold ETA ~{fmt_duration(road_sec + 45 + blk_sec)} ({wtxt} workers)")
            else:
                est = f"Est. scope: ~{gt:,} z17 road geotiles  |  cold ETA ~{fmt_duration(road_sec)} ({wtxt} workers)"
        elif mode == "highways":
            n_c = len(active_c) or len(CORRIDORS)
            blks = int(266 * (n_c / 8.0) * (4 if stride == 1 else 1))
            est = (f"Est. scope: ~{blks} corridor blocks ({n_c}/8 highways, rough)  |  warm ETA ~{fmt_duration(blks / 6.0)}"
                   f", cold ~{fmt_duration(blks * 70 / 266)}")
        elif mode == "city":
            blks = count_city_blocks(rad, stride) * n_anc
            est = f"Est. scope: {blks:,} blocks (±{min(rad, 15.5):.1f} km, stride {stride})  |  ETA ~{fmt_duration(blks / (4.5 * scale))}"
        elif mode == "powerlines":
            est = "Est. scope: ~258 external HV z14 cells  |  ETA ~25s"
        else:
            est = f"Est. scope: farfin levels {self.levels_var.get()}  |  ETA ~1 min warm, ~6 min cold"
        self.est_label.configure(text=est + "\n(Use 'Exact Plan' for the script's own counts.)")
        self.cli_preview_lbl.configure(text="CLI: " + subprocess.list2cmdline(self._build_prewarm_cmd()))

    def _copy_prewarm_cli(self) -> None:
        cmd_str = subprocess.list2cmdline(self._build_prewarm_cmd())
        self.clipboard_clear()
        self.clipboard_append(cmd_str)
        self._log(f"[GUI] Copied pre-warmer CLI to clipboard:\n  {cmd_str}\n", "gui")

    def _exact_plan_async(self) -> None:
        opts = self._prewarm_opts(log_file=self.logs_dir / "prewarm_dryrun.log", dry_run=True)
        errs = validate_prewarm_opts(opts)
        if errs:
            messagebox.showerror("Invalid Pre-Warm Settings", "\n".join(errs))
            return
        cmd = build_prewarm_cmd(str(self.python_exe), str(self.prewarm_script), opts)
        self.est_label.configure(text="Asking the pre-warmer for its plan (--dry-run)…")
        root = Path(self.var_root_dir.get())

        def worker():
            try:
                res = subprocess.run(cmd, cwd=str(root), capture_output=True, text=True, encoding="utf-8",
                                     errors="replace", timeout=600, creationflags=CREATE_NO_WINDOW)
                out = res.stdout + res.stderr
                found = []
                for label, rx in PLAN_RES:
                    for m in rx.finditer(out):
                        found.append(f"{int(m.group(1)):,} {label}")
                txt = ("Exact plan: " + ", ".join(found)) if found else f"Dry-run gave no plan (exit {res.returncode})."
                if res.returncode != 0:
                    txt += f"  [exit {res.returncode}: see logs\\prewarm_dryrun.log]"
            except Exception as exc:
                txt = f"Dry-run failed: {exc}"
            self._after_safe(lambda: self.est_label.configure(text=txt))
        threading.Thread(target=worker, daemon=True).start()

    # -------------------------------------------------------------------------
    # Actions & Queue Execution
    # -------------------------------------------------------------------------

    def _guard_beamng(self, action_label: str) -> bool:
        if self.sys_flags.get("beamng"):
            return messagebox.askyesno(
                "BeamNG.drive Is Running",
                f"BeamNG.drive is currently running, which can lock files or reduce baking performance.\n\nContinue with '{action_label}' anyway?",
            )
        return True

    def _enqueue_tasks(self, tasks: list[tuple]) -> None:
        if not tasks:
            return
        norm = [t if len(t) == 4 else (t[0], t[1], t[2], None) for t in tasks]
        self.task_queue.extend(norm)
        if self.proc is None:
            self.queue_start_ts = time.monotonic()
            self.queue_had_failure = False
            self._run_next_in_queue()
        else:
            self._log(f"[GUI] Added {len(norm)} task(s) to queue ({len(self.task_queue)} pending).\n", "gui")

    def _start_configured_bake(self) -> None:
        errs = validate_prewarm_opts(self._prewarm_opts())
        if errs:
            messagebox.showerror("Invalid Pre-Warm Settings", "Fix these before starting:\n\n" + "\n".join(errs))
            return
        if not self.prewarm_script.exists():
            messagebox.showerror("Missing Script", f"Cannot find:\n{self.prewarm_script}")
            return
        if not self._guard_beamng("City Pre-Warm"):
            return
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        cmd = self._build_prewarm_cmd()
        self._enqueue_tasks([(f"Pre-Warm ({self.mode_var.get()})", cmd, Path(self.var_root_dir.get()), {"kind": "bake"})])

    def _start_headless_areas(self) -> None:
        """The in-game map's Pre-cached Areas list (Vilnius city 1/38..38/38 + the user's own areas / routes) built
        headless in fast mode with BeamNG closed, as vilnius_manager.bat [W] -> [H] (server\\vilniusprecache.py): the
        city bands queued if missing, then run_vilnius.bat in its own console (Ctrl+C once there to stop; resumable;
        it quits by itself when every area is complete)."""
        root = Path(self.var_root_dir.get())
        bat = root / "run_vilnius.bat"
        areas = self.repo / "scripts" / "vilnius_city_areas.py"
        if not bat.is_file() or not areas.is_file():
            messagebox.showerror("Missing File", f"Cannot find:\n{bat}\nor\n{areas}")
            return
        if self.sys_flags.get("earthd") or port_open(EARTHD_PORT):
            messagebox.showinfo("earthd Running", "Stop the running server first: the headless pre-cache starts its own.")
            return
        if self.sys_flags.get("beamng"):
            messagebox.showerror("BeamNG.drive Is Running", "Close BeamNG first: the headless pre-cache uses most cores and RAM.")
            return

        def log(text, tag):
            self.after(0, self._log, text, tag)

        def worker():
            try:
                out = subprocess.run([str(self.python_exe), "-u", str(areas), "queue", "--if-missing"], cwd=str(root),
                                     capture_output=True, text=True, encoding="utf-8", errors="replace",
                                     creationflags=CREATE_NO_WINDOW, timeout=300)
                log((out.stdout or "") + (out.stderr or ""), "gui")
                env = dict(os.environ)
                env.update({"VILNIUS_PRECACHE_FAST": "1", "VILNIUS_PRECACHE_POOL": "10", "BNGE_MAX_RAM_GB": "24"})
                subprocess.Popen(["cmd", "/c", "start", "Vilnius headless pre-cache", str(bat)], cwd=str(root), env=env,
                                 creationflags=CREATE_NO_WINDOW)
                log("[OK] Headless pre-cache started in its own console (Ctrl+C once there to stop; resumable).\n", "ok")
            except Exception as exc:
                log(f"[ERR] Headless pre-cache: {exc}\n", "err")
        threading.Thread(target=worker, daemon=True).start()

    def _quick_preset_run(self, preset_name: str) -> None:
        self._apply_preset(preset_name)
        self._select_page("prewarmer")
        self._start_configured_bake()

    def _expand(self, s: str) -> str:
        return s.format(root=str(Path(self.var_root_dir.get())), repo=str(self.repo), mod=str(self.mod_unpacked_dir),
                        mod_src=str(self.mod_source_dir))

    def _action_task(self, act: AssetAction) -> tuple[str, list[str], Path, dict] | None:
        script = self.repo / act.rel_script
        if not script.exists():
            messagebox.showerror("Missing Script", f"Cannot find:\n{script}")
            return None
        if not act.runnable:
            messagebox.showwarning("Needs Arguments", f"{act.rel_script}: {act.note}")
            return None
        args = [self._expand(a) for a in act.args]
        env = {k: self._expand(v) for k, v in act.env.items()}
        if act.runner == "blender":
            blender = Path(self.var_blender_exe.get().strip())
            if not blender.is_file():
                messagebox.showerror("Blender Not Found", f"Set the Blender .exe in Paths & Settings:\n{blender}")
                return None
            cmd = [str(blender), "-b", "--factory-startup", "--python", str(script), "--", *args]
            pp = self.var_blender_pypath.get().strip()
            if pp:
                env["PYTHONPATH"] = pp
        else:
            cmd = [str(self.python_exe), "-u", str(script), *args]
        return (act.title, cmd, Path(self.var_root_dir.get()), {"kind": "asset", "env": env})

    def _run_asset_action(self, act: AssetAction) -> None:
        if act.confirm and not messagebox.askyesno(act.title, act.confirm):
            return
        t = self._action_task(act)
        if t:
            self._enqueue_tasks([t])

    def _run_action_by_key(self, key: str) -> None:
        for act in self.actions:
            if act.key == key:
                self._run_asset_action(act)
                return

    def _syntax_check_action(self, act: AssetAction) -> None:
        script = self.repo / act.rel_script
        cmd = [str(self.python_exe), "-m", "py_compile", str(script)]
        self._enqueue_tasks([(f"py_compile: {script.name}", cmd, Path(self.var_root_dir.get()))])

    def _run_checked_assets(self) -> None:
        selected = [a for a in self.actions if self.batch_vars.get(a.key) and self.batch_vars[a.key].get()]
        if not selected:
            messagebox.showinfo("Nothing Selected", "Check one or more asset/QC items first.")
            return
        confirms = [f"• {a.title}: {a.confirm}" for a in selected if a.confirm]
        if confirms and not messagebox.askyesno("Confirm Batch", "\n\n".join(confirms)):
            return
        tasks = [t for t in (self._action_task(a) for a in selected) if t]
        self._enqueue_tasks(tasks)

    def _qc_tasks(self) -> list[tuple]:
        tasks = []
        for key in QC_DEFAULT_KEYS:
            act = next((a for a in self.actions if a.key == key), None)
            if act and (self.repo / act.rel_script).exists():
                t = self._action_task(act)
                if t:
                    tasks.append(t)
        return tasks

    def _run_all_qc(self) -> None:
        tasks = self._qc_tasks()
        if not tasks:
            messagebox.showwarning("QC Scripts Missing", "No QC scripts were found in BeamNG.Earth/scripts/.")
            return
        self._enqueue_tasks(tasks)

    def mod_sync_excludes(self) -> tuple[list[str], list[str]]:
        """(/XD dirs, /XF files) for the mod sync: fixed patterns + PNGs that sit beside a same-name DDS."""
        xf = list(SYNC_EXCLUDE_FILES)
        pngs: dict[str, list[bool]] = {}
        src = self.mod_source_dir
        for dp, dns, fns in os.walk(src):
            dns[:] = [d for d in dns if d not in SYNC_EXCLUDE_DIRS]
            lower = {f.lower() for f in fns}
            for f in fns:
                if f.lower().endswith(".png"):
                    pngs.setdefault(f.lower(), []).append((f[:-4] + ".dds").lower() in lower)
        # robocopy's /XF matches names, not full paths: exclude a PNG name only when every file of that name in
        # the tree has its DDS twin (so a same-named real PNG elsewhere still syncs).
        xf += sorted(name for name, twins in pngs.items() if all(twins))
        return list(SYNC_EXCLUDE_DIRS), xf

    def _mod_sync_cmd(self, dry_run: bool) -> list[str]:
        xd, xf = self.mod_sync_excludes()
        cmd = ["robocopy", str(self.mod_source_dir), str(self.mod_unpacked_dir), "/E", "/XO", "/FFT", "/MT:8",
               "/R:1", "/W:1", "/NP", "/NDL"]
        if not dry_run:
            cmd.append("/NFL")
        cmd += ["/XD", *xd, "/XF", *xf]
        if dry_run:
            cmd.append("/L")
        return cmd

    def _run_mod_sync(self, dry_run: bool = False) -> None:
        if not dry_run and not self._guard_beamng("Sync Mod to Unpacked"):
            return
        src = self.mod_source_dir
        if not src.exists():
            messagebox.showerror("Source Missing", f"Mod source folder does not exist:\n{src}")
            return
        label = "Sync Mod (Dry-Run)" if dry_run else "Sync Mod → Unpacked"
        self._enqueue_tasks([(label, self._mod_sync_cmd(dry_run), Path(self.var_root_dir.get()), {"kind": "sync"})])

    def _run_pre_drive_pipeline(self) -> None:
        if not self._guard_beamng("Pre-Drive Pipeline"):
            return
        self._apply_preset("Core Urban Vilnius (14x14 km | Fast ~15-20m)")
        root = Path(self.var_root_dir.get())
        tasks: list[tuple] = list(self._qc_tasks())
        if self.mod_source_dir.exists():
            tasks.append(("Sync Mod → Unpacked", self._mod_sync_cmd(False), root, {"kind": "sync"}))
        tasks.append(("Core Urban Vilnius Bake", self._build_prewarm_cmd(), root, {"kind": "bake"}))
        self._enqueue_tasks(tasks)

    def _run_py_compile_sweep(self) -> None:
        root = Path(self.var_root_dir.get())
        code = (
            "import pathlib, py_compile, sys\n"
            "root = pathlib.Path('BeamNG.Earth')\n"
            "files = [p for sub in ('scripts', 'tools', 'server') if (root/sub).exists() for p in (root/sub).glob('*.py')]\n"
            "bad = 0\n"
            "for f in sorted(files):\n"
            "    try:\n"
            "        py_compile.compile(str(f), doraise=True)\n"
            "    except Exception as e:\n"
            "        print(f'[ERR] {f}: {e}')\n"
            "        bad += 1\n"
            "print(f'[OK] Checked {len(files)} Python files, {bad} error(s).')\n"
            "sys.exit(1 if bad else 0)\n"
        )
        self._enqueue_tasks([("py_compile Sweep", [str(self.python_exe), "-c", code], root)])

    def _clean_temp_baks(self) -> None:
        scripts_dir = self.repo / "scripts"
        baks = list(scripts_dir.glob("*.bak*")) if scripts_dir.exists() else []
        if not baks:
            self._log("[OK] No temporary .bak* files found in BeamNG.Earth/scripts/.\n", "ok")
            return
        if not messagebox.askyesno("Clean Temp Backups", f"Delete {len(baks)} .bak* file(s) in scripts/?\n\n" + "\n".join(b.name for b in baks)):
            return
        for b in baks:
            try:
                b.unlink()
                self._log(f"[OK] Removed {b.name}\n", "ok")
            except Exception as e:
                self._log(f"[ERR] Could not remove {b.name}: {e}\n", "err")

    def _plot_tip(self, act: AssetAction, d: Path | None) -> str:
        p = latest_png(d) if d else None
        if p is None:
            return f"No debug PNG yet in {d}" if d else "This builder writes no debug plots."
        age = fmt_duration(time.time() - p.stat().st_mtime)
        return f"Latest: {p.name} ({age} ago)\n{d}"

    def _view_debug_plot(self, act: AssetAction, d: Path | None) -> None:
        if d is None:
            d = self.repo / "tmp" / "debug_plots" / (act.landmark_id or act.key)
        p = latest_png(d)
        if p is None:
            messagebox.showinfo("No Debug Plot", f"No .png found yet in:\n{d}\n\nRun '{act.title}' first.")
            return
        self._log(f"[GUI] Opening {p}\n", "gui")
        os.startfile(str(p))

    # -------------------------------------------------------------------------
    # Launch, earthd & git
    # -------------------------------------------------------------------------

    def _launch_beamng(self) -> None:
        exe = Path(self.var_beamng_exe.get().strip())
        if not exe.is_file():
            found = detect_beamng_exe(Path(self.var_root_dir.get()))
            if found is None:
                messagebox.showerror("BeamNG.drive Not Found", "Set the BeamNG.drive .exe in Paths & Settings.")
                return
            exe = found
            self.var_beamng_exe.set(str(exe))
        if self.sys_flags.get("beamng"):
            messagebox.showinfo("Already Running", "BeamNG.drive is already running.")
            return
        if self.proc is not None:
            kind = self.current_task_kind
            what = {"bake": "a cache bake", "sync": "a mod sync"}.get(kind, "a task")
            if not messagebox.askyesno("Task Running", f"'{self.current_task_name}' ({what}) is still running.\n\n"
                                       "The game can lock mod files and compete for RAM with the bake workers. "
                                       "Launch anyway?"):
                return
        if not self.sys_flags.get("earthd"):
            if messagebox.askyesno("earthd Not Running", "The BeamNG.Earth server (earthd, port "
                                   f"{EARTHD_PORT}) is not running. Start it with run_vilnius.bat first?"):
                self._start_earthd()
        try:
            subprocess.Popen([str(exe)], cwd=str(exe.parent), creationflags=DETACHED_PROCESS)
            self._log(f"[OK] Launched {exe}\n", "ok")
        except OSError as exc:
            messagebox.showerror("Launch Failed", str(exc))

    # Traffic mod (hwTraffic) status + Vilnius preset ------------------------------------------------------
    def _hwtraffic_mod(self):
        import importlib.util
        path = Path(__file__).resolve().parent / "vilnius_hwtraffic.py"
        spec = importlib.util.spec_from_file_location("vilnius_hwtraffic", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    def _traffic_user_dir(self) -> Path:
        # <user>/mods/unpacked/beamng_earth -> <user>
        return self.mod_unpacked_dir.parent.parent.parent

    def _show_traffic_status(self, st: dict | None, err: str = "") -> None:
        if not hasattr(self, "traffic_lbl"):
            return
        if err or not st:
            self.traffic_lbl.configure(text=f"hwTraffic: {err or 'unknown'}", bg="#7f1d1d", fg="#fecaca")
            self._traffic_tip = err
            return
        good = st["state"] == "ok" and st["preset_ok"]
        warn = st["state"] == "ok" and not st["preset_ok"]
        bg, fg = ("#14532d", "#86efac") if good else (("#78350f", "#fde68a") if warn else ("#7f1d1d", "#fecaca"))
        self.traffic_lbl.configure(text=st["text"], bg=bg, fg=fg)
        lines = [f"{c['kind']} {c['version'] or '?'} {'on' if c['active'] is not False else 'off'}: {c['path']}"
                 for c in st["copies"]] or ["no copy found in the user folder's mods"]
        lines += [f"differs: {d}" for d in st["preset_diff"]]
        self._traffic_tip = "\n".join(lines)

    def _refresh_traffic_status_async(self) -> None:
        def work():
            try:
                st, err = self._hwtraffic_mod().status(self._traffic_user_dir()), ""
            except Exception as e:  # noqa: BLE001
                st, err = None, str(e)
            self.after(0, lambda: self._show_traffic_status(st, err))
        threading.Thread(target=work, daemon=True).start()

    def _apply_traffic_preset(self) -> None:
        try:
            mod = self._hwtraffic_mod()
            st = mod.status(self._traffic_user_dir())
            if st["state"] == "missing":
                messagebox.showwarning("hwTraffic", "hwTraffic is not installed in the mods folder.")
                return
            if st["state"] == "duplicate":
                messagebox.showwarning("hwTraffic", st["text"] + "\n\n" + getattr(self, "_traffic_tip", ""))
                return
            if mod.beamng_running():
                messagebox.showwarning("hwTraffic", "Close BeamNG.drive first: it rewrites its settings when it exits.")
                return
            done = mod.apply_preset(self._traffic_user_dir())
            messagebox.showinfo("hwTraffic", "Vilnius 6-Core preset applied.\n\n" + "\n".join(done)
                                + "\n\nBackups: BeamNG.Earth\\_backup_before_claude_fixes\\vilnius_traffic")
        except Exception as e:  # noqa: BLE001
            messagebox.showerror("hwTraffic", str(e))
        self._refresh_traffic_status_async()

    def _start_earthd(self) -> None:
        if self.sys_flags.get("earthd") or port_open(EARTHD_PORT):
            messagebox.showinfo("earthd Running", f"The server already answers on port {EARTHD_PORT}.")
            return
        bat = Path(self.var_root_dir.get()) / "run_vilnius.bat"
        if not bat.is_file():
            messagebox.showerror("Missing run_vilnius.bat", f"Cannot find:\n{bat}")
            return
        try:
            subprocess.Popen(["cmd", "/c", "start", "Vilnius earthd server", str(bat)], cwd=str(bat.parent),
                             creationflags=CREATE_NO_WINDOW)
            self._log(f"[OK] Started {bat.name} in its own console (server log: logs\\server_*.log).\n", "ok")
        except OSError as exc:
            messagebox.showerror("Start Failed", str(exc))

    def _stop_earthd(self) -> None:
        def worker():
            pids = find_earthd_pids()
            self._after_safe(lambda: self._confirm_stop_earthd(pids))
        threading.Thread(target=worker, daemon=True).start()

    def _confirm_stop_earthd(self, pids: list[int]) -> None:
        if not pids:
            messagebox.showinfo("earthd", "No earthd.py / vilnius_earthd.py process found.")
            return
        if not messagebox.askyesno("Stop earthd", f"Kill the server process tree(s) {pids}?\n"
                                   "A running game loses its world server."):
            return
        for pid in pids:
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)], capture_output=True, creationflags=CREATE_NO_WINDOW)
        self._log(f"[WARN] Stopped earthd process tree(s): {pids}\n", "warn")

    def _open_latest_server_log(self) -> None:
        logs = sorted(self.logs_dir.glob("server_*.log"), key=lambda p: p.stat().st_mtime)
        if not logs:
            messagebox.showinfo("No Server Log", f"No server_*.log in {self.logs_dir}")
            return
        os.startfile(str(logs[-1]))

    def _show_git_status(self) -> None:
        repo = self.repo
        win = tk.Toplevel(self)
        win.title("Modified Files — git status (read-only)")
        win.geometry(f"{self.px(860)}x{self.px(520)}")
        txt = tk.Text(win, bg="#090b0f", fg="#d0d7de", font=("Consolas", 9), wrap=tk.NONE)
        vsb = ttk.Scrollbar(win, orient=tk.VERTICAL, command=txt.yview)
        txt.configure(yscrollcommand=vsb.set)
        vsb.pack(side=tk.RIGHT, fill=tk.Y)
        txt.pack(fill=tk.BOTH, expand=True)
        txt.tag_config("M", foreground="#fbbf24")
        txt.tag_config("D", foreground="#f87171")
        txt.tag_config("A", foreground="#4ade80")
        txt.tag_config("?", foreground="#94a3b8")
        txt.insert(tk.END, f"git -C {repo} status --short --branch\n\n")

        def worker():
            try:
                res = subprocess.run(["git", "-C", str(repo), "status", "--short", "--branch"], capture_output=True,
                                     text=True, encoding="utf-8", errors="replace", timeout=60,
                                     creationflags=CREATE_NO_WINDOW)
                out = res.stdout or res.stderr
            except Exception as exc:
                out = f"git failed: {exc}"

            def fill():
                if not win.winfo_exists():
                    return
                lines = out.splitlines()
                counts = collections.Counter()
                for ln in lines:
                    code = ln[:2]
                    tag = "?" if code == "??" else ("D" if "D" in code else ("A" if "A" in code else ("M" if code.strip() else "")))
                    counts[tag or "other"] += 1
                    txt.insert(tk.END, ln + "\n", tag)
                summary = (f"\n{counts['M']} modified, {counts['A']} added, {counts['D']} deleted, "
                           f"{counts['?']} untracked (read-only view: nothing was staged or committed).\n")
                txt.insert(tk.END, summary)
            self._after_safe(fill)
        threading.Thread(target=worker, daemon=True).start()

    # -------------------------------------------------------------------------
    # Subprocess Runner & Telemetry Parser
    # -------------------------------------------------------------------------

    def _run_next_in_queue(self) -> None:
        if not self.task_queue:
            self.stop_btn.configure(state=tk.DISABLED)
            return
        name, cmd, cwd, meta = self.task_queue.pop(0)
        meta = meta or {}
        self.current_task_name = name
        self.current_task_kind = meta.get("kind", "")
        self.start_ts = time.monotonic()
        self.active_build_start_ts = None
        self.active_built_items = 0
        self.total_hits = 0
        self.total_built = 0
        self.total_miss = 0
        self.speed_samples.clear()
        self.speed_hist.clear()
        self.pbar["value"] = 0

        pending_str = f" (+{len(self.task_queue)} queued)" if self.task_queue else ""
        self.stage_var.set(f"Running: {name}{pending_str}")
        self.stop_btn.configure(state=tk.NORMAL)

        ts = datetime.datetime.now().strftime("%H:%M:%S")
        self._log(f"\n[{ts}] === START: {name} ===\n", "stage")
        self._log(f"  CMD: {subprocess.list2cmdline(cmd)}\n", "gui")

        env = None
        if meta.get("env"):
            env = dict(os.environ)
            env.update(meta["env"])
            self._log(f"  ENV: {meta['env']}\n", "gui")
        try:
            self.proc = subprocess.Popen(
                cmd,
                cwd=str(cwd),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                env=env,
                creationflags=CREATE_NO_WINDOW,
            )
            threading.Thread(target=self._reader_loop, args=(self.proc, name, cmd[0].lower() == "robocopy"), daemon=True).start()
        except Exception as e:
            self._log(f"[ERR] Failed to launch {name}: {e}\n", "err")
            self.proc = None
            self.task_queue.clear()
            self.stage_var.set(f"Error launching {name}")
            self.stop_btn.configure(state=tk.DISABLED)

    def _reader_loop(self, proc: subprocess.Popen, name: str, is_robocopy: bool) -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            self.log_queue.put(("line", line))
        rc = proc.wait()
        ok = (rc <= 7) if is_robocopy else (rc == 0)       # (robocopy exit codes 0..7 are success)
        self.log_queue.put(("done", json.dumps({"name": name, "rc": rc, "ok": ok})))

    def _drain_log_queue(self) -> None:
        if self._closing:
            return
        for _ in range(50):
            try:
                fn = self.ui_calls.get_nowait()
            except queue.Empty:
                break
            try:
                fn()
            except Exception as exc:
                self._log(f"[ERR] UI update failed: {exc}\n", "err")
        try:
            for _ in range(120):
                kind, payload = self.log_queue.get_nowait()
                if kind == "line":
                    self._handle_output_line(payload)
                elif kind == "done":
                    info = json.loads(payload)
                    elapsed = time.monotonic() - self.start_ts
                    finished_kind = self.current_task_kind
                    self.proc = None
                    if info["ok"]:
                        self.pbar["value"] = 100
                        self._log(f"[OK] Finished '{info['name']}' (exit={info['rc']}) in {fmt_duration(elapsed)}.\n", "ok")
                        if self.task_queue:
                            self._run_next_in_queue()
                        else:
                            self.stage_var.set(f"Completed: {info['name']} ({fmt_duration(elapsed)})")
                            self.stop_btn.configure(state=tk.DISABLED)
                            self._queue_finished(ok=True, last=info["name"])
                    else:
                        self._log(f"[ERR] '{info['name']}' failed with exit code {info['rc']} after {fmt_duration(elapsed)}. Queue halted.\n", "err")
                        self.task_queue.clear()
                        self.stage_var.set(f"Failed: {info['name']} (exit={info['rc']})")
                        self.stop_btn.configure(state=tk.DISABLED)
                        self._queue_finished(ok=False, last=info["name"])
                    if finished_kind in ("bake", "asset"):
                        self.refresh_freshness_async(force=True)
        except queue.Empty:
            pass
        self.after(60, self._drain_log_queue)

    def _queue_finished(self, ok: bool, last: str) -> None:
        total = time.monotonic() - (self.queue_start_ts or self.start_ts)
        self.queue_start_ts = None
        msg = f"{'Finished' if ok else 'FAILED'}: {last} after {fmt_duration(total)}"
        self._notify("Vilnius Studio", msg, ok=ok, elapsed=total)

    def _notify(self, title: str, message: str, ok: bool, elapsed: float = 0.0, force: bool = False) -> None:
        try:
            min_s = float(self.notify_min_var.get() or 90)
        except ValueError:
            min_s = 90.0
        if not force and (not self.notify_var.get() or elapsed < min_s):
            return
        if winsound is not None:
            try:
                winsound.MessageBeep(winsound.MB_OK if ok else winsound.MB_ICONHAND)
            except RuntimeError:
                pass
        try:
            ctypes.windll.user32.FlashWindow(int(self.wm_frame(), 16), True)
        except Exception:
            pass
        windows_toast(title, message)

    def _handle_output_line(self, line: str) -> None:
        s = line.strip()
        low = s.lower()
        tag = ""
        if s.startswith("---") and s.endswith("---"):
            tag = "stage"
        elif "Traceback" in s or "Error" in s or "[ERR]" in s:
            tag = "err"
        elif "[OK]" in s or "0 violations" in low:
            tag = "ok"
        elif "warn" in low or (re.search(r"[1-9]\d*\s+miss", low) is not None):
            tag = "warn"
        self._log(line, tag)

        m_stage = STAGE_RE.match(s)
        if m_stage:
            self.stage_var.set(f"{self.current_task_name} — {m_stage.group(1)}")
            self.active_build_start_ts = None
            self.active_built_items = 0
            self.total_hits = 0
            self.total_built = 0
            self.total_miss = 0
            self.speed_samples.clear()
            self.pbar["value"] = 0
            return

        m_probe = PROBE_RE.search(s)
        if m_probe:
            self.total_hits += int(m_probe.group(1))
            self.speed_samples.append((time.monotonic(), self.total_hits, self.total_built))
            return

        m = PROGRESS_RE.search(s)
        if m:
            done, total = int(m.group(1)), int(m.group(2))
            hit, built = int(m.group(4)), int(m.group(5))
            miss = int(m.group(6) or 0)
            self.total_hits += hit
            self.total_built += built
            self.total_miss += miss
            now = time.monotonic()
            self.speed_samples.append((now, self.total_hits, self.total_built))

            if built > 0:
                if self.active_build_start_ts is None:
                    self.active_build_start_ts = now
                self.active_built_items += built

            pct = (done / total * 100.0) if total else 0.0
            self.pbar["value"] = pct
            self._update_stats(done, total)

    def _rolling_rates(self, window: float = 20.0) -> tuple[float, float]:
        if len(self.speed_samples) < 2:
            return 0.0, 0.0
        t1, h1, b1 = self.speed_samples[-1]
        now = time.monotonic()
        t0, h0, b0 = self.speed_samples[0]
        for t, h, b in self.speed_samples:
            if t >= now - window:
                break
            t0, h0, b0 = t, h, b
        dt = max(1.0, now - t0)
        return (h1 - h0) / dt, (b1 - b0) / dt

    def _update_stats(self, done: int, total: int) -> None:
        scan, build = self._rolling_rates()
        rem = max(0, total - done)
        eta_str = "—"
        if self.active_build_start_ts and self.active_built_items >= 8 and build > 0:
            eta_str = fmt_duration(rem / build) + " (if all left are builds)"
        elif scan + build > 0:
            eta_str = fmt_duration(rem / (scan + build))
        pct = (done / total * 100.0) if total else 0.0
        self.stats_var.set(
            f"{done:,}/{total:,} ({pct:.1f}%)  |  Hit: {self.total_hits:,}  |  Built: {self.total_built:,}  |  "
            f"Miss: {self.total_miss:,}  |  Scan: {scan:.1f}/s  |  Build: {build:.2f}/s  |  ETA: {eta_str}  |  "
            f"Elapsed: {fmt_duration(time.monotonic() - self.start_ts)}"
        )

    def _speed_tick(self) -> None:
        if self._closing:
            return
        if self.proc is not None:
            self.speed_hist.append(self._rolling_rates())
            self._draw_spark()
        self.after(1000, self._speed_tick)

    def _draw_spark(self) -> None:
        c = self.spark
        c.delete("all")
        w, h = int(c.winfo_width()), int(c.winfo_height())
        if len(self.speed_hist) < 2 or w < 20:
            return
        peak = max(0.1, max(max(s, b) for s, b in self.speed_hist))
        n = self.speed_hist.maxlen or 120
        step = (w - 4) / max(1, n - 1)
        x0 = w - 2 - step * (len(self.speed_hist) - 1)
        for idx, color in ((0, "#38bdf8"), (1, "#22c55e")):
            pts = []
            for i, sample in enumerate(self.speed_hist):
                pts += [x0 + i * step, h - 3 - (h - 6) * (sample[idx] / peak)]
            c.create_line(*pts, fill=color, width=1.5)
        s, b = self.speed_hist[-1]
        c.create_text(4, 2, text=f"{s:.1f} / {b:.2f}/s", anchor="nw", fill="#64748b", font=("Segoe UI", 7))

    def _log(self, text: str, tag: str = "") -> None:
        if tag:
            self.console.insert(tk.END, text, tag)
        else:
            self.console.insert(tk.END, text)
        if int(self.console.index("end-1c").split(".")[0]) > 4000:
            self.console.delete("1.0", "1000.0")
        if self.auto_scroll_var.get():
            self.console.see(tk.END)

    def _clear_console(self) -> None:
        self.console.delete("1.0", tk.END)

    def stop_all(self) -> None:
        self.task_queue.clear()
        if self.proc is not None:
            pid = self.proc.pid
            self._log(f"\n[WARN] Killing process tree (PID {pid})...\n", "warn")
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)], capture_output=True, creationflags=CREATE_NO_WINDOW)
        self.queue_start_ts = None
        self.stage_var.set("Stopped by user")
        self.stop_btn.configure(state=tk.DISABLED)

    # -------------------------------------------------------------------------
    # Background System, Cache & Map Monitors
    # -------------------------------------------------------------------------

    def _after_safe(self, fn: Callable[[], None]) -> None:
        """Run fn on the Tk thread: worker threads never touch Tk, they queue the call (drained every 60 ms)."""
        if not self._closing:
            self.ui_calls.put(fn)

    def _start_sys_monitor(self) -> None:
        def worker():
            while not self._closing:
                free_gb, tot_gb, load_pct = get_ram_info()
                flags = check_running_apps()
                self._after_safe(lambda f=free_gb, t=tot_gb, lp=load_pct, fl=flags: self._apply_sys_badges(f, t, lp, fl))
                time.sleep(4.0)
        threading.Thread(target=worker, daemon=True).start()

    def _apply_sys_badges(self, free_gb: float, tot_gb: float, load_pct: int, flags: dict[str, bool]) -> None:
        self.sys_flags = flags
        ram_bg = "#14532d" if free_gb >= 14 else ("#78350f" if free_gb >= 8 else "#7f1d1d")
        ram_fg = "#86efac" if free_gb >= 14 else ("#fde68a" if free_gb >= 8 else "#fca5a5")
        self.badge_ram.configure(text=f"Free RAM: {free_gb:.1f}/{tot_gb:.0f} GB ({load_pct}%)", bg=ram_bg, fg=ram_fg)

        if flags["beamng"]:
            self.badge_beam.configure(text="BeamNG: RUNNING", bg="#7f1d1d", fg="#fca5a5")
            self.rt_game_lbl.configure(text="BeamNG.drive is running.")
        else:
            self.badge_beam.configure(text="BeamNG: Closed ✓", bg="#14532d", fg="#86efac")
            exe = self.var_beamng_exe.get().strip()
            self.rt_game_lbl.configure(text=f"Closed  ·  {exe or 'exe not set (Paths & Settings)'}")

        if flags["lmstudio"]:
            self.badge_lm.configure(text="LM Studio: Running", bg="#78350f", fg="#fde68a")
        else:
            self.badge_lm.configure(text="LM Studio: Off ✓", bg="#1e293b", fg="#94a3b8")

        if flags.get("earthd"):
            self.badge_earthd.configure(text="earthd: UP", bg="#14532d", fg="#86efac")
            self.rt_earthd_lbl.configure(text=f"earthd: listening on {EARTHD_PORT}", bg="#14532d", fg="#86efac")
        else:
            self.badge_earthd.configure(text="earthd: off", bg="#1e293b", fg="#94a3b8")
            self.rt_earthd_lbl.configure(text=f"earthd: not running (port {EARTHD_PORT})", bg="#1e293b", fg="#94a3b8")

    def _apply_cache_badge(self) -> None:
        st = self.fresh.get("state")
        if st == "ok":
            self.badge_cache.configure(text="● Cache Valid", bg="#14532d", fg="#86efac")
        elif st == "stale":
            self.badge_cache.configure(text="● Server Changed — Re-Bake Needed", bg="#78350f", fg="#fde68a")
        elif st == "checking":
            self.badge_cache.configure(text="Cache: checking…", bg="#1e293b", fg="#cbd5e1")
        else:
            self.badge_cache.configure(text="Cache: unknown", bg="#1e293b", fg="#94a3b8")

    def refresh_freshness_async(self, force: bool = False) -> None:
        """Non-blocking: probe the live keys (venv subprocess) and scan the cache in a thread."""
        if self._fresh_busy:
            return
        self._fresh_busy = True
        if force or self.fresh.get("state") == "unknown":
            self.fresh = {**self.fresh, "state": "checking"}
            self._apply_cache_badge()
        python, root, cache, repo = self.python_exe, Path(self.var_root_dir.get()), self.cache_dir, self.repo

        def worker():
            try:
                mt = newest_server_py_mtime(repo)
                keys = probe_live_keys(python, root)
                where = scan_revisit_where(cache)
                photos = scan_photo_cells(cache)
                blocks = scan_block_codes(cache)
                gens = read_generations(cache)
                fresh = assess_freshness(keys, where, blocks, gens)
            except Exception as exc:
                keys, where, mt, photos = {}, None, 0.0, None
                fresh = {"state": "unknown", "text": "Cache: check failed", "lines": [str(exc)]}

            def apply():
                self._fresh_busy = False
                self.fresh, self.live_keys, self._server_mtime = fresh, keys, mt
                self._apply_cache_badge()
                if where is not None:
                    self.where_scan = where
                    self.map_canvas.set_data(coverage=where, current_code=keys.get("code", ""), photos=photos)
                    kinds = collections.Counter(classify_cells(where, photos, keys.get("code", "")).values())
                    self.map_status_lbl.configure(
                        text=f"cells: {kinds['loaded']:,} loaded · {kinds['stale']:,} stale · "
                             f"{kinds['streamed']:,} streamed · rest downloadable")
                tag = "ok" if fresh["state"] == "ok" else "warn"
                self._log(f"[GUI] Cache keys: {fresh['text']}\n" + "".join(f"   • {ln}\n" for ln in fresh["lines"]), tag)
            self._after_safe(apply)
        threading.Thread(target=worker, daemon=True).start()

    def _watch_server_sources(self) -> None:
        """Every 20 s: if any server/*.py changed since the last probe, re-probe (an edit can rotate code_key)."""
        if self._closing:
            return

        repo = self.repo

        def worker():
            mt = newest_server_py_mtime(repo)
            if mt and mt > self._server_mtime + 0.5 and not self._fresh_busy:
                self._after_safe(lambda: (self._log("[GUI] server/*.py changed: re-checking cache keys…\n", "gui"),
                                          self.refresh_freshness_async(force=True)))
        threading.Thread(target=worker, daemon=True).start()
        self.after(20000, self._watch_server_sources)

    def _load_map_data_async(self) -> None:
        mod = self.mod_unpacked_dir

        def worker():
            data = load_lod2_data(mod)

            def apply():
                self.lod2_data = data
                self.map_canvas.set_data(lod2=data)
                for err in data["errors"]:
                    self._log(f"[WARN] Map data: {err}\n", "warn")
            self._after_safe(apply)
        threading.Thread(target=worker, daemon=True).start()

    def _scan_cache_stats_async(self) -> None:
        self.dash_status_lbl.configure(text="Scanning cache & mod folders...")
        cdir, mod, root_txt = self.cache_dir, self.mod_unpacked_dir, self.var_root_dir.get()

        def worker():
            total_bytes = 0
            total_files = 0
            sub_summary = []
            if cdir.exists():
                for child in sorted(cdir.iterdir()):
                    if child.is_dir():
                        sb = 0
                        sf = 0
                        for dp, _, fns in os.walk(child):
                            for fn in fns:
                                sf += 1
                                try:
                                    sb += (Path(dp) / fn).stat().st_size
                                except OSError:
                                    pass
                        total_bytes += sb
                        total_files += sf
                        kind = next((k for k, names in CACHE_FOLDER_TYPES.items() if child.name in names), "other")
                        label = {"baked": "LOADED from disk (baked)", "source": "DOWNLOADED source data",
                                 "other": "other"}[kind]
                        sub_summary.append((sb, f"  • cache\\{child.name}: {sf:,} files ({sb / (1024**3):.2f} GB)  — {label}"))
            lm = load_lod2_data(mod)
            n_inst = sum(1 for x in lm["landmarks"] if x.get("installed"))
            sub_summary.sort(reverse=True)
            lines = [
                f"Workspace Root : {root_txt}",
                f"Unpacked Mod   : {mod} ({'FOUND' if mod.exists() else 'NOT FOUND'})",
                f"vilnius_lod2   : {len(lm['chunks'])} chunks, {n_inst}/{len(lm['landmarks'])} landmarks installed "
                f"({', '.join(x['id'] for x in lm['landmarks'])})",
                f"Total Cache    : {total_files:,} files  ({total_bytes / (1024**3):.2f} GB) — largest:",
                *[t for _, t in sub_summary[:8]],
                "Anything not baked under the live keys is STREAMED: earthd builds it while you drive; "
                "source data not on disk yet is DOWNLOADABLE (fetched on first visit).",
            ]
            self._after_safe(lambda txt="\n".join(lines): self.dash_status_lbl.configure(text=txt))

        threading.Thread(target=worker, daemon=True).start()

    # -------------------------------------------------------------------------
    # Utilities
    # -------------------------------------------------------------------------

    def _open_path(self, p: Path) -> None:
        if p.exists():
            os.startfile(str(p))
        else:
            messagebox.showwarning("Path Not Found", f"Folder does not exist yet:\n{p}")

    def _browse_dir(self, var: tk.StringVar) -> None:
        d = filedialog.askdirectory(initialdir=var.get() or str(self.root_dir))
        if d:
            var.set(d)

    def _browse_file(self, var: tk.StringVar) -> None:
        f = filedialog.askopenfilename(initialdir=str(Path(var.get()).parent) if var.get() else str(self.root_dir))
        if f:
            var.set(f)

    def shutdown(self) -> None:
        """Stop timers/threads callbacks and destroy the window (no prompts): used by _on_close and tests."""
        self._closing = True
        self.map_canvas._hide_tip()
        try:
            self.destroy()
        except tk.TclError:
            pass

    def _on_close(self) -> None:
        if self.proc is not None:
            if not messagebox.askyesno("Task Running", "A background task is still running. Kill all worker processes and exit?"):
                return
            self.stop_all()
        self._save_config(quiet=True)
        self.shutdown()


def main() -> int:
    enable_dpi_awareness()          # (before tk.Tk(): sharp fonts and lines on QHD)
    app = VilniusStudioApp()
    app.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
