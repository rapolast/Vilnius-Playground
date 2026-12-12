"""Driving records for the Vilnius pre-bake and performance work (Vilnius, 2026-12-09).

vilnius_earthd.py calls install() before earthd.py runs, in the server's main process. Four records, all in
<install>/data/lithuania/driven/ (VILNIUS_DRIVEN_DIR elsewhere), written once a minute and at exit:

driven_geotiles.json  every live road tile the game asked for (blockworker.roads_geo jobs, zoom 17 = the saved areas'
                      WORLD_Z; saved-area pre-builds not counted): {"v": 2, "z": 17, "tiles": {"<gx>_<gy>": {"n"
                      requests, "first"/"last" unix time, "days" seen, "built" (made fresh), "hit" (from the cache or
                      content not asked), "fail", "wait_s" summed and "wait_max" (s from the request to its answer:
                      queue + build)}}}. Merged with the file at each write, so runs add up.
hitches.csv           the game's own perf reports the server logs ("game: perf hitch / drop / minute / back"): time,
                      kind, ms or fps, lat, lon, mph, what it was doing.
blocks.csv            every terrain (ground) block: time, anchor, block x / y (m from the anchor), lat / lon (rough:
                      the anchor plus the offset, y north), zoom, seconds, queue, grading, base photo seconds.
starts.csv            one line per server start: time, the revisit cache's code / switches / plans keys
                      (cache/revisit/generations.json, newest entry), whether they changed since the last start, the
                      server .py files changed since then and the BNE_* switch names added or removed. A changed code
                      or switches key = every road tile built before is out of date.

How: the pools' submit is wrapped (pools.RespawningPool.submit, pools.SlotPool._submit: the job, its future's answer)
and a logging handler on the "earthd" logger reads the perf, terrain and anchor lines. Cost: a dict update per road
tile job, a regex per server log line, small file writes once a minute. VILNIUS_DRIVEN=off turns all of it off.

A module of its own, imported by nothing the cache keys are made of (revisit.source_closure, blockcache._code_id),
so adding or changing it never makes the built roads stale (like slotaging.py). It never calls revisit.code_key()
itself (that would freeze the key in this process before earthd has set its environment).
"""
import atexit
import csv
import functools
import glob
import hashlib
import json
import logging
import math
import os
import re
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DIR = os.path.join(HERE, "..", "..", "data", "lithuania", "driven")
FLUSH_S = 60.0
ZOOM = 17
START_T = time.time()
COUNTERS = ("n", "built", "hit", "fail")

_lock = threading.Lock()
_tiles = {}         # "gx_gy" -> dict of counters since the last write
_rows = {"hitches.csv": [], "blocks.csv": []}
HEADERS = {"hitches.csv": ["time", "kind", "value", "unit", "lat", "lon", "mph", "doing"],
           "blocks.csv": ["time", "anchor", "x", "y", "lat", "lon", "zoom", "seconds", "queue", "grading",
                          "base_photo"],
           "starts.csv": ["time", "code", "switches", "plans", "code_changed", "switches_changed", "files_changed",
                          "switch_names_changed"]}
_anchors = {}       # anchor id -> (lat, lon)
_installed = [False]
_start_done = [False]


def folder():
    return os.path.abspath(os.environ.get("VILNIUS_DRIVEN_DIR") or DEFAULT_DIR)


# ---- road tiles -------------------------------------------------------------------------------------------------
def _job_name(fn):
    """The function a pool job runs, through StaleJob (.fn) and functools.partial (retry_live's first argument)."""
    for _ in range(4):
        if isinstance(fn, functools.partial):
            fn = fn.args[0] if getattr(fn.func, "__name__", "") == "retry_live" and fn.args else fn.func
            continue
        inner = getattr(fn, "fn", None)
        if inner is not None and type(fn).__name__ == "StaleJob":
            fn = inner
            continue
        break
    return getattr(fn, "__module__", ""), getattr(fn, "__name__", "")


def _tile_of(fn, args):
    if _job_name(fn) != ("blockworker", "roads_geo") or len(args) < 6:
        return None
    return f"{int(args[4])}_{int(args[5])}"     # (aid, lat, lon, zoom, gx, gy, ...: Server.build_roads_geo)


def _entry(k):
    e = _tiles.get(k)
    if e is None:
        e = _tiles[k] = {"n": 0, "first": 0, "last": 0, "built": 0, "hit": 0, "fail": 0, "wait_s": 0.0,
                         "wait_max": 0.0}
    return e


def _merge_into(cur, e):
    for c in COUNTERS:
        cur[c] += e[c]
    cur["wait_s"] += e["wait_s"]
    cur["wait_max"] = max(cur["wait_max"], e["wait_max"])
    firsts = [x for x in (cur["first"], e["first"]) if x]
    cur["first"] = min(firsts) if firsts else 0
    cur["last"] = max(cur["last"], e["last"])


def note(fn, args):
    """A pool job submitted: when it is a live road tile, its geotile noted. -> the tile's key or None. Never raises."""
    try:
        k = _tile_of(fn, args)
        if k is None:
            return None
        now = int(time.time())
        with _lock:
            e = _entry(k)
            e["n"] += 1
            e["first"] = e["first"] or now
            e["last"] = now
        return k
    except Exception:
        return None


def answered(k, t0, fut):
    """A road tile job's future done: its wait and whether it was built fresh. Never raises."""
    try:
        wait = time.monotonic() - t0
        kind = "fail"
        if not fut.cancelled() and fut.exception() is None:
            res = fut.result()
            if isinstance(res, dict):
                st = (res.get("stages") or {}).get("content") or {}
                cs = float((res.get("time") or {}).get("content_s", 0.0) or 0.0)
                kind = "built" if res.get("content") is not None and "build_tile" in st and cs >= 0.2 else "hit"
        with _lock:
            e = _entry(k)
            e[kind] += 1
            e["wait_s"] += wait
            e["wait_max"] = max(e["wait_max"], wait)
    except Exception:
        pass


def _wrap(cls, name, arg_of, skip=None):
    orig = getattr(cls, name, None)
    if orig is None or getattr(orig, "_vilnius_driven", False):
        return

    def wrapped(self, *a, **kw):
        fut = orig(self, *a, **kw)
        try:
            if skip is None or not skip():
                fn, args = arg_of(a)
                k = note(fn, args)
                if k is not None and hasattr(fut, "add_done_callback"):
                    fut.add_done_callback(functools.partial(answered, k, time.monotonic()))
        except Exception:
            pass
        return fut
    wrapped._vilnius_driven = True
    wrapped.__name__, wrapped.__doc__ = orig.__name__, orig.__doc__
    setattr(cls, name, wrapped)


def _in_slot_loop():
    """A SlotPool's own loop handing a job to one of its slots (already noted at SlotPool._submit)."""
    return "-slot" in threading.current_thread().name


# ---- log lines --------------------------------------------------------------------------------------------------
_PERF = re.compile(r"game: perf (hitch|drop|minute|back)\b(.*?) at (-?\d+\.\d+),\s*(-?\d+\.\d+),\s*(\d+) mph(.*)")
_ANCHOR = re.compile(r"anchor (\d+) \((-?\d+\.\d+), (-?\d+\.\d+)\)")
_TERRAIN = re.compile(r"terrain \((\d+), (-?[\d.]+), (-?[\d.]+)\) z(\d+) in ([\d.]+) s \((.*?)\)")


def _stage(stages, name):
    m = re.search(rf"\b{name} ([\d.]+)", stages)
    return float(m.group(1)) if m else ""


def on_line(msg):
    """One server log line (the main process's "earthd" loggers). Never raises."""
    try:
        if "game: perf" in msg:
            m = _PERF.search(msg)
            if not m:
                return
            kind, head, la, lo, mph, rest = m.groups()
            v = re.search(r"(\d+) (ms|fps)", head)
            doing = re.search(r"doing: ([^|]*)", rest)
            row = [int(time.time()), kind, v.group(1) if v else "", v.group(2) if v else "", la, lo, mph,
                   doing.group(1).strip()[:200] if doing else ""]
            with _lock:
                _rows["hitches.csv"].append(row)
        elif msg.startswith("anchor "):
            m = _ANCHOR.match(msg)
            if m:
                _anchors[int(m.group(1))] = (float(m.group(2)), float(m.group(3)))
        elif msg.startswith("terrain ("):
            m = _TERRAIN.match(msg)
            if not m:
                return
            aid, x, y, z, secs, stages = m.groups()
            x, y = float(x), float(y)
            la = lo = ""
            a = _anchors.get(int(aid))
            if a is not None:
                la = round(a[0] + y / 111320.0, 6)
                lo = round(a[1] + x / (111320.0 * max(0.05, math.cos(math.radians(a[0])))), 6)
            row = [int(time.time()), aid, x, y, la, lo, z, secs, _stage(stages, "queue"), _stage(stages, "grading"),
                   _stage(stages, "baseRender")]
            with _lock:
                _rows["blocks.csv"].append(row)
    except Exception:
        pass


class _Handler(logging.Handler):
    def emit(self, record):
        try:
            on_line(record.getMessage())
        except Exception:
            pass


# ---- the start's keys -------------------------------------------------------------------------------------------
def _py_hashes():
    out = {}
    for p in sorted(glob.glob(os.path.join(HERE, "*.py"))):
        try:
            with open(p, "rb") as f:
                out[os.path.basename(p)] = hashlib.sha1(f.read().replace(b"\r\n", b"\n")).hexdigest()[:12]
        except OSError:
            pass
    return out


def check_start():
    """Once this start's generation is in cache/revisit/generations.json: one starts.csv line. True when done."""
    cache = os.environ.get("BNGE_CACHE_DIR") or os.path.join(HERE, "..", "..", "cache")
    try:
        with open(os.path.join(cache, "revisit", "generations.json"), encoding="utf-8") as f:
            gens = json.load(f)
    except (OSError, ValueError):
        return False
    mine = [g for g in gens if isinstance(g, dict) and float(g.get("t", 0) or 0) >= START_T - 5]
    if not mine:
        return False
    g = max(mine, key=lambda g: float(g.get("t", 0)))
    state_p = os.path.join(folder(), "last_start.json")
    try:
        with open(state_p, encoding="utf-8") as f:
            prev = json.load(f)
    except (OSError, ValueError):
        prev = {}
    files = _py_hashes()
    pf = prev.get("files") or {}
    changed = sorted(n for n in set(files) | set(pf) if files.get(n) != pf.get(n)) if pf else []
    names, pn = set(g.get("names") or []), set(prev.get("names") or [])
    nchanged = sorted(("+" if n in names else "-") + n for n in names ^ pn) if prev else []
    row = [int(START_T), g.get("code", ""), g.get("switches", ""), g.get("plans", ""),
           int(bool(prev) and prev.get("code") != g.get("code")),
           int(bool(prev) and prev.get("switches") != g.get("switches")), " ".join(changed), " ".join(nchanged)]
    _append("starts.csv", [row])
    _write_json(state_p, {"code": g.get("code"), "switches": g.get("switches"), "plans": g.get("plans"),
                          "names": sorted(names), "files": files, "time": int(START_T)})
    return True


# ---- writing ----------------------------------------------------------------------------------------------------
def _write_json(p, doc):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = p + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(doc, f, separators=(",", ":"), sort_keys=True)
    os.replace(tmp, p)


def _append(name, rows):
    if not rows:
        return
    p = os.path.join(folder(), name)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    new = not os.path.exists(p)
    with open(p, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(HEADERS[name])
        w.writerows(rows)


def flush():
    """Everything noted since the last write onto disk (the tiles merged into their file). Never raises."""
    with _lock:
        got = dict(_tiles)
        _tiles.clear()
        rows = {k: v[:] for k, v in _rows.items()}
        for v in _rows.values():
            v.clear()
    for name, r in rows.items():
        try:
            _append(name, r)
        except Exception:
            with _lock:
                _rows[name][:0] = r
    if not got:
        return
    p = os.path.join(folder(), "driven_geotiles.json")
    try:
        try:
            with open(p, encoding="utf-8") as f:
                doc = json.load(f)
            tiles = doc.get("tiles") if isinstance(doc, dict) and doc.get("v") == 2 else None
            if not isinstance(tiles, dict):
                tiles = {}
        except (OSError, ValueError):
            tiles = {}
        for k, e in got.items():
            old = tiles.get(k)
            if isinstance(old, dict):
                last_old = int(old.get("last", 0) or 0)
                for c in COUNTERS:
                    old[c] = int(old.get(c, 0)) + e[c]
                old["wait_s"] = round(float(old.get("wait_s", 0.0)) + e["wait_s"], 2)
                old["wait_max"] = round(max(float(old.get("wait_max", 0.0)), e["wait_max"]), 2)
                if e["first"]:
                    old["first"] = min(int(old.get("first") or e["first"]), e["first"])
                if e["last"]:
                    old["days"] = int(old.get("days", 1)) + (0 if last_old // 86400 == e["last"] // 86400 else 1)
                    old["last"] = max(last_old, e["last"])
            else:
                tiles[k] = dict(e, wait_s=round(e["wait_s"], 2), wait_max=round(e["wait_max"], 2), days=1)
        _write_json(p, {"v": 2, "z": ZOOM, "tiles": tiles})
    except Exception:
        with _lock:                 # (kept for the next try)
            for k, e in got.items():
                _merge_into(_entry(k), e)


def _loop():
    while True:
        time.sleep(FLUSH_S)
        flush()
        if not _start_done[0] and time.time() - START_T < 3600:
            try:
                _start_done[0] = check_start()
            except Exception:
                pass


def install():
    """The pools' submit wrapped and the log handler added (main process). True when installed."""
    if _installed[0] or os.environ.get("VILNIUS_DRIVEN", "on").strip().lower() in ("off", "0", "no", "false"):
        return False
    import pools
    _wrap(pools.RespawningPool, "submit", lambda a: (a[0] if a else None, a[1:]), skip=_in_slot_loop)
    _wrap(pools.SlotPool, "_submit", lambda a: (a[0] if a else None, a[1] if len(a) > 1 else ()))
    logging.getLogger("earthd").addHandler(_Handler(logging.INFO))
    threading.Thread(target=_loop, name="vilnius-driven", daemon=True).start()
    atexit.register(flush)
    _installed[0] = True
    return True
