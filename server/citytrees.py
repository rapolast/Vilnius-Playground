"""City tree inventories as mapped trees (vegetation.py, natural.py; BNE_NATURAL_TREES=on).

A city's own register of its street and park trees places them where they stand, with their species, height and
trunk girth, where OpenStreetMap maps few (Vilnius: a handful of natural=tree points against the municipality's
inventory). The trees join the OSM mapped trees as the same OSM-like tags (genus / species, height, circumference),
so natural.rs picks the stock shape and size exactly as for a mapped tree, and drops the canopy model's tops within a
tree's crown (no double trees).

The file: tools_vilnius_trees.py's npz (lon, lat, species, height_m, trunk_cm) at BNE_CITY_TREES (default
data/lithuania/trees/vilnius_trees.npz under the install). No file: nothing changes (key() is "").
"""
import hashlib
import json
import logging
import math
import os
import threading

import numpy as np

log = logging.getLogger("earthd.citytrees")

ENV = "BNE_CITY_TREES"
# (the install folder holds the repo: <install>\BeamNG.Earth\server\citytrees.py)
_DEFAULT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                        "data", "lithuania", "trees", "vilnius_trees.npz")
GRID_M = 250.0              # the lookup grid (Web Mercator m)

_LOCK = threading.Lock()
_STATE = None


def _path():
    p = os.environ.get(ENV, "").strip()
    if p:
        return p
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))        # BeamNG.Earth/
    for cand in (os.path.join(os.path.dirname(here), "data", "lithuania", "trees", "vilnius_trees.npz"),
                 os.path.join(here, "data", "lithuania", "trees", "vilnius_trees.npz"), _DEFAULT):
        if os.path.isfile(cand):
            return cand
    return _DEFAULT


def _tags(species, height, trunk_cm):
    t = {}
    if species:
        t["species" if " " in species else "genus"] = species
    if height and height > 1.0:
        t["height"] = f"{height:.1f}"
    if trunk_cm and trunk_cm > 3.0:
        t["circumference"] = f"{math.pi * trunk_cm / 100.0:.2f}"
    return json.dumps(t, separators=(",", ":")) if t else ""


def _build(p):
    """The inventory's arrays in grid-cell order (a cell's trees one run of rows, in the file's order) and each
    cell's first row: (arrays, meta) for mmcache.load."""
    with np.load(p, allow_pickle=False) as z:
        lon = np.asarray(z["lon"], np.float64)
        lat = np.asarray(z["lat"], np.float64)
        names = np.asarray(z["species"])
        if names.dtype.kind != "U":
            names = names.astype(str)
        sp_names, sp = np.unique(names, return_inverse=True)
        del names
        sp = sp.astype(np.int32)
        h = np.asarray(z["height_m"], np.float32)
        d = np.asarray(z["trunk_cm"], np.float32)
    r = 6378137.0
    x = np.radians(lon) * r
    y = np.log(np.tan(np.pi / 4.0 + np.radians(lat) / 2.0)) * r
    gx = np.floor(x / GRID_M).astype(np.int64)
    gy = np.floor(y / GRID_M).astype(np.int64)
    order = np.lexsort((gy, gx))         # (grouped with numpy: a Python loop over a million trees took seconds)
    gx, gy = gx[order], gy[order]
    n = len(order)
    first = np.r_[0, np.flatnonzero((gx[1:] != gx[:-1]) | (gy[1:] != gy[:-1])) + 1] if n else np.zeros(0, np.int64)
    arrays = {"x": x[order], "y": y[order], "lon": lon[order], "lat": lat[order], "sp": sp[order], "h": h[order],
              "d": d[order], "cgx": gx[first], "cgy": gy[first], "cstart": np.r_[first, n].astype(np.int64)}
    return arrays, {"sp_names": [str(s) for s in sp_names], "n": int(n)}


def _file_key(p):
    st = os.stat(p)
    return hashlib.sha1(f"{st.st_size}:{st.st_mtime_ns}".encode()).hexdigest()[:6]


def _state():
    global _STATE
    with _LOCK:
        if _STATE is not None:
            return _STATE or None
        p = _path()
        if not os.path.isfile(p):
            _STATE = False
            return None
        try:
            # (one copy of the 2.3 M trees for all of the server's processes, mapped from files beside the inventory:
            # each process read and indexed it itself, 129 MB held and ~950 MB while loading, again in every process
            # the memory watchdog replaced, 2026-12-09. The tags are made for the trees a cell asks for, not all at
            # once: a million inventory trees' strings were ~100 MB in every road process, 2026-12-08)
            import mmcache
            a, meta = mmcache.load([p], "citytrees", 1, lambda: _build(p))
            key = _file_key(p)
        except Exception as ex:
            log.warning("citytrees: cannot read %s: %s", p, ex)
            _STATE = False
            return None
        cs = a["cstart"].tolist()
        cells = dict(zip(zip(a["cgx"].tolist(), a["cgy"].tolist()), zip(cs[:-1], cs[1:])))    # (cell: its rows)
        _STATE = {"x": a["x"], "y": a["y"], "lon": a["lon"], "lat": a["lat"], "sp": a["sp"],
                  "sp_names": list(meta["sp_names"]), "h": a["h"], "d": a["d"], "cells": cells, "key": key}
        log.info("citytrees: %d inventory trees from %s", len(a["x"]), p)
        return _STATE


def key():
    """The vegetation cells' folder suffix part: "" without an inventory (cells as before). From the file's size and
    time alone: asking for the key does not load the inventory."""
    s = _STATE
    if s is None:
        try:
            return f"-ct{_file_key(_path())}"
        except OSError:
            return ""
    return f"-ct{s['key']}" if s else ""


def _sel(s, x0, y0, x1, y1):
    i0, i1 = int(math.floor(x0 / GRID_M)), int(math.floor(x1 / GRID_M))
    j0, j1 = int(math.floor(y0 / GRID_M)), int(math.floor(y1 / GRID_M))
    if (i1 - i0 + 1) * (j1 - j0 + 1) > 4000:
        return np.zeros(0, np.int64)
    got = [s["cells"][(i, j)] for i in range(i0, i1 + 1) for j in range(j0, j1 + 1) if (i, j) in s["cells"]]
    if not got:
        return np.zeros(0, np.int64)
    idx = np.concatenate([np.arange(a, b, dtype=np.int64) for a, b in got])
    x, y = s["x"][idx], s["y"][idx]
    return idx[(x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)]


def in_box_3857(x0, y0, x1, y1):
    """(lonlat (n, 2), tags [n]) of the inventory trees in the Web Mercator box; empty without an inventory."""
    s = _state()
    if not s:
        return np.zeros((0, 2)), []
    idx = _sel(s, x0, y0, x1, y1)
    names, sp, h, d = s["sp_names"], s["sp"], s["h"], s["d"]
    return (np.stack([s["lon"][idx], s["lat"][idx]], axis=1),
            [_tags(names[sp[i]], float(h[i]), float(d[i])) for i in idx])


def in_box_lonlat(lon0, lat0, lon1, lat1):
    """lonlat (n, 2) of the inventory trees in the lon / lat box."""
    s = _state()
    if not s:
        return np.zeros((0, 2))
    r = 6378137.0
    x0, x1 = math.radians(lon0) * r, math.radians(lon1) * r
    y0 = math.log(math.tan(math.pi / 4.0 + math.radians(lat0) / 2.0)) * r
    y1 = math.log(math.tan(math.pi / 4.0 + math.radians(lat1) / 2.0)) * r
    idx = _sel(s, x0, y0, x1, y1)
    return np.stack([s["lon"][idx], s["lat"][idx]], axis=1)
