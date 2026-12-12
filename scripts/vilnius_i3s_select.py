"""Which Vilnius_mesh_2022 photomesh nodes a chunk bake really needs (2026-12-08).

The bake projects the photomesh onto Pastatai_3D building walls and roofs, with rays at most
--max-ray-distance (8 m) long. A photomesh node (~34 m square) that comes nowhere near a building
(streets, parks, yards, forest) adds nothing to the bake, yet the old pipeline downloaded every node in
the chunk: ~300 per 500 m chunk, ~1.6 MB each. For builder [U] that was ~207k nodes (~325 GB, more than
the disk had free) at ~2 nodes/s. Only ~19% of them touch a building.

  building_boxes()            per-building XY boxes in vilnius_classifier local metres, from the
                              Pastatai_3D OBJ meshes (cached in <pastatai>/bld_bbox.npz)
  manifest_local()            the city-wide node index (manifest_index.npz) as local-metre boxes
  chunk_nodes(cx, cy, size)   indices into manifest_local() of the nodes the chunk's bake needs
  chunk_list_path(...)        where the pipeline writes that list for the Blender bake to read
"""
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vilnius_classifier as vc  # noqa: E402

NODE_MARGIN_M = 10.0   # >= the bake's max ray distance (8 m) plus slack
CHUNK_PAD_M = 12.0     # as the bake's own chunk window
R_EARTH = 6378137.0

_cache = {}


def _to_local(mx, my):
    lon = np.degrees(np.asarray(mx, np.float64) / R_EARTH)
    lat = np.degrees(2.0 * np.arctan(np.exp(np.asarray(my, np.float64) / R_EARTH)) - np.pi / 2.0)
    x = np.radians(lon - vc.ORIGIN_LON) * R_EARTH * math.cos(math.radians(vc.ORIGIN_LAT))
    y = np.radians(lat - vc.ORIGIN_LAT) * R_EARTH
    return x, y


def _check_projection():
    """Our vectorised conversion must agree with vilnius_classifier's own (a mismatch would pick wrong nodes)."""
    mx, my = 2812000.0, 7298000.0
    lon = math.degrees(mx / R_EARTH)
    lat = math.degrees(2.0 * math.atan(math.exp(my / R_EARTH)) - math.pi / 2.0)
    ex, ey = vc.latlon_to_local_m(lat, lon)
    x, y = _to_local(mx, my)
    if abs(float(x) - ex) > 0.5 or abs(float(y) - ey) > 0.5:
        raise RuntimeError(f"vilnius_i3s_select: local-metre conversion disagrees ({float(x)},{float(y)} vs {ex},{ey})")


def building_boxes(pastatai_dir):
    """(N, 4) float64 [x0, y0, x1, y1] per building, local metres."""
    key = ("bld", pastatai_dir)
    if key in _cache:
        return _cache[key]
    meshes = os.path.join(pastatai_dir, "meshes")
    cache = os.path.join(pastatai_dir, "bld_bbox.npz")
    names = sorted(f for f in os.listdir(meshes) if f.endswith(".obj")) if os.path.isdir(meshes) else []
    stamp = np.array([len(names), max((os.path.getmtime(os.path.join(meshes, f)) for f in names), default=0.0)])
    if os.path.isfile(cache):
        z = np.load(cache)
        if "stamp" in z.files and np.allclose(z["stamp"], stamp):
            _cache[key] = z["bbox"]
            return z["bbox"]
    boxes = []
    for fn in names:
        xs, ys = [], []

        def flush():
            if xs:
                boxes.append((min(xs), min(ys), max(xs), max(ys)))

        with open(os.path.join(meshes, fn), encoding="latin-1") as fh:
            for line in fh:
                if line.startswith("v "):
                    p = line.split()
                    xs.append(float(p[1]))
                    ys.append(float(p[2]))
                elif line.startswith("o "):
                    flush()
                    xs, ys = [], []
        flush()
    bbox = np.asarray(boxes, np.float64).reshape(-1, 4)
    tmp = cache + ".tmp.npz"
    np.savez(tmp, bbox=bbox, stamp=stamp)
    os.replace(tmp, cache)
    _cache[key] = bbox
    return bbox


def manifest_local(i3s_dir):
    """dict(x0, y0, x1, y1, center (N,3), gres, tres, aabb (N,4) in EPSG:3857) or None without the index."""
    key = ("man", i3s_dir)
    if key in _cache:
        return _cache[key]
    p = os.path.join(i3s_dir, "manifest_index.npz")
    if not os.path.isfile(p):
        return None
    _check_projection()
    z = np.load(p)
    ab = z["aabb"]
    x0, y0 = _to_local(ab[:, 0], ab[:, 1])
    x1, y1 = _to_local(ab[:, 2], ab[:, 3])
    d = {"x0": x0, "y0": y0, "x1": x1, "y1": y1, "center": z["center"], "gres": z["gres"], "tres": z["tres"],
         "aabb": ab}
    _cache[key] = d
    return d


def chunk_window(cx, cy, size, pad=CHUNK_PAD_M):
    return cx * size - pad, cy * size - pad, (cx + 1) * size + pad, (cy + 1) * size + pad


def chunk_nodes(man, bld, cx, cy, size, margin=NODE_MARGIN_M):
    """Indices (into man) of the photomesh nodes in the chunk window that come within margin of a building."""
    wx0, wy0, wx1, wy1 = chunk_window(cx, cy, size)
    in_chunk = (man["x1"] >= wx0) & (man["x0"] <= wx1) & (man["y1"] >= wy0) & (man["y0"] <= wy1)
    idx = np.nonzero(in_chunk)[0]
    if len(idx) == 0:
        return idx
    m = margin + 3.0
    b = bld[(bld[:, 2] >= wx0 - m) & (bld[:, 0] <= wx1 + m) & (bld[:, 3] >= wy0 - m) & (bld[:, 1] <= wy1 + m)]
    if len(b) == 0:
        return idx[:0]
    keep = np.zeros(len(idx), bool)
    for s in range(0, len(idx), 512):   # (nodes x buildings) in slices: a dense chunk is ~1000 x ~400
        j = idx[s:s + 512]
        keep[s:s + 512] = ((man["x1"][j, None] >= b[None, :, 0] - margin) & (man["x0"][j, None] <= b[None, :, 2] + margin)
                           & (man["y1"][j, None] >= b[None, :, 1] - margin) & (man["y0"][j, None] <= b[None, :, 3] + margin)).any(1)
    return idx[keep]


def chunk_list_path(i3s_dir, cx, cy, size):
    return os.path.join(i3s_dir, "chunk_nodes", f"{int(size)}_{cx}_{cy}.json")


def write_chunk_list(i3s_dir, cx, cy, size, gres_list):
    p = chunk_list_path(i3s_dir, cx, cy, size)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = f"{p}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"geom_resources": [int(g) for g in gres_list], "margin_m": NODE_MARGIN_M}, f)
    os.replace(tmp, p)
    return p


def read_chunk_list(i3s_dir, cx, cy, size):
    """The geom resources the pipeline chose for this chunk, or None (no list: the bake uses every node)."""
    p = chunk_list_path(i3s_dir, cx, cy, size)
    if not os.path.isfile(p):
        return None
    with open(p, encoding="utf-8") as f:
        return set(int(g) for g in json.load(f).get("geom_resources", []))
