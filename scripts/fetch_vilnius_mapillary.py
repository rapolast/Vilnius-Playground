#!/usr/bin/env python3
"""Download Mapillary's detected traffic signs and point objects for Vilnius (Pass 3, Lithuanian KET signs).

Reads the Mapillary vector tiles at zoom 14 (225 tiles, x 9334..9348, y 5199..5213 by default), both tilesets:

  mly_map_feature_traffic_sign  (layer "traffic_sign": one point per detected sign, its value e.g.
                                 "regulatory--no-entry--g1", first/last seen)
  mly_map_feature_point         (layer "point": poles, street lights, hydrants, manholes, ... )

and writes, into data\\lithuania\\city\\ beside the other Vilnius files:

  vilnius_mapillary_signs.npz    id, lat, lon, value (index into values), first_seen, last_seen, (aligned_direction)
  vilnius_mapillary_points.npz   the same for the point layer
  mapillary_values.csv           layer, value, count, share, cumulative share (most common first)
  mapillary_mvt\\<tileset>\\14_<x>_<y>.mvt   the raw tiles (resume: a tile on disk is never fetched again)

The access token comes ONLY from the MAPILLARY_TOKEN environment variable. It is never written to disk or printed.

    venv\\Scripts\\python.exe BeamNG.Earth\\scripts\\fetch_vilnius_mapillary.py
    ... --directions        also ask the Graph API for each sign's aligned_direction (about one request per sign,
                            cached in mapillary_mvt\\directions.jsonl, resumable)
    ... --tiles 9334 9348 5199 5213  --threads 6  --refresh  --out-dir DIR
    ... --streetprops       offline: vilnius_mapillary_streetprops.npz (hydrants, parking meters, banners, shop signs,
                            manholes, catch basins) from the cached point tiles only, for server/vilniusmly.py

Needs only the Python standard library and numpy (no protobuf / mapbox_vector_tile package).
Data: Mapillary (c) Mapillary contributors, CC BY-SA 4.0.
"""
import argparse
import csv
import gzip
import json
import math
import os
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
try:
    import vilnius_paths as _vp
    CITY_DIR = os.path.join(_vp.DATA_LT, "city")
except Exception:                                       # a copy outside the install: beside the script
    CITY_DIR = os.path.join(HERE, "data", "lithuania", "city")

Z = 14
TILES = (9334, 9348, 5199, 5213)                        # x0, x1, y0, y1 inclusive
TILESETS = {"signs": ("mly_map_feature_traffic_sign", "traffic_sign"),
            "points": ("mly_map_feature_point", "point")}
TILE_URL = "https://tiles.mapillary.com/maps/vtp/{ts}/2/{z}/{x}/{y}"
GRAPH_URL = "https://graph.mapillary.com/{id}"
UA = "BeamNG.Earth-Vilnius-asset-builder/1.0 (offline sign data fetch; python-urllib)"


class TokenError(RuntimeError):
    pass


def _token():
    tok = os.environ.get("MAPILLARY_TOKEN", "").strip()
    if not tok:
        raise TokenError("MAPILLARY_TOKEN is not set in this window's environment. Set it in your Windows user "
                         "environment, then open a NEW command window.")
    return tok


def _scrub(text, tok):
    return text.replace(tok, "<token>") if tok else text


def _get(url, tok, tries=6, timeout=40):
    """GET with the token as a query parameter; retries 429/5xx/network errors with back-off.
    Returns bytes, or None for 404/204 (an empty tile)."""
    sep = "&" if "?" in url else "?"
    full = url + sep + "access_token=" + urllib.parse.quote(tok)
    delay = 2.0
    for attempt in range(tries):
        try:
            req = urllib.request.Request(full, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                if r.status == 204:
                    return None
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code in (404, 204):
                return None
            if e.code in (401, 403):
                body = ""
                try:
                    body = e.read(300).decode("utf-8", "replace")
                except Exception:
                    pass
                raise TokenError("Mapillary refused the token (HTTP %d): %s" % (e.code, _scrub(body, tok)))
            if e.code == 429 or e.code >= 500:
                time.sleep(delay)
                delay = min(delay * 2, 60)
                continue
            raise RuntimeError("HTTP %d for %s" % (e.code, _scrub(url, tok)))
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
            if attempt == tries - 1:
                raise RuntimeError("network error for %s: %s" % (url, _scrub(str(e), tok)))
            time.sleep(delay)
            delay = min(delay * 2, 60)
    raise RuntimeError("gave up after %d tries: %s" % (tries, url))


# ---------------------------------------------------------------- minimal Mapbox Vector Tile (protobuf) decoder
def _varint(b, i):
    shift = val = 0
    while True:
        c = b[i]
        i += 1
        val |= (c & 0x7F) << shift
        if c < 0x80:
            return val, i
        shift += 7


def _fields(b):
    """Yield (field number, wire type, value) of one protobuf message. Length-delimited values are bytes."""
    i, n = 0, len(b)
    while i < n:
        key, i = _varint(b, i)
        f, wt = key >> 3, key & 7
        if wt == 0:
            v, i = _varint(b, i)
        elif wt == 1:
            v = b[i:i + 8]
            i += 8
        elif wt == 2:
            ln, i = _varint(b, i)
            v = b[i:i + ln]
            i += ln
        elif wt == 5:
            v = b[i:i + 4]
            i += 4
        else:
            raise ValueError("unsupported protobuf wire type %d" % wt)
        yield f, wt, v


def _packed(b):
    out, i = [], 0
    while i < len(b):
        v, i = _varint(b, i)
        out.append(v)
    return out


def _zz(n):
    return (n >> 1) ^ -(n & 1)


def _value(b):
    import struct
    for f, wt, v in _fields(b):
        if f == 1:
            return bytes(v).decode("utf-8", "replace")
        if f == 2:
            return struct.unpack("<f", v)[0]
        if f == 3:
            return struct.unpack("<d", v)[0]
        if f in (4, 5):
            return v if v < (1 << 63) else v - (1 << 64)
        if f == 6:
            return _zz(v)
        if f == 7:
            return bool(v)
    return None


def _points(geom):
    """Point geometry commands -> list of (x, y) in tile units (MoveTo with one or more points)."""
    pts, i, x, y = [], 0, 0, 0
    while i < len(geom):
        cmd = geom[i]
        cid, cnt = cmd & 7, cmd >> 3
        i += 1
        if cid == 1:                                     # MoveTo
            for _ in range(cnt):
                x += _zz(geom[i])
                y += _zz(geom[i + 1])
                i += 2
                pts.append((x, y))
        elif cid == 2:                                   # LineTo (not expected for points): skip
            i += 2 * cnt
        # ClosePath (7) has no parameters
    return pts


def decode_mvt(data):
    """bytes -> {layer name: (extent, [ {id, props, pts} ])}"""
    if data[:2] == b"\x1f\x8b":
        data = gzip.decompress(data)
    data = memoryview(data)
    layers = {}
    for f, wt, lb in _fields(data):
        if f != 3:
            continue
        name, extent, keys, vals, feats = "", 4096, [], [], []
        for lf, lwt, lv in _fields(lb):
            if lf == 1:
                name = bytes(lv).decode("utf-8", "replace")
            elif lf == 5:
                extent = lv
            elif lf == 3:
                keys.append(bytes(lv).decode("utf-8", "replace"))
            elif lf == 4:
                vals.append(_value(lv))
            elif lf == 2:
                feats.append(lv)
        out = []
        for fb in feats:
            fid, tags, geom = None, [], []
            for ff, fwt, fv in _fields(fb):
                if ff == 1:
                    fid = fv
                elif ff == 2:
                    tags = _packed(fv) if fwt == 2 else [fv]
                elif ff == 4:
                    geom = _packed(fv) if fwt == 2 else [fv]
            props = {}
            for k in range(0, len(tags) - 1, 2):
                if tags[k] < len(keys) and tags[k + 1] < len(vals):
                    props[keys[tags[k]]] = vals[tags[k + 1]]
            out.append({"id": fid, "props": props, "pts": _points(geom)})
        layers[name] = (extent, out)
    return layers


def tile_lonlat(x, y, z, px, py, extent):
    n = float(1 << z)
    fx = x + px / float(extent)
    fy = y + py / float(extent)
    lon = fx / n * 360.0 - 180.0
    lat = math.degrees(math.atan(math.sinh(math.pi * (1.0 - 2.0 * fy / n))))
    return lat, lon


# ---------------------------------------------------------------- fetch + collect
def fetch_tiles(kind, tiles, cache, tok, threads, refresh):
    ts, _ = TILESETS[kind]
    d = os.path.join(cache, ts)
    os.makedirs(d, exist_ok=True)
    x0, x1, y0, y1 = tiles
    jobs = [(x, y) for x in range(x0, x1 + 1) for y in range(y0, y1 + 1)]
    done = [0]
    lock = threading.Lock()
    stats = {"fetched": 0, "cached": 0, "empty": 0}

    def one(xy):
        x, y = xy
        path = os.path.join(d, "%d_%d_%d.mvt" % (Z, x, y))
        if not refresh and os.path.exists(path):
            with lock:
                stats["cached"] += 1
        else:
            data = _get(TILE_URL.format(ts=ts, z=Z, x=x, y=y), tok)
            tmp = path + ".part"
            with open(tmp, "wb") as fh:
                fh.write(data or b"")
            os.replace(tmp, path)
            with lock:
                stats["fetched" if data else "empty"] += 1
        with lock:
            done[0] += 1
            if done[0] % 25 == 0 or done[0] == len(jobs):
                print("  %s: %d/%d tiles" % (kind, done[0], len(jobs)), flush=True)

    with ThreadPoolExecutor(max_workers=max(1, threads)) as ex:
        for fut in [ex.submit(one, j) for j in jobs]:
            fut.result()                                 # re-raise TokenError / network errors
    print("  %s: %d downloaded, %d already on disk, %d empty" % (kind, stats["fetched"], stats["cached"],
                                                                  stats["empty"]))
    return d, jobs


def collect(kind, d, jobs):
    _, layer = TILESETS[kind]
    rows = {}
    for x, y in jobs:
        path = os.path.join(d, "%d_%d_%d.mvt" % (Z, x, y))
        if not os.path.exists(path) or os.path.getsize(path) == 0:
            continue
        with open(path, "rb") as fh:
            layers = decode_mvt(fh.read())
        if layer not in layers:
            continue
        extent, feats = layers[layer]
        for ft in feats:
            p = ft["props"]
            fid = p.get("id", ft["id"])
            try:
                fid = int(fid)
            except (TypeError, ValueError):
                continue
            if fid in rows or not ft["pts"]:
                continue                                 # a feature on a tile edge comes in both tiles
            px, py = ft["pts"][0]
            if not (0 <= px <= extent and 0 <= py <= extent):
                continue                                 # buffer copy: the neighbour tile owns it
            lat, lon = tile_lonlat(x, y, Z, px, py, extent)
            rows[fid] = (lat, lon, str(p.get("value", "")), int(p.get("first_seen_at") or 0),
                         int(p.get("last_seen_at") or 0))
    return rows


def fetch_directions(ids, cache, tok, threads):
    path = os.path.join(cache, "directions.jsonl")
    have = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                    have[int(r["id"])] = r.get("dir")
                except Exception:
                    pass
    todo = [i for i in ids if i not in have]
    print("  directions: %d cached, %d to ask" % (len(have), len(todo)), flush=True)
    lock = threading.Lock()
    done = [0]
    with open(path, "a", encoding="utf-8") as out:
        def one(fid):
            try:
                body = _get(GRAPH_URL.format(id=fid) + "?fields=id,aligned_direction", tok)
                d = json.loads(body.decode("utf-8")).get("aligned_direction") if body else None
            except TokenError:
                raise
            except Exception:
                return                                   # not cached: asked again next run
            with lock:
                have[fid] = d
                out.write(json.dumps({"id": fid, "dir": d}) + "\n")
                done[0] += 1
                if done[0] % 500 == 0:
                    out.flush()
                    print("  directions: %d/%d" % (done[0], len(todo)), flush=True)

        with ThreadPoolExecutor(max_workers=max(1, threads)) as ex:
            for fut in [ex.submit(one, i) for i in todo]:
                fut.result()
    return have


def save(kind, rows, out_dir, dirs=None):
    ids = sorted(rows)
    values = sorted({rows[i][2] for i in ids})
    vix = {v: k for k, v in enumerate(values)}
    arr = dict(
        id=np.array(ids, dtype=np.int64),
        lat=np.array([rows[i][0] for i in ids], dtype=np.float64),
        lon=np.array([rows[i][1] for i in ids], dtype=np.float64),
        value=np.array([vix[rows[i][2]] for i in ids], dtype=np.int32),
        values=np.array(values, dtype=str),
        first_seen=np.array([rows[i][3] for i in ids], dtype=np.int64),
        last_seen=np.array([rows[i][4] for i in ids], dtype=np.int64),
        fetched=np.array(time.strftime("%Y-%m-%d"), dtype=str),
        licence=np.array("Mapillary (c) Mapillary contributors, CC BY-SA 4.0", dtype=str),
    )
    if dirs is not None:
        arr["aligned_direction"] = np.array(
            [float(dirs[i]) if dirs.get(i) is not None else np.nan for i in ids], dtype=np.float32)
    name = "vilnius_mapillary_%s.npz" % kind
    tmp = os.path.join(out_dir, name + ".part.npz")
    np.savez_compressed(tmp, **arr)
    os.replace(tmp, os.path.join(out_dir, name))
    counts = {}
    for i in ids:
        counts[rows[i][2]] = counts.get(rows[i][2], 0) + 1
    return name, counts


# ---------------------------------------------------------------- street props (offline, from the cached tiles)
# Mapillary value -> the short class server/vilniusmly.py places (2026-12-16: hydrants, JUDU pay stations, lamp
# banners, projecting shop signs as models; manholes and storm grates as road-surface decals). The tiles' values carry
# no "--g1" suffix ("object--fire-hydrant"); a suffixed spelling ("object--fire-hydrant--g1") is matched too.
STREET_PROPS = (("object--fire-hydrant", "hydrant"), ("object--parking-meter", "parking_meter"),
                ("object--banner", "banner"), ("object--sign--store", "store_sign"),
                ("object--manhole", "manhole"), ("object--catch-basin", "catch_basin"))
STREETPROPS_NPZ = "vilnius_mapillary_streetprops.npz"


def street_class(value):
    """1-based index into STREET_PROPS of a Mapillary point value, 0 for any other value."""
    for k, (base, _) in enumerate(STREET_PROPS, 1):
        if value == base or value.startswith(base + "--"):
            return k
    return 0


def save_streetprops(rows, out_dir):
    """vilnius_mapillary_streetprops.npz: lat, lon, cls (1-based into classes), last_seen, id. Returns {class: count}."""
    ids = sorted(i for i in rows if street_class(rows[i][2]))
    cls = np.array([street_class(rows[i][2]) for i in ids], dtype=np.uint8)
    arr = dict(
        id=np.array(ids, dtype=np.int64),
        lat=np.array([rows[i][0] for i in ids], dtype=np.float64),
        lon=np.array([rows[i][1] for i in ids], dtype=np.float64),
        cls=cls,
        classes=np.array([c for _, c in STREET_PROPS], dtype=str),
        values=np.array([v for v, _ in STREET_PROPS], dtype=str),
        last_seen=np.array([rows[i][4] for i in ids], dtype=np.int64),
        licence=np.array("Mapillary (c) Mapillary contributors, CC BY-SA 4.0", dtype=str),
    )
    tmp = os.path.join(out_dir, STREETPROPS_NPZ + ".part.npz")
    np.savez_compressed(tmp, **arr)
    os.replace(tmp, os.path.join(out_dir, STREETPROPS_NPZ))
    return {name: int((cls == k).sum()) for k, (_, name) in enumerate(STREET_PROPS, 1)}


def export_streetprops(tiles, out_dir):
    """Decode the cached point tiles (no token, no network) and write STREETPROPS_NPZ; prints the counts."""
    d = os.path.join(out_dir, "mapillary_mvt", TILESETS["points"][0])
    x0, x1, y0, y1 = tiles
    jobs = [(x, y) for x in range(x0, x1 + 1) for y in range(y0, y1 + 1)]
    missing = [j for j in jobs if not os.path.exists(os.path.join(d, "%d_%d_%d.mvt" % (Z, j[0], j[1])))]
    if missing:
        print("[mapillary] WARNING: %d of %d point tiles are not cached (they are skipped, nothing is downloaded)"
              % (len(missing), len(jobs)), file=sys.stderr)
    rows = collect("points", d, jobs)
    counts = save_streetprops(rows, out_dir)
    print("[mapillary] street props from %d cached point features -> %s" % (len(rows), STREETPROPS_NPZ))
    for (value, name) in STREET_PROPS:
        print("  %-24s %-14s %7d" % (value, name, counts[name]))
    print("  %-24s %-14s %7d" % ("total", "", sum(counts.values())))
    return counts


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--tiles", nargs=4, type=int, metavar=("X0", "X1", "Y0", "Y1"), default=list(TILES))
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--refresh", action="store_true", help="download tiles again even if on disk")
    ap.add_argument("--directions", action="store_true", help="also fetch each sign's aligned_direction")
    ap.add_argument("--out-dir", default=CITY_DIR)
    ap.add_argument("--only", choices=("signs", "points"), help="one layer only")
    ap.add_argument("--streetprops", action="store_true",
                    help="offline: only write %s from the cached point tiles (no token, no download; the signs and "
                         "points .npz are left as they are)" % STREETPROPS_NPZ)
    a = ap.parse_args(argv)

    out_dir = os.path.abspath(a.out_dir)
    if a.streetprops:
        export_streetprops(a.tiles, out_dir)
        return 0
    cache = os.path.join(out_dir, "mapillary_mvt")
    os.makedirs(cache, exist_ok=True)
    t0 = time.time()
    try:
        tok = _token()
        all_counts = {}
        for kind in (("signs", "points") if not a.only else (a.only,)):
            print("[mapillary] %s: zoom %d, x %d..%d, y %d..%d" % ((kind, Z) + tuple(a.tiles)), flush=True)
            d, jobs = fetch_tiles(kind, a.tiles, cache, tok, a.threads, a.refresh)
            rows = collect(kind, d, jobs)
            dirs = None
            if kind == "signs" and a.directions:
                dirs = fetch_directions(sorted(rows), cache, tok, a.threads)
            name, counts = save(kind, rows, out_dir, dirs)
            all_counts[kind] = counts
            print("[mapillary] %s: %d features, %d distinct values -> %s" % (kind, len(rows), len(counts), name))
    except TokenError as e:
        print("[mapillary] ERROR: %s" % e, file=sys.stderr)
        return 2
    except RuntimeError as e:
        print("[mapillary] ERROR: %s (run again: finished tiles are kept)" % e, file=sys.stderr)
        return 1

    csv_path = os.path.join(out_dir, "mapillary_values.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["layer", "rank", "value", "count", "share", "cumulative"])
        for kind, counts in all_counts.items():
            tot = float(sum(counts.values())) or 1.0
            cum = 0
            for rank, (v, c) in enumerate(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])), 1):
                cum += c
                w.writerow([kind, rank, v, c, "%.4f" % (c / tot), "%.4f" % (cum / tot)])
    sc = all_counts.get("signs")
    if sc:
        tot = float(sum(sc.values()))
        top = sorted(sc.values(), reverse=True)[:80]
        print("[mapillary] top 80 sign values cover %.1f%% of %d signs" % (100 * sum(top) / tot, int(tot)))
    print("[mapillary] done in %.0f s -> %s" % (time.time() - t0, out_dir))
    return 0


if __name__ == "__main__":
    sys.exit(main())
