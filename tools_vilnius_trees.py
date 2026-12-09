#!/usr/bin/env python3
"""Download the Vilnius municipal tree inventory (Žalias Vilnius) into data/lithuania/trees/vilnius_trees.npz.

Source: Vilnius city municipality's public ArcGIS MapServer "Interaktyvus_zemelapis/Zalias_Vilnius":
  layer 117 "Medžių būklė" (inventoried trees: species, height m, trunk diameter cm, condition, inventory date)
  layer 111 "Pasodinti medžiai" (newly planted trees: species, height, diameter, planting year, condition)
One point per tree. Stumps, dead and removed trees are left out. The server (server/citytrees.py) turns each into a
mapped tree for vegetation.py (BNE_NATURAL_TREES=on): the real position, species (-> the closest stock tree shape),
height and trunk girth.

Usage:  venv\\Scripts\\python.exe tools_vilnius_trees.py [--layers 117,111] [--thin 10] [--max-km 5] [--threads 4]
Layer 117 is read in 500 m squares nearest the middle first, kept as they come (stop and rerun any time).
"""
import argparse
import json
import math
import os
import shutil
import sys
import threading
import time
import unicodedata
import urllib.parse
import urllib.request

import numpy as np

SERVICE = "https://gis.vplanas.lt/arcgis/rest/services/Interaktyvus_zemelapis/Zalias_Vilnius/MapServer"
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "scripts"))
import vilnius_paths as vp  # noqa: E402  (where the install folder is: scripts/vilnius_paths.py)

ROOT = vp.ROOT
DEFAULT_OUT = os.path.join(ROOT, "data", "lithuania", "trees")
BATCH = 500
_HEADERS = {"User-Agent": "BeamNG.Earth-Vilnius/1.0"}

# Lithuanian common names (accents stripped, lower case, matched as word stems) -> scientific genus / species.
# First match wins, so the more specific stems come first.
LT_SPECIES = (
    ("drebul", "Populus tremula"),
    ("tuop", "Populus"),
    ("mazalap", "Tilia cordata"),
    ("didziala", "Tilia platyphyllos"),
    ("liep", "Tilia"),
    ("klev", "Acer"),
    ("berz", "Betula"),
    ("azuol", "Quercus robur"),
    ("uosis", "Fraxinus"),
    ("uosi", "Fraxinus"),
    ("kaston", "Aesculus"),
    ("guob", "Ulmus"),
    ("vinksn", "Ulmus"),
    ("skirpst", "Ulmus"),
    ("gluos", "Salix"),
    ("karkl", "Salix"),
    ("alksn", "Alnus"),
    ("pusis", "Pinus sylvestris"),
    ("pusi", "Pinus"),
    ("egle", "Picea"),
    ("egl", "Picea"),
    ("ken", "Abies"),
    ("maumed", "Larix"),
    ("tuj", "Thuja"),
    ("kadag", "Juniperus"),
    ("kukmed", "Taxus"),
    ("obel", "Malus"),
    ("kriaus", "Pyrus"),
    ("ieva", "Prunus padus"),
    ("vysn", "Prunus"),
    ("tresn", "Prunus"),
    ("slyv", "Prunus"),
    ("sermuksn", "Sorbus"),
    ("gudobel", "Crataegus"),
    ("robinij", "Robinia"),
    ("akacij", "Robinia"),
    ("riesutmed", "Juglans"),
    ("buk", "Fagus"),
    ("skrobl", "Carpinus"),
    ("platan", "Platanus"),
    ("lazdyn", "Corylus"),
)
DEAD_WORDS = ("kelm", "zuv", "nudzuv", "nukirst", "pasalint", "isvert")


class Progress:
    """One console line, redrawn in place: label [#####.....] 45% 123/270 | extra | elapsed, ETA."""

    def __init__(self, label, total, width=28):
        self.label, self.total, self.width = label, max(0, int(total)), width
        self.done = 0
        self.t0 = time.time()
        self._last = 0.0
        self._lock = threading.Lock()

    @staticmethod
    def _fmt(s):
        s = int(max(0, s))
        return f"{s // 3600}h{s % 3600 // 60:02d}m" if s >= 3600 else (f"{s // 60}m{s % 60:02d}s" if s >= 60 else f"{s}s")

    def step(self, n=1, extra="", force=False):
        with self._lock:
            self.done += n
            now = time.time()
            if not force and now - self._last < 0.25 and self.done < self.total:
                return
            self._last = now
            el = now - self.t0
            if self.total:
                f = min(1.0, self.done / self.total)
                bar = "#" * int(f * self.width) + "." * (self.width - int(f * self.width))
                eta = self._fmt(el / f - el) if f > 0 else "?"
                line = f"  {self.label} [{bar}] {f * 100:5.1f}% {self.done}/{self.total} | {extra} | {self._fmt(el)}, ETA {eta}"
            else:
                line = f"  {self.label} {self.done} | {extra} | {self._fmt(el)}"
            cols = max(40, shutil.get_terminal_size((100, 20)).columns - 1)   # (a wrapped line would not redraw)
            sys.stdout.write("\r" + line[:cols].ljust(cols))
            sys.stdout.flush()

    def close(self, extra=""):
        self.step(0, extra, force=True)
        sys.stdout.write("\n")
        sys.stdout.flush()


def fold(s):
    """lower case, accents stripped (ą -> a, ž -> z)"""
    s = unicodedata.normalize("NFKD", str(s or "")).encode("ascii", "ignore").decode("ascii")
    return s.lower().strip()


def scientific(name):
    f = fold(name)
    for stem, sci in LT_SPECIES:
        if stem in f:
            return sci
    return ""


def http_json(url, params=None, data=None, retries=4, timeout=60):
    if params:
        url = url + "?" + urllib.parse.urlencode(params)
    body = urllib.parse.urlencode(data).encode("ascii") if data else None
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, data=body, headers=_HEADERS)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                out = json.loads(r.read().decode("utf-8"))
            if isinstance(out, dict) and out.get("error"):
                raise RuntimeError(out["error"])
            return out
        except Exception as ex:
            if attempt >= retries:
                raise
            wait = (2, 5, 10, 20)[min(attempt, 3)]
            print(f"\n    request failed ({type(ex).__name__}: {str(ex)[:80]}), retry {attempt + 1}/{retries} in {wait}s...",
                  flush=True)
            time.sleep(wait)


def domains(meta):
    """field name -> {code: name} for coded-value domains"""
    out = {}
    for fld in meta.get("fields") or []:
        dom = fld.get("domain") or {}
        if dom.get("type") == "codedValue":
            out[fld["name"]] = {cv["code"]: cv["name"] for cv in dom.get("codedValues") or []}
    for st in meta.get("types") or []:          # subtype domains, if any
        for fname, dom in (st.get("domains") or {}).items():
            if (dom or {}).get("type") == "codedValue":
                out.setdefault(fname, {}).update({cv["code"]: cv["name"] for cv in dom.get("codedValues") or []})
    return out


def pick(fields, *cands):
    names = {f.upper(): f for f in fields}
    for c in cands:
        if c.upper() in names:
            return names[c.upper()]
    return None


def fetch_layer(layer):
    base = f"{SERVICE}/{layer}"
    print(f"  layer {layer}: reading its fields...", flush=True)
    meta = http_json(base, {"f": "json"})
    fields = [f["name"] for f in meta.get("fields") or []]
    doms = domains(meta)
    f_sp = pick(fields, "RUSIS_T", "RUSIS")
    f_h = pick(fields, "AUKSTIS")
    f_d = pick(fields, "DIAMETRAS", "DIAMETR")
    f_c = pick(fields, "BUKLE")
    oid = pick(fields, "OBJECTID") or "OBJECTID"
    out_fields = [x for x in (oid, f_sp, f_h, f_d, f_c) if x]
    print(f"  layer {layer} '{meta.get('name')}': listing its trees...", flush=True)
    # (the whole id list in one answer: the city's server can take minutes for it, 2026-12-08 "read operation timed
    # out" at 30 s; given up after one long try, the trees are then read in OBJECTID order, BATCH at a time)
    try:
        ids = http_json(f"{base}/query", data={"where": "1=1", "returnIdsOnly": "true", "f": "json"},
                        retries=1, timeout=300).get("objectIds") or []
    except Exception as ex:
        print(f"\n  layer {layer}: the id list did not come ({type(ex).__name__}); reading the trees page by page...",
              flush=True)
        ids = None
    if ids is None:
        try:
            total = int(http_json(f"{base}/query", data={"where": "1=1", "returnCountOnly": "true", "f": "json"},
                                  timeout=300).get("count") or 0)
        except Exception:
            total = 0
    else:
        ids = sorted(ids)
        total = len(ids)
    print(f"  layer {layer}: {total:,} trees; fields {out_fields}", flush=True)
    rows = []
    prog = Progress(f"layer {layer}", max(total, 1))

    def pages():
        if ids is not None:
            for k in range(0, len(ids), BATCH):
                chunk = ids[k:k + BATCH]
                yield len(chunk), http_json(f"{base}/query", data={
                    "objectIds": ",".join(str(i) for i in chunk), "outFields": ",".join(out_fields),
                    "returnGeometry": "true", "outSR": "4326", "f": "json"}, timeout=120)
            return
        last = -1
        while True:
            got = http_json(f"{base}/query", data={
                "where": f"{oid} > {last}", "orderByFields": f"{oid} ASC", "resultRecordCount": str(BATCH),
                "outFields": ",".join(out_fields), "returnGeometry": "true", "outSR": "4326", "f": "json"},
                timeout=120)
            fts = got.get("features") or []
            if not fts:
                return
            nxt = max(int((ft.get("attributes") or {}).get(oid, last)) for ft in fts)
            yield len(fts), got
            if nxt <= last:
                return
            last = nxt

    for n_page, got in pages():
        for ft in got.get("features") or []:
            g = ft.get("geometry") or {}
            if "x" not in g or "y" not in g:
                continue
            a = ft.get("attributes") or {}

            def val(f):
                v = a.get(f) if f else None
                return doms.get(f, {}).get(v, v) if f else None
            rows.append((float(g["x"]), float(g["y"]), val(f_sp), val(f_h), val(f_d), val(f_c)))
        prog.step(n_page, f"{len(rows):,} kept")
    prog.close(f"{len(rows):,} kept")
    return rows


def num(v):
    try:
        x = float(v)
        return x if np.isfinite(x) else 0.0
    except (TypeError, ValueError):
        return 0.0


# --- layer 117 by squares (2026-12-08): 6.8 million points (every street, park and forest tree and shrub); the one
# id list timed out, and all of them would slow the trees down. Squares of TILE_M nearest the middle first, each kept
# in tiles/<layer>/ as it comes (stop any time; a rerun goes on where it stopped), shrubs under MIN_H_M left out, and
# in dense stands (a forest: the canopy model has its trees anyway) one tree in THIN kept, by its id (the same ones
# every run). Street rows and park trees stay whole.
VILNIUS_BOX = (54.57, 25.02, 54.83, 25.48)      # south, west, north, east (as run_vilnius.bat's BNE_VEG_WARM_BOX)
TILE_M = 500.0
PAGE = 1000
MIN_H_M = 3.0               # (vegetation.TREE_MIN_M: lower is a bush, the ground cover's)
DENSE_CELL_M = 10.0         # a tree in a 10 x 10 m square with DENSE_N or more is in a stand ...
DENSE_N = 3
THIN = 10                   # ... and one in THIN of those is kept


def _tiles(box, tile_m, max_km=None):
    s, w, n, e = box
    clat = (s + n) / 2.0
    dlat = tile_m / 111320.0
    dlon = tile_m / (111320.0 * math.cos(math.radians(clat)))
    ny, nx = int(math.ceil((n - s) / dlat)), int(math.ceil((e - w) / dlon))
    cy, cx = (s + n) / 2.0, (w + e) / 2.0
    out = []
    for j in range(ny):
        for i in range(nx):
            b = (s + j * dlat, w + i * dlon, s + (j + 1) * dlat, w + (i + 1) * dlon)
            mid = ((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0)
            d = math.hypot((mid[0] - cy) * 111.32, (mid[1] - cx) * 111.32 * math.cos(math.radians(clat)))
            if max_km is None or d <= max_km + tile_m / 1000.0:
                out.append((d, i, j, b))
    out.sort()
    return out


def thin_dense(lon, lat, oid, thin=THIN, cell_m=DENSE_CELL_M, dense_n=DENSE_N):
    """bool mask: the trees kept (all outside dense stands, one in thin inside them, by id)."""
    lon, lat, oid = np.asarray(lon, np.float64), np.asarray(lat, np.float64), np.asarray(oid, np.int64)
    if len(lon) == 0 or thin <= 1:
        return np.ones(len(lon), bool)
    k = math.cos(math.radians(float(lat.mean())))
    gx = np.floor(lon * 111320.0 * k / cell_m).astype(np.int64)
    gy = np.floor(lat * 111320.0 / cell_m).astype(np.int64)
    key = gx * 10_000_003 + gy
    _, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    dense = cnt[inv] >= dense_n
    pick = ((oid * 2654435761) % 4294967296) % thin == 0
    return ~dense | pick


def fetch_layer_tiled(layer, out_dir, threads=4, max_km=None, thin=THIN, tile_m=TILE_M):
    base = f"{SERVICE}/{layer}"
    print(f"  layer {layer}: reading its fields...", flush=True)
    meta = http_json(base, {"f": "json"})
    fields = [f["name"] for f in meta.get("fields") or []]
    doms = domains(meta)
    f_sp = pick(fields, "RUSIS_T", "RUSIS")
    f_h = pick(fields, "AUKSTIS")
    f_d = pick(fields, "DIAMETRAS", "DIAMETR")
    f_c = pick(fields, "BUKLE")
    oid = pick(fields, "OBJECTID") or "OBJECTID"
    out_fields = ",".join(x for x in (oid, f_sp, f_h, f_d, f_c) if x)
    where = f"{f_h} >= {MIN_H_M:g}" if f_h else "1=1"
    tdir = os.path.join(out_dir, "tiles", f"{layer}_t{int(tile_m)}_h{MIN_H_M:g}_thin{thin}")
    os.makedirs(tdir, exist_ok=True)
    tiles = _tiles(VILNIUS_BOX, tile_m, max_km)
    todo = [t for t in tiles if not os.path.exists(os.path.join(tdir, f"{t[1]}_{t[2]}.json"))]
    print(f"  layer {layer} '{meta.get('name')}': {len(tiles)} squares of {tile_m:g} m nearest the middle first, "
          f"{len(tiles) - len(todo)} done before; {threads} at a time; trees >= {MIN_H_M:g} m, 1 in {thin} in dense "
          f"stands", flush=True)
    prog = Progress(f"layer {layer}", max(len(todo), 1))
    lock = threading.Lock()
    stats = {"got": 0, "kept": 0, "failed": 0}

    def one(t):
        _, i, j, b = t
        rows, last = [], -1
        while True:
            got = http_json(f"{base}/query", data={
                "where": f"({where}) AND {oid} > {last}", "geometry": f"{b[1]},{b[0]},{b[3]},{b[2]}",
                "geometryType": "esriGeometryEnvelope", "inSR": "4326", "spatialRel": "esriSpatialRelIntersects",
                "orderByFields": f"{oid} ASC", "resultRecordCount": str(PAGE), "outFields": out_fields,
                "returnGeometry": "true", "outSR": "4326", "f": "json"}, timeout=120)
            fts = got.get("features") or []
            for ft in fts:
                g = ft.get("geometry") or {}
                a = ft.get("attributes") or {}
                if "x" not in g or "y" not in g:
                    continue

                def val(f):
                    v = a.get(f) if f else None
                    return doms.get(f, {}).get(v, v) if f else None
                rows.append([float(g["x"]), float(g["y"]), int(a.get(oid) or 0), val(f_sp), val(f_h), val(f_d),
                             val(f_c)])
            if not fts:
                break
            nxt = max(int((ft.get("attributes") or {}).get(oid, last)) for ft in fts)
            if nxt <= last or (len(fts) < PAGE and not got.get("exceededTransferLimit")):
                break
            last = nxt
        n_all = len(rows)
        if rows:
            keep = thin_dense([r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows], thin)
            rows = [r for r, k in zip(rows, keep) if k]
        path = os.path.join(tdir, f"{i}_{j}.json")
        with open(path + ".tmp", "w", encoding="utf-8") as f:
            json.dump(rows, f, ensure_ascii=False, separators=(",", ":"))
        os.replace(path + ".tmp", path)
        return n_all, len(rows)

    def worker():
        while True:
            with lock:
                if not todo:
                    return
                t = todo.pop(0)
            try:
                n_all, n_keep = one(t)
                with lock:
                    stats["got"] += n_all
                    stats["kept"] += n_keep
            except Exception as ex:
                with lock:
                    stats["failed"] += 1
                print(f"\n    square {t[1]}_{t[2]} failed ({type(ex).__name__}: {str(ex)[:80]}); a rerun tries it again",
                      flush=True)
            with lock:
                prog.step(1, f"{stats['got']:,} trees, {stats['kept']:,} kept, {stats['failed']} failed")

    ths = [threading.Thread(target=worker, daemon=True) for _ in range(max(1, threads))]
    for th in ths:
        th.start()
    for th in ths:
        th.join()
    prog.close(f"{stats['kept']:,} kept")
    rows = []
    for _, i, j, _b in tiles:
        p = os.path.join(tdir, f"{i}_{j}.json")
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                for r in json.load(f):
                    rows.append((r[0], r[1], r[3], r[4], r[5], r[6]))
    missing = sum(1 for _, i, j, _b in tiles if not os.path.exists(os.path.join(tdir, f"{i}_{j}.json")))
    if missing:
        print(f"  layer {layer}: {missing} squares not downloaded yet (run again to finish them)", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser(description="Download the Vilnius municipal tree inventory")
    ap.add_argument("--layers", default="117,111")
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--tiled", default="117", help="layers read by squares, thinned (the big ones)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--thin", type=int, default=THIN, help="keep 1 in N trees in dense stands (1: all)")
    ap.add_argument("--max-km", type=float, default=None, help="only squares this near the city middle")
    args = ap.parse_args()
    tiled = {x.strip() for x in args.tiled.split(",") if x.strip()}
    os.makedirs(args.out, exist_ok=True)

    print(f"Server: {SERVICE}", flush=True)
    rows = []
    for lay in [s.strip() for s in args.layers.split(",") if s.strip()]:
        try:
            rows += (fetch_layer_tiled(lay, args.out, args.threads, args.max_km, args.thin) if lay in tiled
                     else fetch_layer(lay))
        except Exception as ex:
            print(f"  layer {lay} failed: {ex}", flush=True)
    if not rows:
        raise SystemExit("No trees downloaded (is gis.vplanas.lt reachable?)")

    lon, lat, sci, height, diam, seen = [], [], [], [], [], set()
    dead = unknown = dup = 0
    names = {}
    for x, y, sp, h, d, cond in rows:
        if any(w in fold(cond) for w in DEAD_WORDS):
            dead += 1
            continue
        key = (round(x, 6), round(y, 6))       # (a tree in both layers once)
        if key in seen:
            dup += 1
            continue
        seen.add(key)
        s = scientific(sp)
        if not s:
            unknown += 1
            names[fold(sp)] = names.get(fold(sp), 0) + 1
        lon.append(x)
        lat.append(y)
        sci.append(s)
        height.append(num(h))
        diam.append(num(d))
    tmp = os.path.join(args.out, "vilnius_trees.tmp.npz")
    np.savez(tmp, v=np.array(1, np.int32), lon=np.asarray(lon, np.float64), lat=np.asarray(lat, np.float64),
             species=np.asarray(sci, dtype="U32"), height_m=np.asarray(height, np.float32),
             trunk_cm=np.asarray(diam, np.float32))
    dst = os.path.join(args.out, "vilnius_trees.npz")
    os.replace(tmp, dst)
    print(f"Saved {len(lon)} trees to {dst} (left out {dead} dead/stumps, {dup} duplicates; "
          f"{unknown} without a known species -> generic broadleaf)")
    if names:
        top = sorted(names.items(), key=lambda t: -t[1])[:15]
        print("  most common unmatched names:", ", ".join(f"{n or '(none)'} x{c}" for n, c in top))
    print("DONE. Restart the server to see the trees (vegetation tiles rebuild once).")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
