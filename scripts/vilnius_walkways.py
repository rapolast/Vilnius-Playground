#!/usr/bin/env python3
"""Vilnius footway / path / cycleway tags from OpenStreetMap (Layercake highways.parquet) for the road server and QC.

Why (Rapolas, 2026-12-16, thread "Explore adding footways and cycleways"): Overture's roads layer (cached under
cache\\mapdata\\v2\\overture-pmt2) carries every Vilnius footway and path, but not the OSM tags that say which of them
are bike paths: most of Vilnius's ~170 km of cycle paths are highway=path / footway + bicycle=designated, so Overture's
class=cycleway alone gave 36.6 km. The weekly osmtags shards (server/osmtags.py, tools/build_osm_tag_shards.py) are
built upstream for the whole planet and their manifest schema is checked column by column (osmtagshards.schema_ok):
adding columns to osmtags.COLUMNS / USED would make every cell in the world fall back to the slow Layercake parquet
path until a full planet shard build (~1 h, ~11 GB temporary rows, ~2.5 GB out) is hosted somewhere. So the Vilnius
tags live in a small sidecar file instead, read by server/vilniuscity.py (the same way id join: Overture's
src_record "w<id>@<v>") and keyed into the road tiles by vilniuscity.key().

Writes, into data/lithuania/city/ (--out):
  vilnius_osm_walks.json  {"source", "etag", "made", "bbox", "columns", "ways": {"<way id>": [values by columns]}}
                          footway / path / cycleway / pedestrian / steps / bridleway ways (with the tags below), and
                          car roads that map a cycle lane (cycleway, cycleway:left, cycleway:right).
  vilnius_qc_walks.json   {"ways": [{"id", "cls", "bicycle", "foot", "footway", "surface", "width", "bridge", "tunnel",
                          "layer", "covered", "pts": [[lat, lon], ...]}]}: the non-car QC set beside vilnius_qc_roads.json
                          (scripts/qc_road_markings.py, qc_road_assets_clearance.py, vilnius_road_check.py).
Layercake has no segregated column (checked 2026-12-16), so segregated is not available from this source.

Usage (PC, the venv has duckdb):  venv\\Scripts\\python.exe BeamNG.Earth\\scripts\\vilnius_walkways.py
A Vilnius bbox query reads only the row groups whose statistics touch the box: ~3-30 s. Road tiles rebuild once after
the file changes (vilniuscity.key()).
"""
import argparse
import json
import math
import os
import struct
import sys
import time
import urllib.request

URL = "https://data.openstreetmap.us/layercake/highways.parquet"
CITY_BOX = (25.02, 54.56, 25.48, 54.84)        # lon0, lat0, lon1, lat1 (tools_vilnius_citystreets.CITY_BOX)
WALK_HIGHWAYS = ("footway", "path", "cycleway", "pedestrian", "steps", "bridleway")
COLUMNS = ("highway", "bicycle", "foot", "footway", "surface", "width", "cycleway", "cycleway:left", "cycleway:right")
QC_KEYS = ("bicycle", "foot", "footway", "surface", "width", "bridge", "tunnel", "layer", "covered")


def _default_out():
    here = os.path.dirname(os.path.abspath(__file__))             # BeamNG.Earth/scripts
    repo = os.path.dirname(here)
    root = os.environ.get("BNE_VILNIUS_ROOT") or os.path.dirname(repo)
    return os.path.join(root, "data", "lithuania", "city")


def _etag(url):
    try:
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "BeamNG.Earth-Vilnius/1.0"})
        with urllib.request.urlopen(req, timeout=30) as r:
            return (r.headers.get("ETag") or "").strip('"')
    except Exception:
        return ""


def _linestring(wkb):
    """[(lon, lat)] of a WKB LineString (or the first line of a MultiLineString), else []."""
    b = bytes(wkb or b"")
    if len(b) < 9:
        return []
    end = "<" if b[0] == 1 else ">"
    kind = struct.unpack(end + "I", b[1:5])[0] & 0xFF
    off = 5
    if kind == 5:                       # MultiLineString: its first line
        if struct.unpack(end + "I", b[off:off + 4])[0] < 1:
            return []
        off += 4
        end = "<" if b[off] == 1 else ">"
        kind = struct.unpack(end + "I", b[off + 1:off + 5])[0] & 0xFF
        off += 5
    if kind != 2:
        return []
    n = struct.unpack(end + "I", b[off:off + 4])[0]
    off += 4
    xy = struct.unpack(end + "%dd" % (2 * n), b[off:off + 16 * n])
    return list(zip(xy[0::2], xy[1::2]))


def query(url=URL, box=CITY_BOX):
    import duckdb
    con = duckdb.connect()
    con.execute("INSTALL httpfs; LOAD httpfs; SET http_timeout=120000")
    lo0, la0, lo1, la1 = box
    walk = ", ".join(repr(h) for h in WALK_HIGHWAYS)
    cols = ", ".join(f'"{c}"' for c in ("id",) + COLUMNS + ("bridge", "tunnel", "layer", "covered"))
    sql = (f"SELECT {cols}, CAST(geometry AS BLOB) FROM read_parquet('{url}') "
           f"WHERE bbox.xmax >= {lo0} AND bbox.xmin <= {lo1} AND bbox.ymax >= {la0} AND bbox.ymin <= {la1} "
           f"AND type = 'way' AND (highway IN ({walk}) OR cycleway IS NOT NULL OR \"cycleway:left\" IS NOT NULL "
           f"OR \"cycleway:right\" IS NOT NULL)")
    return con.execute(sql).fetchall()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=_default_out())
    ap.add_argument("--source", default=URL)
    a = ap.parse_args()
    t0 = time.time()
    rows = query(a.source)
    ways, qc = {}, []
    names = ("id",) + COLUMNS + ("bridge", "tunnel", "layer", "covered")
    for row in rows:
        d = dict(zip(names, row[:-1]))
        ways[str(int(d["id"]))] = [d[c] for c in COLUMNS]
        if d["highway"] in WALK_HIGHWAYS:
            pts = _linestring(row[-1])
            if len(pts) >= 2:
                w = {"id": int(d["id"]), "cls": d["highway"]}
                w.update({k: d[k] for k in QC_KEYS if d[k] is not None})
                w["pts"] = [[round(la, 7), round(lo, 7)] for lo, la in pts]
                qc.append(w)
    os.makedirs(a.out, exist_ok=True)
    doc = {"source": "OpenStreetMap via Layercake highways.parquet (ODbL)", "url": a.source, "etag": _etag(a.source),
           "made": time.strftime("%Y-%m-%d"), "bbox": list(CITY_BOX), "columns": list(COLUMNS),
           "ways": dict(sorted(ways.items(), key=lambda kv: int(kv[0])))}
    p1 = os.path.join(a.out, "vilnius_osm_walks.json")
    p2 = os.path.join(a.out, "vilnius_qc_walks.json")
    for p, body in ((p1, doc), (p2, {"source": doc["source"], "made": doc["made"], "ways": qc})):
        tmp = p + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(body, fh, ensure_ascii=False, separators=(",", ":"))
        os.replace(tmp, p)
    km = {}
    for w in qc:
        bike = w["cls"] == "cycleway" or w.get("bicycle") == "designated"
        k = "cycle (cycleway or bicycle=designated)" if bike else w["cls"]
        la0 = w["pts"][0][0]
        kx = 111320.0 * math.cos(math.radians(la0))
        km[k] = km.get(k, 0.0) + sum(math.hypot((b[1] - a_[1]) * kx, (b[0] - a_[0]) * 110574.0)
                                     for a_, b in zip(w["pts"], w["pts"][1:])) / 1000.0
    print(f"{len(ways)} ways ({len(qc)} walk lines) in {time.time() - t0:.1f} s -> {p1}, {p2}")
    for k, v in sorted(km.items(), key=lambda kv: -kv[1]):
        print(f"  {k:42s} {v:8.1f} km")
    return 0


if __name__ == "__main__":
    sys.exit(main())
