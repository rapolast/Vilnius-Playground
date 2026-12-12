#!/usr/bin/env python3
"""Download Vilnius city street data that the map lacks into data/lithuania/city/vilnius_city_roads.json.

Source: Vilnius municipality's public ArcGIS MapServer (gis.vplanas.lt, Interaktyvus_zemelapis2), Rapolas 2026-12-08:
  Miesto_tvarkymas_public layer 41 "Gatvių danga": street centre lines with their surface (DANGA). Only the
    non-asphalt ones are kept: 3 concrete, 4 pavers (trinkelės), 6 gravel / compacted, 7 stone setts (akmeninis
    grindinys), 8 field / forest track. Asphalt is what an untagged street gets anyway.
  Transportas_public layer 9 "Viešojo transporto A juostos (Esamos)": the existing bus (A / A+) lanes.
Reklaminiai_irenginiai_VMSA layer 1: the city's advertising register (boards, pylons, city info boards: type, height,
  faces, plate area) into vilnius_ads.json: the server (server/vilniusads.py) stands the mod's board models there.
And Geoportal.lt's GRPK road lines with their surveyed width (PLOTIS) into vilnius_grpk_widths.json: the server gives
a road that width where OpenStreetMap maps none and the line lies on that one carriageway.
The server (server/vilniuscity.py, BNE_VILNIUS_CITY_ROADS) gives a road the city's surface where OpenStreetMap maps
none (or a stone surface the map calls asphalt), and a bus lane where the map has none: no paint on setts, solid
bus-lane lines. Small (a few MB), no API key. Run again whenever you like; road tiles rebuild once after a change.

Usage:  venv\\Scripts\\python.exe tools_vilnius_citystreets.py [--out data\\lithuania\\city]
"""
import argparse
import json
import math
import os
import sys
import time
import urllib.parse
import urllib.request

BASE = "https://gis.vplanas.lt/arcgis/rest/services/Interaktyvus_zemelapis2"
SURFACE_LAYER = BASE + "/Miesto_tvarkymas_public/MapServer/41"
BUS_LAYER = BASE + "/Transportas_public/MapServer/9"
KEEP_DANGA = (3, 4, 6, 7, 8)
# Geoportal.lt GRPK (georeferencinio pagrindo kadastras, CC BY 4.0, monthly): road centre lines with a surveyed width
# PLOTIS (whole m). Read tile by tile over the city (a whole-city query takes minutes on its server).
ADS_LAYER = BASE + "/Reklaminiai_irenginiai_VMSA/MapServer/1"
ADS_FIELDS = ["OBJECTID", "ID", "ADRESAS", "X", "Y", "GRUPE", "TIPAS", "PASTABA", "PLOKST_PL", "PLOKST_SK", "FORMATAS",
              "APSVIETIM", "KINT_VAIZD", "IR_AUKSTIS", "PIL_PLOTIS"]
GRPK_ROADS = "https://www.geoportal.lt/mapproxy/rest/services/gisc_grpk/MapServer/11"
CITY_BOX = (25.02, 54.56, 25.48, 54.84)
TILE_DEG = (0.04, 0.025)
PAGE = 1000
_HEADERS = {"User-Agent": "BeamNG.Earth-Vilnius/1.0"}

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "scripts"))
try:
    import vilnius_paths as vp  # noqa: E402
    ROOT = vp.ROOT
except Exception:                   # (run from somewhere odd: beside the repo)
    ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_OUT = os.path.join(ROOT, "data", "lithuania", "city")


TIMEOUT_S, RETRIES = 60, 4


def http_json(url, data, retries=None):
    retries = RETRIES if retries is None else retries
    body = urllib.parse.urlencode(data).encode("ascii")
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, data=body, headers=_HEADERS)
            with urllib.request.urlopen(req, timeout=TIMEOUT_S) as r:
                out = json.loads(r.read().decode("utf-8"))
            if isinstance(out, dict) and out.get("error"):
                raise RuntimeError(out["error"])
            return out
        except Exception as ex:
            if attempt >= retries:
                raise
            wait = (2, 5, 10, 20)[min(attempt, 3)]
            print(f"    request failed ({type(ex).__name__}: {str(ex)[:80]}), retry in {wait}s...", flush=True)
            time.sleep(wait)


def fetch(layer, where, fields):
    """All features of layer matching where: [(attributes, [[lon, lat], ...] per path)] in WGS84."""
    ids = http_json(layer + "/query", {"where": where, "returnIdsOnly": "true", "f": "json"}).get("objectIds") or []
    ids = sorted(ids)
    out = []
    for k in range(0, len(ids), PAGE):
        got = http_json(layer + "/query", {
            "objectIds": ",".join(str(i) for i in ids[k:k + PAGE]), "outFields": ",".join(fields),
            "returnGeometry": "true", "outSR": "4326", "geometryPrecision": "7", "f": "json"})
        for f in got.get("features") or []:
            paths = (f.get("geometry") or {}).get("paths") or []
            paths = [[[round(float(x), 7), round(float(y), 7)] for x, y, *_ in p] for p in paths if len(p) >= 2]
            if paths:
                out.append((f.get("attributes") or {}, paths))
        print(f"    {min(k + PAGE, len(ids)):,} / {len(ids):,}", flush=True)
    return out


def lks94_to_wgs84(northing, easting):
    """(lat, lon) degrees of an LKS-94 (EPSG:3346: GRS80 transverse Mercator, 24 E, k 0.9998, E 500 000) point."""
    a, f = 6378137.0, 1 / 298.257222101
    k0, lon0, fe = 0.9998, math.radians(24.0), 500000.0
    e2 = f * (2 - f)
    ep2 = e2 / (1 - e2)
    m = northing / k0
    mu = m / (a * (1 - e2 / 4 - 3 * e2 ** 2 / 64 - 5 * e2 ** 3 / 256))
    e1 = (1 - math.sqrt(1 - e2)) / (1 + math.sqrt(1 - e2))
    p1 = (mu + (3 * e1 / 2 - 27 * e1 ** 3 / 32) * math.sin(2 * mu) + (21 * e1 ** 2 / 16 - 55 * e1 ** 4 / 32) * math.sin(4 * mu)
          + (151 * e1 ** 3 / 96) * math.sin(6 * mu) + (1097 * e1 ** 4 / 512) * math.sin(8 * mu))
    c1 = ep2 * math.cos(p1) ** 2
    t1 = math.tan(p1) ** 2
    n1 = a / math.sqrt(1 - e2 * math.sin(p1) ** 2)
    r1 = a * (1 - e2) / (1 - e2 * math.sin(p1) ** 2) ** 1.5
    d = (easting - fe) / (n1 * k0)
    lat = p1 - (n1 * math.tan(p1) / r1) * (d ** 2 / 2 - (5 + 3 * t1 + 10 * c1 - 4 * c1 ** 2 - 9 * ep2) * d ** 4 / 24
                                           + (61 + 90 * t1 + 298 * c1 + 45 * t1 ** 2 - 252 * ep2 - 3 * c1 ** 2) * d ** 6 / 720)
    lon = lon0 + (d - (1 + 2 * t1 + c1) * d ** 3 / 6
                  + (5 - 2 * c1 + 28 * t1 - 3 * c1 ** 2 + 8 * ep2 + 24 * t1 ** 2) * d ** 5 / 120) / math.cos(p1)
    return math.degrees(lat), math.degrees(lon)


def fetch_ads():
    """The advertising register's devices: [{id, lat, lon, type, h, faces, area, ...}] (its points carry no geometry
    in the service: the X (northing) / Y (easting) attributes are LKS-94)."""
    out, off = [], 0
    while True:
        got = http_json(ADS_LAYER + "/query", {"where": "1=1", "outFields": ",".join(ADS_FIELDS), "returnGeometry": "false",
                                               "resultOffset": str(off), "resultRecordCount": str(PAGE), "f": "json"})
        feats = got.get("features") or []
        for f in feats:
            at = f.get("attributes") or {}
            try:
                lat, lon = lks94_to_wgs84(float(at["X"]), float(at["Y"]))
            except (KeyError, TypeError, ValueError):
                continue
            out.append({"id": at.get("ID") or at.get("OBJECTID"), "addr": at.get("ADRESAS"),
                        "lat": round(lat, 7), "lon": round(lon, 7), "group": at.get("GRUPE"), "type": at.get("TIPAS"),
                        "sub": at.get("PASTABA"), "h": at.get("IR_AUKSTIS"), "w": at.get("PIL_PLOTIS"),
                        "faces": at.get("PLOKST_SK"), "area": at.get("PLOKST_PL"), "format": at.get("FORMATAS"),
                        "light": at.get("APSVIETIM"), "digital": at.get("KINT_VAIZD")})
        print(f"    {len(out):,} devices", flush=True)
        if len(feats) < PAGE and not got.get("exceededTransferLimit"):
            break
        off += len(feats)
        if not feats:
            break
    return out


def fetch_grpk_widths():
    """GRPK road lines with a width over CITY_BOX: [{"w": m, "paths": [...]}], each line once."""
    seen, out = set(), []
    x0, y0, x1, y1 = CITY_BOX
    nx, ny = int(round((x1 - x0) / TILE_DEG[0])), int(round((y1 - y0) / TILE_DEG[1]))
    for j in range(ny):
        for i in range(nx):
            env = json.dumps({"xmin": x0 + i * TILE_DEG[0], "ymin": y0 + j * TILE_DEG[1],
                              "xmax": x0 + (i + 1) * TILE_DEG[0], "ymax": y0 + (j + 1) * TILE_DEG[1],
                              "spatialReference": {"wkid": 4326}})
            ids = http_json(GRPK_ROADS + "/query", {
                "where": "PLOTIS IS NOT NULL", "geometry": env, "geometryType": "esriGeometryEnvelope",
                "inSR": "4326", "spatialRel": "esriSpatialRelIntersects", "returnIdsOnly": "true",
                "f": "json"}).get("objectIds") or []
            ids = sorted(set(ids) - seen)
            seen.update(ids)
            for k in range(0, len(ids), PAGE):
                got = http_json(GRPK_ROADS + "/query", {
                    "objectIds": ",".join(str(v) for v in ids[k:k + PAGE]), "outFields": "OBJECTID,PLOTIS",
                    "returnGeometry": "true", "outSR": "4326", "geometryPrecision": "7", "f": "json"})
                for f in got.get("features") or []:
                    w = (f.get("attributes") or {}).get("PLOTIS")
                    paths = (f.get("geometry") or {}).get("paths") or []
                    paths = [[[round(float(x), 7), round(float(y), 7)] for x, y, *_ in p] for p in paths if len(p) >= 2]
                    if w and paths:
                        out.append({"w": float(w), "paths": paths})
            print(f"    tile {j * nx + i + 1} / {nx * ny}: {len(out):,} roads with a width", flush=True)
    return out


def _write(path, doc):
    tmp = path + ".part"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, ensure_ascii=False, separators=(",", ":"))
    os.replace(tmp, path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--timeout", type=float, default=60.0, help="s a request may take")
    ap.add_argument("--retries", type=int, default=4)
    ap.add_argument("--if-missing", action="store_true",
                    help="do nothing when the file is already there (run_vilnius.bat's automatic first fetch)")
    a = ap.parse_args(argv)
    global TIMEOUT_S, RETRIES
    TIMEOUT_S, RETRIES = a.timeout, max(0, a.retries)
    path = os.path.join(a.out, "vilnius_city_roads.json")
    wpath = os.path.join(a.out, "vilnius_grpk_widths.json")
    city = not (a.if_missing and os.path.isfile(path))
    widths = not (a.if_missing and os.path.isfile(wpath))
    apath = os.path.join(a.out, "vilnius_ads.json")
    failed = 0
    os.makedirs(a.out, exist_ok=True)
    if not (a.if_missing and os.path.isfile(apath)):
        print("  advertising register (Reklaminiai irenginiai)...", flush=True)
        try:
            ads = fetch_ads()
            if not ads:
                raise RuntimeError("no devices returned")
            _write(apath, {"source": "gis.vplanas.lt Reklaminiai_irenginiai_VMSA (Vilnius municipality)",
                           "made": time.strftime("%Y-%m-%d"), "ads": ads})
            print(f"  wrote {apath}: {len(ads):,} advertising devices")
        except Exception as ex:
            failed = 1
            print(f"  could not download the advertising register: {type(ex).__name__}: {str(ex)[:120]}")
    if widths:                          # (its own file: one part failing leaves the other)
        print("  surveyed road widths (Geoportal GRPK)...", flush=True)
        try:
            rows = fetch_grpk_widths()
            _write(wpath, {"source": "geoportal.lt GRPK (CC BY 4.0)", "made": time.strftime("%Y-%m-%d"),
                           "width": rows})
            print(f"  wrote {wpath}: {len(rows):,} roads with a surveyed width")
        except Exception as ex:
            failed = 1
            print(f"  could not download the GRPK widths: {type(ex).__name__}: {str(ex)[:120]}")
    if not city:
        return failed
    os.makedirs(a.out, exist_ok=True)
    print("  street surfaces (Gatviu danga)...", flush=True)
    where = "DANGA IN (%s) AND GKODAS='gc2'" % ",".join(str(d) for d in KEEP_DANGA)    # (gc2: street axes)
    surf = [{"danga": int(at.get("DANGA") or 0), "cat": at.get("KATEGOR"), "name": at.get("PAV"), "paths": p}
            for at, p in fetch(SURFACE_LAYER, where, ["OBJECTID", "DANGA", "KATEGOR", "PAV"])]
    print("  bus lanes (A juostos)...", flush=True)
    bus = [{"street": at.get("Gatve"), "where": at.get("A_juostos_vieta"), "type": at.get("Tipas"),
            "stage": at.get("Etapas"), "paths": p}
           for at, p in fetch(BUS_LAYER, "1=1", ["OBJECTID", "Gatve", "A_juostos_vieta", "Tipas", "Etapas"])]
    doc = {"source": "gis.vplanas.lt Interaktyvus_zemelapis2 (Vilnius municipality)",
           "made": time.strftime("%Y-%m-%d"), "surface": surf, "bus": bus}
    _write(path, doc)
    by = {}
    for s in surf:
        by[s["danga"]] = by.get(s["danga"], 0) + 1
    print(f"  wrote {path}: {len(surf):,} non-asphalt street pieces {dict(sorted(by.items()))}, {len(bus)} bus lanes")
    return failed


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as ex:             # (offline, the city's server down: nothing written, the server runs without)
        print(f"  could not download the city street data: {type(ex).__name__}: {str(ex)[:120]}")
        sys.exit(1)
