"""Can this PC reach the places the Vilnius data is downloaded from? (vilnius.bat --check)

Asks each source for its first byte only (or its service description), at most 15 s each, all at once, and prints
OK / FAILED per source with what it is for. Downloads nothing and changes nothing.

    python vilnius_sources.py [--root <install folder>] [--timeout 15]
"""
import argparse
import concurrent.futures
import csv
import os
import ssl
import sys
import time
import urllib.error
import urllib.request

UA = "VilniusLauncher-check/1"

# (name, what it is for, url, required for a first install)
SOURCES = [
    ("Pastatai 3D buildings", "the 3D shapes of all 38,783 Vilnius buildings",
     "https://opencity.idvilnius.lt/server/rest/services/Hosted/Pastatai_3D/SceneServer/layers/0?f=json", True),
    ("Vilnius photomesh 2022", "the aerial photos wrapped onto the buildings",
     "https://opencity.idvilnius.lt/server/rest/services/3D/Vilnius_mesh_2022/SceneServer/layers/0?f=json", True),
    ("Vilnius city GIS", "street surfaces, bus lanes, billboards",
     "https://gis.vplanas.lt/arcgis/rest/services/Interaktyvus_zemelapis2?f=json", True),
    ("Vilnius tree inventory", "where the city's trees stand (optional download)",
     "https://gis.vplanas.lt/arcgis/rest/services/Interaktyvus_zemelapis/Zalias_Vilnius/MapServer?f=json", False),
    ("Geoportal road widths (GRPK)", "surveyed road widths",
     "https://www.geoportal.lt/mapproxy/rest/services/gisc_grpk/MapServer/11?f=json", True),
    ("Geoportal LiDAR sheets", "1 m ground height (first sheet of your list)",
     "https://www.geoportal.lt/download/lidar_data/2025/74_32.zip", True),
    ("Lithuania buildings (ArcGIS Online)", "older building outlines tool (tools_lt_buildings.py)",
     "https://services-eu1.arcgis.com/rHAjZpbf6qHK8UCL/arcgis/rest/services/?f=json", False),
    ("Regitra vehicle register", "Vilnius car mix for traffic (optional download)",
     "https://www.regitra.lt/atvduom/Atviri_TP_parko_duomenys.zip", False),
    ("Mapterhorn terrain tiles", "BeamNG.Earth's ground height outside the LiDAR area",
     "https://tiles.mapterhorn.com/0/0/0.webp", True),
    ("AWS terrain tiles", "BeamNG.Earth's fallback ground height",
     "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/0/0/0.png", True),
    ("Python packages (PyPI)", "installing the Python packages on a new PC",
     "https://pypi.org/simple/numpy/", True),
    ("texconv (GitHub)", "the texture converter tools\\texconv.exe",
     "https://github.com/microsoft/DirectXTex/releases/latest", True),
    ("Blender downloads", "Blender, only for the bake (optional)",
     "https://download.blender.org/release/", False),
]


def lidar_url(root):
    """The first sheet URL of the LiDAR list on this PC (data\\lithuania\\raw\\LiDAR_lapai_URL.csv), else None."""
    p = os.path.join(root, "data", "lithuania", "raw", "LiDAR_lapai_URL.csv") if root else ""
    try:
        with open(p, encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                u = (r.get("LIDAR_LAZ") or "").strip()
                if u.startswith("http"):
                    return u
    except OSError:
        pass
    return None


def probe(url, timeout):
    """(ok, note, seconds): ask for the first byte (Range); any HTTP answer below 400 is a reachable source."""
    t0 = time.time()
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Range": "bytes=0-0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=ssl.create_default_context()) as r:
            r.read(1)
            return True, f"HTTP {r.status}", time.time() - t0
    except urllib.error.HTTPError as e:
        return False, f"HTTP {e.code} {e.reason}", time.time() - t0
    except urllib.error.URLError as e:
        return False, f"{getattr(e, 'reason', e)}", time.time() - t0
    except Exception as e:      # timeouts, resets
        return False, f"{type(e).__name__}: {e}", time.time() - t0


def check(root=None, timeout=15, out=print):
    rows = list(SOURCES)
    lu = lidar_url(root)
    if lu:
        rows = [(n, w, lu if n == "Geoportal LiDAR sheets" else u, req) for n, w, u, req in rows]
    out(f"Checking {len(rows)} download sources (up to {timeout} s each, nothing is downloaded)...\n")
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        res = list(ex.map(lambda r: probe(r[2], timeout), rows))
    bad_req = 0
    for (name, what, url, req), (ok, note, sec) in zip(rows, res):
        mark = "OK    " if ok else ("FAILED" if req else "failed")
        out(f"  [{mark}] {name:36s} {sec:5.1f} s  {note}")
        out(f"           {what}")
        if not ok:
            out(f"           {url}")
            bad_req += req
    n_ok = sum(1 for r in res if r[0])
    out(f"\n{n_ok} of {len(rows)} reachable.", )
    if bad_req:
        out(f"{bad_req} source(s) needed for a first install did not answer: try again later, or check the "
            "internet connection / firewall. Lower-case 'failed' ones are optional.")
    else:
        out("Everything needed for a first install is reachable.")
    return 0 if not bad_req else 2


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default=os.environ.get("VL_ROOT", ""))
    ap.add_argument("--timeout", type=float, default=15)
    a = ap.parse_args()
    sys.exit(check(a.root, a.timeout))
