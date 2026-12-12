#!/usr/bin/env python3
"""The Vilnius trolleybus network for the overhead wires (round 32, 2026-12-09): the streets the trolleybus routes
drive, from the city's public transport timetable (GTFS, www.stops.lt/vilnius/vilnius/gtfs.zip, published by
JUDU / "Susisiekimo paslaugos": route_type 800 = trolleybus), written as points every SPACING_M metres with their
heading to data\\lithuania\\city\\vilnius_trolley.json. server/vilniustrolley.py hangs the wires over the roads near
those points.

    venv\\Scripts\\python.exe tools_vilnius_trolley.py [--out <folder>] [--if-missing] [--gtfs <local gtfs.zip>]

run_vilnius.bat runs it with --if-missing at each start (a few seconds, once). Limits: the timetable says where the
trolleybuses drive, not where wire hangs: a battery trolleybus's short stretch off the wire still gets wires.
"""
import argparse
import csv
import io
import json
import math
import os
import sys
import time
import urllib.request
import zipfile

URL = "https://www.stops.lt/vilnius/vilnius/gtfs.zip"
NAME = "vilnius_trolley.json"
TROLLEY_TYPES = {"800", "11"}       # GTFS extended (800) and basic (11) trolleybus route types
SPACING_M = 10.0                    # m between the points along a route
MERGE_M = 6.0                       # m: a point this close to one already kept (same street, either direction) is dropped
R_EARTH = 6371008.8
HERE = os.path.dirname(os.path.abspath(__file__))


def _csv(z, name):
    with z.open(name) as fh:
        return list(csv.DictReader(io.TextIOWrapper(fh, encoding="utf-8-sig")))


def _xy(lat, lon, lat0):
    k = math.pi / 180.0 * R_EARTH
    return lon * k * math.cos(math.radians(lat0)), lat * k


def trolley_shapes(z):
    """{shape_id: [(lat, lon), ...]} of the trolleybus routes' trips."""
    routes = {r["route_id"] for r in _csv(z, "routes.txt") if r.get("route_type", "").strip() in TROLLEY_TYPES}
    shapes = {t["shape_id"] for t in _csv(z, "trips.txt") if t["route_id"] in routes and t.get("shape_id")}
    pts = {}
    for r in _csv(z, "shapes.txt"):
        if r["shape_id"] in shapes:
            pts.setdefault(r["shape_id"], []).append((int(r["shape_pt_sequence"]), float(r["shape_pt_lat"]),
                                                      float(r["shape_pt_lon"])))
    return {k: [(la, lo) for _, la, lo in sorted(v)] for k, v in pts.items()}, len(routes)


def resample(line, lat0):
    """Points every SPACING_M along line, each (lat, lon, heading deg, 0 = north, clockwise)."""
    out = []
    if len(line) < 2:
        return out
    xy = [_xy(la, lo, lat0) for la, lo in line]
    carry = 0.0
    for (la0, lo0), (la1, lo1), (x0, y0), (x1, y1) in zip(line[:-1], line[1:], xy[:-1], xy[1:]):
        d = math.hypot(x1 - x0, y1 - y0)
        if d < 1e-6:
            continue
        hd = math.degrees(math.atan2(x1 - x0, y1 - y0)) % 360.0
        s = carry
        while s < d:
            t = s / d
            out.append((la0 + (la1 - la0) * t, lo0 + (lo1 - lo0) * t, hd))
            s += SPACING_M
        carry = s - d
    return out


def build(z):
    shapes, n_routes = trolley_shapes(z)
    if not shapes:
        raise SystemExit("no trolleybus routes in the GTFS (route_type 800 / 11)")
    lat0 = sum(p[0][0] for p in shapes.values()) / len(shapes)
    kept, grid = [], {}
    cell = MERGE_M
    for sid in sorted(shapes):
        for la, lo, hd in resample(shapes[sid], lat0):
            x, y = _xy(la, lo, lat0)
            cx, cy = int(x // cell), int(y // cell)
            near = False
            for gx in (cx - 1, cx, cx + 1):
                for gy in (cy - 1, cy, cy + 1):
                    for px, py in grid.get((gx, gy), ()):
                        if (px - x) ** 2 + (py - y) ** 2 < MERGE_M ** 2:
                            near = True
                            break
                    if near:
                        break
                if near:
                    break
            if near:
                continue
            grid.setdefault((cx, cy), []).append((x, y))
            kept.append([round(la, 6), round(lo, 6), round(hd, 1)])
    return {"source": URL, "made": time.strftime("%Y-%m-%d"), "routes": n_routes, "shapes": len(shapes),
            "spacing_m": SPACING_M, "points": kept}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Vilnius trolleybus streets from the city's GTFS")
    ap.add_argument("--out", default=os.path.join(HERE, "..", "data", "lithuania", "city")
                    if os.path.basename(HERE) == "BeamNG.Earth" else os.path.join(HERE, "data", "lithuania", "city"))
    ap.add_argument("--gtfs", help="a local gtfs.zip instead of the download")
    ap.add_argument("--if-missing", action="store_true", help="do nothing when the file is there")
    ap.add_argument("--timeout", type=float, default=60.0)
    a = ap.parse_args(argv)
    out = os.path.join(os.path.abspath(a.out), NAME)
    if a.if_missing and os.path.isfile(out):
        return 0
    try:
        if a.gtfs:
            data = open(a.gtfs, "rb").read()
        else:
            req = urllib.request.Request(URL, headers={"User-Agent": "BeamNG.Earth-Vilnius/1.0"})
            with urllib.request.urlopen(req, timeout=a.timeout) as r:
                data = r.read()
        result = build(zipfile.ZipFile(io.BytesIO(data)))
    except Exception as e:          # (non-fatal at a start: no file, no wires)
        print(f"Trolleybus wires: GTFS not read ({type(e).__name__}: {e})")
        return 0 if a.if_missing else 1
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tmp = out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(result, fh, separators=(",", ":"))
    os.replace(tmp, out)
    print(f"Trolleybus wires: {result['routes']} routes, {result['shapes']} shapes, {len(result['points'])} points "
          f"-> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
