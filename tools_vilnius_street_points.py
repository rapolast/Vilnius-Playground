#!/usr/bin/env python3
"""Pull the OSM points the Vilnius street furniture kit (server/vilniusprops.py, tools/build_lt_props.py) keys on, from
the Geofabrik Lithuania extract already on disk. Writes data/lithuania/city/vilnius_street_points.json:

  points:   amenity=bench / waste_basket / recycling / waste_disposal / parcel_locker, highway=bus_stop / crossing /
            traffic_signals, barrier=bollard, public_transport=platform (bus), and the centres of shop=supermarket /
            convenience / mall (nodes and building / landuse ways, a way's centre = its nodes' mean)
  cycleways: highway=cycleway ways as lat/lon lines (the bike-lane delineators)

    python tools_vilnius_street_points.py                    (data\\lithuania\\raw\\osm\\lithuania-latest.osm.pbf)
    python tools_vilnius_street_points.py --pbf file.osm.pbf --out points.json

Needs pyosmium (already in the venv: the landmark tool uses it). Data (c) OpenStreetMap contributors, ODbL.
"""
import argparse
import json
import os
import sys
import time

import osmium

HERE = os.path.dirname(os.path.abspath(__file__))
CITY = (54.57, 25.02, 54.83, 25.48)          # south, west, north, east (the same box as the other Vilnius tools)
KEEP = ("shelter", "bench", "bin", "covered", "name", "operator", "brand", "container", "recycling_type", "location",
        "capacity", "crossing", "traffic_signals", "public_transport", "bus", "shop", "amenity", "highway", "barrier",
        "lit", "tactile_paving", "segregated", "oneway", "lanes", "width", "sidewalk", "cycleway", "surface",
        "recycling:glass_bottles", "recycling:paper", "recycling:plastic", "recycling:glass", "recycling:clothes",
        "vending", "parcel_locker:brand")
NODE_AMENITY = {"bench", "waste_basket", "recycling", "waste_disposal", "parcel_locker"}
SHOPS = {"supermarket", "convenience", "mall"}


def inside(lat, lon):
    return CITY[0] <= lat <= CITY[2] and CITY[1] <= lon <= CITY[3]


def small(tags):
    return {k: tags[k] for k in KEEP if k in tags}


def kind_of(tags):
    """The point kind of a tagged node / area, or None."""
    am, hw = tags.get("amenity"), tags.get("highway")
    if am in NODE_AMENITY:
        return am
    if hw in ("bus_stop", "crossing", "traffic_signals"):
        return hw
    if tags.get("barrier") == "bollard":
        return "bollard"
    if tags.get("public_transport") == "platform" and tags.get("bus") == "yes":
        return "bus_stop"
    if tags.get("shop") in SHOPS:
        return "shop"
    return None


class H(osmium.SimpleHandler):
    def __init__(self):
        super().__init__()
        self.points, self.cycle = [], []

    def node(self, n):
        if not n.tags or not n.location.valid():
            return
        la, lo = n.location.lat, n.location.lon
        if not inside(la, lo):
            return
        k = kind_of(n.tags)
        if k:
            self.points.append({"k": k, "id": f"n{n.id}", "la": round(la, 7), "lo": round(lo, 7), "t": small(n.tags)})

    def way(self, w):
        if not w.tags:
            return
        t = w.tags
        hw = t.get("highway")
        shopish = t.get("shop") in SHOPS or t.get("amenity") in ("recycling", "waste_disposal", "parcel_locker")
        if not (shopish or hw == "cycleway"):
            return
        try:
            ll = [(n.lat, n.lon) for n in w.nodes if n.location.valid()]
        except osmium.InvalidLocationError:
            return
        if len(ll) < 2 or not any(inside(a, b) for a, b in ll[::max(1, len(ll) // 4)]):
            return
        if shopish:
            la = sum(p[0] for p in ll) / len(ll)
            lo = sum(p[1] for p in ll) / len(ll)
            k = kind_of(t)
            if k and inside(la, lo):
                self.points.append({"k": k, "id": f"w{w.id}", "la": round(la, 7), "lo": round(lo, 7), "t": small(t),
                                    "area": True})
        elif hw == "cycleway":
            self.cycle.append({"id": f"w{w.id}", "ll": [[round(a, 7), round(b, 7)] for a, b in ll], "t": small(t)})


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pbf", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--if-missing", action="store_true", help="do nothing when the output file is already there")
    a = ap.parse_args(argv)
    root = os.path.dirname(HERE) if os.path.basename(HERE) == "BeamNG.Earth" else HERE
    pbf = a.pbf or os.path.join(root, "data", "lithuania", "raw", "osm", "lithuania-latest.osm.pbf")
    out = a.out or os.path.join(root, "data", "lithuania", "city", "vilnius_street_points.json")
    if a.if_missing and os.path.isfile(out):
        return 0
    if not os.path.isfile(pbf):
        print(f"  no OSM extract at {pbf}: the street furniture kit keeps to the stock benches and bins "
              f"(download the Geofabrik Lithuania .osm.pbf, or run tools_vilnius_osm_landmarks.py once)")
        return 1
    t0 = time.time()
    h = H()
    h.apply_file(pbf, locations=True)
    doc = {"source": "OpenStreetMap contributors (ODbL), Geofabrik Lithuania extract " + time.strftime(
        "%Y-%m-%d", time.gmtime(os.path.getmtime(pbf))), "bbox": CITY, "points": h.points, "cycleways": h.cycle}
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, separators=(",", ":"))
    kinds = {}
    for p in h.points:
        kinds[p["k"]] = kinds.get(p["k"], 0) + 1
    print(f"{out}: {len(h.points)} points {kinds}, {len(h.cycle)} cycleways, {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
