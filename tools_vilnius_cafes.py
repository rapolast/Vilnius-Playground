#!/usr/bin/env python3
"""Pull the Vilnius hospitality venues the outdoor cafe terraces (server/vilniuscafes.py) key on, from the Geofabrik
Lithuania extract already on disk (no Overpass calls). Writes data/lithuania/city/vilnius_cafes.json:

  venues:  amenity=cafe / restaurant / pub / bar / biergarten / ice_cream (nodes, and building / area ways at their
           centre = the nodes' mean) with their outdoor_seating tag, plus leisure=outdoor_seating nodes / areas
           (a mapped terrace: "k": "seating"). Only inside the city box.

    python tools_vilnius_cafes.py                    (data\\lithuania\\raw\\osm\\lithuania-latest.osm.pbf)
    python tools_vilnius_cafes.py --pbf file.osm.pbf --out cafes.json

Needs pyosmium (in the venv). Data (c) OpenStreetMap contributors, ODbL.
"""
import argparse
import json
import os
import time

import osmium

HERE = os.path.dirname(os.path.abspath(__file__))
CITY = (54.57, 25.02, 54.83, 25.48)          # south, west, north, east (the same box as the other Vilnius tools)
AMENITY = {"cafe", "restaurant", "pub", "bar", "biergarten", "ice_cream"}
KEEP = ("amenity", "leisure", "outdoor_seating", "name", "cuisine", "level")


def inside(lat, lon):
    return CITY[0] <= lat <= CITY[2] and CITY[1] <= lon <= CITY[3]


def kind_of(tags):
    if tags.get("amenity") in AMENITY:
        return tags.get("amenity")
    if tags.get("leisure") == "outdoor_seating":
        return "seating"
    return None


def small(tags):
    return {k: tags[k] for k in KEEP if k in tags}


class H(osmium.SimpleHandler):
    def __init__(self):
        super().__init__()
        self.venues = []

    def node(self, n):
        if not n.tags or not n.location.valid():
            return
        k = kind_of(n.tags)
        if not k:
            return
        la, lo = n.location.lat, n.location.lon
        if inside(la, lo):
            self.venues.append({"k": k, "id": f"n{n.id}", "la": round(la, 7), "lo": round(lo, 7), "t": small(n.tags)})

    def way(self, w):
        if not w.tags:
            return
        k = kind_of(w.tags)
        if not k:
            return
        try:
            ll = [(n.lat, n.lon) for n in w.nodes if n.location.valid()]
        except osmium.InvalidLocationError:
            return
        if len(ll) < 2:
            return
        if ll[0] == ll[-1]:
            ll = ll[:-1]
        la = sum(p[0] for p in ll) / len(ll)
        lo = sum(p[1] for p in ll) / len(ll)
        if inside(la, lo):
            self.venues.append({"k": k, "id": f"w{w.id}", "la": round(la, 7), "lo": round(lo, 7), "t": small(w.tags),
                                "area": True})


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pbf", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--if-missing", action="store_true", help="do nothing when the output file is already there")
    a = ap.parse_args(argv)
    root = os.path.dirname(HERE) if os.path.basename(HERE) == "BeamNG.Earth" else HERE
    pbf = a.pbf or os.path.join(root, "data", "lithuania", "raw", "osm", "lithuania-latest.osm.pbf")
    out = a.out or os.path.join(root, "data", "lithuania", "city", "vilnius_cafes.json")
    if a.if_missing and os.path.isfile(out):
        return 0
    if not os.path.isfile(pbf):
        print(f"  no OSM extract at {pbf}: no cafe terraces")
        return 1
    t0 = time.time()
    h = H()
    h.apply_file(pbf, locations=True)
    h.venues.sort(key=lambda v: v["id"])
    doc = {"source": "OpenStreetMap contributors (ODbL), Geofabrik Lithuania extract " + time.strftime(
        "%Y-%m-%d", time.gmtime(os.path.getmtime(pbf))), "bbox": CITY, "venues": h.venues}
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, separators=(",", ":"), ensure_ascii=False)
    kinds, tagged = {}, 0
    for v in h.venues:
        kinds[v["k"]] = kinds.get(v["k"], 0) + 1
        tagged += v["t"].get("outdoor_seating") in ("yes", "terrace", "sidewalk", "garden")
    print(f"{out}: {len(h.venues)} venues {kinds}, {tagged} tagged outdoor_seating, {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
