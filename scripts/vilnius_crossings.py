"""Writes data/lithuania/city/vilnius_crossings.json, the painted pedestrian crossings of the whole Vilnius map
(server/vilniuscrossings.py paints them). Sources: the OpenStreetMap extract (vilnius_street_points.json), the cached
Overture infrastructure cells round it, and missing_crossings/missing_crossings.json (crossings the map lacks, each seen
in a street photo). Run it again after the map data is updated:  python scripts\\vilnius_crossings.py"""
import glob
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CITY = os.path.join(ROOT, "data", "lithuania", "city")
PAINTED = ("uncontrolled", "marked", "zebra", "traffic_signals")
MARKS = ("zebra", "yes", "dots", "dashes")
Z = 14


def cell_of(la, lo):
    n = 2 ** Z
    return int((lo + 180) / 360 * n), int((1 - np.arcsinh(np.tan(np.radians(la))) / np.pi) / 2 * n)


def kind_of(tags):
    """"zebra", "signals" (KET 1.13.3, two broken lines) or None (no paint there) of a crossing's OpenStreetMap tags."""
    c, m = tags.get("crossing"), str(tags.get("crossing:markings", "")).split(";")[0].split(":")[0]
    if not (m in MARKS or (c in PAINTED and m != "no")):
        return None
    return "signals" if c == "traffic_signals" and m != "zebra" else "zebra"


def main():
    with open(os.path.join(CITY, "vilnius_street_points.json"), encoding="utf-8") as f:
        src = json.load(f)
    nodes = {q["id"]: [q["la"], q["lo"], dict(q.get("t") or {})] for q in src["points"] if q["k"] == "crossing"}
    las, los = [q["la"] for q in src["points"]], [q["lo"] for q in src["points"]]
    (x0, y1), (x1, y0) = cell_of(min(las), min(los)), cell_of(max(las), max(los))
    # (the extract's outermost cells are cut by its box: covered only where the infrastructure cells have them too)
    cells = {(x, y) for x in range(x0 + 1, x1) for y in range(y0 + 1, y1)}
    releases = sorted(glob.glob(os.path.join(ROOT, "cache", "mapdata", "v2", "overture", "*", "infrastructure")))
    for p in glob.glob(os.path.join(releases[-1], str(Z), "*", "*.npz")) if releases else ():
        x, y = int(os.path.basename(os.path.dirname(p))), int(os.path.basename(p).split(".")[0])
        cells.add((x, y))
        with np.load(p, allow_pickle=False) as z:
            if "attr.class" not in z.files:
                continue
            cls, rec, tags = z["attr.class"], z["attr.src_record"], z["attr.tags"]
            for i in np.flatnonzero(cls == "crossing"):
                nid = str(rec[i]).split("@")[0]
                try:
                    tag = json.loads(str(tags[i]) or "{}")
                except ValueError:
                    tag = {}
                if nid in nodes:
                    nodes[nid][2].update(tag)
                else:
                    lo, la = z["lonlat"][z["coord_off"][z["ring_off"][z["part_off"][i]]]]
                    nodes[nid] = [float(la), float(lo), tag]
    out = []
    for nid, (la, lo, tag) in sorted(nodes.items()):
        kind = kind_of(tag)
        if kind:
            out.append([nid, round(la, 7), round(lo, 7), kind])
    mapped = len(out)
    with open(os.path.join(ROOT, "missing_crossings", "missing_crossings.json"), encoding="utf-8") as f:
        photo = json.load(f)["photo_confirmed_not_in_map"]
    out += [[q["id"], q["la"], q["lo"], q["kind"]] for q in photo]
    path = os.path.join(CITY, "vilnius_crossings.json")
    with open(path + ".tmp", "w", encoding="utf-8", newline="\n") as f:
        json.dump({"source": "OpenStreetMap contributors (ODbL); Mapillary photos (CC BY-SA 4.0)", "zoom": Z,
                   "cells": sorted(cells), "crossings": out}, f, separators=(",", ":"))
    os.replace(path + ".tmp", path)
    print(f"{mapped} mapped + {len(photo)} from photos = {len(out)} crossings "
          f"({sum(q[3] == 'signals' for q in out)} at signals), {len(cells)} map cells")


if __name__ == "__main__":
    main()
