"""Build mapcoverage.js: the outline of the Vilnius custom-data coverage for the BeamNG.Earth map (EarthMap.vue).

The coverage is the union of the ACTIVE baked chunks in chunks_manifest.json. Chunks only exist where there are
buildings, so the raw union is full of one-chunk gaps; the outline is that union "closed" (gaps narrower than
~2 x CLOSE_M bridged), with holes under HOLE_KM2 filled and specks under ISLAND_KM2 dropped, corners rounded.

    python scripts/build_map_coverage.py            (run again after the active zones or baked chunks change)

Writes the .js beside EarthMap.vue in the repo mod and, when it exists, in the unpacked mod. Standard library only.
"""
import argparse
import json
import math
import os
import sys

ORIGIN_LAT = 54.687157      # vilnius_classifier.ORIGIN_LAT / vilniuslod2.lua
ORIGIN_LON = 25.279652
R_EARTH = 6378137.0
CELL = 250.0                # the finest chunk size (old_town); 500 m chunks are 2 x 2 cells
CLOSE_M = 750.0
HOLE_KM2 = 2.0
ISLAND_KM2 = 0.6

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
UNPACKED = r"K:\SteamLibrary\steamapps\common\beamNG.drive.mods\current\mods\unpacked\beamng_earth"
REL_MANIFEST = os.path.join("levels", "beamng_earth", "art", "shapes", "vilnius_lod2", "chunks_manifest.json")
REL_OUT = os.path.join("ui", "ui-vue", "mods", "beamngEarth", "mapcoverage.js")


def load_cells(manifest):
    with open(manifest, encoding="utf-8") as f:
        m = json.load(f)
    cells = set()
    for c in m["chunks"]:
        sz = float(c.get("size_m") or c.get("chunk_size_m") or 500.0)
        x, y = c["origin_m"]
        i0, j0 = int(math.floor(x / CELL + 1e-6)), int(math.floor(y / CELL + 1e-6))
        n = max(1, int(round(sz / CELL)))
        for i in range(n):
            for j in range(n):
                cells.add((i0 + i, j0 + j))
    return cells, m.get("active_zones", []), len(m["chunks"])


def disk(r):
    return [(dx, dy) for dx in range(-r, r + 1) for dy in range(-r, r + 1) if dx * dx + dy * dy <= r * r + r]


def close(cells, r):
    d = disk(r)
    grown = {(x + dx, y + dy) for (x, y) in cells for (dx, dy) in d}
    return {c for c in grown if all((c[0] + dx, c[1] + dy) in grown for (dx, dy) in d)}


def components(cells):
    left, out = set(cells), []
    while left:
        seed = left.pop()
        comp, stack = {seed}, [seed]
        while stack:
            x, y = stack.pop()
            for n in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                if n in left:
                    left.remove(n)
                    comp.add(n)
                    stack.append(n)
        out.append(comp)
    return out


def fill_small_holes(cells, max_cells):
    xs = [c[0] for c in cells]
    ys = [c[1] for c in cells]
    x0, x1, y0, y1 = min(xs) - 1, max(xs) + 1, min(ys) - 1, max(ys) + 1
    empty = {(x, y) for x in range(x0, x1 + 1) for y in range(y0, y1 + 1)} - cells
    out = set(cells)
    for comp in components(empty):
        if (x0, y0) in comp:
            continue                        # the outside
        if len(comp) <= max_cells:
            out |= comp
    return out


def trace(cells):
    """Boundary rings of a cell set, as closed lists of grid corners (cells kept on the left)."""
    nxt = {}
    for (x, y) in cells:
        if (x, y - 1) not in cells:
            nxt.setdefault((x, y), []).append((x + 1, y))
        if (x + 1, y) not in cells:
            nxt.setdefault((x + 1, y), []).append((x + 1, y + 1))
        if (x, y + 1) not in cells:
            nxt.setdefault((x + 1, y + 1), []).append((x, y + 1))
        if (x - 1, y) not in cells:
            nxt.setdefault((x, y + 1), []).append((x, y))
    rings = []
    while nxt:
        start = next(iter(nxt))
        ring, cur, prev = [start], start, None
        while True:
            outs = nxt[cur]
            if len(outs) == 1 or prev is None:
                n = outs.pop(0)
            else:                           # two rings touch at this corner: turn left, they stay apart
                dx, dy = cur[0] - prev[0], cur[1] - prev[1]
                left = (cur[0] - dy, cur[1] + dx)
                n = left if left in outs else outs[0]
                outs.remove(n)
            if not outs:
                del nxt[cur]
            prev, cur = cur, n
            if cur == start:
                break
            ring.append(cur)
        rings.append(ring)
    return rings


def drop_collinear(ring):
    out, n = [], len(ring)
    for i in range(n):
        a, b, c = ring[i - 1], ring[i], ring[(i + 1) % n]
        if abs((b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])) > 1e-9:
            out.append(b)
    return out


def chaikin(ring, times=2):
    for _ in range(times):
        out, n = [], len(ring)
        for i in range(n):
            a, b = ring[i], ring[(i + 1) % n]
            out.append((0.75 * a[0] + 0.25 * b[0], 0.75 * a[1] + 0.25 * b[1]))
            out.append((0.25 * a[0] + 0.75 * b[0], 0.25 * a[1] + 0.75 * b[1]))
        ring = out
    return drop_collinear(ring)


def to_lonlat(x_m, y_m):
    lat = ORIGIN_LAT + math.degrees(y_m / R_EARTH)
    lon = ORIGIN_LON + math.degrees(x_m / (R_EARTH * math.cos(math.radians(ORIGIN_LAT))))
    return lon, lat


def build(manifest):
    raw, zones, nchunks = load_cells(manifest)
    cells = close(raw, int(round(CLOSE_M / CELL))) | raw
    cells = fill_small_holes(cells, int(HOLE_KM2 * 1e6 / (CELL * CELL)))
    keep = set()
    for comp in components(cells):
        if len(comp) * CELL * CELL >= ISLAND_KM2 * 1e6:
            keep |= comp
    lines = []
    for ring in trace(keep):
        pts = chaikin(drop_collinear(ring))
        pts.append(pts[0])
        flat = []
        for (gx, gy) in pts:
            lon, lat = to_lonlat(gx * CELL, gy * CELL)
            flat += [round(lon, 5), round(lat, 5)]
        lines.append(flat)
    lines.sort(key=len, reverse=True)
    return {"zones": zones, "chunks": nchunks, "rawKm2": round(len(raw) * CELL * CELL / 1e6, 1),
            "km2": round(len(keep) * CELL * CELL / 1e6, 1), "lines": lines}


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--manifest", default=None)
    args = p.parse_args()
    cands = [args.manifest] if args.manifest else [os.path.join(UNPACKED, REL_MANIFEST),
                                                   os.path.join(REPO, "mod", "beamng_earth", REL_MANIFEST)]
    manifest = next((c for c in cands if c and os.path.isfile(c)), None)
    if not manifest:
        sys.exit("no chunks_manifest.json found: " + "; ".join(cands))
    d = build(manifest)
    body = ("// The Vilnius custom-data coverage outline for the map (EarthMap.vue, Layers > Vilnius coverage): the union of\n"
            "// the active baked chunks, gaps closed. Lines are [lon, lat, lon, lat, ...]. GENERATED by\n"
            "// scripts/build_map_coverage.py from chunks_manifest.json: run it again, do not edit by hand.\n"
            "export default " + json.dumps(d, separators=(",", ":")) + "\n")
    for root in (os.path.join(REPO, "mod", "beamng_earth"), UNPACKED):
        out = os.path.join(root, REL_OUT)
        if os.path.isdir(os.path.dirname(out)):
            with open(out, "w", encoding="utf-8", newline="\n") as f:
                f.write(body)
            print("wrote", out)
    print("zones=%d chunks=%d raw=%.1f km2 outlined=%.1f km2 rings=%d vertices=%d" % (
        len(d["zones"]), d["chunks"], d["rawKm2"], d["km2"], len(d["lines"]), sum(len(l) // 2 for l in d["lines"])))


if __name__ == "__main__":
    main()
