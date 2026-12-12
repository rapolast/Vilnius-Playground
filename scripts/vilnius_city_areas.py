"""Pre-build the whole of Vilnius into the game cache: the server's own Saved Areas, queued for the built-up city.

BeamNG.Earth already pre-builds areas ahead of play (server/areas.py, "world" mode: the map data, elevation and imagery
downloaded, then every road geotile's content -- roads, sidewalks, bridges, buildings, street furniture -- built into
the revisit cache and pinned there, resumed after a restart, one request at a time while the game is idle so it costs
no RAM beyond the server's own). Its in-game map takes one box at a time of at most 400 km2; the city's buildings span
~640 km2 of box but only ~330 km2 of built-up land. This writes bands over the built-up land (the Pastatai_3D
buildings' 1 km cells, BAND_KM tall, split where GAP_CELLS empty cells lie between built-up ones) into
<cache>/areas/areas.json, nearest the centre first, for the server to work through.

    python scripts/vilnius_city_areas.py plan      # the bands, their road tiles and the disk they take (nothing written)
    python scripts/vilnius_city_areas.py queue     # write them (the server must be stopped: it rewrites the file)
    python scripts/vilnius_city_areas.py status    # how far each band is
    python scripts/vilnius_city_areas.py remove    # take them out again (the cache keeps what was built until evicted)
"""
import argparse
import json
import math
import os
import shutil
import sys
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
import vilnius_paths as vp  # noqa: E402

ROOT_DIR = vp.ROOT
META = os.path.join(ROOT_DIR, "data", "lithuania", "pastatai_3d", "metadata.json")
CACHE = vp.CACHE
NAME = "Vilnius city"           # the bands' names: "Vilnius city 1/38" ... (how this tool finds its own)
CENTRE = (54.6872, 25.2797)     # Cathedral Square
CELL_KM = 1.0                   # built-up cells (a building's centre in it)
BAND_KM = 1.0                   # a band's height
GAP_CELLS = 2                   # a band is split where this many empty cells or more lie between built-up ones (fields,
                                # forest, the river: 1 km / 2 cells: 10,600 road tiles against 3 km / unsplit's 13,600)
MIN_BLDS = 3                    # a cell with fewer buildings is not built-up (a lone shed in a field)
MAX_WORLD_KM2 = 380.0           # (areas.MAX_WORLD_KM2 400 less a margin)
TILE_BYTES = 0.78e6             # a road geotile's content in the revisit cache (areas.WORLD_TILE_BYTES)
DATA_BYTES_KM2 = 9e6            # the downloads kept per km2: map data, elevation, imagery (rough, areas._estimate's)
TILE_S = 2.0                    # a geotile's build (areas.WORLD_TILE_S)
PIN_SHARE = 0.9                 # areas.PIN_SHARE
KM_LAT = 111.32


def _km_lon(lat):
    return KM_LAT * math.cos(math.radians(lat))


def _tile(lat, lon, z=17):
    n = 2 ** z
    return int((lon + 180) / 360 * n), int((1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n)


def _tiles_in(s, w, n, e):
    x0, y1 = _tile(s, w)
    x1, y0 = _tile(n, e)
    return (abs(x1 - x0) + 1) * (abs(y1 - y0) + 1)


def bands():
    """[(s, w, n, e)] over the built-up city, nearest the centre first."""
    with open(META, encoding="utf-8") as f:
        meta = json.load(f)
    lat0 = CENTRE[0]
    kx = _km_lon(lat0)
    cells = {}
    for v in meta.values():
        try:
            la, lo = float(v["lat"]), float(v["lon"])
        except (KeyError, TypeError, ValueError):
            continue
        c = (math.floor((la - lat0) * KM_LAT / CELL_KM), math.floor((lo - CENTRE[1]) * kx / CELL_KM))
        cells[c] = cells.get(c, 0) + 1
    built = [c for c, k in cells.items() if k >= MIN_BLDS]
    per_band = int(round(BAND_KM / CELL_KM))
    rows = {}
    for cy, cx in built:
        rows.setdefault(math.floor(cy / per_band), []).append(cx)
    out = []
    runs = []
    for b, xs in rows.items():
        xs = sorted(set(xs))
        cur = [xs[0], xs[0]]
        for x in xs[1:]:
            if x - cur[1] - 1 >= GAP_CELLS:
                runs.append((b, cur[0], cur[1]))
                cur = [x, x]
            else:
                cur[1] = x
        runs.append((b, cur[0], cur[1]))
    for b, c0, c1 in runs:
        y0, y1 = b * per_band * CELL_KM, (b + 1) * per_band * CELL_KM
        x0, x1 = c0 * CELL_KM, (c1 + 1) * CELL_KM
        # (a band wider than MAX_WORLD_KM2 split in pieces)
        n_pieces = max(1, math.ceil((y1 - y0) * (x1 - x0) / MAX_WORLD_KM2))
        step = (x1 - x0) / n_pieces
        for i in range(n_pieces):
            a0, a1 = x0 + i * step, x0 + (i + 1) * step
            out.append((lat0 + y0 / KM_LAT, CENTRE[1] + a0 / kx, lat0 + y1 / KM_LAT, CENTRE[1] + a1 / kx))
    out.sort(key=lambda bx: math.hypot(((bx[0] + bx[2]) / 2 - lat0) * KM_LAT, ((bx[1] + bx[3]) / 2 - CENTRE[1]) * kx))
    return [tuple(round(x, 6) for x in bx) for bx in out]


def _km2(bx):
    s, w, n, e = bx
    return (n - s) * KM_LAT * (e - w) * _km_lon((s + n) / 2)


def _cache_cap():
    try:
        with open(os.path.join(CACHE, "index.tsv"), encoding="utf-8") as f:
            head = f.readline()
        for part in head.split():
            if part.startswith("cap="):
                return int(part[4:])
    except (OSError, ValueError):
        pass
    return 0


def _fmt_s(s):
    s = int(s)
    return f"{s // 3600}h{s % 3600 // 60:02d}m" if s >= 3600 else f"{s // 60}m{s % 60:02d}s"


def plan(verbose=True):
    bxs = bands()
    tiles = sum(_tiles_in(*bx) for bx in bxs)
    km2 = sum(_km2(bx) for bx in bxs)
    disk = tiles * TILE_BYTES + km2 * DATA_BYTES_KM2
    if verbose:
        print(f"  {len(bxs)} bands over the built-up city: {km2:,.0f} km2, {tiles:,} road tiles")
        for i, bx in enumerate(bxs, 1):
            print(f"    {NAME} {i}/{len(bxs)}: {bx[0]:.4f},{bx[1]:.4f} .. {bx[2]:.4f},{bx[3]:.4f} "
                  f"({_km2(bx):.0f} km2, {_tiles_in(*bx):,} tiles)")
        print(f"  Disk: about {disk / 1e9:.1f} GB in the cache (kept: pinned, never evicted)")
        print(f"  Time: about {_fmt_s(tiles * TILE_S)} of building, done in the background while the game runs "
              "(faster in the map's Saved Areas panel: Fast)")
        print(f"  With Fast (map > Saved Areas > Fast, game paused): about {_fmt_s(tiles * TILE_S / 4)} on a 6-core "
              f"16 GB PC (4 road processes, ~1.5 GB each), {_fmt_s(tiles * TILE_S / 8)} with 32 GB (8)")
        print("  RAM: nothing extra (one step at a time inside the running server)")
        cap = _cache_cap()
        if cap:
            room = PIN_SHARE * cap
            print(f"  Cache cap: {cap / 1e9:.0f} GB (saved areas may pin up to {room / 1e9:.0f} GB)"
                  + ("" if disk <= room else "  ** TOO SMALL: raise --cache-cap in run_vilnius.bat **"))
    return bxs, disk


def _store():
    return os.path.join(CACHE, "areas", "areas.json")


def _load():
    try:
        with open(_store(), encoding="utf-8") as f:
            doc = json.load(f)
        return doc if isinstance(doc, dict) else {"v": 1, "next": 1, "areas": []}
    except FileNotFoundError:
        return {"v": 1, "next": 1, "areas": []}


def _save(doc):
    p = _store()
    os.makedirs(os.path.dirname(p), exist_ok=True)
    if os.path.isfile(p):
        shutil.copy2(p, p + ".before_vilnius_city")
    tmp = p + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1)
    os.replace(tmp, p)


def _ours(a):
    return str(a.get("name", "")).startswith(NAME + " ")


def queue():
    bxs, disk = plan()
    cap = _cache_cap()
    if cap and disk > PIN_SHARE * cap:
        print("  Not queued: the cache cap is too small for it (raise --cache-cap in run_vilnius.bat and run once).")
        return 1
    doc = _load()
    keep = [a for a in doc.get("areas", []) if not _ours(a)]
    nxt = max([int(doc.get("next", 1))] + [int(str(a.get("id", "a0"))[1:]) + 1 for a in keep
                                           if str(a.get("id", "a0"))[1:].isdigit()])
    now = time.time()
    new = []
    for i, (s, w, n, e) in enumerate(bxs, 1):
        new.append({"id": f"a{nxt}", "name": f"{NAME} {i}/{len(bxs)}", "s": s, "w": w, "n": n, "e": e,
                    "created": now + i * 1e-3, "paused": False, "complete": False, "total": 0,
                    "diskBytes": int(disk * _km2((s, w, n, e)) / max(1e-9, sum(_km2(b) for b in bxs))),
                    "mode": "world"})
        nxt += 1
    doc.update(v=doc.get("v", 1), next=nxt, areas=keep + new)
    _save(doc)
    print(f"  Queued {len(new)} bands in {_store()}.")
    print("  Start the server and the game: the bands are built in order while you play or idle.")
    print("  Watch them in the game's big map (Saved Areas); press Fast there to use every core (pauses physics).")
    return 0


def remove():
    doc = _load()
    before = len(doc.get("areas", []))
    doc["areas"] = [a for a in doc.get("areas", []) if not _ours(a)]
    _save(doc)
    print(f"  Removed {before - len(doc['areas'])} Vilnius city bands (what they built stays until the cache evicts it).")
    return 0


def status():
    doc = _load()
    ours = [a for a in doc.get("areas", []) if _ours(a)]
    if not ours:
        print("  No Vilnius city bands queued (option: queue).")
        return 0
    width = 28
    tot_t = done_t = 0
    for a in ours:
        bx = (a["s"], a["w"], a["n"], a["e"])
        want = _tiles_in(*bx)
        got = 0
        try:
            with open(os.path.join(CACHE, "areas", f"{a['id']}.world"), encoding="utf-8") as f:
                got = sum(1 for ln in f if ln.strip())
        except OSError:
            pass
        if a.get("complete"):
            got = want
        got = min(got, want)
        tot_t += want
        done_t += got
        f_ = got / max(1, want)
        bar = "#" * int(f_ * width) + "." * (width - int(f_ * width))
        state = "done" if a.get("complete") else "paused" if a.get("paused") else "queued"
        print(f"  {a['name']:18s} [{bar}] {f_ * 100:5.1f}% {got:,}/{want:,} tiles  {state}")
    f_ = done_t / max(1, tot_t)
    print(f"  All: {f_ * 100:.1f}% ({done_t:,}/{tot_t:,} road tiles; counts update after each pass of a band)")
    return 0


def main():
    ap = argparse.ArgumentParser(description="Queue the whole of Vilnius for the server's Saved Areas pre-build")
    ap.add_argument("cmd", choices=["plan", "queue", "status", "remove"])
    ap.add_argument("--if-missing", action="store_true", help="queue: do nothing when the bands are already queued "
                    "(keeps their progress; the headless fast pre-cache, manager [W] -> [H])")
    args = ap.parse_args()
    if args.cmd == "queue" and args.if_missing and any(_ours(a) for a in _load().get("areas", [])):
        print("  Already queued: resuming the bands there.")
        return 0
    if not os.path.isfile(META):
        print(f"  Pastatai_3D metadata missing ({META}): download the 3D buildings first (manager [2]).")
        return 1
    return {"plan": lambda: (plan(), 0)[1], "queue": queue, "status": status, "remove": remove}[args.cmd]()


if __name__ == "__main__":
    sys.exit(main())
