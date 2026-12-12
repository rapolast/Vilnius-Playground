#!/usr/bin/env python3
"""Fetch the OSM features that lock a Vilnius building to its photo look (vilnius_look_rules.py, landmark gate
layer 1): buildings tagged as churches, palaces, museums..., buildings / POIs with wikidata or wikipedia, notable
amenity / tourism / historic features and landmark names. Writes data/lithuania/city/vilnius_osm_landmarks.json
(only the features that match, with the reason). Data (c) OpenStreetMap contributors, ODbL.

    python tools_vilnius_osm_landmarks.py                 (Geofabrik Lithuania .osm.pbf, parsed locally: the default)
    python tools_vilnius_osm_landmarks.py --pbf file.osm.pbf   (an extract you already have; .osm XML works too)
    python tools_vilnius_osm_landmarks.py --overpass      (the old Overpass path: slow, its servers time out)
The .pbf path needs pyosmium (pip install osmium). The download (~220 MB) is kept in data/lithuania/raw/osm/ and
fetched again when older than --max-age-days.
"""
import argparse
import json
import os
import sys
import time
import urllib.parse
import urllib.request

MIRRORS = ("https://maps.mail.ru/osm/tools/overpass/api/interpreter",
           "https://overpass-api.de/api/interpreter",
           "https://overpass.private.coffee/api/interpreter")
CITY = (54.57, 25.02, 54.83, 25.48)
GEOFABRIK = "https://download.geofabrik.de/europe/lithuania-latest.osm.pbf"
KEYS = ("building", "amenity", "tourism", "historic", "wikidata", "wikipedia", "name")

BUILDING_LOCK = {"cathedral", "church", "chapel", "monastery", "synagogue", "shrine", "castle", "palace", "civic",
                 "public", "museum", "theatre", "university", "train_station", "hospital", "government", "tower",
                 "ruins"}
AMENITY_LOCK = {"place_of_worship", "townhall", "theatre", "arts_centre"}
TOURISM_LOCK = {"museum", "attraction"}
HISTORIC_LOCK = {"castle", "palace", "monument", "memorial", "church", "monastery", "tower", "manor", "ruins",
                 "city_gate", "fort"}
NAME_WORDS = ("bažnyčia", "katedra", "koplyčia", "rūmai", "muziejus", "teatras", "rotušė", "bokštas", "vienuolynas",
              "vartai", "filharmonija", "sinagoga")
# a plaque / a stumbling stone on an ordinary house is not a landmark (Old Town has hundreds)
MEMORIAL_SKIP = {"plaque", "stolperstein", "blue_plaque"}


def reasons(tags, is_building, kind=None):
    """The layer-1 reasons a feature's tags give (empty: no lock). kind "node": a POI counts only with an amenity /
    tourism / historic / wikidata / wikipedia tag (a bus stop named "Arkikatedra" is not a landmark); kind "area"
    (not a building): only amenity / tourism / historic lock (a square, park or district with wikidata does not)."""
    if kind == "node" and not any(tags.get(k) for k in ("amenity", "tourism", "historic", "wikidata", "wikipedia")):
        return []
    r = []
    b = tags.get("building", "")
    if is_building and b in BUILDING_LOCK:
        r.append(f"building={b}")
    if tags.get("amenity") in AMENITY_LOCK:
        r.append(f"amenity={tags['amenity']}")
    if tags.get("tourism") in TOURISM_LOCK:
        r.append(f"tourism={tags['tourism']}")
    h = tags.get("historic")
    if h in HISTORIC_LOCK and not (h == "memorial" and tags.get("memorial") in MEMORIAL_SKIP):
        r.append(f"historic={h}")
    if (tags.get("wikidata") or tags.get("wikipedia")) and not (h == "memorial" and tags.get("memorial") in MEMORIAL_SKIP):
        r.append("wikidata" if tags.get("wikidata") else "wikipedia")
    nm = (tags.get("name") or "").lower()
    for w in NAME_WORDS:
        if w in nm:
            r.append(f"name~{w}")
            break
    if kind == "area" and not is_building:
        r = [x for x in r if x.split("=")[0] in ("amenity", "tourism", "historic")]
        if not r:
            return []
        r += [x for x in reasons(tags, False) if x not in r]       # (the rest only as labels)
    return r


def query(bbox):
    b = ",".join(f"{v:.5f}" for v in bbox)
    return (f"[out:json][timeout:170];(way[building]({b});relation[building]({b});node[amenity]({b});"
            f"node[tourism]({b});node[historic]({b});node[wikidata]({b});node[wikipedia]({b});"
            f"way[!building][amenity~\"^(place_of_worship|townhall|theatre|arts_centre)$\"]({b});"
            f"way[!building][tourism~\"^(museum|attraction)$\"]({b});way[!building][historic]({b}););out tags geom;")


def fetch_split(bbox, depth=3):
    """fetch(bbox); a box the server cannot answer in time is asked again as 4 quarters (down to depth splits)."""
    try:
        return [fetch(bbox, tries=3 if depth else 6)]
    except RuntimeError:
        if depth <= 0:
            raise
    s, w, n, e = bbox
    ms, mw = (s + n) / 2, (w + e) / 2
    out = []
    for q in ((s, w, ms, mw), (s, mw, ms, e), (ms, w, n, mw), (ms, mw, n, e)):
        out += fetch_split(q, depth - 1)
    return out


def fetch(bbox, tries=6):
    data = urllib.parse.urlencode({"data": query(bbox)}).encode()
    last = None
    for att in range(tries):
        url = MIRRORS[0] if att < 3 else MIRRORS[att % len(MIRRORS)]
        try:
            req = urllib.request.Request(url, data=data, headers={"User-Agent": "BeamNG.Earth-Vilnius/1.0"})
            with urllib.request.urlopen(req, timeout=220) as r:
                d = json.loads(r.read())
            if "elements" in d and not (d.get("remark") or "").lower().startswith("runtime error"):
                return d
            last = d.get("remark")
        except Exception as ex:  # noqa: BLE001
            last = ex
        time.sleep(3 * (att + 1))
    raise RuntimeError(f"Overpass failed for {bbox}: {last}")


def download_pbf(dst, max_age_days):
    """Geofabrik's Lithuania extract into dst (kept; fetched again when older than max_age_days)."""
    if os.path.isfile(dst) and (time.time() - os.path.getmtime(dst)) < max_age_days * 86400:
        print(f"using {dst} ({os.path.getsize(dst) / 1e6:.0f} MB)", flush=True)
        return dst
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = dst + ".part"
    for att in range(4):
        try:
            req = urllib.request.Request(GEOFABRIK, headers={"User-Agent": "BeamNG.Earth-Vilnius/1.0"})
            with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
                total = int(r.headers.get("Content-Length") or 0)
                got = 0
                while True:
                    b = r.read(1 << 20)
                    if not b:
                        break
                    f.write(b)
                    got += len(b)
                    if total:
                        print(f"\r  downloading Lithuania OSM {got / 1e6:.0f}/{total / 1e6:.0f} MB", end="", flush=True)
            print(flush=True)
            if total and got != total:
                raise IOError(f"short download {got}/{total}")
            os.replace(tmp, dst)
            return dst
        except Exception as ex:  # noqa: BLE001
            print(f"\n  download failed ({ex}); retry {att + 1}/4", flush=True)
            time.sleep(5 * (att + 1))
    raise RuntimeError(f"could not download {GEOFABRIK}")


def from_pbf(path, bbox):
    """(features, osm timestamp) of the locking OSM features inside bbox, read with pyosmium (areas assembled from
    closed ways and multipolygon relations)."""
    import osmium
    s, w, n, e = bbox

    def inside(lat, lon):
        return s <= lat <= n and w <= lon <= e

    feats, stamp = [], None
    fp = osmium.FileProcessor(path).with_areas().with_filter(osmium.filter.KeyFilter(*KEYS))
    for obj in fp:
        tags = {k: obj.tags.get(k) for k in KEYS if k in obj.tags}
        if "memorial" in obj.tags:
            tags["memorial"] = obj.tags.get("memorial")
        if obj.is_node():
            if not obj.location.valid() or not inside(obj.location.lat, obj.location.lon):
                continue
            r = reasons(tags, False, "node")
            if r:
                feats.append({"osm": f"n{obj.id}", "building": False, "reasons": r, "name": tags.get("name", ""),
                              "point": [round(obj.location.lat, 7), round(obj.location.lon, 7)]})
        elif obj.is_area():
            is_b = "building" in tags
            r = reasons(tags, is_b, "area")
            if not r:
                continue
            rings = []
            for outer in obj.outer_rings():
                rg = [[round(nd.location.lat, 7), round(nd.location.lon, 7)] for nd in outer if nd.location.valid()]
                if len(rg) >= 4:
                    rings.append(rg)
            if not rings or not any(inside(*p) for rg in rings for p in rg):
                continue
            oid = ("w" if obj.from_way() else "r") + str(obj.orig_id())
            feats.append({"osm": oid, "building": is_b, "reasons": r, "name": tags.get("name", ""), "rings": rings})
    try:
        stamp = osmium.io.Reader(path, osmium.osm.osm_entity_bits.NOTHING).header().get("osmosis_replication_timestamp")
    except Exception:  # noqa: BLE001
        stamp = None
    return feats, stamp or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(os.path.getmtime(path)))


def rings_of(el):
    """Outer rings [[lat, lon], ...] of a way / relation with geometry."""
    if el["type"] == "way" and el.get("geometry"):
        return [[[p["lat"], p["lon"]] for p in el["geometry"]]]
    if el["type"] == "relation":     # (outer member ways joined end to end into closed rings)
        parts = [[(p["lat"], p["lon"]) for p in m["geometry"]] for m in el.get("members", [])
                 if m.get("type") == "way" and m.get("role") in ("outer", "") and m.get("geometry")]
        rings = []
        while parts:
            cur = parts.pop(0)
            while cur[0] != cur[-1]:
                for k, q in enumerate(parts):
                    if q[0] == cur[-1]:
                        cur = cur + q[1:]
                    elif q[-1] == cur[-1]:
                        cur = cur + q[::-1][1:]
                    elif q[-1] == cur[0]:
                        cur = q[:-1] + cur
                    elif q[0] == cur[0]:
                        cur = q[::-1][:-1] + cur
                    else:
                        continue
                    parts.pop(k)
                    break
                else:
                    break           # (an open ring: left out)
            if len(cur) >= 4 and cur[0] == cur[-1]:
                rings.append([list(p) for p in cur])
        return rings
    return []


def write(out, feats, stamp, bbox, missing):
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    tmp = out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"source": "OpenStreetMap contributors (ODbL)", "osm_base": stamp, "bbox": list(bbox),
                   "missing_tiles": missing, "features": feats}, f, ensure_ascii=False)
    os.replace(tmp, out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bbox", nargs=4, type=float, default=list(CITY))
    ap.add_argument("--tiles", type=int, default=4, help="split the box into N x N queries")
    ap.add_argument("--out", default=None)
    ap.add_argument("--pbf", default=None, help="an .osm.pbf / .osm file to read instead of downloading Geofabrik's")
    ap.add_argument("--overpass", action="store_true", help="ask the Overpass servers instead (slow, times out)")
    ap.add_argument("--max-age-days", type=float, default=14.0)
    a = ap.parse_args()
    out = a.out
    root = None
    if out is None or (not a.pbf and not a.overpass):
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "scripts"))
        import vilnius_paths as vp
        root = vp.ROOT
    if out is None:
        out = os.path.join(root, "data", "lithuania", "city", "vilnius_osm_landmarks.json")
    if not a.overpass:
        pbf = a.pbf or download_pbf(os.path.join(root, "data", "lithuania", "raw", "osm", "lithuania-latest.osm.pbf"),
                                    a.max_age_days)
        t0 = time.time()
        feats, stamp = from_pbf(pbf, a.bbox)
        write(out, feats, stamp, a.bbox, [])
        print(f"{len(feats)} locking features from {os.path.basename(pbf)} in {time.time() - t0:.0f} s -> {out}")
        return
    s, w, n, e = a.bbox
    feats, seen, stamp, missing = [], set(), None, []
    for i in range(a.tiles):
        for j in range(a.tiles):
            bb = (s + (n - s) * i / a.tiles, w + (e - w) * j / a.tiles,
                  s + (n - s) * (i + 1) / a.tiles, w + (e - w) * (j + 1) / a.tiles)
            try:
                ds = fetch_split(bb)
            except RuntimeError as ex:
                print(f"tile {i},{j}: FAILED ({ex}); run again later", flush=True)
                missing.append(list(bb))
                continue
            stamp = ds[0].get("osm3s", {}).get("timestamp_osm_base", stamp)
            k = 0
            for el in (el for d in ds for el in d["elements"]):
                key = (el["type"], el["id"])
                if key in seen:
                    continue
                seen.add(key)
                tags = el.get("tags", {})
                is_b = "building" in tags
                r = reasons(tags, is_b)
                if not r:
                    continue
                f = {"osm": f"{el['type'][0]}{el['id']}", "building": is_b, "reasons": r,
                     "name": tags.get("name", "")}
                if el["type"] == "node":
                    f["point"] = [el["lat"], el["lon"]]
                else:
                    f["rings"] = [[[round(p[0], 7), round(p[1], 7)] for p in rg] for rg in rings_of(el)]
                    if not f["rings"]:
                        continue
                feats.append(f)
                k += 1
            print(f"tile {i},{j}: {sum(len(d['elements']) for d in ds)} elements, {k} locking features", flush=True)
    write(out, feats, stamp, a.bbox, missing)
    print(f"{len(feats)} locking features -> {out}" + (f"; {len(missing)} tile(s) MISSING" if missing else ""))


if __name__ == "__main__":
    main()
