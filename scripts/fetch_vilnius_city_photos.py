"""Downloads the Mapillary street photos of the whole of Vilnius, sorted by district and street.

STEP 1  the list of every photo in the city (225 map tiles of Mapillary's coverage; kept, a second run reads it from disk)
STEP 2  sorting: the district (seniunija) and the nearest named street of each photo, metres along that street, and a mark
        for quality, season, time of day and age; then a choice of how many to take, with the size and time of each
STEP 3  the download, best districts first. Can be stopped with Ctrl+C at any time and started again: it goes on at once
        with the same choice (--new: choose again), because the results of steps 1 and 2 are kept.

    <out>\\Senamiestis\\Pilies g\\0120m_2023-07_360_<id>.jpg     (0120m: metres along the street)
    <out>\\photos.csv        one line a photo: district, street, metres, place, heading, date, file (opens in Excel)
    <out>\\photos.jsonl      the same with Mapillary's camera pose, for the facade tools

    python fetch_vilnius_city_photos.py                                  # asks how many
    python fetch_vilnius_city_photos.py --take 1 --districts Senamiestis,Uzupis
    python fetch_vilnius_city_photos.py --count                          # only the list and the counts, no download
    python fetch_vilnius_city_photos.py --out D:\\vilnius_photos          # another place

The token comes only from the MAPILLARY_TOKEN environment variable and is never written or printed.
Photos: (c) Mapillary contributors, CC BY-SA 4.0 (faces and number plates are blurred by Mapillary). Streets and districts:
OpenStreetMap contributors, ODbL (data\\lithuania\\city\\vilnius_streets.json).
"""
import argparse
import csv
import json
import math
import os
import re
import shutil
import sys
import threading
import time
import unicodedata
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fetch_vilnius_mapillary as fm  # noqa: E402
from vilnius_facade_progress import Progress, clock  # noqa: E402

TILESET = "mly1_public"
KY = 111320.0
KX = KY * math.cos(math.radians(54.69))
LAT0, LON0 = 54.5, 25.0
STREET_M = 25.0                 # a photo further than this from every named street belongs to none
FIRST = ("Senamiestis", "Rasos", "Naujamiestis", "Zverynas", "Snipiskes", "Zirmunai", "Antakalnis")
GENITIVE = {"Senamiesčio": "Senamiestis", "Rasų": "Rasos", "Naujamiesčio": "Naujamiestis", "Žvėryno": "Žvėrynas",
            "Šnipiškių": "Šnipiškės", "Žirmūnų": "Žirmūnai", "Antakalnio": "Antakalnis", "Lazdynų": "Lazdynai",
            "Karoliniškių": "Karoliniškės", "Viršuliškių": "Viršuliškės", "Šeškinės": "Šeškinė", "Pašilaičių": "Pašilaičiai",
            "Fabijoniškių": "Fabijoniškės", "Grigiškių": "Grigiškės", "Verkių": "Verkiai", "Panerių": "Paneriai",
            "Naujininkų": "Naujininkai", "Naujosios Vilnios": "Naujoji Vilnia", "Vilkpėdės": "Vilkpėdė",
            "Justiniškių": "Justiniškės", "Pilaitės": "Pilaitė"}
FIELDS = ("id,computed_geometry,geometry,computed_compass_angle,compass_angle,computed_altitude,computed_rotation,"
          "camera_parameters,camera_type,captured_at,width,height,is_pano,sequence,thumb_2048_url")
BATCH = 25                      # photos asked about in one request
MB = 0.20                       # a photo (the mean of the first 160)
KEEP_GB = 15.0                  # left free on the disk


def plain(s):
    """A name for a folder: no accents, nothing Windows refuses."""
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    return re.sub(r'[<>:"/\\|?*]', "", s).strip(" .") or "_"


def xy(lat, lon):
    return (np.asarray(lon, float) - LON0) * KX, (np.asarray(lat, float) - LAT0) * KY


# ------------------------------------------------------------------ step 1: the list
def listing(cache, tok, refresh, threads):
    """{id, lat, lon, t (ms), a (heading), pano, q (quality or nan), seq} of every photo in the city, as arrays."""
    x0, x1, y0, y1 = fm.TILES
    jobs = [(x, y) for x in range(x0, x1 + 1) for y in range(y0, y1 + 1)]
    d = os.path.join(cache, TILESET)
    os.makedirs(d, exist_ok=True)

    def one(j):
        p = os.path.join(d, f"14_{j[0]}_{j[1]}.mvt")
        if refresh or not os.path.isfile(p):
            data = fm._get(fm.TILE_URL.format(ts=TILESET, z=14, x=j[0], y=j[1]), tok) or b""
            with open(p + ".part", "wb") as f:
                f.write(data)
            os.replace(p + ".part", p)
        return j, p
    col = {k: [] for k in ("id", "lat", "lon", "t", "a", "pano", "q", "seq")}
    n = float(1 << 14)
    with Progress(len(jobs), parallel=True) as bar, ThreadPoolExecutor(threads) as ex:
        bar.start("map tiles")
        for k, (j, p) in enumerate(ex.map(one, jobs), 1):
            with open(p, "rb") as f:
                data = f.read()
            ext, feats = (fm.decode_mvt(data).get("image") if data else None) or (4096, [])
            for ft in feats:
                pr = ft["props"]
                if not ft["pts"] or pr.get("id") is None:
                    continue
                px, py = ft["pts"][0]
                if not (0 <= px < ext and 0 <= py < ext):          # (the neighbour tile has it as well)
                    continue
                col["id"].append(int(pr["id"]))
                col["lon"].append((j[0] + px / ext) / n * 360 - 180)
                col["lat"].append(math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * (j[1] + py / ext) / n)))))
                col["t"].append(int(pr.get("captured_at") or 0))
                col["a"].append(float(pr["compass_angle"]) if pr.get("compass_angle") is not None else math.nan)
                col["pano"].append(bool(pr.get("is_pano")))
                col["q"].append(float(pr["quality_score"]) if pr.get("quality_score") is not None else math.nan)
                col["seq"].append(str(pr.get("sequence_id") or ""))
            bar.done(f"map tiles read, {len(col['id']):,} photos so far" if k % 45 == 0 or k == len(jobs) else None)
    I = {k: np.array(v) for k, v in col.items()}
    _, first = np.unique(I["id"], return_index=True)
    return {k: v[first] for k, v in I.items()}


# ------------------------------------------------------------------ step 2: sorting
SORTED = 2                      # raise it when the sorting changes, so that kept results are made anew


def kept(path, stamp):
    """(I, S, names, streets) of an earlier run, or None."""
    try:
        with np.load(path) as z:
            if str(z["stamp"]) != stamp:
                return None
            return ({k[2:]: z[k] for k in z.files if k.startswith("I_")}, {k[2:]: z[k] for k in z.files if k.startswith("S_")},
                    z["names"].tolist(), z["streets"].tolist())
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
        return None


def keep_sorted(path, stamp, I, S, names, streets):
    with open(path + ".part", "wb") as f:
        np.savez(f, stamp=np.array(stamp), names=np.array(names), streets=np.array(streets),
                 **{"I_" + k: v for k, v in I.items() if k != "seq"}, **{"S_" + k: v for k, v in S.items()})
    os.replace(path + ".part", path)


def in_ring(px, py, ring, by_y=None):
    """Which points lie in the ring. by_y: the points' order by py, when it is known already."""
    r = np.asarray(ring, float)
    x, y = xy(r[:, 0], r[:, 1])
    o = np.argsort(py, kind="stable") if by_y is None else by_y
    qx, qy = px[o], py[o]
    ins = np.zeros(len(px), bool)
    for ax, ay, bx, by in zip(x, y, np.roll(x, -1), np.roll(y, -1)):
        if ay != by:                                    # only the points between the ends of this edge
            i, j = np.searchsorted(qy, (min(ay, by), max(ay, by)))
            ins[i:j] ^= qx[i:j] < (bx - ax) * (qy[i:j] - ay) / (by - ay) + ax
    out = np.zeros(len(px), bool)
    out[o] = ins
    return out


def districts(px, py, doc):
    """(names, index of each photo's district, -1: outside the city)."""
    names, at, o = [], np.full(len(px), -1), np.argsort(py, kind="stable")
    qx, qy, same = px[o], py[o], np.arange(len(px))
    for k, (n, rings) in enumerate(sorted(doc["districts"].items())):
        names.append(GENITIVE.get(n, n))
        for r in rings:
            at[o[in_ring(qx, qy, r, same)]] = k
    return names, at


def nearest_street(px, py, doc, step=5.0, cell=STREET_M):
    """For each photo: index into the street names (-1: none within STREET_M), the way, metres along it, its heading there."""
    S, names, idx = [], [], {}
    for w, s in enumerate(doc["streets"]):
        k = idx.setdefault(s["n"], len(idx))
        if k == len(names):
            names.append(s["n"])
        p = np.asarray(s["p"], float)
        x, y = xy(p[:, 0], p[:, 1])
        seg = np.hypot(np.diff(x), np.diff(y))
        at = np.r_[0, np.cumsum(seg)]
        q = np.arange(0, at[-1] + step, step).clip(0, at[-1])
        i = np.clip(np.searchsorted(at, q, "right") - 1, 0, len(seg) - 1)
        head = np.degrees(np.arctan2(np.diff(x), np.diff(y))) % 360
        S.append(np.column_stack((np.interp(q, at, x), np.interp(q, at, y), np.full(len(q), k), np.full(len(q), w), q, head[i])))
    S = np.concatenate(S)
    key = lambda x, y: (np.floor(x / cell).astype(np.int64) + 5000) * 100000 + np.floor(y / cell).astype(np.int64) + 5000  # noqa: E731
    sk = key(S[:, 0], S[:, 1])
    o = np.argsort(sk, kind="stable")
    S, sk = S[o], sk[o]
    pk = key(px, py)
    po = np.argsort(pk, kind="stable")
    best = np.full(len(px), -1, np.int64)
    cells, start = np.unique(pk[po], return_index=True)
    bar, part = Progress(100, parallel=True, wait_text="time left in a moment"), 0
    bar.start("part of the photos put on their street")
    for c, a, b in zip(cells, start, np.r_[start[1:], len(po)]):
        while (part + 1) * len(po) <= a * 100:
            part += 1
            bar.done()
        near = [np.arange(*np.searchsorted(sk, (c + i * 100000 + j, c + i * 100000 + j + 1))) for i in (-1, 0, 1) for j in (-1, 0, 1)]
        near = np.concatenate(near)
        if not len(near):
            continue
        for g in np.array_split(po[a:b], max(1, (b - a) * len(near) // 2000000 + 1)):
            d = (S[near, 0][None] - px[g][:, None]) ** 2 + (S[near, 1][None] - py[g][:, None]) ** 2
            m = d.argmin(1)
            ok = d[np.arange(len(g)), m] <= STREET_M ** 2
            best[g[ok]] = near[m[ok]]
    bar.__exit__()
    hit = best >= 0
    out = np.full((len(px), 4), -1.0)
    out[hit] = S[best[hit]][:, 2:6]
    return names, out[:, 0].astype(int), out[:, 1].astype(int), out[:, 2], out[:, 3], S


def along(street, dist, x, y, S, sdist):
    """Metres of each photo along its street inside its district, from the western or southern end (0 without a street).
    By district, because several districts have a street of the same name."""
    m = np.zeros(len(x))
    key, skey = street.astype(np.int64) * 100 + dist + 1, S[:, 2].astype(np.int64) * 100 + sdist + 1
    ph, sm = np.argsort(key, kind="stable"), np.argsort(skey, kind="stable")
    ks, a = np.unique(key[ph], return_index=True)
    sk = skey[sm]
    for k, i, j in zip(ks, a, np.r_[a[1:], len(ph)]):
        if k < 0 or street[ph[i]] < 0:
            continue
        q = S[sm[np.searchsorted(sk, k):np.searchsorted(sk, k + 1)], :2]
        if not len(q):                                  # (just over the border from its street)
            q = S[S[:, 2] == k // 100, :2]
        c = q.mean(0)
        v = np.linalg.svd(q - c, full_matrices=False)[2][0] if len(q) > 1 else np.array([1., 0.])
        v = v if v[np.argmax(np.abs(v))] > 0 else -v
        g = ph[i:j]
        m[g] = np.maximum((x[g] - c[0]) * v[0] + (y[g] - c[1]) * v[1] - ((q - c) @ v).min(), 0)
    return m


def marks(I, heading):
    """How useful each photo is: 360 first, then quality, daylight, leaves on or off, age."""
    t = I["t"] / 1000.0
    days = (t / 86400).astype("int64").astype("datetime64[D]")
    year = days.astype("datetime64[Y]").astype(int) + 1970
    mon = days.astype("datetime64[M]").astype(int) % 12 + 1
    hour = (t % 86400) / 3600
    s = np.clip(year - 2012, 0, 15) * .10 + np.nan_to_num(I["q"], nan=.5) * 1.2
    s += np.where((mon >= 4) & (mon <= 10), .5, 0) + np.where((hour >= 6) & (hour <= 16), .5, -1.0)      # (UTC)
    side = np.abs(np.sin(np.radians(np.nan_to_num(I["a"] - heading))))
    return s + np.where(I["pano"], 2.5, .8 * side)


def choose(I, S, step):
    """Photos to take: on every step metres of every street the best 360 photo, or without one the best to the left, to the
    right and along the street."""
    on = np.flatnonzero((S["street"] >= 0) & (S["dist"] >= 0))
    slot = S["way"][on].astype(np.int64) * 100000 + (S["s"][on] // step).astype(np.int64)
    rel = (np.nan_to_num(I["a"][on]) - S["head"][on]) % 360
    look = np.where((rel > 45) & (rel < 135), 1, np.where((rel > 225) & (rel < 315), 2, 3))
    pano = I["pano"][on]
    has = np.isin(slot, slot[pano])
    key = slot * 4 + np.where(pano, 0, look)
    use = pano | ~has
    on, key = on[use], key[use]
    o = np.lexsort((-S["mark"][on], key))
    _, f = np.unique(key[o], return_index=True)
    return on[o[f]]


def order(pick, S, names):
    """The centre first, then the other districts; inside one street by street, along it."""
    pr = {k: (FIRST.index(plain(n)) if plain(n) in FIRST else 99, plain(n)) for k, n in enumerate(names)}
    rank = {k: i for i, k in enumerate(sorted(pr, key=pr.get))}
    rank[-1] = len(rank)
    r = np.array([rank[k] for k in S["dist"][pick]], int)
    return pick[np.lexsort((S["m"][pick], S["street"][pick], r))]


# ------------------------------------------------------------------ step 3: the download
class Stop(Exception):
    pass


class Limit(Exception):
    """Mapillary's request limit, also after waiting."""


def ask(ids, tok, state):
    """{id: Mapillary's fields} of a batch; one by one when the service does not take batches."""
    def get(url):
        for wait_s in (0, 20, 60, 60, 120):
            if state["stop"].wait(wait_s):
                raise Stop
            try:
                raw = fm._get(url, tok)
            except fm.TokenError as e:
                if "limit" not in str(e).lower():
                    raise
                continue                                # (too many requests for the moment)
            d = json.loads(raw) if raw else {}
            if "error" in d and "limit" in json.dumps(d["error"]).lower():
                continue
            return d
        raise Limit("Mapillary's request limit is reached. Wait an hour")
    if state["batch"]:
        for _ in range(3):
            try:
                d = get("https://graph.mapillary.com/?" + f"ids={','.join(map(str, ids))}&fields={FIELDS}")
                got = {int(k): v for k, v in d.items() if str(k).isdigit() and isinstance(v, dict)}
                if got:
                    state["batch_ok"] = True
                    return got
            except fm.TokenError:
                raise
            except (RuntimeError, ValueError):
                pass
            if state["stop"].wait(2):
                raise Stop
        if not state.get("batch_ok"):
            state["batch"] = False
    out = {}
    for i in ids:
        try:
            d = get(f"https://graph.mapillary.com/{i}?fields={FIELDS}")
            if "id" in d:
                out[i] = d
        except fm.TokenError:
            raise
        except (RuntimeError, ValueError):
            pass
    return out


def grab(url, path, state):
    """Bytes written, 0 when it did not work."""
    for k in range(4):
        if state["stop"].is_set():
            raise Stop
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": fm.UA}), timeout=60) as r:
                data = r.read()
            if data[:2] == b"\xff\xd8" and len(data) > 5000:
                with open(path + ".part", "wb") as f:
                    f.write(data)
                os.replace(path + ".part", path)
                return len(data)
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            pass
        state["stop"].wait(1.5 * 2 ** k)
    return 0


def target(i, I, S, names, streets):
    k = S["dist"][i]
    d = plain(names[k]) if k >= 0 else "_outside"
    s = plain(streets[S["street"][i]]) if S["street"][i] >= 0 else "_no_street"
    ym = time.strftime("%Y-%m", time.gmtime(I["t"][i] / 1000))
    return os.path.join(d, s, f"{int(S['m'][i]):04d}m_{ym}_{'360' if I['pano'][i] else 'cam'}_{I['id'][i]}.jpg")


def download(pick, I, S, names, streets, out, tok, threads):
    have = {}
    log = os.path.join(out, "photos.jsonl")
    if os.path.isfile(log):
        with open(log, encoding="utf-8") as f:
            for line in f:
                try:
                    d = json.loads(line)
                    have[int(d["id"])] = d
                except (ValueError, KeyError):
                    pass                                # (a line cut off by a crash)
    todo, moved = [], []
    for i in map(int, pick):
        d = have.get(int(I["id"][i]))
        if d is None or not os.path.isfile(os.path.join(out, d["file"])):
            todo.append(i)
            continue
        rel = target(i, I, S, names, streets)
        if d["file"] != rel.replace("\\", "/"):       # (sorted differently since)
            try:
                os.makedirs(os.path.dirname(os.path.join(out, rel)), exist_ok=True)
                os.replace(os.path.join(out, d["file"]), os.path.join(out, rel))
                moved.append(dict(d, file=rel.replace("\\", "/"), metres=round(float(S["m"][i]), 1)))
            except OSError:
                pass
    if moved:
        with open(log, "a", encoding="utf-8") as f:
            f.writelines(json.dumps(d, ensure_ascii=False) + "\n" for d in moved)
    print(f"  {len(pick) - len(todo):,} are here already, {len(todo):,} to go. Stop with Ctrl+C at any time, a new start goes on.",
          flush=True)
    state = {"stop": threading.Event(), "batch": True}
    lock, size, bad, row = threading.Lock(), [0, 0], [0], [0]
    why = None
    with open(log, "a", encoding="utf-8") as lf, Progress(max(1, len(todo)), parallel=True) as bar:
        def one(batch):
            meta = ask([int(I["id"][i]) for i in batch], tok, state)
            for i in batch:
                if state["stop"].is_set():
                    raise Stop
                im = meta.get(int(I["id"][i]))
                rel = target(i, I, S, names, streets)
                url = im.pop("thumb_2048_url", None) if im else None
                n = 0
                if url:
                    os.makedirs(os.path.dirname(os.path.join(out, rel)), exist_ok=True)
                    n = grab(url, os.path.join(out, rel), state)
                with lock:
                    if n:
                        size[0], size[1], row[0] = size[0] + n, size[1] + 1, 0
                        im.update(file=rel.replace("\\", "/"), district=names[S["dist"][i]] if S["dist"][i] >= 0 else "",
                                  street=streets[S["street"][i]] if S["street"][i] >= 0 else "", metres=round(float(S["m"][i]), 1),
                                  street_heading=round(float(S["head"][i]), 1), mark=round(float(S["mark"][i]), 2))
                        lf.write(json.dumps(im, ensure_ascii=False) + "\n")
                    else:
                        bad[0], row[0] = bad[0] + 1, row[0] + 1
                    bar.start(f"{os.path.dirname(rel)}, {size[0] / 1e9:.1f} GB")
                    bar.done(f"photos, {size[0] / 1e9:.1f} GB, now {os.path.dirname(rel)}" if (bar.n + 1) % 1000 == 0 else None)
        jobs = iter([todo[k:k + BATCH] for k in range(0, len(todo), BATCH)])
        ex, run = ThreadPoolExecutor(threads), set()
        try:
            while True:
                while len(run) < threads * 2:
                    b = next(jobs, None)
                    if b is None:
                        break
                    run.add(ex.submit(one, b))
                if not run:
                    break
                done, run = wait(run, timeout=1.0, return_when=FIRST_COMPLETED)
                for f in done:
                    f.result()
                if row[0] >= 100:
                    why = "100 photos in a row did not come. Is the internet connection up?"
                    break
                if shutil.disk_usage(out).free < KEEP_GB * 1e9:
                    why = f"less than {KEEP_GB:.0f} GB are free on this disk"
                    break
                lf.flush()
        except KeyboardInterrupt:
            why = "stopped by you"
        except (fm.TokenError, Limit, RuntimeError, OSError) as e:
            why = str(e)
        finally:
            state["stop"].set()
            ex.shutdown(wait=True, cancel_futures=True)
    return size, bad[0], why


def table(out):
    """photos.csv from photos.jsonl, by district, street and metres."""
    rows = {}
    with open(os.path.join(out, "photos.jsonl"), encoding="utf-8") as f:
        for line in f:
            try:
                d = json.loads(line)
                rows[d["id"]] = d
            except (ValueError, KeyError):
                pass
    path = os.path.join(out, "photos.csv")
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(("district", "street", "metres", "date", "360", "heading", "lat", "lon", "mark", "id", "file"))
        for d in sorted(rows.values(), key=lambda d: (d["district"], d["street"], d["metres"])):
            lo, la = ((d.get("computed_geometry") or d.get("geometry") or {}).get("coordinates") or (None, None))[:2]
            w.writerow((d["district"], d["street"], d["metres"], time.strftime("%Y-%m-%d", time.gmtime(d.get("captured_at", 0) / 1000)),
                        "yes" if d.get("is_pano") else "", d.get("computed_compass_angle", d.get("compass_angle")), la, lo, d["mark"],
                        d["id"], d["file"]))
    return path, len(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--take", choices="1234", help="1: every 20 m, 2: every 10 m, 3: every 5 m, 4: every photo")
    ap.add_argument("--districts", help="only these, comma separated (without accents is fine)")
    ap.add_argument("--count", action="store_true", help="only list and count, download nothing")
    ap.add_argument("--refresh", action="store_true", help="ask Mapillary for a fresh list")
    ap.add_argument("--new", action="store_true", help="choose again how many, instead of going on with the last choice")
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--out", default=os.path.join(fm.CITY_DIR, "street_photos_city"))
    a, go_on = ap.parse_args(), False
    try:
        tok = fm._token()
    except fm.TokenError as e:
        sys.exit(str(e))
    with open(os.path.join(fm.CITY_DIR, "vilnius_streets.json"), encoding="utf-8") as f:
        doc = json.load(f)
    os.makedirs(a.out, exist_ok=True)
    last = os.path.join(a.out, "last_choice.json")
    if not (a.new or a.take or a.districts or a.count):
        try:
            with open(last, encoding="utf-8") as f:
                d = json.load(f)
            a.take, a.districts = d["take"] if d["take"] in ("1", "2", "3", "4") else None, d["districts"]
        except (OSError, ValueError, KeyError, TypeError):
            pass
        if a.take:
            print(f"Going on with choice {a.take} from last time. To choose again: fetch_city_photos.bat --new\n", flush=True)
            go_on = True
    store = os.path.join(fm.CITY_DIR, "vilnius_city_photos_sorted.npz")
    stamp = f"{SORTED} {os.path.getsize(os.path.join(fm.CITY_DIR, 'vilnius_streets.json'))}"
    old = None if a.refresh else kept(store, stamp)
    if old:
        I, S, names, streets = old
        print(f"STEPS 1 and 2 of 3 are done already: {len(I['id']):,} photos, sorted. (--refresh asks Mapillary for a new list)", flush=True)
    else:
        print("STEP 1 of 3  The list of all Mapillary photos in Vilnius", flush=True)
        try:
            I = listing(os.path.join(fm.CITY_DIR, "mapillary_mvt"), tok, a.refresh, a.threads)
        except (fm.TokenError, RuntimeError) as e:
            sys.exit(f"\nSTOPPED: {e}")
        if not len(I["id"]):
            sys.exit("\nSTOPPED: Mapillary's list came back empty. Try again with --refresh")
        print("\nSTEP 2 of 3  Sorting them by district and street (only this once)", flush=True)
        x, y = xy(I["lat"], I["lon"])
        names, dist = districts(x, y, doc)
        streets, st, way, s, head, smp = nearest_street(x, y, doc)
        S = {"dist": dist, "street": st, "way": way, "s": s, "head": head,
             "m": along(st, dist, x, y, smp, districts(smp[:, 0], smp[:, 1], doc)[1])}
        S["mark"] = marks(I, head)
        keep_sorted(store, stamp, I, S, names, streets)
    dist, st = S["dist"], S["street"]
    keep = dist >= 0
    if a.districts:
        want = [plain(v).lower() for v in a.districts.split(",") if v.strip()]
        no = [v for v in want if v not in [plain(n).lower() for n in names]]
        if no:
            sys.exit(f"No such district: {', '.join(no)}. There are: {', '.join(plain(n) for n in names)}")
        keep = np.isin(dist, [k for k, n in enumerate(names) if plain(n).lower() in want])
    out_of = np.where(keep, dist, -1)
    if go_on:
        pick = choose(I, dict(S, dist=out_of), {"1": 20., "2": 10., "3": 5.}[a.take]) if a.take != "4" else np.flatnonzero(keep)
    else:
        P = [choose(I, dict(S, dist=out_of), q) for q in (20., 10., 5.)] + [np.flatnonzero(keep)]
        print(f"  {int(keep.sum()):,} photos, {int((keep & I['pano']).sum()):,} of them 360, on {len(np.unique(st[keep & (st >= 0)])):,} streets\n")
        print(f"  {'district':<18}{'all photos':>12}{'360':>10}{'streets':>9}{'every 10 m':>12}")
        for k in sorted(range(len(names)), key=lambda k: -int((out_of == k).sum())):
            q = out_of == k
            if q.any():
                print(f"  {plain(names[k]):<18}{int(q.sum()):>12,}{int((q & I['pano']).sum()):>10,}{len(np.unique(st[q & (st >= 0)])):>9,}"
                      f"{int((out_of[P[1]] == k).sum()):>12,}")
        free = shutil.disk_usage(a.out).free / 1e9
        print(f"\n  How many to download? {free:.0f} GB are free, {KEEP_GB:.0f} GB stay free. The sizes are estimates; the time left shows once it runs.")
        for k, (p, t) in enumerate(zip(P, ("best one every 20 m of street", "best one every 10 m (recommended)", "best one every 5 m",
                                           "every photo")), 1):
            print(f"    {k}  {t:<36}{len(p):>10,} photos {len(p) * MB / 1000:>7.1f} GB"
                  + ("   (stops when the disk is full)" if len(p) * MB / 1000 > free - KEEP_GB else ""))
        if a.count:
            return
        take = a.take
        while take not in ("1", "2", "3", "4"):
            try:
                take = input("  Type 1, 2, 3 or 4 and press Enter (Enter alone: 2): ").strip() or "2"
            except (EOFError, KeyboardInterrupt):
                sys.exit("\nNothing downloaded.")
        pick, a.take = P[int(take) - 1], take
        with open(last, "w", encoding="utf-8") as f:
            json.dump({"take": take, "districts": a.districts}, f)
    pick = order(pick, S, names)
    print(f"\nSTEP 3 of 3  Downloading into {a.out}", flush=True)
    t0 = time.time()
    size, bad, why = download(pick, I, S, names, streets, a.out, tok, a.threads)
    print(f"\n  {size[1]:,} photos, {size[0] / 1e9:.1f} GB in {clock(time.time() - t0)}" + (f", {bad:,} did not come" if bad else ""))
    if os.path.isfile(os.path.join(a.out, "photos.jsonl")):
        path, n = table(a.out)
        print(f"  {n:,} photos in the list {path}")
    if why:
        sys.exit(f"\nSTOPPED: {why.rstrip('.')}\nStart this again to go on.")
    if not bad and os.path.isfile(last):
        os.remove(last)                                 # (all here: the next start asks again)


if __name__ == "__main__":
    main()
