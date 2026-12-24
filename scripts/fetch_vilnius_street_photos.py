#!/usr/bin/env python3
"""A small batch of Mapillary street photos along the facade test route, to read true wall colours from.

Route: Rotuses a. - Didzioji g. - Pilies g. (the four Old Town test chunks) and the side streets off it. Every ~12 m the
best few photos are taken: looking at the houses rather than down the street, or panoramas; by day, April to October,
the newer the better. Written to data\\lithuania\\city\\street_photos\\ as <id>.jpg + photos.json (position, heading,
camera, date, author's sequence). A photo on disk is not fetched again.

The token comes only from the MAPILLARY_TOKEN environment variable, as for fetch_vilnius_mapillary.py, and is never
written or printed. Photos: (c) Mapillary contributors, CC BY-SA 4.0 (faces and number plates are blurred by Mapillary).

    venv\\Scripts\\python.exe BeamNG.Earth\\scripts\\fetch_vilnius_street_photos.py [--max 160]
"""
import argparse
import json
import math
import os
import sys
import time
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fetch_vilnius_mapillary as fm  # noqa: E402
from vilnius_facade_progress import Progress  # noqa: E402

OUT = os.path.join(fm.CITY_DIR, "street_photos")
ROUTES = {          # lat, lon
    "didzioji-pilies": [(54.67862, 25.28696), (54.67926, 25.28739), (54.67995, 25.28826), (54.68068, 25.28867),
        (54.68145, 25.28916), (54.68241, 25.28916), (54.68311, 25.28910), (54.68372, 25.28943)],
    "stikliu-sv-jono": [(54.68241, 25.28916), (54.68234, 25.28842), (54.68208, 25.28761)],
    "savicius-side": [(54.68145, 25.28916), (54.68109, 25.28971), (54.68073, 25.29028)],
    "rotuse-east": [(54.67826, 25.28745), (54.67916, 25.28783), (54.67926, 25.28896), (54.67936, 25.28989)],
}
STEP_M, NEAR_M, PER_STEP = 12.0, 9.0, 3
FIELDS = ("id,computed_geometry,geometry,computed_compass_angle,compass_angle,computed_altitude,computed_rotation,"
          "camera_parameters,camera_type,captured_at,width,height,is_pano,sequence,thumb_2048_url")
KY = 111320.0
KX = KY * math.cos(math.radians(54.68))


def stations():
    for name, line in ROUTES.items():
        for (la, lo), (lb, lp) in zip(line[:-1], line[1:]):
            dx, dy = (lp - lo) * KX, (lb - la) * KY
            L = math.hypot(dx, dy)
            for i in range(max(1, int(L // STEP_M))):
                t = (i + .5) * STEP_M / L
                if t < 1:
                    yield name, la + (lb - la) * t, lo + (lp - lo) * t, math.degrees(math.atan2(dx, dy)) % 360


def score(im, heading):
    """Higher is better; None: not usable."""
    if not im.get("thumb_2048_url"):
        return None
    t = time.gmtime(im.get("captured_at", 0) / 1000)
    s = min(t.tm_year - 2012, 14) * .12
    s += .6 if 4 <= t.tm_mon <= 10 else 0
    s += .6 if 7 <= t.tm_hour <= 15 else -.8                             # (UTC: about 9 to 18 in Vilnius)
    if im.get("is_pano"):
        return s + 1.6
    a = im.get("computed_compass_angle", im.get("compass_angle"))
    if a is None:
        return None
    side = abs(math.sin(math.radians(a - heading)))                      # 1: straight at the houses
    return s + 1.5 * side


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--max", type=int, default=160, help="at most this many photos (about 0.6 MB each)")
    a = ap.parse_args()
    try:
        tok = fm._token()
    except fm.TokenError as e:
        sys.exit(str(e))
    os.makedirs(OUT, exist_ok=True)
    chosen, st = {}, list(stations())
    print(f"STEP 1 of 2  Looking for photos at {len(st)} places along the route", flush=True)
    with Progress(len(st)) as bar:
        bar.start("searching")
        for i, (name, la, lo, head) in enumerate(st):
            d_la, d_lo = NEAR_M / KY, NEAR_M / KX
            q = urllib.parse.urlencode({"fields": FIELDS, "limit": 200,
                                        "bbox": f"{lo - d_lo:.6f},{la - d_la:.6f},{lo + d_lo:.6f},{la + d_la:.6f}"})
            try:
                raw = fm._get("https://graph.mapillary.com/images?" + q, tok)
            except (fm.TokenError, RuntimeError) as e:
                if isinstance(e, fm.TokenError):
                    sys.exit(str(e))
                bar.done(f"place {i + 1} skipped: {e}")
                continue
            got = [(score(im, head), im) for im in (json.loads(raw).get("data", []) if raw else [])]
            got = sorted((g for g in got if g[0] is not None), key=lambda g: -g[0])
            n, seqs = 0, set()
            for s, im in got:
                if n >= PER_STEP:
                    break
                if im["id"] in chosen or im.get("sequence") in seqs:         # (another day or camera each time)
                    continue
                im.update(route=name, street_heading=round(head, 1), score=round(s, 2))
                chosen[im["id"]] = im
                seqs.add(im.get("sequence"))
                n += 1
            bar.start(f"places searched, {len(chosen)} photos picked")
            bar.done(f"places searched, {len(chosen)} photos picked" if (i + 1) % 20 == 0 or i + 1 == len(st) else None)
    pick = sorted(chosen.values(), key=lambda im: -im["score"])[:a.max]
    done = []
    print(f"STEP 2 of 2  Downloading {len(pick)} photos (the ones already here are kept)", flush=True)
    with Progress(len(pick)) as bar:
        bar.start("photos")
        for i, im in enumerate(pick):
            p = os.path.join(OUT, im["id"] + ".jpg")
            url = im.pop("thumb_2048_url")
            if not os.path.isfile(p):
                try:
                    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": fm.UA}), timeout=60) as r:
                        data = r.read()
                    with open(p + ".tmp", "wb") as f:
                        f.write(data)
                    os.replace(p + ".tmp", p)
                except OSError as e:
                    bar.done(f"photo {im['id']} skipped: {e}")
                    continue
            done.append(im)
            bar.done("photos downloaded" if (i + 1) % 40 == 0 or i + 1 == len(pick) else None)
    with open(os.path.join(OUT, "photos.json"), "w", encoding="utf-8") as f:
        json.dump({"source": "Mapillary contributors, CC BY-SA 4.0", "photos": done}, f, indent=1)
    print(f"Done: {len(done)} photos in {OUT}")


if __name__ == "__main__":
    main()
