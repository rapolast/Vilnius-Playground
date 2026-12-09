"""The Vilnius car mix for BeamNG's traffic, from Regitra's open vehicle register (no API key).

Downloads Regitra's open fleet data (www.regitra.lt/atvduom/Atviri_TP_parko_duomenys.zip, every registered vehicle:
make, municipality, ...), counts the cars and vans registered in Vilnius city by the make's origin, and turns that
into weights for BeamNG's own fictional brands (ETK for the German makes, Hirochi / Ibishu for the Japanese, Cherrier
for the French ...). Written to:
  data\\lithuania\\traffic\\vilnius_fleet.json                       (the counts)
  <unpacked mod>\\vilnius_traffic\\vilnius_fleet.json               (what vilniustraffic.lua reads in the game)
The game's traffic pool is drawn again at the next traffic start (restart the game or toggle traffic).

    python tools_vilnius_fleet.py [--refresh] [--zip path]
"""
import argparse
import collections
import csv
import io
import json
import os
import sys
import time
import urllib.request
import zipfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "scripts"))
import vilnius_paths as vp  # noqa: E402

URL = "https://www.regitra.lt/atvduom/Atviri_TP_parko_duomenys.zip"
OUT_DIR = os.path.join(vp.DATA_LT, "traffic")
ZIP_PATH = os.path.join(OUT_DIR, "Atviri_TP_parko_duomenys.zip")
GAME_JSON = os.path.join(vp.UNPACKED_MOD, "vilnius_traffic", "vilnius_fleet.json")
MAX_AGE_DAYS = 30

# The real makes by where the cars come from (lower case, as Regitra writes them upper case)
ORIGIN = {
    "germany": "volkswagen vw audi bmw mercedes-benz mercedes opel porsche skoda škoda seat cupra smart mini man",
    "japan": "toyota lexus nissan honda mazda mitsubishi subaru suzuki infiniti isuzu daihatsu hyundai kia ssangyong "
             "genesis byd mg chery geely",          # (the Korean and Chinese makes: BeamNG's Asian brands too)
    "france": "peugeot citroen citroën renault dacia ds alpine",
    "usa": "ford chevrolet chrysler dodge jeep tesla cadillac lincoln gmc buick ram",
    "italy": "fiat alfa romeo lancia iveco abarth maserati ferrari lamborghini",
    "sweden": "volvo saab polestar",
}
MIN_BRAND_W = 0.12    # every brand keeps a little (the vans and pick-ups are American brands in BeamNG)
# BeamNG's brands by the origin they stand in for (vilniustraffic.lua weights each brand by its origin's share)
BEAMNG_BRANDS = {
    "germany": ["ETK"],
    "sweden": ["ETK"],
    "japan": ["Hirochi", "Ibishu"],
    "france": ["Cherrier"],
    "usa": ["Bruckell", "Gavril", "Soliad", "Burnside"],
    "italy": ["Civetta", "Autobello"],
}


def log(*a):
    print(*a, flush=True)


def _origin_of(make):
    m = (make or "").strip().lower()
    if not m:
        return "other"
    for origin, names in ORIGIN.items():
        for n in names.split():
            if m == n or m.startswith(n + " ") or m.startswith(n + "-"):
                return origin
    if m.startswith("alfa"):
        return "italy"
    return "other"


def download(path, refresh=False):
    if os.path.isfile(path) and not refresh and time.time() - os.path.getmtime(path) < MAX_AGE_DAYS * 86400:
        log(f"[fleet] using {path} ({os.path.getsize(path) / 1e6:.0f} MB, under {MAX_AGE_DAYS} days old)")
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    log(f"[fleet] downloading {URL} ...")
    req = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Vilnius-BeamNG/1.0"})
    tmp = path + ".part"
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
        got, t0 = 0, time.time()
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            f.write(b)
            got += len(b)
            if time.time() - t0 > 2:
                print(f"\r[fleet]   {got / 1e6:.0f} MB", end="", flush=True)
                t0 = time.time()
    print()
    os.replace(tmp, path)
    return path


def _col(fields, *names):
    up = {f.upper().strip(): f for f in fields}
    for n in names:
        for k, f in up.items():
            if k == n or n in k:
                return f
    return None


def count(zip_path):
    """{origin: n}, {make: n}, vans, cars, fields used: Vilnius city's passenger cars (M1) and vans (N1)."""
    by_origin, by_make = collections.Counter(), collections.Counter()
    cars = vans = rows = 0
    with zipfile.ZipFile(zip_path) as z:
        name = max((i for i in z.infolist() if i.filename.lower().endswith((".csv", ".txt"))), key=lambda i: i.file_size)
        log(f"[fleet] reading {name.filename} ({name.file_size / 1e6:.0f} MB)")
        with z.open(name) as raw:
            head = raw.read(65536)
        enc = "utf-8-sig"
        try:
            head.decode(enc)
        except UnicodeDecodeError:
            enc = "cp1257"
        first = head.decode(enc, errors="replace").splitlines()[0]
        delim = max(";,\t|", key=first.count)
        with z.open(name) as raw:
            rd = csv.DictReader(io.TextIOWrapper(raw, encoding=enc, errors="replace", newline=""), delimiter=delim)
            f_make = _col(rd.fieldnames, "MARKE", "MARK")
            f_mun = _col(rd.fieldnames, "SAVIVALDYBE", "SAVIVALD")
            f_cat = _col(rd.fieldnames, "KATEGORIJA", "KATEG", "KLASE")
            if not (f_make and f_mun):
                raise SystemExit(f"[fleet] unexpected columns: {rd.fieldnames}")
            log(f"[fleet] columns: make={f_make} municipality={f_mun} category={f_cat}")
            for r in rd:
                rows += 1
                mun = (r.get(f_mun) or "").lower()
                if "vilniaus m" not in mun:           # (Vilnius city, not Vilnius district)
                    continue
                cat = (r.get(f_cat) or "").upper() if f_cat else "M1"
                if cat.startswith("M1"):
                    cars += 1
                elif cat.startswith("N1"):
                    vans += 1
                else:
                    continue
                make = (r.get(f_make) or "").strip()
                by_make[make.upper()] += 1
                by_origin[_origin_of(make)] += 1
    log(f"[fleet] {rows} vehicles in the register; Vilnius city: {cars} cars, {vans} vans")
    return by_origin, by_make, cars, vans


def weights(by_origin, vans, cars):
    """The game's weights: {brand: weight} (each origin's share split over its stand-in brands), other, truck."""
    total = max(1, sum(by_origin.values()))
    brand = collections.defaultdict(float)
    for origin, n in by_origin.items():
        names = BEAMNG_BRANDS.get(origin)
        if not names:
            continue
        for b in names:
            brand[b] += n / total / len(names)
    top = max(brand.values()) if brand else 1.0
    out = {b: round(max(MIN_BRAND_W, w / top), 4) for b, w in sorted(brand.items())}
    van_share = vans / max(1, cars + vans)
    # (stock BeamNG.Earth: trucks 0.6 of cars; 0.6 stands for a ~10% van share, scaled from the real one)
    truck = round(min(1.0, max(0.25, 0.6 * van_share / 0.10)), 3)
    return out, round(by_origin.get("other", 0) / total / max(1e-6, top), 4), truck, van_share


def main():
    ap = argparse.ArgumentParser(description="Vilnius car mix for BeamNG traffic (Regitra open data)")
    ap.add_argument("--refresh", action="store_true", help="download again even if the copy is recent")
    ap.add_argument("--zip", default="", help="use this Regitra zip instead of downloading")
    args = ap.parse_args()
    zp = args.zip or download(ZIP_PATH, args.refresh)
    by_origin, by_make, cars, vans = count(zp)
    if cars + vans == 0:
        raise SystemExit("[fleet] no Vilnius city vehicles found (municipality names changed?)")
    brand_w, other_w, truck_w, van_share = weights(by_origin, vans, cars)
    total = sum(by_origin.values())
    doc = {
        "version": 1, "source": URL, "made": time.strftime("%Y-%m-%d"),
        "cars": cars, "vans": vans, "van_share": round(van_share, 4),
        "origin_share": {k: round(v / total, 4) for k, v in by_origin.most_common()},
        "top_makes": dict(by_make.most_common(25)),
        "brand_weights": brand_w, "other_weight": max(0.05, other_w), "truck_weight": truck_w,
    }
    os.makedirs(OUT_DIR, exist_ok=True)
    for p in (os.path.join(OUT_DIR, "vilnius_fleet.json"), GAME_JSON):
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p + ".tmp", "w", encoding="utf-8") as f:
            json.dump(doc, f, indent=1, ensure_ascii=False)
        os.replace(p + ".tmp", p)
        log(f"[fleet] wrote {p}")
    log("[fleet] where Vilnius cars come from:")
    for k, v in doc["origin_share"].items():
        log(f"[fleet]   {k:8s} {v * 100:5.1f}%")
    log("[fleet] top makes: " + ", ".join(f"{m} {n}" for m, n in list(by_make.most_common(10))))
    log(f"[fleet] game weights: {brand_w}  other={doc['other_weight']}  trucks/vans={truck_w}")
    log("[fleet] Restart the game (or turn traffic off and on) to draw the new traffic pool.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
