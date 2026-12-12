#!/usr/bin/env python3
"""qc_lt_signs.py: hard-fail quality gates for the Vilnius KET signs (Pass 3).

    python scripts/qc_lt_signs.py --assets <mod .../beamngEarth/lt_signs> [--mapillary data/lithuania/city]
    python scripts/qc_lt_signs.py --full-city ...      [--roads <vilnius_qc_roads.json>] [--png <dir>]  (Step 3: placement gates)

Asset gate (exit 1 on any failure):
  - exactly one material in lt_signs/main.materials.json (bne_lt_signs), doubleSided never true
  - every .dae binds only bne_lt_signs; Colmesh only on posts / frames / the cantilever, none on plates or clamps
  - 0 inverted faces: each triangle's stored normal agrees with its winding (and the Blender check file, if any)
  - the four 4096 x 4096 PNG maps exist; every sign cell has non-zero colour variance
  - every drawn text box keeps >= 4 px from its cell's drawing edge
With --mapillary: the share of Mapillary sign detections the catalogue maps (warning under 90 %).
"""
import argparse
import csv
import json
import os
import re
import sys

import numpy as np

MAT = "bne_lt_signs"
MOUNT_COL = re.compile(r"^bne_lts_(post_|frame_|cantilever|gantry)")
MAPS = ("lt_signs_albedo.png", "lt_signs_normal.png", "lt_signs_roughness.png", "lt_signs_metallic.png")
TEXT_MARGIN_PX = 4
# Mapillary values another sign system draws (kept on purpose, so not counted against the catalogue's coverage)
OTHER_SYSTEMS = {"information--general-directions--g1": "dirsigns", "information--highway-interchange--g1":
                 "highwaysigns"}


def _floats(xml, sid):
    m = re.search(r'<float_array id="%s-a"[^>]*>([^<]*)</float_array>' % re.escape(sid), xml)
    return np.array(m.group(1).split(), np.float64) if m else np.zeros(0)


def check_dae(path):
    errs = []
    xml = open(path, encoding="utf-8").read()
    name = os.path.basename(path)[:-4]
    mats = set(re.findall(r'<material id="([^"]+)-mat"', xml))
    if mats != {MAT}:
        errs.append("materials %s (want only %s)" % (sorted(mats), MAT))
    has_col = "Colmesh_" in xml
    want_col = bool(MOUNT_COL.match(name))
    if has_col != want_col:
        errs.append("collision %s (want %s)" % ("present" if has_col else "missing", "Colmesh" if want_col else "none"))
    inverted = 0
    for gid in re.findall(r'<geometry id="([^"]+)">', xml):
        p = _floats(xml, gid + "-p").reshape(-1, 3)
        n = _floats(xml, gid + "-n").reshape(-1, 3)
        body = xml[xml.index('<geometry id="%s">' % gid):]
        body = body[:body.index("</geometry>")]
        for blk in re.findall(r"<p>([^<]*)</p>", body):
            t = np.array(blk.split(), np.int64).reshape(-1, 3)
            if not len(t):
                continue
            fn = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
            ok = np.linalg.norm(fn, axis=1) > 1e-12
            inverted += int(((np.einsum("ij,ij->i", fn, n[t[:, 0]]) <= 0) & ok).sum())
    if inverted:
        errs.append("%d inverted faces" % inverted)
    if "<node id=\"base00\"" not in xml or "start01" not in xml:
        errs.append("missing base00/start01 nodes")
    return errs


def asset_gate(d):
    fails, warns = [], []
    mp = os.path.join(d, "main.materials.json")
    mats = json.load(open(mp, encoding="utf-8")) if os.path.exists(mp) else {}
    if list(mats) != [MAT]:
        fails.append("main.materials.json: materials %s (want exactly %s)" % (list(mats), MAT))
    for k, v in mats.items():
        if v.get("doubleSided"):
            fails.append("material %s is doubleSided" % k)
    daes = sorted(f for f in os.listdir(d) if f.endswith(".dae"))
    if not daes:
        fails.append("no .dae files")
    for f in daes:
        for e in check_dae(os.path.join(d, f)):
            fails.append("%s: %s" % (f, e))
    bc = os.path.join(d, "lt_signs_bpy_check.json")
    if os.path.exists(bc):
        for k, v in json.load(open(bc)).items():
            if v.get("winding_mismatch"):
                fails.append("%s: Blender found %d inverted faces" % (k, v["winding_mismatch"]))
    from PIL import Image
    alb = None
    for m in MAPS:
        p = os.path.join(d, m)
        if not os.path.exists(p):
            fails.append("missing %s" % m)
            continue
        im = Image.open(p)
        if im.size != (4096, 4096):
            fails.append("%s is %s, want 4096x4096" % (m, im.size))
        if m == MAPS[0]:
            alb = np.asarray(im.convert("RGB"), np.float32)
    lay = json.load(open(os.path.join(d, "lt_signs_layout.json"), encoding="utf-8"))["cells"]
    for k, c in lay.items():
        x, y, w, h = c["rect_px"]
        if alb is not None and float(alb[y:y + h, x:x + w].std()) <= 0.0:
            fails.append("cell %s has zero colour variance" % k)
        for b in c.get("text_boxes", []):
            m = min(b[0] - x, b[1] - y, x + w - b[2], y + h - b[3])
            if m < TEXT_MARGIN_PX:
                fails.append("cell %s: text %.1f px from its edge (< %d)" % (k, m, TEXT_MARGIN_PX))
        want = ["%s_r" % k, "%s_l" % k] if c.get("role") == "blade" else [k]
        for wk in (want if c.get("role") != "aux" else []):
            if not os.path.exists(os.path.join(d, "bne_lts_%s.dae" % wk)):
                fails.append("cell %s has no shape bne_lts_%s.dae" % (k, wk))
    return fails, warns, len(daes), len(lay)


def coverage(city, d):
    lay = json.load(open(os.path.join(d, "lt_signs_layout.json"), encoding="utf-8"))["cells"]
    mapped = {v for c in lay.values() for v in c.get("mly", [])}
    tot = hit = 0
    top_missing = []
    with open(os.path.join(city, "mapillary_values.csv"), encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["layer"] != "signs":
                continue
            n = int(r["count"])
            if r["value"] in OTHER_SYSTEMS:
                continue
            tot += n
            if r["value"] in mapped:
                hit += n
            elif int(r["rank"]) <= 80:
                top_missing.append((r["value"], n))
    return hit, tot, top_missing


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--assets")
    ap.add_argument("--mapillary", help="the data/lithuania/city folder (coverage report)")
    ap.add_argument("--full-city", action="store_true")
    ap.add_argument("--roads", help="the QC road / pole extract (default data/lithuania/city/vilnius_qc_roads.json)")
    ap.add_argument("--png", help="folder for the 2D QA PNGs (default tmp/previews/lt_signs)")
    a = ap.parse_args(argv)
    rc = 0
    if a.full_city:
        import qc_lt_signs_city
        repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        if not os.path.isdir(os.path.join(repo, "server")):          # the outer scripts\ copy: the repo is beside it
            repo = os.path.join(repo, "BeamNG.Earth")
        roads = a.roads or os.path.join(os.path.dirname(repo), "data", "lithuania", "city", "vilnius_qc_roads.json")
        png = a.png or os.path.join(repo, "tmp", "previews", "lt_signs")
        rc = max(rc, qc_lt_signs_city.run(roads, png, os.path.join(png, "step3_report.json")))
    if a.assets:
        fails, warns, nd, nc = asset_gate(a.assets)
        print("[qc lt signs] assets: %d shapes, %d atlas cells" % (nd, nc))
        for f in fails:
            print("  FAIL", f)
        for w in warns:
            print("  warn", w)
        if a.mapillary:
            hit, tot, miss = coverage(a.mapillary, a.assets)
            share = 100.0 * hit / max(tot, 1)
            print("[qc lt signs] Mapillary coverage: %d of %d sign detections (%.1f%%) map to a modelled sign (direction boards left to dirsigns / highwaysigns)"
                  % (hit, tot, share))
            if miss:
                print("  top-80 values not modelled: " + ", ".join("%s (%d)" % m for m in miss))
            if share < 90:
                print("  warn: coverage under 90%")
        print("[qc lt signs] asset gate %s" % ("PASSED" if not fails else "FAILED (%d)" % len(fails)))
        rc = rc or (1 if fails else 0)
    return rc


if __name__ == "__main__":
    sys.exit(main())
