#!/usr/bin/env python3
"""Per-building look rules on the already-baked Vilnius photo chunks, without Blender (2026-12-11).

For each chunk it reads the chunk DAE (the full one in photo_full/ when there is one), its colour atlas
(textures/baked/<mat>.color.png) and normal atlas (<mat>.normal.png), maps every triangle back to its Pastatai_3D
building (the bake moves vertices only in z), and runs vilnius_look_rules (landmark gate first) per building:
  hit rate   the exact one from bake_stats/<chunk>.json when the bake wrote it; else a proxy: the share of the bake's
             7 sample points per triangle whose normal-atlas texel is exactly flat (the relief pass leaves misses flat),
             mapped to the colour bake's hit rate by the calibration; buildings on fallback materials: below 0.5
  colour     the median wall / roof colour from the colour atlas, mapped back to the raw bake colour (calibration)
Generator buildings go to look_gen/<chunk>.json (as the bake writes it) and are cut out of the chunk DAE. Before a DAE
is changed for the first time the full one is copied to photo_full/, so the rules can be re-run, tuned or undone.

    python scripts/vilnius_look_apply.py --calibrate            compare proxy vs exact on chunks with bake_stats
    python scripts/vilnius_look_apply.py --dry-run [--zone old_town]   counts only, nothing written
    python scripts/vilnius_look_apply.py --apply [--chunk 250_5_-2] [--redo]   write (game closed)
    python scripts/vilnius_look_apply.py --undo [--chunk ...]   put photo_full/ back, empty look_gen
"""
import argparse
import collections
import hashlib
import json
import math
import os
import re
import shutil
import sys
import time

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
import vilnius_classifier as vc  # noqa: E402
import vilnius_look_rules as vlr  # noqa: E402
import vilnius_paths as vp  # noqa: E402

OUT = vp.LOD2_OUT
PASTATAI = os.path.join(vp.ROOT, "data", "lithuania", "pastatai_3d")
STATE = os.path.join(vp.ROOT, "data", "lithuania", "look_apply_state.json")
CALIB = os.path.join(vp.ROOT, "data", "lithuania", "look_apply_calibration.json")
FLAT = np.array([128, 128, 255])
KEY_M = 0.05            # vertex match grid (the bake welds at 1 cm)
VERSION = 1


# ----------------------------------------------------------------------------------------------------------- DAE
def read_dae(path):
    """{'pos': (n,3), 'uv': (m,2), 'blocks': [(material, tri_pos (k,3), tri_uv (k,3) or None, raw dict)]}"""
    with open(path, encoding="utf-8") as f:
        txt = f.read()
    arrays = {m.group(1): m.group(2) for m in re.finditer(r'<float_array id="([^"]+)"[^>]*>([^<]*)</float_array>', txt)}
    srcs = {}
    for m in re.finditer(r'<source id="([^"]+)">\s*<float_array id="([^"]+)"', txt):
        srcs[m.group(1)] = np.array(arrays[m.group(2)].split(), np.float64)
    verts_src = {m.group(1): m.group(2) for m in
                 re.finditer(r'<vertices id="([^"]+)">\s*<input semantic="POSITION" source="#([^"]+)"', txt)}
    blocks = []
    for m in re.finditer(r'<triangles([^>]*)>(.*?)</triangles>', txt, re.S):
        attrs, body = m.group(1), m.group(2)
        mat = re.search(r'material="([^"]*)"', attrs)
        inputs = re.findall(r'<input semantic="(\w+)" source="#([^"]+)" offset="(\d+)"', body)
        stride = max(int(o) for _, _, o in inputs) + 1
        p = np.array(re.search(r'<p>([^<]*)</p>', body).group(1).split(), np.int64).reshape(-1, 3, stride)
        tri_pos = tri_uv = None
        pos_arr = uv_arr = None
        for sem, src, off in inputs:
            off = int(off)
            if sem == "VERTEX":
                pos_arr = srcs[verts_src[src]].reshape(-1, 3)
                tri_pos = p[:, :, off]
            elif sem == "TEXCOORD":
                uv_arr = srcs[src].reshape(-1, 2)
                tri_uv = p[:, :, off]
        blocks.append({"material": mat.group(1) if mat else "", "pos": pos_arr, "tri_pos": tri_pos,
                       "uv": uv_arr, "tri_uv": tri_uv, "span": m.span(), "attrs": attrs, "body": body,
                       "stride": stride, "p": p})
    return txt, blocks


def write_dae_without(txt, blocks, drop_masks, path):
    """The DAE with the triangles drop_masks[i] (bool per triangle of block i) removed; sources untouched."""
    out, last = [], 0
    for b, drop in zip(blocks, drop_masks):
        s, e = b["span"]
        out.append(txt[last:s])
        keep = b["p"][~drop]
        if len(keep) == 0:
            out.append("")      # (the whole block goes)
        else:
            attrs = re.sub(r'count="\d+"', f'count="{len(keep)}"', b["attrs"])
            body = re.sub(r'<p>[^<]*</p>', "<p>" + " ".join(map(str, keep.ravel().tolist())) + "</p>", b["body"])
            out.append(f"<triangles{attrs}>{body}</triangles>")
        last = e
    out.append(txt[last:])
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write("".join(out))
    os.replace(tmp, path)


# ----------------------------------------------------------------------------------------------------------- buildings
def chunk_of(x, y, size):
    return int(math.floor(x / size)), int(math.floor(y / size))


def load_buildings(chunks):
    """{(size, cx, cy): [(bid, verts, tris)]} for the wanted chunks (a building belongs to the chunk of its centre)."""
    want = {(int(c["size"]), c["cx"], c["cy"]) for c in chunks}
    by = collections.defaultdict(list)
    for bid, verts, tris in vlr.iter_buildings(os.path.join(PASTATAI, "meshes")):
        if len(tris) == 0:
            continue
        u, inv = np.unique(tris, return_inverse=True)
        v, t = np.asarray(verts, np.float64)[u], inv.reshape(-1, 3)
        cx, cy = float(v[:, 0].mean()), float(v[:, 1].mean())
        for size in (250, 500):
            k = (size,) + chunk_of(cx, cy, size)
            if k in want:
                by[k].append((str(bid), v, t))
    return by


# ----------------------------------------------------------------------------------------------------------- atlases
def load_png(path):
    from PIL import Image
    im = Image.open(path).convert("RGB")
    return np.asarray(im)


def sample_points(uv3):
    """The bake's 7 sample points per triangle (3 corners, centroid, 3 edge middles): (k, 7, 2)."""
    a, b, c = uv3[:, 0], uv3[:, 1], uv3[:, 2]
    return np.stack([a, b, c, (a + b + c) / 3, (a + b) / 2, (b + c) / 2, (c + a) / 2], axis=1)


def texels(img, uv):
    h, w = img.shape[:2]
    ix = np.clip((uv[..., 0] * w).astype(np.int64), 0, w - 1)
    iy = np.clip(((1.0 - uv[..., 1]) * h).astype(np.int64), 0, h - 1)      # (PNG row 0 = v 1)
    return img[iy, ix]


# ----------------------------------------------------------------------------------------------------------- chunk
def chunk_paths(c):
    tag = "250_" if c["size"] == 250 else ""
    name = f"vilnius_chunk{tag}_{c['cx']}_{c['cy']}"
    mat = f"vilnius_baked{tag}_{c['cx']}_{c['cy']}"
    return {"name": name, "mat": mat, "dae": os.path.join(OUT, f"{name}.dae"),
            "full": os.path.join(OUT, "photo_full", f"{name}.dae"),
            "color": os.path.join(OUT, "textures", "baked", f"{mat}.color.png"),
            "normal": os.path.join(OUT, "textures", "baked", f"{mat}.normal.png"),
            "stats": os.path.join(OUT, "bake_stats", f"{name}.json"),
            "gen": os.path.join(OUT, "look_gen", f"{name}.json")}


def list_chunks():
    with open(os.path.join(OUT, "chunks_manifest.json"), encoding="utf-8") as f:
        man = json.load(f)
    out = []
    for e in man.get("chunks", []):
        out.append({"size": int(e["chunk_size_m"]), "cx": int(e["chunk"][0]), "cy": int(e["chunk"][1]),
                    "zone": e.get("zone", ""), "id": f"{int(e['chunk_size_m'])}_{e['chunk'][0]}_{e['chunk'][1]}"})
    return out


def analyse(c, blds, calib):
    """Per-building facts of one chunk from its files: {bid: {...}}, plus the DAE handles for writing."""
    P = chunk_paths(c)
    src = P["full"] if os.path.isfile(P["full"]) else P["dae"]
    if not os.path.isfile(src):
        return None
    txt, blocks = read_dae(src)
    key = {}
    for bid, v, _t in blds:
        for k in map(tuple, np.round(v[:, :2] / KEY_M).astype(np.int64)):
            key.setdefault(k, set()).add(bid)
    color = load_png(P["color"]) if os.path.isfile(P["color"]) else None
    normal = load_png(P["normal"]) if os.path.isfile(P["normal"]) else None
    per = collections.defaultdict(lambda: {"tris": 0, "fallback_tris": 0, "miss": 0.0, "area": 0.0,
                                           "wall": [], "roof": [], "top": -1e9})
    owners = []
    for b in blocks:
        pos = b["pos"][b["tri_pos"]]                                   # (k, 3, 3)
        ks = np.round(pos[:, :, :2] / KEY_M).astype(np.int64)
        own = []
        for i in range(len(pos)):
            votes = collections.Counter()
            for k in map(tuple, ks[i]):
                for bid in key.get(k, ()):
                    votes[bid] += 1
            own.append(votes.most_common(1)[0][0] if votes else None)
        owners.append(own)
        baked = b["material"].startswith("vilnius_baked") and b["tri_uv"] is not None
        n = np.cross(pos[:, 1] - pos[:, 0], pos[:, 2] - pos[:, 0])
        area = 0.5 * np.linalg.norm(n, axis=1)
        nz = np.where(area > 1e-9, n[:, 2] / np.maximum(2 * area, 1e-12), 0.0)
        if baked:
            uv3 = b["uv"][b["tri_uv"]]
            sp = sample_points(uv3)
            miss = None
            if normal is not None:
                miss = (np.abs(texels(normal, sp).astype(np.int64) - FLAT).max(axis=-1) <= 1).mean(axis=1)
            col = texels(color, sp[:, 3:]) if color is not None else None
        for i, bid in enumerate(own):
            if bid is None:
                continue
            r = per[bid]
            r["tris"] += 1
            r["top"] = max(r["top"], float(pos[i, :, 2].max()))
            if not baked:
                r["fallback_tris"] += 1
                continue
            if miss is not None:
                r["miss"] += area[i] * miss[i]
            r["area"] += area[i]
            if col is not None:
                lst = r["roof"] if nz[i] > 0.3 else r["wall"]
                if len(lst) < 600:
                    lst.extend((col[i] / 255.0).tolist())
    return {"paths": P, "src": src, "txt": txt, "blocks": blocks, "owners": owners, "per": per}


def proxy_hit(r):
    if r["area"] <= 0:
        return None
    return 1.0 - r["miss"] / r["area"]


def apply_calib(hit_proxy, hexcol, calib, kind="wall"):
    h = hit_proxy
    if h is not None and calib.get("hit"):
        a, b = calib["hit"]
        h = float(min(1.0, max(0.0, a * h + b)))
    col = hexcol
    cm = calib.get(kind)
    if col is not None and cm:
        rgb = np.array([int(col[i:i + 2], 16) / 255.0 for i in (1, 3, 5)])
        rgb = np.clip(np.array(cm[0]) * rgb + np.array(cm[1]), 0, 1)
        col = "#%02x%02x%02x" % tuple(int(round(255 * x)) for x in rgb)
    return h, col


def decide(c, an, blds, meta, calib, exact):
    """The bake's look-rule decision for each building of the chunk: (gen records, gen bids, rule counts)."""
    recs, gen, cnt = [], set(), collections.Counter()
    src_by = {bid: (v, t) for bid, v, t in blds}
    for bid, r in an["per"].items():
        v, t = src_by[bid]
        info = meta.get(bid, {})
        lat, lon = float(info.get("lat", vc.ORIGIN_LAT)), float(info.get("lon", vc.ORIGIN_LON))
        mt = vlr.metrics(v, t)
        ring = vlr.base_ring(v, t)
        if ring is None or len(ring) < 3:
            ring = vlr.rect_ring(v[:, :2])
        mt["gate"] = vlr.gate(bid, v, t, mt, ring)
        ex = exact.get(bid)
        if ex is not None:
            hit, wall_hex, roof_hex = ex.get("hit"), ex.get("wall_hex"), ex.get("roof_hex")
            fallback = ex.get("fallback")
        else:
            fallback = r["fallback_tris"] > 0 and r["area"] == 0
            hit, wall_hex = apply_calib(proxy_hit(r), vlr.median_colour(r["wall"]), calib, "wall")
            _, roof_hex = apply_calib(None, vlr.median_colour(r["roof"]), calib, "roof")
            if fallback:
                hit = 0.0 if hit is None else min(hit, 0.49)
        if fallback and ex is None:
            cnt[("fallback", -1)] += 1
        look, rule = vlr.choose(mt, vc.classify_district(lat, lon), hit=(0.0 if hit is None else hit))
        cnt[(look, rule)] += 1
        if look != "gen":
            continue
        if wall_hex is None and (hit or 0.0) > 0.3:
            continue
        dz = r["top"] - float(v[:, 2].max())          # (the bake seated the building by dz: tops line up)
        zmin = float(v[:, 2].min())
        zs = v[:, 2] + dz
        roof_z = [v[i, 2] + dz for tri in t for i in tri if min(v[k, 2] for k in tri) > zmin + 1.5]
        top_z = float(zs.max())
        eave_z = float(min(roof_z)) if (mt["pitched"] and roof_z) else top_z
        rla, rlo = vc.local_m_to_latlon(ring[:, 0], ring[:, 1])
        gen.add(bid)
        recs.append({"bid": bid, "lat": lat, "lon": lon, "rule": rule, "hit": None if hit is None else round(hit, 3),
                     "ring": [[round(float(a), 7), round(float(b), 7)] for a, b in zip(rla, rlo)],
                     "ground_z": float(zmin + dz), "eave_z": eave_z, "top_z": top_z, "pitched": bool(mt["pitched"]),
                     "roof_shape": "gabled" if mt["R"] >= 0.85 else "hipped", "wall_hex": wall_hex,
                     "roof_hex": roof_hex, "source": "look_apply",
                     "metrics": {k: (round(x, 3) if isinstance(x, float) else x) for k, x in mt.items() if k != "gate"}})
    return recs, gen, cnt


# ----------------------------------------------------------------------------------------------------------- modes
def rules_hash():
    h = hashlib.sha1()
    for p in (os.path.join(SCRIPT_DIR, "vilnius_look_rules.py"), os.path.abspath(__file__),
              vlr._data_path("BNE_VILNIUS_OSM_LANDMARKS", "vilnius_osm_landmarks.json"),
              vlr._data_path("BNE_VILNIUS_LOOK_OVERRIDES", "look_overrides.json"), CALIB):
        if os.path.isfile(p):
            with open(p, "rb") as f:
                h.update(f.read())
    return h.hexdigest()[:12]


def load_json(p, default):
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def calibrate(chunks, by, meta):
    """Proxy hit / colour vs the exact bake_stats values, on every chunk that has bake_stats; fits the maps."""
    hx, hy, cols = [], [], {"wall": ([], []), "roof": ([], [])}
    n_ch = 0
    for c in chunks:
        P = chunk_paths(c)
        st = load_json(P["stats"], None)
        if not st:
            continue
        an = analyse(c, by.get((c["size"], c["cx"], c["cy"]), []), {})
        if an is None:
            continue
        n_ch += 1
        for b in st["buildings"]:
            r = an["per"].get(b["bid"])
            if r is None or b.get("hit") is None:
                continue
            ph = proxy_hit(r)
            if ph is not None and not b.get("fallback"):
                hx.append(ph)
                hy.append(b["hit"])
            for kind in ("wall", "roof"):
                pc, ec = vlr.median_colour(r[kind]), b.get(f"{kind}_hex")
                if pc and ec:
                    cols[kind][0].append([int(pc[i:i + 2], 16) for i in (1, 3, 5)])
                    cols[kind][1].append([int(ec[i:i + 2], 16) for i in (1, 3, 5)])
    if not hx:
        print("calibration: no chunk with bake_stats/ yet: bake a few reference chunks first")
        return None
    hx, hy = np.array(hx), np.array(hy)
    a, b = np.polyfit(hx, hy, 1)
    pred = np.clip(a * hx + b, 0, 1)
    err = np.abs(pred - hy)
    out = {"chunks": n_ch, "buildings": int(len(hx)), "hit": [float(a), float(b)],
           "hit_mae": float(err.mean()), "hit_p90_err": float(np.percentile(err, 90))}
    for lim in (0.55, 0.60):
        exact_gen, proxy_gen = hy < lim, pred < lim
        out[f"agree_at_{lim}"] = float((exact_gen == proxy_gen).mean())
        out[f"false_gen_at_{lim}"] = int((proxy_gen & ~exact_gen).sum())
        out[f"missed_gen_at_{lim}"] = int((~proxy_gen & exact_gen).sum())
    for kind, (pc, ec) in cols.items():
        if len(pc) < 10:
            continue
        pc, ec = np.array(pc) / 255.0, np.array(ec) / 255.0
        g, o = [], []
        for ch in range(3):
            s_, i_ = np.polyfit(pc[:, ch], ec[:, ch], 1)
            g.append(float(s_))
            o.append(float(i_))
        fit = np.clip(np.array(g) * pc + np.array(o), 0, 1)
        out[kind] = [g, o]
        out[f"{kind}_err_raw_png"] = float(np.abs(pc - ec).mean() * 255)
        out[f"{kind}_err_fitted"] = float(np.abs(fit - ec).mean() * 255)
        out[f"{kind}_n"] = int(len(pc))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--calibrate", action="store_true")
    g.add_argument("--dry-run", action="store_true")
    g.add_argument("--apply", action="store_true")
    g.add_argument("--undo", action="store_true")
    ap.add_argument("--chunk", action="append", default=[], help="250_5_-2 / 500_1_2 (repeat)")
    ap.add_argument("--zone", action="append", default=[])
    ap.add_argument("--redo", action="store_true", help="also chunks already done with the same rules")
    ap.add_argument("--report", default=None, help="csv of every building's decision (dry run / apply)")
    a = ap.parse_args()

    chunks = list_chunks()
    if a.chunk:
        chunks = [c for c in chunks if c["id"] in set(a.chunk)]
    if a.zone:
        chunks = [c for c in chunks if c["zone"] in set(a.zone)]
    print(f"{len(chunks)} chunk(s)", flush=True)

    if a.undo:
        for c in chunks:
            P = chunk_paths(c)
            if os.path.isfile(P["full"]):
                shutil.copy2(P["full"], P["dae"])
                with open(P["gen"], "w", encoding="utf-8") as f:
                    json.dump({"chunk": P["name"], "rules": False, "buildings": []}, f)
                print(f"  {c['id']}: full photo chunk back")
        st = load_json(STATE, {"chunks": {}})
        for c in chunks:
            st["chunks"].pop(c["id"], None)
        with open(STATE, "w", encoding="utf-8") as f:
            json.dump(st, f, indent=1)
        return

    t0 = time.time()
    with open(os.path.join(PASTATAI, "metadata.json"), encoding="utf-8") as f:
        meta = json.load(f)
    by = load_buildings(chunks)
    print(f"buildings loaded in {time.time() - t0:.0f} s", flush=True)

    if a.calibrate:
        out = calibrate(chunks, by, meta)
        if out:
            print(json.dumps(out, indent=1))
            with open(CALIB, "w", encoding="utf-8") as f:
                json.dump(out, f, indent=1)
            print(f"-> {CALIB}")
        return

    calib = load_json(CALIB, {})
    if not calib:
        print("WARNING: no look_apply_calibration.json: raw proxy hit rates and atlas colours are used")
    rh = rules_hash()
    st = load_json(STATE, {"version": VERSION, "chunks": {}})
    totals = collections.Counter()
    rows = []
    for i, c in enumerate(chunks, 1):
        if a.apply and not a.redo and st["chunks"].get(c["id"], {}).get("rules") == rh:
            continue
        blds = by.get((c["size"], c["cx"], c["cy"]), [])
        try:
            an = analyse(c, blds, calib)
            if an is None:
                continue
            P = an["paths"]
            exact = {b["bid"]: b for b in load_json(P["stats"], {}).get("buildings", [])}
            recs, gen, cnt = decide(c, an, blds, meta, calib, exact)
            prev = load_json(P["gen"], {}).get("buildings", [])
            if an["src"] == P["dae"] and prev:
                # (stripped by an earlier rules bake and no full copy: those buildings are not in the DAE; keep them)
                have = set(an["per"])
                carried = [r for r in prev if r["bid"] not in have and r["bid"] not in gen]
                recs += carried
                cnt[("carried", 0)] += len(carried)
            n_all = sum(len(b["p"]) for b in an["blocks"])
            drops = [np.array([o in gen for o in own], bool) for own in an["owners"]]
            if sum(int(d.sum()) for d in drops) >= n_all:      # (never an empty chunk: they all stay photo)
                recs, gen = [r for r in recs if r.get("source") != "look_apply"], set()
                drops = [np.zeros(len(own), bool) for own in an["owners"]]
            totals.update({f"{l} {r}": n for (l, r), n in cnt.items()})
            for r in recs:
                rows.append({"chunk": c["id"], "zone": c["zone"], "bid": r["bid"], "rule": r["rule"], "hit": r["hit"],
                             "wall_hex": r["wall_hex"]})
            if a.apply:
                if not os.path.isfile(P["full"]):
                    os.makedirs(os.path.dirname(P["full"]), exist_ok=True)
                    shutil.copy2(P["dae"], P["full"])
                write_dae_without(an["txt"], an["blocks"], drops, P["dae"])
                os.makedirs(os.path.dirname(P["gen"]), exist_ok=True)
                with open(P["gen"] + ".tmp", "w", encoding="utf-8") as f:
                    json.dump({"chunk": P["name"], "rules": True, "source": "look_apply", "buildings": recs}, f)
                os.replace(P["gen"] + ".tmp", P["gen"])
                st["chunks"][c["id"]] = {"rules": rh, "gen": len(recs), "at": time.strftime("%Y-%m-%dT%H:%M:%S")}
                with open(STATE + ".tmp", "w", encoding="utf-8") as f:
                    json.dump(st, f, indent=1)
                os.replace(STATE + ".tmp", STATE)
            print(f"[{i}/{len(chunks)}] {c['id']} ({c['zone']}): {len(an['per'])} bldgs, {len(gen)} to generator"
                  + ("" if a.apply else " (dry run)"), flush=True)
        except Exception as ex:  # noqa: BLE001
            print(f"[{i}/{len(chunks)}] {c['id']} FAILED: {ex!r}", flush=True)
    print("\nrules:", ", ".join(f"{k} {n}" for k, n in sorted(totals.items())))
    print(f"done in {time.time() - t0:.0f} s")
    if a.report and rows:
        import csv
        with open(a.report, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
