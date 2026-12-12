#!/usr/bin/env python3
"""Memory budget gate for the Vilnius build (round50_ram_opt, 2026-12-12; plan_ram_step1.md Step 2).

Checks (each PASS / FAIL / PENDING; PENDING = needs a server start or a drive first, not a failure):
  kit_dds        lt_props + vilnius_ads materials (repo and unpacked mod) point at DDS only; each DDS valid, with mips
  threedmr_dds   three_dmr.materials.json (the landmark models): no PNG colour maps, one file per distinct image
  chunk_mats     every material named by an active chunk DAE is defined; no material points at a missing file
  cdae_cache     how many chunk .cdae engine caches are older than their DAE (info: first loads re-parse the XML)
  lua_stream     vilniuslod2.lua driven offline (tools/qc_lod2_stream_sim.lua, needs luajit/lua): no orphan objects,
                 chunk objects bounded
  server_rss     newest server log with >= MIN_TILES road tiles: peak <= limit, road-tile process <= ROAD_MAX_MB
  game_rss       the game's own memory (gamemem lines in the server log), info
The Colmesh gate of the first plan is left out: the chunks carry no collision (plan_ram_step1.md section 3).

Usage: python scripts\\qc_memory_budget.py [--mod <unpacked beamng_earth>] [--logs <logs dir>] [--json out.json]
       [--lua <luajit.exe>] [--log <one server log>]
Exit code 1 when any check FAILs.
"""
import argparse
import glob
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
ROOT = os.path.dirname(REPO)
SHAPES = ("levels", "beamng_earth", "art", "shapes")
KIT_DIRS = (("beamngEarth", "lt_props"), ("beamngEarth", "vilnius_ads"))
MIN_TILES = 50
ROAD_MAX_MB = 1500.0
LIMIT_MB_DEFAULT = 5382.0


def _default_mod():
    for cand in (os.environ.get("BNE_BEAMNG_USER_DIR"),
                 os.path.join(os.path.dirname(ROOT), "beamNG.drive.mods", "current")):
        if cand and os.path.isdir(os.path.join(cand, "mods", "unpacked", "beamng_earth")):
            return os.path.join(cand, "mods", "unpacked", "beamng_earth")
    return None


def dds_info(path):
    """(w, h, mips, fmt) of a DDS (fmt: FourCC or DXGI number), or None."""
    try:
        with open(path, "rb") as f:
            h = f.read(148)
    except OSError:
        return None
    if h[:4] != b"DDS ":
        return None
    hh, w = struct.unpack("<II", h[12:20])
    mips = struct.unpack("<I", h[28:32])[0]
    four = h[84:88]
    fmt = struct.unpack("<I", h[128:132])[0] if four == b"DX10" else four.decode("ascii", "replace")
    return w, hh, mips, fmt


def png_size(path):
    with open(path, "rb") as f:
        b = f.read(32)
    if b[:8] != b"\x89PNG\r\n\x1a\n":
        return None
    return struct.unpack(">II", b[16:24])


def decoded_mb(w, h):
    """RGBA8 + mips, MB: what a PNG costs once the game has it."""
    return w * h * 4 * 4 / 3 / 2 ** 20


def dds_mb(path):
    return os.path.getsize(path) / 2 ** 20


def vfs_file(mod, vfs):
    return os.path.join(mod, *vfs.strip("/").split("/"))


def _maps(doc):
    for name, mat in doc.items():
        for st in mat.get("Stages") or []:
            for key, val in st.items():
                if isinstance(val, str) and val.startswith("/"):
                    yield name, key, val


def check_kit(mods):
    res = {"png_refs": 0, "dds_refs": 0, "bad_dds": [], "vram_mb_now": 0.0, "vram_mb_as_png": 0.0}
    for mod in mods:
        for parts in KIT_DIRS:
            d = os.path.join(mod, *SHAPES, *parts)
            for mf in glob.glob(os.path.join(d, "*.materials.json")):
                with open(mf, encoding="utf-8") as fh:
                    doc = json.load(fh)
                for _n, _k, val in _maps(doc):
                    f = vfs_file(mod, val)
                    if val.endswith(".png"):
                        res["png_refs"] += 1
                        s = png_size(f) if os.path.isfile(f) else None
                        if s and mod == mods[-1]:
                            res["vram_mb_now"] += decoded_mb(*s)
                            res["vram_mb_as_png"] += decoded_mb(*s)
                    elif val.endswith(".dds"):
                        res["dds_refs"] += 1
                        info = dds_info(f)
                        if not info or info[2] < 2:
                            res["bad_dds"].append(os.path.relpath(f, mod))
                        elif mod == mods[-1]:
                            res["vram_mb_now"] += dds_mb(f)
                            p = f[:-4] + ".png"
                            if os.path.isfile(p):
                                res["vram_mb_as_png"] += decoded_mb(*png_size(p))
    ok = res["png_refs"] == 0 and not res["bad_dds"] and res["dds_refs"] > 0
    return ("PASS" if ok else "FAIL"), res


def check_threedmr(mod):
    mf = os.path.join(mod, *SHAPES, "beamngEarth", "three_dmr.materials.json")
    cache = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(mod))), "temp", "beamngEarth", "threedmr_cache")
    if not os.path.isfile(mf):
        return "PENDING", {"why": "no three_dmr.materials.json yet"}
    with open(mf, encoding="utf-8") as fh:
        doc = json.load(fh)
    refs = [val for _n, k, val in _maps(doc) if k in ("colorMap", "baseColorMap")]
    files = sorted(set(refs))
    png = [r for r in files if r.endswith(".png")]
    dds = [r for r in files if r.endswith(".dds")]
    hashes, vram = {}, 0.0
    for r in files:
        p = os.path.join(cache, os.path.basename(r))
        if not os.path.isfile(p):
            continue
        with open(p, "rb") as fh:
            hashes.setdefault(hashlib.sha256(fh.read()).hexdigest(), []).append(r)
        if r.endswith(".png"):
            s = png_size(p)
            vram += decoded_mb(*s) if s else 0
        else:
            vram += dds_mb(p)
    res = {"materials": len(doc), "texture_refs": len(refs), "files": len(files), "png_files": len(png),
           "dds_files": len(dds), "distinct_images": len(hashes), "est_vram_mb": round(vram)}
    stale = os.path.getmtime(mf) < os.path.getmtime(os.path.join(REPO, "server", "threedmr.py"))
    if png:
        return ("PENDING" if stale else "FAIL"), dict(res, why="models not rebuilt since the DDS change" if stale
                                                       else "PNG colour maps after a rebuild")
    return ("PASS" if len(files) <= len(hashes) else "FAIL"), res


def _manifest_daes(lod2):
    with open(os.path.join(lod2, "chunks_manifest.json"), encoding="utf-8") as fh:
        man = json.load(fh)
    return man, [os.path.join(lod2, c["file"]) for c in man.get("chunks", [])]


def check_chunk_mats(mod):
    lod2 = os.path.join(mod, *SHAPES, "vilnius_lod2")
    defined, missing_files = {}, []
    for mf in glob.glob(os.path.join(lod2, "*.materials.json")):
        with open(mf, encoding="utf-8") as fh:
            doc = json.load(fh)
        defined.update(doc)
        for n, k, val in _maps(doc):
            if val.startswith("/levels/") and not os.path.isfile(vfs_file(mod, val)):
                missing_files.append((n, val))
    _man, daes = _manifest_daes(lod2)
    undefined = []
    for f in daes:
        if not os.path.isfile(f):
            continue
        with open(f, "rb") as fh:
            head = fh.read(400000).decode("utf-8", "ignore")
        for nm in set(re.findall(r'<material id="[^"]+" name="([^"]+)"', head)):
            if nm not in defined:
                undefined.append((os.path.basename(f), nm))
    unbaked = sum(1 for v in defined.values() if str(v.get("persistentId", "")).startswith("vilnius-unbaked-"))
    res = {"active_chunks": len(daes), "undefined": len(undefined), "undefined_sample": undefined[:5],
           "missing_files": len(missing_files), "unbaked_entries": unbaked}
    return ("PASS" if not undefined and not missing_files else "FAIL"), res


def check_cdae(mod):
    lod2 = os.path.join(mod, *SHAPES, "vilnius_lod2")
    temp = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(mod))), "temp", *SHAPES[:-1], "shapes",
                        "vilnius_lod2")
    temp = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(mod))), "temp", "levels", "beamng_earth",
                        "art", "shapes", "vilnius_lod2")
    _man, daes = _manifest_daes(lod2)
    ok = stale = missing = 0
    for f in daes:
        c = os.path.join(temp, os.path.basename(f)[:-4] + ".cdae")
        if not os.path.isfile(c):
            missing += 1
        elif os.path.getmtime(c) < os.path.getmtime(f):
            stale += 1
        else:
            ok += 1
    return "INFO", {"fresh": ok, "stale": stale, "missing": missing}


def _lua_value(v):
    if isinstance(v, dict):
        return "{" + ",".join(f"[{json.dumps(str(k))}]={_lua_value(x)}" for k, x in v.items()) + "}"
    if isinstance(v, list):
        return "{" + ",".join(_lua_value(x) for x in v) + "}"
    if isinstance(v, bool):
        return "true" if v else "false"
    if v is None:
        return "nil"
    if isinstance(v, (int, float)):
        return repr(v)
    return json.dumps(v)


def check_lua(mod, lua_exe):
    exe = lua_exe or shutil.which("luajit") or shutil.which("lua") or shutil.which("lua5.1")
    if not exe:
        return "PENDING", {"why": "no luajit/lua found (pass --lua <exe>)"}
    lod2 = os.path.join(mod, *SHAPES, "vilnius_lod2")
    base = "/levels/beamng_earth/art/shapes/vilnius_lod2"
    files = {}
    man, _ = _manifest_daes(lod2)
    files[base + "/chunks_manifest.json"] = man
    for c in man.get("chunks", []):
        files[f"{base}/{c['file']}"] = True
    for rel in ("skyline/skyline_manifest.json", "landmarks_manifest.json"):
        p = os.path.join(lod2, *rel.split("/"))
        if os.path.isfile(p):
            with open(p, encoding="utf-8") as fh:
                doc = json.load(fh)
            files[f"{base}/{rel}"] = doc
            for e in doc.get("cells", []) + doc.get("landmarks", []):
                if e.get("file"):
                    files[f"{base}/{e['file']}"] = True
    files[base + "/main.materials.json"] = True
    lua_file = os.path.join(mod, "lua", "ge", "extensions", "beamngEarth", "vilniuslod2.lua")
    with tempfile.TemporaryDirectory() as d:
        dp = os.path.join(d, "data.lua")
        with open(dp, "w", encoding="utf-8") as fh:
            fh.write("return {files=" + _lua_value(files) + "}\n")
        r = subprocess.run([exe, os.path.join(REPO, "tools", "qc_lod2_stream_sim.lua"), lua_file, dp, "120"],
                           capture_output=True, text=True, timeout=600)
    out = (r.stdout + r.stderr).strip().splitlines()
    line = out[-1] if out else ""
    return ("PASS" if r.returncode == 0 and "PASS" in line else "FAIL"), {"result": line}


MEM_RE = re.compile(r"the server at (\d+) MB of (\d+) \((\d+) processes(?:, peak (\d+))?")
GAME_RE = re.compile(r"the game at (\d+) MB private, (\d+) MB working set \((\d+) processes; peak (\d+) private / (\d+) "
                     r"working set(?:; GPU dedicated (\d+) MB, peak (\d+))?")


def parse_log(path):
    s = {"log": os.path.basename(path), "peak": 0, "limit": None, "road_max": 0, "other_max": 0, "main_max": 0,
         "replacements": 0, "tiles": 0, "game_peak_priv": None, "game_peak_ws": None, "game_gpu_peak": None,
         "min_avail": None}
    with open(path, encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if "earthd.memwatch" in line and "the server's limit" in line:
                m0 = re.search(r"the server's limit ([\d.]+) GB", line)
                if m0:
                    s["limit_set"] = round((float(m0.group(1)) - 0.05) * 1024)   # (printed to 0.1 GB: its lower bound)
            if "earthd.memwatch" in line and "the server at" in line:
                m = MEM_RE.search(line)
                if m:
                    s["peak"] = max(s["peak"], int(m.group(1)), int(m.group(4) or 0))
                    if "available" in line:
                        s["limit"] = max(s["limit"] or 0, int(m.group(2)))
                        a = re.search(r"(\d+) MB available", line)
                        if a:
                            s["min_avail"] = int(a.group(1)) if s["min_avail"] is None else min(s["min_avail"],
                                                                                                int(a.group(1)))
                for m2 in re.finditer(r"road tile (?:\d+ x (\d+) max = \d+|(\d+))", line):
                    s["road_max"] = max(s["road_max"], int(m2.group(1) or m2.group(2)))
                for m2 in re.finditer(r"other (?:\d+ x (\d+) max = (\d+)|(\d+))", line):
                    s["other_max"] = max(s["other_max"], int(m2.group(2) or m2.group(3)))
                m3 = re.search(r"main (\d+)", line)
                if m3:
                    s["main_max"] = max(s["main_max"], int(m3.group(1)))
            elif "worker processes replaced" in line:
                s["replacements"] += 1
            elif "road geotile " in line or "tile build ms" in line:
                s["tiles"] += 1
            elif "the game at" in line:
                g = GAME_RE.search(line)
                if g:
                    s["game_peak_priv"] = max(s["game_peak_priv"] or 0, int(g.group(4)))
                    s["game_peak_ws"] = max(s["game_peak_ws"] or 0, int(g.group(5)))
                    if g.group(7):
                        s["game_gpu_peak"] = max(s["game_gpu_peak"] or 0, int(g.group(7)))
    return s


def check_server(logs_dir, one_log=None):
    paths = [one_log] if one_log else sorted(glob.glob(os.path.join(logs_dir, "server_*.log")))
    runs = [parse_log(p) for p in paths]
    runs = [r for r in runs if r["peak"]]
    if not runs:
        return "PENDING", {"why": "no server log with memory lines"}, "PENDING", {}
    good = [r for r in runs if r["tiles"] >= MIN_TILES]
    newest = good[-1] if good else runs[-1]
    limit = newest.get("limit_set") or newest["limit"] or LIMIT_MB_DEFAULT
    srv = dict(newest, limit=limit, runs_seen=len(runs))
    if not good:
        status = "PENDING"
        srv["why"] = f"newest run built {newest['tiles']} road tiles (< {MIN_TILES})"
    else:
        status = "PASS" if newest["peak"] <= limit and newest["road_max"] <= ROAD_MAX_MB else "FAIL"
    game = {k: newest[k] for k in ("game_peak_priv", "game_peak_ws", "game_gpu_peak")}
    gstatus = "INFO" if game["game_peak_priv"] else "PENDING"
    return status, srv, gstatus, game


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mod", default=_default_mod())
    ap.add_argument("--logs", default=os.path.join(ROOT, "logs"))
    ap.add_argument("--log", default=None, help="one server log instead of the newest qualifying one")
    ap.add_argument("--lua", default=None)
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    if not a.mod or not os.path.isdir(a.mod):
        print("qc_memory_budget: unpacked mod not found (--mod)")
        return 2
    repo_mod = os.path.join(REPO, "mod", "beamng_earth")
    out = {}
    out["kit_dds"] = check_kit([repo_mod, a.mod])
    out["threedmr_dds"] = check_threedmr(a.mod)
    out["chunk_mats"] = check_chunk_mats(a.mod)
    out["cdae_cache"] = check_cdae(a.mod)
    out["lua_stream"] = check_lua(a.mod, a.lua)
    s1, r1, s2, r2 = check_server(a.logs, a.log)
    out["server_rss"] = (s1, r1)
    out["game_rss"] = (s2, r2)
    fail = False
    for k, (st, res) in out.items():
        print(f"{st:8s} {k:13s} {json.dumps(res, default=str)}")
        fail = fail or st == "FAIL"
    if a.json:
        with open(a.json, "w", encoding="utf-8") as fh:
            json.dump({k: {"status": st, **res} for k, (st, res) in out.items()}, fh, indent=1, default=str)
    print("qc_memory_budget:", "FAIL" if fail else "OK (PENDING items need a server start / a drive)")
    return 1 if fail else 0


if __name__ == "__main__":
    sys.exit(main())
