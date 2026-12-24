#!/usr/bin/env python3
"""Check that the Vilnius patches are still inside BeamNG.Earth's files, and keep the update-proof hook files in the
game's unpacked mod (round 32, 2026-12-09). run_vilnius.bat runs it before each start: it never stops the start.

Why: an upstream update replaces whole files. 1.11.3 replaced roads.lua and dropped our hooks, and the baked city
stopped loading without an error (round 28). Run it by hand right after copying an update in:

    venv\\Scripts\\python.exe scripts\\vilnius_mod_check.py --mod <user dir>\\mods\\unpacked\\beamng_earth

What it does:
  1. copies our own new files (vilniushooks.lua + scripts/beamng_earth_vilnius/modScript.lua) from the repo's mod
     into the unpacked mod when they are missing or older there. Upstream never ships these, so they survive updates,
     and vilniushooks.lua does the Lua hooks' work itself where an update dropped them;
  2. looks for a marker of each Vilnius patch in the repo's server code and in both copies of the mod Lua, and lists
     the ones missing (the file then needs our patch merged in again; vilniushooks covers the Lua ones meanwhile).
Exit code 0 always unless --strict (then 1 when something is missing).
"""
import argparse
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
LUA = ("lua", "ge", "extensions", "beamngEarth")

# files that are ours alone: copied into the unpacked mod (relative to mod/beamng_earth)
OWN_FILES = [
    LUA + ("vilniushooks.lua",),
    LUA + ("vilniusqa.lua",),
    LUA + ("vilniuslook.lua",),
    LUA + ("vilniusholes.lua",),
    ("scripts", "beamng_earth_vilnius", "modScript.lua"),
]

# upstream files carrying a Vilnius patch (round 36, 2026-12-09: the Weather page's preset / Off wins over the real
# winter): copied into the unpacked mod only while the repo's copy has the marker and the game's lacks it (a newer
# upstream file without our patch is never copied over; merge the patch into the repo's copy first).
PATCHED_FILES = [
    (LUA + ("weather.lua",), "function M.realWinterShown"),
    (LUA + ("winter.lua",), "function M.realWinter()"),
    (LUA + ("winterroad.lua",), "function M.setSuppressed"),
    (LUA + ("winterlook.lua",), "function M.followWeather"),
    (LUA + ("trees.lua",), "lt_trolley_pole_lamp2 = {"),
]

# (path relative to the mod root, marker, what breaks without it): checked in the repo mod and the unpacked mod.
# The first seven are covered by vilniushooks.lua when missing (same markers as its M.MARKERS).
LUA_MARKERS = [
    ("roads.lua", "vilniuslod2').ensureAnchor", "baked city chunks never load (covered by vilniushooks)"),
    ("roads.lua", "vilniuslod2').clear", "chunks stay after leaving the level (covered by vilniushooks)"),
    ("roads.lua", "bldfaces').register", "streamed facades lose their photo materials (covered by vilniushooks)"),
    ("core.lua", "package.loaded['beamngEarth/vilniuslod2']", "chunks never stream in/out (covered by vilniushooks)"),
    ("core.lua", "vilniustraffic').update", "Vilnius traffic amount/style (covered by vilniushooks)"),
    ("core.lua", "vilniusbus').onVehicleSpawned", "VVT bus/trolleybus skins (covered by vilniushooks)"),
    ("navgraph.lua", "vilniustraffic').adjustGroupParams", "Lithuanian car mix (covered by vilniushooks)"),
    ("core.lua", "vilniusholes').noteAnchor", "the CUP garage's ground cut comes only after the first drive (covered by vilniushooks)"),
    ("core.lua", "setRebaseDistance", "the Rebase distance slider is not saved"),
    ("weather.lua", "function M.realWinterShown", "real snow/ice shows under a weather preset or Off"),
    ("weather.lua", "function M.setFogChoice", "the menu's fog sliders snap back with a fixed view distance"),
    ("winter.lua", "function M.realWinter()", "real snow/ice grip + status bar under a weather preset or Off"),
    ("trees.lua", "-- Vilnius's advertising boards", "billboards (vilnius_sync_ads.py re-adds it at start)"),
]

SERVER_MARKERS = [
    ("mapdata.py", "vilniuscity", "city street surfaces, bus lanes, GRPK widths"),
    ("revisit.py", "vilniuscity", "city street data not in the cache key"),
    ("revisit.py", "vilniusads", "billboard data not in the cache key"),
    ("worldprops.py", "vilniusads", "billboards / info boards"),
    ("markings.py", "_LT", "Lithuanian road markings"),
    ("guardrails.py", "_rail_call", "guard rail fix"),
    ("roads.py", "_median_band_bare_ok", "floating median grass on motorways"),
    ("buildings.py", "uncovered_items", "lone doors / invisible walls where Pastatai lacks a building"),
    ("buildings.py", "_exclude_vilnius_static", "OSM buildings drawn inside the baked chunks"),
    ("vegetation.py", "warm_box", "tree cells prepared ahead"),
    ("navgraph.py", "KMH_COUNTRY", "Lithuanian default speed limits"),
    ("vilnius_earthd.py", "vilniusdriven", "driven-tile recorder"),
    ("blockworker.py", "vilniussigns", "streetscape (trolleybus poles/wires, signs, traffic lights)"),
    ("vilniussigns.py", "vilniustrolley", "trolleybus poles and wires"),
    ("revisit.py", "vilniustrolley", "trolleybus data not in the cache key"),
    ("vilnius_earthd.py", "BNE_LT_SPEED_SEASON", "Lithuanian summer/winter motorway limits"),
]


def _read(path):
    try:
        with open(path, "rb") as fh:
            return fh.read().decode("utf-8", "replace")
    except OSError:
        return None


def sync_own(src_mod, dst_mod, dry=False):
    """Copy OWN_FILES into dst_mod where missing or different. Returns the copied relative paths."""
    done = []
    for rel in OWN_FILES:
        src, dst = os.path.join(src_mod, *rel), os.path.join(dst_mod, *rel)
        if not os.path.isfile(src):
            continue
        a, b = _read(src), _read(dst)
        if a == b:
            continue
        if not dry:
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(src, dst)
        done.append("/".join(rel))
    for rel, marker in PATCHED_FILES:
        src, dst = os.path.join(src_mod, *rel), os.path.join(dst_mod, *rel)
        a, b = _read(src), _read(dst)
        if a is None or marker not in a or (b is not None and marker in b):
            continue
        if not dry:
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(src, dst)
        done.append("/".join(rel))
    return done


def missing_markers(lua_dir=None, server_dir=None):
    """[(file, marker, effect)] not found. A file that does not exist is reported as missing too."""
    out = []
    for base, table in ((lua_dir, LUA_MARKERS), (server_dir, SERVER_MARKERS)):
        if not base:
            continue
        cache = {}
        for name, marker, effect in table:
            if name not in cache:
                cache[name] = _read(os.path.join(base, name))
            text = cache[name]
            if text is None or marker not in text:
                out.append((os.path.join(base, name), marker, effect))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mod", help="the game's unpacked beamng_earth mod folder")
    ap.add_argument("--repo", default=REPO)
    ap.add_argument("--strict", action="store_true", help="exit 1 when a marker is missing")
    ap.add_argument("--dry-run", action="store_true", help="copy nothing")
    a = ap.parse_args(argv)
    repo_mod = os.path.join(a.repo, "mod", "beamng_earth")
    miss = missing_markers(os.path.join(repo_mod, *LUA), os.path.join(a.repo, "server"))
    if a.mod:
        if os.path.isdir(a.mod):
            for rel in sync_own(repo_mod, a.mod, a.dry_run):
                print(f"[vilnius check] {'would copy' if a.dry_run else 'copied'} {rel} into the game's mod")
            miss += missing_markers(os.path.join(a.mod, *LUA))
        else:
            print(f"[vilnius check] no unpacked mod at {a.mod} (skipped the game copy)")
    if miss:
        print("[vilnius check] WARNING: Vilnius patches missing (an upstream update replaced these files?):")
        for path, marker, effect in miss:
            print(f"    {os.path.relpath(path, a.repo) if path.startswith(a.repo) else path}: no '{marker}' -> {effect}")
        print("    Merge our changes back in (see _backup_before_claude_fixes) or ask Claude. The game still starts.")
    else:
        print("[vilnius check] all Vilnius patches present")
    return 1 if (miss and a.strict) else 0


if __name__ == "__main__":
    sys.exit(main())
