#!/usr/bin/env python3
"""Put the Vilnius billboard models and their catalog into the game's unpacked mod (run_vilnius.bat runs it at each
start; it does nothing once they are there and unchanged).

- copies mod/.../art/shapes/beamngEarth/vilnius_ads/ (tools/build_vilnius_ads.py) into the unpacked mod's same folder;
- adds the lt_* catalog block (the repo trees.lua's, from "-- Vilnius's advertising boards" to its closing "end") to
  the unpacked mod's trees.lua after its drag-strip billboard line, when it is not there yet (a copy of the file before
  that goes beside it as trees.lua.before_vilnius_ads).

Usage:  venv\\Scripts\\python.exe scripts\\vilnius_sync_ads.py [--mod <unpacked beamng_earth>]
"""
import argparse
import filecmp
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
SHAPES_REL = ("levels", "beamng_earth", "art", "shapes", "beamngEarth", "vilnius_ads")
TREES_REL = ("lua", "ge", "extensions", "beamngEarth", "trees.lua")
START = "-- Vilnius's advertising boards"
ANCHOR = "M.CATALOG.billboard = { { WCA .. 'objects/dragbillboard', 11.95 } }"


def catalog_block(repo_trees):
    with open(repo_trees, "rb") as fh:
        text = fh.read().decode("utf-8").replace("\r\n", "\n")
    i = text.index(START)
    j = text.index("\nend\nend\n", i) + len("\nend\nend\n")
    return text[i:j]


def sync(mod):
    src_mod = os.path.join(REPO, "mod", "beamng_earth")
    src = os.path.join(src_mod, *SHAPES_REL)
    dst = os.path.join(mod, *SHAPES_REL)
    os.makedirs(dst, exist_ok=True)
    copied = 0
    for name in sorted(os.listdir(src)):
        a, b = os.path.join(src, name), os.path.join(dst, name)
        if os.path.isfile(a) and not (os.path.isfile(b) and filecmp.cmp(a, b, shallow=False)):
            shutil.copy2(a, b)
            copied += 1
    trees = os.path.join(mod, *TREES_REL)
    with open(trees, "rb") as fh:
        raw = fh.read().decode("utf-8")
    crlf = "\r\n" in raw
    text = raw.replace("\r\n", "\n")
    block = catalog_block(os.path.join(src_mod, *TREES_REL))
    patched = "already there"
    if block not in text:
        if START in text:           # an older block: take it out first
            i = text.index(START)
            j = text.index("\nend\nend\n", i) + len("\nend\nend\n")
            text = text[:i] + text[j:]
        if ANCHOR not in text:
            raise SystemExit(f"  {trees}: the billboard catalog line is not there; nothing changed")
        backup = trees + ".before_vilnius_ads"
        if not os.path.isfile(backup):
            shutil.copy2(trees, backup)
        text = text.replace(ANCHOR + "\n", ANCHOR + "\n" + block, 1)
        with open(trees, "wb") as fh:
            fh.write((text.replace("\n", "\r\n") if crlf else text).encode("utf-8"))
        patched = "added"
    print(f"  Vilnius billboards in the game mod: {copied} model files copied, catalog {patched}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mod", default=None)
    a = ap.parse_args(argv)
    mod = a.mod
    if not mod:
        import vilnius_paths as vp
        mod = vp.UNPACKED_MOD
    if not os.path.isdir(mod):
        print(f"  no unpacked mod at {mod}: billboards not synced")
        return 1
    sync(mod)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as ex:
        print(f"  could not sync the billboard models: {type(ex).__name__}: {ex}")
        sys.exit(1)
