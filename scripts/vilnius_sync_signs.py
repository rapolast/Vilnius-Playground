#!/usr/bin/env python3
"""Put the Vilnius KET street signs (tools/build_lt_signs.py: 350 models on two atlas pages, main.materials.json) and their
catalog into the game's unpacked mod (run_vilnius.bat runs it at each start; it does nothing once they are there and
unchanged).

- copies mod/.../art/shapes/beamngEarth/lt_signs/ into the unpacked mod's same folder;
- converts the atlas pages to mipmapped DDS first when texconv.exe is there (scripts/vilnius_lt_signs_dds.py; PNG
  otherwise) and points main.materials.json at them;
- puts the lts_* catalog block (the repo trees.lua's, from "-- Vilnius KET street signs" to its closing "end") into the
  unpacked mod's trees.lua before its barn line: an older block (an earlier catalogue) or any duplicate is REPLACED, so
  exactly one current block is there (a copy of the file before the first change goes beside it as
  trees.lua.before_vilnius_signs).

Usage:  venv\\Scripts\\python.exe scripts\\vilnius_sync_signs.py [--mod <unpacked beamng_earth>]
"""
import argparse
import filecmp
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
SHAPES_REL = ("levels", "beamng_earth", "art", "shapes", "beamngEarth", "lt_signs")
TREES_REL = ("lua", "ge", "extensions", "beamngEarth", "trees.lua")
START = "-- Vilnius KET street signs"
ANCHOR = "M.CATALOG.barn = {"
END = "\nend\nend\n"


def catalog_block(repo_trees):
    with open(repo_trees, "rb") as fh:
        text = fh.read().decode("utf-8").replace("\r\n", "\n")
    i = text.index(START)
    j = text.index(END, i) + len(END)
    return text[i:j]


def _blocks(text):
    """[(i, j)] of every KET sign block in text (START .. its closing END)."""
    out, k = [], 0
    while True:
        i = text.find(START, k)
        if i < 0:
            return out
        j = text.index(END, i) + len(END)
        out.append((i, j))
        k = j


def patch_trees(trees, block):
    """Put exactly one copy of the repo's KET sign block into trees: every older copy (an earlier catalogue, or a
    duplicate) is taken out, the current one goes in before the barn line. Returns "already there" / "replaced" /
    "added"."""
    with open(trees, "rb") as fh:
        raw = fh.read().decode("utf-8")
    crlf = "\r\n" in raw
    text = raw.replace("\r\n", "\n")
    found = _blocks(text)
    if len(found) == 1 and text[found[0][0]:found[0][1]] == block:
        return "already there"
    for i, j in reversed(found):
        text = text[:i] + text[j:]
    if ANCHOR not in text:
        raise SystemExit(f"  {trees}: the barn catalog line is not there; nothing changed")
    backup = trees + ".before_vilnius_signs"
    if not os.path.isfile(backup):
        shutil.copy2(trees, backup)
    text = text.replace(ANCHOR, block + ANCHOR, 1)
    if len(_blocks(text)) != 1:
        raise SystemExit(f"  {trees}: the KET sign block is not there exactly once after patching; nothing changed")
    with open(trees, "wb") as fh:
        fh.write((text.replace("\n", "\r\n") if crlf else text).encode("utf-8"))
    return "replaced" if found else "added"


def sync(mod):
    src_mod = os.path.join(REPO, "mod", "beamng_earth")
    src = os.path.join(src_mod, *SHAPES_REL)
    dst = os.path.join(mod, *SHAPES_REL)
    try:                            # the atlas pages as mipmapped DDS (texconv), the materials file pointed at them
        import vilnius_lt_signs_dds
        vilnius_lt_signs_dds.main(["--shapes", src])
    except SystemExit:
        pass
    except Exception as ex:
        print(f"  KET sign atlases stay PNG: {type(ex).__name__}: {ex}")
    os.makedirs(dst, exist_ok=True)
    copied = 0
    for name in sorted(os.listdir(src)):
        a, b = os.path.join(src, name), os.path.join(dst, name)
        if os.path.isfile(a) and not (os.path.isfile(b) and filecmp.cmp(a, b, shallow=False)):
            shutil.copy2(a, b)
            copied += 1
    trees = os.path.join(mod, *TREES_REL)
    patched = patch_trees(trees, catalog_block(os.path.join(src_mod, *TREES_REL)))
    print(f"  Vilnius KET signs in the game mod: {copied} files copied, catalog {patched}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mod", default=None)
    a = ap.parse_args(argv)
    mod = a.mod
    if not mod:
        import vilnius_paths as vp
        mod = vp.UNPACKED_MOD
    if not os.path.isdir(mod):
        print(f"  no unpacked mod at {mod}: KET signs not synced")
        return 1
    sync(mod)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as ex:
        print(f"  could not sync the KET sign models: {type(ex).__name__}: {ex}")
        sys.exit(1)
