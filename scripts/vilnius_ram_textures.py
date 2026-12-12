#!/usr/bin/env python3
"""RAM/VRAM texture fixes for the Vilnius mod files (round50_ram_opt, 2026-12-12; plan_ram_step1.md items #3 and #5).

#5  The street furniture kit (lt_props) and the advertising boards (vilnius_ads) pointed their materials at PNGs, which
    the game decodes to raw RGBA8 and builds the mips of on its main thread (~136 MB for 8 images). Each referenced PNG
    gets a DDS twin with its full mip chain, and the materials point at the DDS:
      colour (baseColorMap): BC7_UNORM_SRGB          normal (normalMap): BC7_UNORM (linear)
      roughness / metallic / other grey maps: BC1 (plain DXT1, linear)
    Sides not powers of two are scaled up to the next one (the models' UVs are 0-1 over the image). The PNGs stay (the
    build tools write them; the DDS is made again when its PNG is newer).
#3  42 chunk DAEs name a vilnius_baked_<x>_<y> material that no materials file defines (chunks with no photo atlas: all
    their buildings went to the generated look). The engine then makes a material of the root placeholder PNG of that
    name (up to 4096² RGBA). They get an entry with no texture at all (no triangle of those chunks uses it), marked by
    its persistentId "vilnius-unbaked-<name>". A bake / look-apply rewrites main.materials.json: run_vilnius.bat runs
    this at every start, so the entries come back.

Both repo mod (mod/beamng_earth) and the unpacked mod are treated; run_vilnius.bat runs it before the sync scripts.
Usage:  python scripts\\vilnius_ram_textures.py --mod <unpacked beamng_earth> [--dry-run | --undo] [--no-repo]
        BNGE_RAM_TEXTURES=off (environment / run_vilnius.bat): the .bat skips it (then --undo puts the PNG paths back).
"""
import argparse
import glob
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
SHAPES = ("levels", "beamng_earth", "art", "shapes")
KIT_DIRS = (("beamngEarth", "lt_props"), ("beamngEarth", "vilnius_ads"))
LOD2 = ("vilnius_lod2",)
UNBAKED_ID = "vilnius-unbaked-"
COLOR_KEYS = ("baseColorMap", "colorMap", "diffuseMap", "emissiveMap")
NORMAL_KEYS = ("normalMap", "detailNormalMap")


def _server():
    sys.path.insert(0, os.path.join(REPO, "server"))


def _pow2(n):
    return 1 << max(2, (int(n) - 1).bit_length())


def encode(png_path, kind):
    """DDS bytes of png_path as kind ("color" | "normal" | "grey")."""
    _server()
    import numpy as np
    from PIL import Image
    import bc7
    import imagery
    with Image.open(png_path) as im:
        im = im.convert("RGB")
        w, h = im.size
        pw, ph = _pow2(w), _pow2(h)
        if (pw, ph) != (w, h):
            im = im.resize((pw, ph), Image.LANCZOS)
        arr = np.ascontiguousarray(np.asarray(im, np.uint8))
    if kind == "grey":
        return imagery.encode_dds(arr, srgb=False)
    chain = bc7.mips(arr)
    dxgi = bc7.DXGI_BC7_UNORM_SRGB if kind == "color" else bc7.DXGI_BC7_UNORM
    return bc7.header(pw, ph, len(chain), dxgi=dxgi) + b"".join(bc7.encode(m) for m in chain)


def _vfs_to_file(mod, vfs):
    return os.path.join(mod, *vfs.strip("/").split("/"))


def kit(mod, undo=False, dry=False, out=print):
    """#5 for one mod root: (DDS written, material paths changed)."""
    made = changed = 0
    for parts in KIT_DIRS:
        d = os.path.join(mod, *SHAPES, *parts)
        if not os.path.isdir(d):
            continue
        for mf in sorted(glob.glob(os.path.join(d, "*.materials.json"))):
            with open(mf, "rb") as fh:
                raw = fh.read().decode("utf-8")
            doc = json.loads(raw)
            new = raw
            for mat in doc.values():
                for st in mat.get("Stages") or []:
                    for key, val in list(st.items()):
                        if not isinstance(val, str) or not val.startswith("/levels/"):
                            continue
                        if undo:
                            if val.endswith(".dds") and os.path.isfile(_vfs_to_file(mod, val[:-4] + ".png")):
                                new = new.replace(f'"{val}"', f'"{val[:-4]}.png"')
                            continue
                        if not val.endswith(".png"):
                            continue
                        png = _vfs_to_file(mod, val)
                        if not os.path.isfile(png):
                            out(f"  missing {png}: left as it is")
                            continue
                        dds = png[:-4] + ".dds"
                        kind = "color" if key in COLOR_KEYS else "normal" if key in NORMAL_KEYS else "grey"
                        if not (os.path.isfile(dds) and os.path.getmtime(dds) >= os.path.getmtime(png)):
                            if not dry:
                                data = encode(png, kind)
                                tmp = dds + ".tmp"
                                with open(tmp, "wb") as fh:
                                    fh.write(data)
                                os.replace(tmp, dds)
                            made += 1
                            out(f"  {os.path.basename(png)} -> {os.path.basename(dds)} ({kind})")
                        new = new.replace(f'"{val}"', f'"{val[:-4]}.dds"')
            if new != raw:
                changed += 1
                out(f"  {os.path.relpath(mf, mod)}: material paths {'back to .png' if undo else 'to .dds'}")
                if not dry:
                    with open(mf, "wb") as fh:
                        fh.write(new.encode("utf-8"))
    return made, changed


def _defined(lod2):
    names = set()
    for mf in glob.glob(os.path.join(lod2, "*.materials.json")):
        try:
            with open(mf, "rb") as fh:
                names.update(json.loads(fh.read().decode("utf-8")).keys())
        except (OSError, ValueError):
            pass
    return names


def unbaked(mod, undo=False, dry=False, out=print):
    """#3 for the unpacked mod: number of entries added (or removed with undo)."""
    lod2 = os.path.join(mod, *SHAPES, *LOD2)
    mf = os.path.join(lod2, "main.materials.json")
    if not os.path.isfile(mf):
        return 0
    with open(mf, "rb") as fh:
        raw = fh.read().decode("utf-8")
    doc = json.loads(raw)
    if undo:
        gone = [k for k, v in doc.items() if str(v.get("persistentId", "")).startswith(UNBAKED_ID)]
        for k in gone:
            del doc[k]
        n = len(gone)
    else:
        have = _defined(lod2)
        want = set()
        for f in glob.glob(os.path.join(lod2, "vilnius_chunk*.dae")):
            with open(f, "rb") as fh:
                head = fh.read(400000).decode("utf-8", "ignore")
            for nm in re.findall(r'<material id="[^"]+" name="(vilnius_baked[^"]*)"', head):
                if nm not in have:
                    want.add(nm)
        for nm in sorted(want):
            doc[nm] = {"name": nm, "mapTo": nm, "class": "Material", "persistentId": UNBAKED_ID + nm, "version": 1.5,
                       "Stages": [{"baseColorFactor": [0.6, 0.6, 0.6, 1.0], "roughnessFactor": 0.85,
                                   "metallicFactor": 0.0}]}
        n = len(want)
    if n:
        out(f"  main.materials.json: {n} chunk material entries {'removed' if undo else 'added (no texture)'}")
        if not dry:
            crlf = "\r\n" in raw[:200]
            m = re.match(r"\{\r?\n( +)", raw)
            text = json.dumps(doc, indent=len(m.group(1)) if m else None)
            if crlf:
                text = text.replace("\n", "\r\n")
            tmp = mf + ".tmp"
            with open(tmp, "wb") as fh:
                fh.write(text.encode("utf-8"))
            os.replace(tmp, mf)
    return n


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mod", required=True, help="the unpacked beamng_earth mod folder")
    ap.add_argument("--undo", action="store_true", help="material paths back to the PNGs, the added entries out")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-repo", action="store_true", help="leave the repo's mod/beamng_earth alone")
    a = ap.parse_args(argv)
    roots = [] if a.no_repo else [os.path.join(REPO, "mod", "beamng_earth")]
    roots.append(a.mod)
    for r in roots:
        if not os.path.isdir(r):
            print(f"vilnius_ram_textures: {r} not found, skipped")
            continue
        made, changed = kit(r, a.undo, a.dry_run)
        n = unbaked(r, a.undo, a.dry_run) if os.path.abspath(r) == os.path.abspath(a.mod) else 0
        print(f"vilnius_ram_textures: {r}: {made} DDS made, {changed} materials files changed, {n} chunk entries"
              + (" (dry run)" if a.dry_run else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
