#!/usr/bin/env python3
"""vilnius_lt_signs_dds.py: the KET sign atlas pages (lt_signs_*.png = bne_lt_signs, lt_signs_b_*.png = bne_lt_signs_b)
as mipmapped DDS with the texconv.exe the other Vilnius DDS scripts use (scripts/build_vilnius_surfaces_dds.py,
bake_vilnius_lod2_textures.py), then main.materials.json pointed at the .dds files.

    venv\\Scripts\\python.exe scripts\\vilnius_lt_signs_dds.py [--shapes <lt_signs dir>] [--texconv <texconv.exe>]

Formats (full mip chain, -m 0):
  albedo     BC7_UNORM_SRGB (-srgb)   sign faces: sharp lettering and pictograms
  normal     BC5_UNORM                as the surfaces script's normals
  roughness  BC1_UNORM                single-channel maps; grey in every channel
  metallic   BC1_UNORM

A page whose .dds is missing or older than its .png is encoded again; nothing else is touched. When texconv is not
there, or it fails for a map, that map keeps its .png (the materials file names whichever exists), so the signs always
load. scripts/vilnius_sync_signs.py runs this before it copies the signs into the unpacked mod.
"""
import argparse
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
SHAPES = os.path.join(REPO, "mod", "beamng_earth", "levels", "beamng_earth", "art", "shapes", "beamngEarth", "lt_signs")
PAGES = ("lt_signs", "lt_signs_b")
FORMATS = {"albedo": ("BC7_UNORM_SRGB", True), "normal": ("BC5_UNORM", False),
           "roughness": ("BC1_UNORM", False), "metallic": ("BC1_UNORM", False)}


def find_texconv(given=None):
    for cand in (given, os.path.join(os.path.dirname(REPO), "tools", "texconv.exe"),
                 os.path.join(REPO, "tools", "texconv.exe"), shutil.which("texconv"), shutil.which("texconv.exe")):
        if cand and os.path.isfile(cand):
            return cand
    return None


def encode(shapes, texconv, force=False):
    """Encode the stale maps. Returns (encoded, kept_png, failed) lists of file names."""
    done, kept, failed = [], [], []
    for page in PAGES:
        for kind, (fmt, srgb) in FORMATS.items():
            png = os.path.join(shapes, "%s_%s.png" % (page, kind))
            dds = png[:-4] + ".dds"
            if not os.path.isfile(png):
                continue
            if not force and os.path.isfile(dds) and os.path.getmtime(dds) >= os.path.getmtime(png):
                continue
            if texconv is None:
                kept.append(os.path.basename(png))
                continue
            args = [texconv, "-nologo", "-f", fmt, "-m", "0", "-y", "-o", shapes]
            if srgb:
                args.append("-srgb")
            res = subprocess.run(args + [png], capture_output=True, text=True)
            if res.returncode != 0 or not os.path.isfile(dds) or os.path.getmtime(dds) < os.path.getmtime(png):
                failed.append(os.path.basename(png))
                print("  texconv failed on %s (%s): %s %s" % (os.path.basename(png), fmt, res.stdout[-300:],
                                                             res.stderr[-300:]))
                if os.path.isfile(dds) and os.path.getmtime(dds) < os.path.getmtime(png):
                    os.replace(dds, dds + ".stale")          # never point the material at an old encode
                continue
            done.append(os.path.basename(dds))
    return done, kept, failed


def write_materials(shapes):
    sys.path.insert(0, os.path.join(REPO, "tools"))
    import build_lt_signs                       # noqa: E402  (the one place that writes the signs' materials)
    build_lt_signs.write_materials(shapes)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--shapes", default=SHAPES)
    ap.add_argument("--texconv")
    ap.add_argument("--force", action="store_true", help="encode every map again")
    a = ap.parse_args(argv)
    tc = find_texconv(a.texconv)
    done, kept, failed = encode(a.shapes, tc, a.force)
    write_materials(a.shapes)
    n_dds = sum(os.path.isfile(os.path.join(a.shapes, "%s_%s.dds" % (p, k))) for p in PAGES for k in FORMATS)
    if tc is None and kept:
        print("  KET sign atlases: texconv.exe not found (tools\\texconv.exe): %d maps stay PNG" % len(kept))
    print("  KET sign atlases: %d encoded now, %d DDS in place, %d failed (PNG kept)" % (len(done), n_dds, len(failed)))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
