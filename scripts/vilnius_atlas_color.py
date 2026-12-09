"""Colour fix for the baked Vilnius photomesh atlases (2026-12-08).

The Vilnius_mesh_2022 photos carry blue sky light in every shaded wall. The bake's post step
(postprocess_baked_atlas.py) then raised contrast x1.18 and saturation x1.20, which pushed that cast to a strong
blue / violet. In game the engine lights the shaded side with its own blue sky as well, so near buildings looked
violet and over-contrasty while roads, trees and cars looked right.

neutralize() undoes the saturation boost, pulls the blue / violet cast out of shaded walls (most in deep shade,
less in sunlit plaster), and eases the contrast a little. Warm colours (brick, roof tiles, ochre plaster) keep
their hue.

CLI: fix every baked atlas in place, once.
    python vilnius_atlas_color.py [--dry-run] [--only NAME_SUBSTR] [--force]
Backs up each .color.png / .color.dds to <ROOT>\\_backup_before_claude_fixes\\round13_atlas_colour\\ first and
tags each fixed PNG (text chunk bne_colorfix; postprocess_baked_atlas.py tags new bakes the same way), so a
second run skips them (--force re-applies). textures\\baked\\colorfix.json logs what this tool fixed.
The DDS is re-encoded with texconv (BC1_UNORM_SRGB, full mips) when it runs, else with the server's own
BC1 sRGB encoder (the same format).
"""
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys

import numpy as np

COLORFIX_VERSION = 1
PNG_TAG = "bne_colorfix"


def pnginfo():
    from PIL import PngImagePlugin
    info = PngImagePlugin.PngInfo()
    info.add_text(PNG_TAG, str(COLORFIX_VERSION))
    return info


def is_fixed(png_path):
    from PIL import Image
    try:
        with Image.open(png_path) as im:
            return PNG_TAG in getattr(im, "text", {})
    except OSError:
        return False


def neutralize(rgb, shade_keep=0.30, lit_keep=0.70, desat=1 / 1.2, contrast=0.90):
    """uint8 RGB -> uint8 RGB with the shaded walls' blue / violet cast pulled out (see module doc)."""
    import cv2
    rgb = np.ascontiguousarray(np.asarray(rgb, dtype=np.uint8)[..., :3])
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    L = lab[..., 0] * (100.0 / 255.0)
    a = (lab[..., 1] - 128.0) * desat
    b = (lab[..., 2] - 128.0) * desat
    t = np.clip((L - 30.0) / 40.0, 0.0, 1.0)
    keep = shade_keep + (lit_keep - shade_keep) * t
    blue = b < 0
    b = np.where(blue, b * keep, b)
    a = np.where(blue & (a > 0), a * keep, a)
    L2 = (L - 55.0) * contrast + 55.0
    out = np.empty_like(lab)
    out[..., 0] = np.clip(L2 * 2.55, 0, 255)
    out[..., 1] = np.clip(a + 128.0, 0, 255)
    out[..., 2] = np.clip(b + 128.0, 0, 255)
    res = cv2.cvtColor(np.round(out).astype(np.uint8), cv2.COLOR_LAB2RGB)
    empty = rgb.astype(np.int32).sum(axis=-1) < 10   # the atlas' unused black stays black
    res[empty] = rgb[empty]
    return res


def _encode(png_path, dds_path, rgb, texconv):
    if texconv and os.path.isfile(texconv) and os.name == "nt":
        subprocess.run([texconv, "-f", "BC1_UNORM_SRGB", "-srgb", "-m", "0", "-y", "-o",
                        os.path.dirname(dds_path), png_path], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return "texconv"
    import vilnius_paths as vp
    if vp.SERVER_DIR not in sys.path:
        sys.path.insert(0, vp.SERVER_DIR)
    import imagery
    imagery.write_dds(dds_path, rgb, srgb=True)
    return "server BC1"


def main():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import vilnius_paths as vp
    from PIL import Image

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--only", default="")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    baked = os.path.join(vp.UNPACKED_MOD, "levels", "beamng_earth", "art", "shapes", "vilnius_lod2", "textures", "baked")
    backup = os.path.join(vp.ROOT, "_backup_before_claude_fixes", "round13_atlas_colour")
    log_path = os.path.join(baked, "colorfix.json")
    done = {}
    if os.path.isfile(log_path):
        with open(log_path, encoding="utf-8") as f:
            done = json.load(f)
    pngs = sorted(glob.glob(os.path.join(baked, "*.color.png")))
    if args.only:
        pngs = [p for p in pngs if args.only in os.path.basename(p)]
    todo = []
    for p in pngs:
        name = os.path.basename(p)
        if not args.force and is_fixed(p):
            continue
        todo.append(p)
    print(f"atlases: {len(pngs)}, to fix: {len(todo)}" + (" (dry run)" if args.dry_run else ""))
    if args.dry_run:
        return
    os.makedirs(backup, exist_ok=True)
    texconv = getattr(vp, "TEXCONV", "")
    for i, p in enumerate(todo, 1):
        name = os.path.basename(p)
        dds = p[:-4] + ".dds"
        for src in (p, dds):
            dst = os.path.join(backup, os.path.basename(src))
            if os.path.isfile(src) and not os.path.isfile(dst):
                shutil.copy2(src, dst)
        rgb = np.asarray(Image.open(p).convert("RGB"))
        out = neutralize(rgb)
        tmp = p + ".tmp"
        Image.fromarray(out, mode="RGB").save(tmp, format="PNG", pnginfo=pnginfo())
        os.replace(tmp, p)   # a killed run never leaves a half-written PNG
        how = _encode(p, dds, out, texconv)
        done[name] = {"v": COLORFIX_VERSION, "encoder": how}
        with open(log_path, "w", encoding="utf-8") as f:
            json.dump(done, f, indent=1)
        print(f"[{i}/{len(todo)}] {name} ({how})", flush=True)
    print(f"done. Originals in {backup}")


if __name__ == "__main__":
    main()
