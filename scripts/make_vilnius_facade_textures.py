"""Paints the facade texture pictures with the ComfyUI on this PC and puts them where vilnius_facades.py looks for them.

ComfyUI has to be running (K:\\ComfyUI_windows_portable\\run_nvidia_gpu.bat) with sd_xl_base_1.0.safetensors in
models\\checkpoints and the ComfyUI-seamless-tiling node. Every picture is asked for over ComfyUI's own local address.
A picture that is there already is kept. Brick and stone are tried with a few seeds: the one whose rows come nearest to
the size the walls use is taken.

    python make_vilnius_facade_textures.py                    # everything that is missing
    python make_vilnius_facade_textures.py --again brick,interior_home_3     # these once more, with other seeds
    python make_vilnius_facade_textures.py --only plaster
"""
import argparse
import io
import json
import os
import random
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

import numpy as np
from PIL import Image, ImageDraw

from vilnius_facade_progress import Progress, clock

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "data", "lithuania", "facade_textures")
MODEL = "sd_xl_base_1.0.safetensors"
STEPS, CFG = 32, 6.0
FLAT = ("flat overcast light, completely even brightness, no shadows from the sun, straight-on orthographic view, seamless "
        "tileable game texture, photorealistic, sharp detail")
NOT_FLAT = ("strong shadows, sunlight, vignette, gradient, perspective, angled view, blurry, text, watermark, graffiti, window, "
            "door, plastic look")
ROOM = ("straight-on interior view into a European Old Town apartment room, {}, realistic depth, soft natural indoor light, muted "
        "realistic colours, photorealistic photograph")
NOT_ROOM = ("window frame, mullions, window sill, glass reflections, exterior wall, brick exterior, people, faces, text, watermark, "
            "neon, fisheye, wide-angle distortion")
# name: (prompt, what not, rows wanted from top to bottom (None: any), seeds tried)
TILES = {
    "plaster": ("aged European historic lime stucco plaster wall, neutral light warm grey, subtle hand-troweled texture, faint fine "
                "cracks, gentle age patina, " + FLAT, "bricks, stones, dark stains, big cracks, bright colours, grid, " + NOT_FLAT, None, 1),
    "brick": ("historic Baltic old town red brick wall, twenty straight horizontal rows of small bricks, weathered terracotta and muted "
              "ochre-red clay bricks, slightly irregular hand-made bricks, pale grey lime mortar joints, natural colour variation, "
              + FLAT, "giant bricks, stacked bricks, single odd coloured brick, plaster, moss, dark brown mud, " + NOT_FLAT, 20, 5),
    "stone": ("very large rectangular cut granite blocks of an old European building foundation, only four tall horizontal rows, "
              "each block wide and flat with straight sawn edges, tight thin straight mortar joints, fine matte granite grain, light "
              "pitting, neutral medium grey, " + FLAT,
              "stacked stone, ledge stone, slate cladding, stone veneer, dry stone wall, small stones, thin stones, irregular "
              "stones, rock face, cobblestone street, round stones, polished marble, black stone, grass, moss, " + NOT_FLAT, 4, 5),
    "clay": ("old clay pantile roof, eight straight horizontal rows of terracotta pantiles, light red-orange, slight soot and "
             "lichen, seen straight on, " + FLAT, "slate, shingles, chimney, sky, broken tiles, " + NOT_FLAT, 8, 4),
}
ROOMS = (
    "sheer white lace curtains slightly parted, dim warm plaster room behind",
    "beige linen drapes framing a cosy vintage room with a warm table lamp in the background",
    "wooden venetian blinds half closed, soft shadowed room",
    "classic living room in soft shadow with wooden bookshelves and framed paintings on a cream wall",
    "sheer white tulle curtains, two small potted green plants at the bottom, dim room behind",
    "dark muted olive curtains drawn partway across a quiet dim historic room",
    "pale minimalist apartment wall with a hanging pendant light and a bookshelf in soft shadow",
    "partially lowered white roller blind, faint warm wall and a doorway below it",
    "warm cream curtains pulled to one side, antique wooden cabinet inside",
    "dark unlit room with faint outlines of white curtains and a doorway in deep shadow",
    "softly lit evening room with a warm glowing floor lamp and cream curtains",
    "rustic study in soft shadow with pale stucco wall, wooden shelf and a small indoor plant",
)


def graph(prompt, negative, seed, w, h, tiled):
    """The workflow as ComfyUI's API wants it."""
    g = {"1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": MODEL}},
         "2": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["1", 1], "text": prompt}},
         "3": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["1", 1], "text": negative}},
         "4": {"class_type": "EmptyLatentImage", "inputs": {"width": w, "height": h, "batch_size": 1}},
         "5": {"class_type": "SeamlessTile", "inputs": {"model": ["1", 0], "copy_model": "Make a copy",
                                                        "tiling": "enable" if tiled else "disable"}},
         "6": {"class_type": "KSampler", "inputs": {"model": ["5", 0], "positive": ["2", 0], "negative": ["3", 0],
                                                    "latent_image": ["4", 0], "seed": seed, "steps": STEPS, "cfg": CFG,
                                                    "sampler_name": "dpmpp_2m", "scheduler": "karras", "denoise": 1.0}},
         "7": {"class_type": "CircularVAEDecode", "inputs": {"samples": ["6", 0], "vae": ["1", 2],
                                                             "tiling": "enable" if tiled else "disable"}},
         "8": {"class_type": "PreviewImage", "inputs": {"images": ["7", 0]}}}
    return g


class Comfy:
    def __init__(self, url):
        self.url = url.rstrip("/")

    def get(self, path, data=None, timeout=30):
        r = urllib.request.Request(self.url + path, None if data is None else json.dumps(data).encode(),
                                   {"Content-Type": "application/json"})
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(r, timeout=timeout) as f:
            return f.read()

    def wait(self):
        told = False
        while True:
            try:
                self.get("/system_stats", timeout=3)
                return
            except (urllib.error.URLError, OSError):
                if not told:
                    print("  Waiting for ComfyUI. Start K:\\ComfyUI_windows_portable\\run_nvidia_gpu.bat and leave its window open;\n"
                          "  this goes on by itself once it answers.", flush=True)
                    told = True
                time.sleep(3)

    def ready(self):
        """What is missing in this ComfyUI, in words, or None."""
        info = json.loads(self.get("/object_info/CheckpointLoaderSimple"))
        names = info["CheckpointLoaderSimple"]["input"]["required"]["ckpt_name"]
        names = names[0] if isinstance(names[0], list) else names[1].get("options", [])
        if MODEL not in names:
            return f"ComfyUI does not list {MODEL} (models\\checkpoints). If it was open while you copied the file, restart it."
        if not json.loads(self.get("/object_info/SeamlessTile") or b"{}"):
            return "ComfyUI has not loaded the seamless tiling node (custom_nodes). Restart ComfyUI."
        return None

    def picture(self, g):
        try:
            pid = json.loads(self.get("/prompt", {"prompt": g}))["prompt_id"]
        except urllib.error.HTTPError as e:
            raise SystemExit("ComfyUI refused the job: " + e.read().decode("utf-8", "replace")[:600])
        while True:
            h = json.loads(self.get(f"/history/{pid}")).get(pid)
            if h:
                if h.get("status", {}).get("status_str") == "error":
                    raise SystemExit("ComfyUI stopped with an error, see its window.")
                im = h["outputs"]["8"]["images"][0]
                q = urllib.parse.urlencode({k: im[k] for k in ("filename", "subfolder", "type")})
                return Image.open(io.BytesIO(self.get("/view?" + q))).convert("RGB")
            time.sleep(.5)


def rows(im):
    """How many rows of bricks / blocks / tiles are in a picture: the strongest beat of its joints down the picture."""
    a = np.asarray(im.convert("L").resize((512, 512)), float).mean(1)
    f = np.abs(np.fft.rfft(a - a.mean()))[:65]
    f[:3] = 0
    k = int(np.argmax(f))
    return k // 2 if k >= 6 and f[k // 2] > .5 * f[k] else k


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--only", help="just these, comma separated")
    ap.add_argument("--again", help="these once more with other seeds, comma separated")
    ap.add_argument("--url", default="http://127.0.0.1:8188")
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    split = lambda s: {v.strip().replace("_color.png", "") for v in (s or "").split(",") if v.strip()}   # noqa: E731
    again, only = split(a.again), split(a.only)
    jobs = {k: (p, n, want, tries, 1024, 1024, True) for k, (p, n, want, tries) in TILES.items()}
    jobs.update({f"interior_home_{i}": (ROOM.format(r), NOT_ROOM, None, 1, 832, 1216, False) for i, r in enumerate(ROOMS, 1)})
    unknown = (again | only) - set(jobs)
    if unknown:
        raise SystemExit(f"No such picture: {', '.join(sorted(unknown))}. There are: {', '.join(jobs)}")
    os.makedirs(a.out, exist_ok=True)
    path = lambda k: os.path.join(a.out, k + "_color.png")                                               # noqa: E731
    todo = [k for k in jobs if (k in again) or ((not (again or only) or k in only) and not os.path.exists(path(k)))]
    if not todo:
        print("Every picture is there already. For another try: --again brick")
        return
    c = Comfy(a.url)
    print("STEP 1 of 3  Connecting to ComfyUI", flush=True)
    c.wait()
    why = c.ready()
    if why:
        raise SystemExit(why)
    t0, total = time.time(), sum(jobs[k][3] for k in todo)
    print(f"  Connected, the model and the tiling node are there.\n\nSTEP 2 of 3  Painting {len(todo)} pictures, at most {total} "
          f"renders\n  The first one takes longer because ComfyUI loads the model. Stop with Ctrl+C at any time: finished pictures "
          "are kept.", flush=True)
    try:
        with Progress(total) as bar:
            paint(c, jobs, todo, again, path, a.out, bar)
    except KeyboardInterrupt:
        raise SystemExit("\nSTOPPED by you. The finished pictures are kept; run this again to go on with the rest.")
    except (urllib.error.URLError, ConnectionError, TimeoutError) as e:
        raise SystemExit(f"\nSTOPPED: ComfyUI does not answer any more ({e}). Look at its window, start it again, then run this "
                         "again: the finished pictures are kept.")
    have = [k for k in jobs if os.path.exists(path(k))]
    S = 300
    sheet = Image.new("RGB", (S * 6, (S + 18) * ((len(have) + 5) // 6)), (20, 20, 22))
    for i, k in enumerate(have):
        im = Image.open(path(k)).convert("RGB")
        im.thumbnail((S - 6, S))
        x, y = i % 6 * S, i // 6 * (S + 18)
        sheet.paste(im, (x, y + 16))
        ImageDraw.Draw(sheet).text((x + 2, y + 2), k, fill="white")
    sheet.save(os.path.join(a.out, "_overview.jpg"), quality=90)
    print(f"  Painted in {clock(time.time() - t0)}. All pictures at a glance: {os.path.join(a.out, '_overview.jpg')}")


def paint(c, jobs, todo, again, path, out, bar):
    """Renders the pictures one by one; each is saved as soon as it is chosen."""
    for no, k in enumerate(todo, 1):
        p, n, want, tries, w, h, tiled = jobs[k]
        best = None
        for i in range(tries):
            seed = random.randrange(1 << 48) if k in again else 20261222 + 101 * i + sum(map(ord, k))
            bar.start(f"{k}" + (f", try {i + 1} of up to {tries}" if tries > 1 else ""))
            im = c.picture(graph(p, n, seed, w, h, tiled))
            r = rows(im) if want else 0
            miss = abs(np.log(max(r, 1) / want)) if want else 0
            if best is None or miss < best[0]:
                best = (miss, im, r)
            good = bool(want) and miss < .08
            if good:
                bar.fewer(tries - 1 - i)
            if good or i == tries - 1:
                if os.path.exists(path(k)):        # (the one before stays beside it)
                    os.replace(path(k), os.path.join(out, k + "_before.png"))
                best[1].save(path(k))
                bar.done(f"{k} saved, picture {no} of {len(todo)}" + (f", {best[2]} rows (wanted {want})" if want else ""))
                break
            bar.done(f"{k} try {i + 1}: {r} rows (wanted {want})" if want else None)
        if want and best[0] > .35:
            bar.note(f"NOTE: {k} came out with {best[2]} rows instead of {want}. For another try: make_facade_textures.bat --again {k}")


if __name__ == "__main__":
    sys.exit(main())
