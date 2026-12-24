"""The seamless base textures of the modelled facades (vilnius_facades.py), and the slots they fill.

Each slot is painted here, or taken from a picture dropped into data\\lithuania\\facade_textures (made in ComfyUI, say):

    <slot>_color.png     needed; any square size, seamless (the two interior sheets hold several rooms instead)
    <slot>_height.png    optional, grey, light = high: the normal map is made from it
    <slot>_normal.png    optional instead of _height (OpenGL, green up, as the generators write it)
    <slot>_rough.png     optional, grey

Colours are tinted per building by the geometry, so a tinted slot's picture is brought to the mean lightness the
painted one has (REF) and most of its hue is taken out: any clean plaster will do, whatever its colour.
"""
import os

import numpy as np
from PIL import Image

SIZE = 1024
# slot: (metres across, metres up, tinted, mean lightness, what it is)
SLOTS = {
    "plaster": (4.0, 4.0, True, 0.90, "weathered lime plaster"),
    "stone": (2.4, 2.4, True, 0.70, "plinth of large sawn stone blocks"),
    "brick": (5 / 3, 5 / 3, True, 0.70, "old red brick, thick lime joints"),
    "clay": (2.4, 2.64, True, 0.62, "old clay pantile roof"),
    "metal": (2.4, 2.4, True, 0.70, "standing seam sheet metal roof"),
    "flat": (4.0, 4.0, True, 0.60, "bitumen / gravel flat roof"),
    "wood": (1.0, 2.0, True, 0.60, "painted door wood"),
    "interior_home": (2.4, 3.4, False, None, "twelve dim rooms behind house windows, 4 across x 3 down; or one file each: interior_home_1 .. _12"),
    "interior_shop": (4.0, 4.6, False, None, "four lit shop and cafe interiors, 2 x 2"),
}
TILES = ("plaster", "stone", "brick", "clay", "metal", "flat")
LUM = np.array((0.299, 0.587, 0.114))


def noise(rng, scale, shape=(SIZE, SIZE), aniso=1.0):
    """Seamless smooth noise, about -1..1, blobs of ~scale pixels (aniso > 1: longer up and down)."""
    f = np.fft.rfft2(rng.standard_normal(shape))
    ky = np.fft.fftfreq(shape[0])[:, None] * scale * aniso
    kx = np.fft.rfftfreq(shape[1])[None, :] * scale
    a = np.fft.irfft2(f * np.exp(-2.0 * (kx * kx + ky * ky)), s=shape)
    return a / (2.2 * a.std() + 1e-12)


def _smooth(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def _plaster(rng):
    big, mid, fine = noise(rng, 260), noise(rng, 60), noise(rng, 4)
    streak = noise(rng, 22, aniso=14)
    L = 0.80 + .035 * big + .030 * mid + .018 * fine + .025 * streak
    worn = _smooth(noise(rng, 90) + .5 * noise(rng, 18), .95, 1.35)            # rubbed patches, the coat under it
    crack = np.abs(noise(rng, 70) + .35 * noise(rng, 14))
    crack = (1 - _smooth(crack, .004, .016)) * _smooth(noise(rng, 200), .35, .8)
    L = L - .07 * worn - .16 * crack
    hue = np.stack([1 + .012 * mid, np.ones_like(mid), 1 - .025 * big - .02 * worn], 2)
    z = .0009 * fine + .0016 * noise(rng, 11) + .003 * mid - .002 * worn - .003 * crack
    return L[..., None] * hue, z, .86 + .05 * worn - .03 * mid


def _stone(rng):
    H, rows, cols = SIZE, 4, 2                                          # blocks 1.2 x 0.6 m, half bond
    y, x = np.mgrid[0:H, 0:H].astype(float) / H
    r = np.floor(y * rows).astype(int)
    xs = (x * cols + .5 * (r % 2)) % cols
    c = np.floor(xs).astype(int)
    fx, fy = (xs - c) * 1.2, (y * rows - r) * .6
    edge = np.minimum(np.minimum(fx, 1.2 - fx), np.minimum(fy, .6 - fy)) + .003 * noise(rng, 12)
    joint = 1 - _smooth(edge, .006, .016)
    tone = rng.uniform(-.055, .055, (rows, cols))[r, c]
    L = .70 + tone + .05 * noise(rng, 40) + .045 * noise(rng, 3) + .02 * noise(rng, 220) - .26 * joint
    z = -.010 * joint + .003 * noise(rng, 24) + .0016 * noise(rng, 5)
    return L[..., None] * np.array((1.01, 1, .97)), z, .82 + .1 * joint


def _brick(rng):
    """Bricks 0.28 x 0.08 m in a cross bond: 6 across, 20 courses."""
    y, x = np.mgrid[0:SIZE, 0:SIZE] / SIZE
    r = np.floor(y * 20).astype(int)
    n = np.where(r % 2, 12, 6)                    # headers, stretchers
    u = x * n + np.where(r % 2, .5, .25)
    c = np.floor(u).astype(int) % n
    fx, fy = u % 1, (y * 20) % 1
    d = np.minimum(np.minimum(fx, 1 - fx) / n, np.minimum(fy, 1 - fy) / 20) * 5 / 3
    face = _smooth(d + .003 * (noise(rng, 90) - .5), .004, .011)
    tone = rng.random((20, 12))[r, c]
    l = .50 + .17 * (tone - .5) + .07 * (noise(rng, 50) - .5) + .10 * (noise(rng, 4) - .5)
    col = l[..., None] * (1 + face[..., None] * (tone[..., None] - .5) * (.10, 0, -.06))
    col = col * face[..., None] + (.60 + .08 * (noise(rng, 60) - .5))[..., None] * np.array((.92, 1.04, 1.12)) * (1 - face[..., None])
    return col, face * .008 + .003 * noise(rng, 40), .86 + .08 * (1 - face)


def _clay(rng):
    H, cols, rows = SIZE, 12, 8                                          # pantiles 20 cm wide, 33 cm courses
    y, x = np.mgrid[0:H, 0:H].astype(float) / H
    r = np.floor(y * rows).astype(int)
    c = np.floor(x * cols).astype(int)
    fx, fy = x * cols - c, y * rows - r                                 # fy 0: the tile's upper end, 1: its nose
    wave = .5 + .5 * np.sin(2 * np.pi * (fx - .08))
    nose = _smooth(fy, .93, .985)
    z = .034 * wave ** 1.3 + .016 * fy * (1 - nose)
    tone = rng.normal(0, .055, (rows, cols))[r, c]
    odd = (rng.random((rows, cols)) < .07)[r, c]
    moss = _smooth(noise(rng, 70) + .4 * noise(rng, 9), .75, 1.3)
    L = .64 + tone + .035 * noise(rng, 16) + .03 * noise(rng, 3) + .05 * (wave - .5) - .10 * odd
    L = L - .30 * nose - .16 * (1 - _smooth(fy, 0, .10)) - .15 * _smooth(1 - wave, .82, 1)
    col = L[..., None] * np.array((1.0, 1.0, 1.0))
    col = col * (1 - .28 * moss[..., None]) + .28 * moss[..., None] * np.array((.44, .47, .36))
    return col, z + .001 * noise(rng, 4), .80 + .08 * moss


def _metal(rng):
    y, x = np.mgrid[0:SIZE, 0:SIZE].astype(float) / SIZE
    n = 4
    d = np.abs(((x * n + .5) % 1) - .5) / n * 2.4                       # metres from the nearest seam
    seam = 1 - _smooth(d, .008, .016)
    cross = 1 - _smooth(np.abs(y - .37) * 2.4, .003, .010)
    streak = noise(rng, 14, aniso=16)
    L = .70 + .035 * noise(rng, 150) + .03 * streak + .012 * noise(rng, 3) + .07 * seam - .10 * _smooth(d, .035, .012) * (
        1 - seam) - .10 * cross
    z = .022 * seam + .002 * noise(rng, 130) - .003 * cross
    return L[..., None] * np.ones(3), z, .46 + .08 * streak + .05 * noise(rng, 40)


def _flat(rng):
    y = np.mgrid[0:SIZE, 0:SIZE][0].astype(float) / SIZE
    lap = 1 - _smooth(np.abs((y * 4) % 1 - .5), .006, .018)
    L = .60 + .05 * noise(rng, 120) + .05 * noise(rng, 2.2) - .12 * lap + .03 * noise(rng, 25)
    return L[..., None] * np.ones(3), .002 * noise(rng, 3) + .004 * lap, .9 + .04 * noise(rng, 30)


def wood(rng, w, h):
    """(lightness about 1, height) of painted boards seen close, w x h pixels."""
    a = noise(rng, 3.0, (h, w), aniso=26) + .5 * noise(rng, 9, (h, w), aniso=18)
    return 1 + .09 * a, .0008 * a


def _src_dir():
    import vilnius_passthroughs as vpt
    return os.path.join(os.path.dirname(vpt.data_dir()), "facade_textures")


def picture(slot, part="color"):
    """A dropped-in picture of the slot, or None."""
    p = os.path.join(_src_dir(), f"{slot}_{part}.png")
    if not os.path.isfile(p):
        return None
    with Image.open(p) as im:
        return im.convert("RGB" if part in ("color", "normal") else "L")


def normal_from(z, metres_x, metres_y):
    """DirectX normal map (green down) of a seamless height field in metres."""
    h, w = z.shape
    gx = (np.roll(z, -1, 1) - np.roll(z, 1, 1)) * w / (2 * metres_x)
    gy = (np.roll(z, -1, 0) - np.roll(z, 1, 0)) * h / (2 * metres_y)
    n = np.dstack([-gx, -gy, np.ones_like(z)])
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    return np.clip(n * 127.5 + 128, 0, 255).astype(np.uint8)


def seam(a):
    """How much harder the picture's edges meet than its own neighbouring pixels do (1 or less = seamless). A joint between two
    rows is a hard step of its own, so the measure is the hardest steps inside the picture, not the usual ones."""
    l = a @ LUM if a.ndim == 3 else a
    worst = 0.
    for k in (l, l.T):
        inner = np.percentile(np.abs(np.diff(k, axis=0)).mean(1), 97) + 1e-6
        worst = max(worst, np.abs(k[0] - k[-1]).mean() / inner)
    return worst


def heal(a):
    """A picture without joints made seamless: its own middle blended over its edges."""
    n = a.shape[0]
    t = np.minimum(np.arange(n), n - 1 - np.arange(n)) / n
    f = _smooth(t, .02, .22)
    m = np.minimum(f[:, None], f[None, :])[..., None]
    return a * m + np.roll(a, (n // 2, n // 2), (0, 1)) * (1 - m)


def tile(slot):
    """(colour, normal, roughness, where from) of a seamless slot, uint8."""
    mx, my, _tint, ref, _what = SLOTS[slot]
    rng = np.random.default_rng([ord(c) for c in slot])
    im = picture(slot)
    if im is None:
        col, z, rough = {"plaster": _plaster, "stone": _stone, "brick": _brick, "clay": _clay, "metal": _metal, "flat": _flat}[slot](rng)
        n, src = normal_from(z, mx, my), "painted"
    else:
        a = np.asarray(im.resize((SIZE, SIZE), Image.LANCZOS), float) / 255
        rough_edge = seam(a)
        if rough_edge > 1.15 and slot == "plaster":
            a = heal(a)
        lum = a @ LUM
        col = lum[..., None] + .25 * ((a - lum[..., None]) - (a - lum[..., None]).mean((0, 1)))
        hp, nm, rg = (picture(slot, k) for k in ("height", "normal", "rough"))
        if nm is not None:
            n = np.array(nm.resize((SIZE, SIZE), Image.LANCZOS))
            n[..., 1] = 255 - n[..., 1]
        else:
            z = np.asarray(hp.resize((SIZE, SIZE), Image.LANCZOS), float) / 255 if hp is not None else lum
            n = normal_from((z - z.mean()) * .012, mx, my)
        rough = np.asarray(rg.resize((SIZE, SIZE)), float) / 255 if rg is not None else np.full(lum.shape, .85)
        src = "picture" if rough_edge <= 1.15 else "picture (edges blended)" if slot == "plaster" else "picture (NOT SEAMLESS, its edges will show)"
    if slot == "plaster":                          # (stains stay subtle: it covers whole streets)
        col = col.mean((0, 1)) + .6 * (col - col.mean((0, 1)))
    col = col * (ref / (col @ LUM).mean())
    return (np.clip(col * 255, 0, 255).astype(np.uint8), n, np.clip(rough * 255, 0, 255).astype(np.uint8), src)
