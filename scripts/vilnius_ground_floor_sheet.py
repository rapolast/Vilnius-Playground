"""The openings sheet of the ground-floor strips (vilnius_ground_floor.py): windows, doors, shop windows and gates,
painted here (no photo, no lettering), with a normal, a roughness and a night-light map in the same layout.

Every opening is one rectangle of the sheet; CELLS gives its place in metres (PXM pixels a metre). The wall round it is
not in the sheet: that is tinted plaster geometry, so the paint colour of a building never tints its glass or doors.
"""
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

import vilnius_facade_textures as tex

PXM = 165
W, H = 4096, 2048            # doors, shops and gates in the left half, windows in the right
SS = 2                      # painted at this many times the size, then reduced
GAP = 8                    # px between cells (their edges are bled into it, for the mips)

# name: (kind, width m, height m, variant)
SPEC = [
    # name_<k>: the same window with room k behind it (ROOMS), so that no two neighbours look alike
    *[(f"win_{'abcde'[v]}_{k}", "window", 1.10, 1.75, v) for v in range(5) for k in range(12)],
    ("shop_a", "shop", 1.90, 2.30, 0), ("shop_b", "shop", 1.90, 2.30, 1), ("shop_c", "shop", 1.90, 2.30, 2),
    ("shop_d", "shop", 1.90, 2.30, 3),
    ("door_a", "door", 1.25, 2.65, 0), ("door_b", "door", 1.25, 2.65, 1), ("door_c", "door", 1.25, 2.65, 2),
    ("door_d", "door", 1.25, 2.65, 3), ("sdoor_a", "sdoor", 1.10, 2.65, 0), ("sdoor_b", "sdoor", 1.10, 2.65, 1),
    ("shutter_a", "shutter", 0.52, 1.75, 0), ("shutter_b", "shutter", 0.52, 1.75, 1),
    ("gate_a", "gate", 2.60, 3.00, 0), ("gate_b", "gate", 2.60, 3.00, 1),            # board leaves, set back in the dark
    ("gate_o", "gate", 2.60, 3.00, 2), ("gate_g", "gate", 2.60, 3.00, 3),            # an open passage; one behind a grille
]
ROOMS = 12
LIT = {1: (255, 206, 138), 2: (214, 170, 112), 4: (232, 190, 128), 6: (236, 160, 96), 8: (255, 206, 138), 9: (250, 214, 160)}
FRAMES = [                    # white, brown, cream, grey green, charred brown (brick houses)
    (226, 222, 210), (84, 58, 40), (214, 204, 182), (70, 78, 70), (58, 44, 36)]
DOORS = [(92, 56, 34), (58, 74, 62), (112, 74, 44), (74, 40, 34)]
SHOPF = [(46, 50, 50), (84, 54, 36), (52, 66, 58), (96, 92, 84)]


def _layout():
    out = {}
    for left, right, windows in ((0, W // 2, False), (W // 2, W, True)):
        x, y, row = left + GAP, GAP, 0
        for name, kind, w, h, v in SPEC:
            if (kind == "window") != windows:
                continue
            pw, ph = int(round(w * PXM)), int(round(h * PXM))
            if x + pw + GAP > right:
                x, y, row = left + GAP, y + row + 2 * GAP, 0
            out[name] = (x, y, pw, ph)
            x += pw + 2 * GAP
            row = max(row, ph)
        if y + row + GAP > H:
            raise ValueError("the sheet is full")
    return out


CELLS = _layout()
SIZE = {n: (w, h) for n, _k, w, h, _v in SPEC}
KIND = {n: k for n, k, _w, _h, _v in SPEC}


def uv(name):
    """(u0, v0, u1, v1), v up, half a pixel inside the cell."""
    x, y, w, h = CELLS[name]
    return (x + .5) / W, 1 - (y + h - .5) / H, (x + w - .5) / W, 1 - (y + .5) / H


class _Cell:
    """One cell's layers, in metres from its top left: colour, height (m), roughness, light."""

    def __init__(self, w, h, base):
        self.k = PXM * SS
        self.size = (int(round(w * PXM)) * SS, int(round(h * PXM)) * SS)
        self.c = Image.new("RGB", self.size, base)
        self.z = Image.new("L", self.size, 128)         # 128 = 0, 1 step = 0.5 mm
        self.r = Image.new("L", self.size, 200)
        self.e = Image.new("RGB", self.size, (0, 0, 0))

    def box(self, x0, y0, x1, y1, col=None, z=None, r=None, e=None):
        q = [int(round(v * self.k)) for v in (x0, y0, x1, y1)]
        if q[2] <= q[0] or q[3] <= q[1]:
            return
        q = (q[0], q[1], q[2] - 1, q[3] - 1)
        for im, v in ((self.c, col), (self.z, None if z is None else int(128 + z * 2000)),
                      (self.r, r), (self.e, e)):
            if v is not None:
                ImageDraw.Draw(im).rectangle(q, fill=v)

    def paste(self, x0, y0, x1, y1, im):
        q = [int(round(v * self.k)) for v in (x0, y0, x1, y1)]
        self.c.paste(im.resize((max(1, q[2] - q[0]), max(1, q[3] - q[1])), Image.BICUBIC), (q[0], q[1]))


def _shade(c, f):
    return tuple(int(max(0, min(255, v * f))) for v in c)


def _picture_room(rng, w, h, kind, k=None):
    """A dropped-in interior: <slot>_<k + 1>_color.png on its own, or one field of the whole sheet; None without."""
    im = tex.picture(f"interior_{kind}_{k + 1}") if k is not None else None
    cols, rows = (4, 3) if kind == "home" else (2, 2)
    if im is None:
        im = tex.picture("interior_" + kind)
        if im is None:
            return None
        k = int(rng.integers(0, cols * rows)) if k is None else k
        qx, qy = im.width / cols, im.height / rows
        a, b = k % cols, k // cols
        im = im.crop((int(a * qx) + 2, int(b * qy) + 2, int((a + 1) * qx) - 2, int((b + 1) * qy) - 2))
    f = min(im.width / w, im.height / h)
    cw, ch = int(w * f), int(h * f)
    x0, y0 = (im.width - cw) // 2, im.height - ch
    im = im.crop((x0, y0, x0 + cw, y0 + ch)).resize((max(8, int(w * 330)), max(8, int(h * 330))), Image.LANCZOS)
    a = np.asarray(im, float)                          # (a room behind glass by day: however bright the picture is)
    f = (62 if kind == "home" else 84) / max(float((a @ np.array((.299, .587, .114))).mean()), 1)
    return Image.fromarray(np.clip(a * min(max(f, .25), 1.6), 0, 255).astype(np.uint8))


def lit_rooms():
    """{room: its light at night}: the painted ones as LIT says; of the pictures the half with the warmest lamps."""
    warm = {}
    for k in range(ROOMS):
        im = _picture_room(np.random.default_rng(0), 1.10, 1.75, "home", k)
        if im is not None:
            a = np.asarray(im.resize((64, 100)), float)
            warm[k] = float(np.percentile(a[..., 0] * 1.4 - a[..., 2] * .6, 96))
    out = {k: v for k, v in LIT.items() if k not in warm}
    out.update({k: (255, 212, 150) for k in sorted(warm, key=warm.get)[len(warm) // 2:]})
    return out


def _room(rng, w, h, kind):
    """What is seen through a pane: a dim room, brighter low down, with curtains or shop shelves, very soft."""
    got = _picture_room(rng, w, h, kind)
    if got is not None:
        return got
    W0, H0 = max(8, int(w * 60)), max(8, int(h * 60))
    y = np.linspace(0, 1, H0)[:, None]
    base = np.array({"home": (40, 43, 46), "shop": (56, 50, 43)}[kind], float)
    a = base * (0.75 + 0.55 * y[..., None]) * np.ones((H0, W0, 1))
    im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    if kind == "shop":
        for _ in range(int(9 * w)):                       # goods, lamps, people: only soft patches of colour
            x = rng.integers(0, W0)
            y0 = int(H0 * rng.uniform(.42, .92))
            s = int(rng.uniform(3, 11))
            tone = np.array(((150, 132, 108), (104, 82, 62), (92, 98, 100), (128, 88, 70))[rng.integers(0, 4)])
            c = tuple(int(v) for v in tone * rng.uniform(.6, 1.05))
            d.rectangle((x - s, y0 - int(s * rng.uniform(.6, 2)), x + s, y0 + s), fill=c)
        for _ in range(max(2, int(2 * w))):
            x, y0 = rng.integers(4, W0 - 4), int(H0 * rng.uniform(.08, .24))
            d.ellipse((x - 3, y0 - 3, x + 3, y0 + 3), fill=(236, 206, 150))
        d.rectangle((0, int(H0 * .90), W0, H0), fill=(74, 62, 50))
    im = im.filter(ImageFilter.GaussianBlur(2.2 if kind == "shop" else 3))
    a = np.asarray(im, float)
    # the sky and the houses opposite, faint in the glass
    x = np.linspace(0, 1, W0)[None, :]
    sky = np.clip(1.15 - 1.9 * y + .25 * np.sin(5 * x + rng.uniform(0, 6)), 0, 1)[..., None]
    a = a * (1 - .30 * sky) + np.array((118, 130, 142)) * .30 * sky
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def _pane(c, rng, x0, y0, x1, y1, kind, lit):
    c.paste(x0, y0, x1, y1, _room(rng, x1 - x0, y1 - y0, kind))
    c.box(x0, y0, x1, y1, z=-.022, r=20, e=lit)


def _cloth(im, x0, y0, x1, y1, col, alpha, fold=.09, amp=.22):
    """Hanging cloth over part of a room picture (metres), its folds `fold` m apart."""
    q = [int(v * 330) for v in (x0, y0, x1, y1)]
    a = np.asarray(im.crop(q), float)
    if not a.size:
        return
    x = np.arange(a.shape[1]) / 330
    f = 1 - amp * (.5 + .5 * np.sin(2 * np.pi * x / fold + 1.3 * np.sin(x * 17)))
    y = np.linspace(1.04, .86, a.shape[0])[:, None]
    c = (f[None, :] * y)[..., None] * np.array(col, float)
    im.paste(Image.fromarray(np.clip(a * (1 - alpha) + c * alpha, 0, 255).astype(np.uint8)), (q[0], q[1]))


def _home(rng, w, h, k):
    """Room k of ROOMS behind a whole window, w x h metres at 330 px: mostly dim, each dressed another way."""
    got = _picture_room(rng, w, h, "home", k)
    if got is not None:
        im = got
    else:
        W0, H0 = int(w * 330), int(h * 330)
        y = np.linspace(0, 1, H0)[:, None, None]
        base = np.array(((34, 37, 41), (46, 43, 39), (52, 50, 46), (38, 40, 40), (44, 42, 40), (40, 42, 44), (48, 38, 32),
                         (42, 44, 42), (74, 58, 40), (62, 50, 38), (40, 42, 46), (36, 40, 42))[k], float)
        im = Image.fromarray(np.clip(base * (.7 + .6 * y) * np.ones((H0, W0, 1)), 0, 255).astype(np.uint8))
        d = ImageDraw.Draw(im)
        box = lambda x0, y0, x1, y1, c: d.rectangle([int(v * 330) for v in (x0, y0, x1, y1)], fill=c)       # noqa: E731
        if k in (0, 7, 11):                            # the far wall with a door left open
            box(w * .55, h * .35, w * .82, h, (62, 60, 56) if k else (52, 54, 56))
        if k == 8:                                     # a standard lamp and a picture
            box(w * .16, h * .30, w * .42, h * .48, (112, 92, 62))
            box(w * .19, h * .32, w * .39, h * .46, (66, 74, 72))
            box(w * .705, h * .62, w * .715, h, (40, 32, 26))
            d.polygon([int(v * 330) for v in (w * .62, h * .62, w * .80, h * .62, w * .76, h * .50, w * .66, h * .50)],
                      fill=(255, 224, 160))
        if k == 9:                                     # bookshelves
            for r in range(6):
                y0, x = h * (.12 + .145 * r), .10
                while x < w - .14:
                    bw = rng.uniform(.018, .045)
                    c = ((122, 62, 44), (78, 86, 92), (142, 120, 82), (64, 82, 62), (150, 142, 124))[rng.integers(0, 5)]
                    box(x, y0 + rng.uniform(.0, .05), x + bw, y0 + h * .125, c)
                    x += bw + .004
                box(.06, y0 + h * .125, w - .06, y0 + h * .14, (74, 54, 38))
        im = im.filter(ImageFilter.GaussianBlur(5 if k != 9 else 2.5))
        if k in (1, 11):                               # net curtains drawn aside
            _cloth(im, 0, 0, w * .34, h, (196, 194, 184), .72)
            if k == 1:
                _cloth(im, w * .66, 0, w, h, (196, 194, 184), .72)
        if k == 2:                                     # a net over the whole window
            _cloth(im, 0, 0, w, h, (184, 182, 172), .66, .075, .28)
        if k == 3:                                     # a cafe curtain, its rail half way up
            _cloth(im, 0, h * .52, w, h, (212, 206, 192), .82, .06, .3)
            ImageDraw.Draw(im).rectangle((0, int(h * 330 * .515), im.width, int(h * 330 * .525)), fill=(120, 96, 60))
        if k == 4:                                     # a roller blind part way down
            _cloth(im, 0, 0, w, h * .46, (206, 190, 158), .96, 9, .02)
            ImageDraw.Draw(im).rectangle((0, int(h * 330 * .455), im.width, int(h * 330 * .47)), fill=(150, 132, 100))
        if k == 5:                                     # venetian blinds
            d, n = ImageDraw.Draw(im), int(h / .05)
            for i in range(n):
                y0 = i * h / n * 330
                d.rectangle((0, int(y0), im.width, int(y0 + 10)), fill=(158, 160, 158))
                d.rectangle((0, int(y0 + 10), im.width, int(y0 + 12)), fill=(96, 98, 98))
        if k == 6:                                     # heavy curtains
            _cloth(im, 0, 0, w * .30, h, (134, 60, 44), .95, .11, .5)
            _cloth(im, w * .70, 0, w, h, (134, 60, 44), .95, .11, .5)
            _cloth(im, w * .30, 0, w * .70, h, (170, 164, 150), .45)
        if k == 10:                                    # a white blind all the way down
            _cloth(im, 0, 0, w, h, (188, 186, 178), .93, 9, .03)
        if k in (7, 11):                               # pots on the sill
            d = ImageDraw.Draw(im)
            for x in ((.26, .78) if k == 7 else (.70,)):
                x0, y0 = w * x * 330, (h - .09) * 330
                for _ in range(46):
                    a, r = rng.uniform(0, 6.28), rng.uniform(0, 44)
                    px, py, g = x0 + np.cos(a) * r, y0 - 78 + np.sin(a) * r, rng.uniform(.6, 1.2)
                    d.ellipse((px - 8, py - 6, px + 8, py + 6), fill=(int(62 * g), int(92 * g), int(48 * g)))
                d.polygon((x0 - 26, y0 - 44, x0 + 26, y0 - 44, x0 + 19, y0, x0 - 19, y0), fill=(142, 78, 52))
        im = im.filter(ImageFilter.GaussianBlur(1.2))
    # the sky over the houses opposite, faint in the glass; its roof line another in each window
    a = np.asarray(im, float) * (.80 if got is None else 1) * (.62 if got is None and k == 9 else 1)      # (glass and depth)
    H0, W0 = a.shape[:2]
    x, y = np.linspace(0, 1, W0)[None, :], np.linspace(0, 1, H0)[:, None]
    line = .40 + .10 * np.sin(3 * x + k * 1.7) + .06 * np.sign(np.sin(7 * x + k * 2.3))
    sky = np.clip((line - y) * 14 + .5, 0, 1) * (.14 + .22 * ((k * 5) % 12) / 11)
    a = a * (1 - sky[..., None]) + np.array((150, 168, 186)) * sky[..., None]
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def _window(rng, w, h, v, k, lit):
    f = FRAMES[v]
    c = _Cell(w, h, f)
    c.box(0, 0, w, h, z=0, r=130)
    t, m = .065, .05
    ty = h * .34
    mid = w / 2
    im = _home(rng, w, h, k)
    c.paste(0, 0, w, h, im)
    c.box(0, 0, w, h, z=-.022, r=20)
    if k in lit:                                       # at night the room itself glows, not a flat field
        g = np.asarray(im.resize(c.size, Image.BICUBIC), float) @ np.array((.299, .587, .114))
        g = np.clip(.35 + .65 * g / max(np.percentile(g, 90), 1), 0, 1)[..., None] * np.array(lit[k])
        c.e.paste(Image.fromarray(g.astype(np.uint8)))
    bar = lambda x0, y0, x1, y1, col=f, z=0: c.box(x0, y0, x1, y1, col=col, z=z, r=130, e=(0, 0, 0))         # noqa: E731
    dark = _shade((30, 31, 32), .9)
    for a, b in ((t, mid - m / 2), (mid + m / 2, w - t)):
        for y0, y1 in ((t, ty - m / 2), (ty + m / 2, h - t)):       # the sash's shadow on the glass
            c.box(a, y0, b, y0 + .02, col=dark, e=(0, 0, 0))
            c.box(a, y0, a + .012, y1, col=dark, e=(0, 0, 0))
        low = {0: (.5,), 1: (.5,), 4: (1 / 3, 2 / 3)}.get(v, ())        # more glazing bars in the old casements
        for q in low:
            yb = ty + (h - ty) * q
            bar(a, yb - .012, b, yb + .012, z=-.006)
        if v == 4:
            bar((a + b) / 2 - .011, t, (a + b) / 2 + .011, h - t, z=-.006)
    for q in ((0, 0, w, t), (0, h - t, w, h), (0, 0, t, h), (w - t, 0, w, h)):
        bar(*q)
    bar(mid - m / 2, 0, mid + m / 2, h, _shade(f, .97), .004)
    bar(0, ty - m / 2, w, ty + m / 2, _shade(f, 1.03), .006)
    bar(0, ty + m / 2, w, ty + m / 2 + .012, _shade(f, .55))
    c.box(mid + .012, h * .62, mid + .022, h * .62 + .09, col=(150, 140, 110), z=.01, r=80)
    return c


def _shop(rng, w, h, v):
    f = SHOPF[v]
    c = _Cell(w, h, f)
    c.box(0, 0, w, h, z=0, r=110)
    lit = ((255, 214, 150), (255, 196, 122), (244, 226, 190), (255, 208, 140))[v]
    t, base, ty = .07, .32, h * .24
    n = 1 if v in (0, 3) else 2
    for i in range(n):
        a = t + i * (w - 2 * t + .05) / n
        b = a + (w - 2 * t + .05) / n - .05
        _pane(c, rng, a, ty + .03, b, h - base, "shop", lit)
        _pane(c, rng, a, t, b, ty - .03, "shop", lit)
        c.box(a, ty + .03, b, ty + .055, col=(24, 24, 24), e=(0, 0, 0))
        c.box(a + .06, h - base + .07, b - .06, h - .07, col=_shade(f, 1.12), z=-.012, r=120)
        c.box(a + .06, h - base + .07, b - .06, h - base + .085, col=_shade(f, .5))
    c.box(0, h - base - .02, w, h - base + .02, col=_shade(f, 1.3), z=.012, r=100)
    c.box(0, h - base + .02, w, h - base + .032, col=_shade(f, .5))
    return c


def _grain(c, rng, x0, y0, x1, y1, amt=1.0):
    q = [int(v * c.k) for v in (x0, y0, x1, y1)]
    w, h = q[2] - q[0], q[3] - q[1]
    im = tex.picture("wood")
    if im is None:
        g, _z = tex.wood(rng, w, h)
    else:
        g = np.asarray(im.convert("L").resize((max(8, w // 2), h), Image.LANCZOS), float)
        g = np.tile(g / g.mean(), (1, 3))[:, :w]
    a = np.asarray(c.c.crop(q), float) * (1 + amt * (g - 1))[..., None]
    c.c.paste(Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)), (q[0], q[1]))


def _shutter(rng, w, h, v):
    f = ((66, 84, 70), (104, 70, 46))[v]
    c = _Cell(w, h, f)
    c.box(0, 0, w, h, z=0, r=150)
    for y0, y1 in ((.07, h / 2 - .04), (h / 2 + .04, h - .07)):
        c.box(.06, y0, w - .06, y1, col=_shade(f, .7), z=-.01)
        n = int((y1 - y0) / .055)
        for i in range(n):
            y = y0 + (y1 - y0) * i / n
            c.box(.06, y, w - .06, y + .034, col=_shade(f, 1.1), z=.002)
            c.box(.06, y + .034, w - .06, y + .045, col=_shade(f, .42), z=-.012)
    _grain(c, rng, 0, 0, w, h, .7)
    return c


def _panel(c, x0, y0, x1, y1, f):
    c.box(x0, y0, x1, y1, col=_shade(f, .62), z=-.012, r=150)
    c.box(x0 + .018, y0 + .018, x1, y1, col=_shade(f, 1.25))
    c.box(x0 + .018, y0 + .018, x1 - .018, y1 - .018, col=_shade(f, .92))
    c.box(x0 + .05, y0 + .05, x1 - .05, y1 - .05, col=_shade(f, 1.06), z=.004)


def _door(rng, w, h, v):
    f = DOORS[v]
    c = _Cell(w, h, _shade(f, .9))
    c.box(0, 0, w, h, z=0, r=140)
    t, th = .06, .50
    _pane(c, rng, t, t, w - t, th - .04, "home", (255, 210, 150))
    for i in range(1, 4):
        x = t + (w - 2 * t) * i / 4
        c.box(x - .012, t, x + .012, th - .04, col=f, z=.002, r=140, e=(0, 0, 0))
    c.box(0, th - .04, w, th + .03, col=_shade(f, 1.12), z=.014)
    c.box(0, th + .03, w, th + .045, col=_shade(f, .4))
    for a, b in ((t, w / 2 - .008), (w / 2 + .008, w - t)):
        c.box(a, th + .045, b, h - .04, col=f, z=-.004)
        for y0, y1 in ((th + .13, th + .85), (th + .95, th + 1.20), (th + 1.30, h - .14)):
            _panel(c, a + .075, y0, b - .075, y1, f)
    c.box(w / 2 - .008, th + .045, w / 2 + .008, h - .04, col=(18, 14, 12), z=-.02)
    c.box(w / 2 + .03, th + 1.02, w / 2 + .052, th + 1.20, col=(176, 150, 92), z=.03, r=60)
    _grain(c, rng, 0, th, w, h)
    c.box(0, h - .12, w, h - .03, col=_shade(f, .7), z=.002)
    return c


def _sdoor(rng, w, h, v):
    f = SHOPF[v]
    c = _Cell(w, h, f)
    c.box(0, 0, w, h, z=0, r=110)
    lit = (255, 212, 146)
    _pane(c, rng, .07, .07, w - .07, .46, "shop", lit)
    c.box(.05, .52, w - .05, h - .02, col=_shade(f, 1.15), z=-.006)
    _pane(c, rng, .17, .64, w - .17, h - .42, "shop", lit)
    c.box(.17, h - .32, w - .17, h - .12, col=_shade(f, .9), z=-.014)
    c.box(w - .15, 1.35, w - .125, 1.75, col=(190, 184, 170), z=.03, r=50)
    return c


def _passage(c, w, h):
    """An open carriage way seen from the street: dark vault, plastered sides, setts, the yard's light at its end."""
    W0, H0 = c.size
    y, x = np.mgrid[0:H0, 0:W0].astype(float)
    x, y = x / W0 * 2 - 1, y / H0
    cx, cy, ex, et, eb = .10, .60, .17, .46, .74                    # the far end: centre, half width, top, bottom
    left, right = (x + 1) / (cx - ex + 1), (1 - x) / (1 - cx - ex)
    top, bot = y / et, (1 - y) / (1 - eb)
    d = np.clip(np.minimum(np.minimum(left, right), np.minimum(top, bot)), 0, 1)       # 0 at the street, 1 at the end
    side = np.minimum(left, right) <= np.minimum(top, bot)
    floor = ~side & (bot < top)
    lum = np.where(side, 92, np.where(floor, 88, 54)) * (.20 + .80 * (1 - d) ** 1.7)
    lum = lum * np.where(side, .82 + .18 * np.clip(y * 1.6, 0, 1), 1)
    z = 1 / np.maximum(1 - d * .86, .1)
    joint = floor & ((np.abs((z * 5) % 1 - .5) > .43) | (np.abs(((x - cx) * z * 7) % 1 - .5) > .45))
    lum = np.where(joint, lum * .72, lum)
    col = lum[..., None] * np.where(side[..., None], (1.06, 1.0, .88), (1.0, .99, .95))
    end = d >= .999
    yard = np.where(((y - et) / (eb - et))[..., None] < .72, (176, 168, 146), (120, 114, 104))
    col = np.where(end[..., None], yard * (.75 + .25 * np.sin(x * 60) ** 2)[..., None], col)
    c.c.paste(Image.fromarray(np.clip(col, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(2)))
    c.box(0, 0, w, h, z=0, r=225)


def _gate(rng, w, h, v):
    f = ((84, 56, 38), (74, 40, 32), (60, 58, 54), (44, 44, 46))[v]
    c = _Cell(w, h, f)
    c.box(0, 0, w, h, z=0, r=165)
    if v >= 2:
        _passage(c, w, h)
        if v == 3:                                     # wrought iron leaves
            for x in np.arange(.06, w, .12):
                c.box(x - .011, 0, x + .011, h, col=(24, 24, 26), z=.012, r=110)
            for y in (.62, .70, h - .95, h - .12):
                c.box(0, y - .018, w, y + .018, col=(28, 28, 30), z=.016, r=110)
            c.box(w / 2 - .03, 0, w / 2 + .03, h, col=(20, 20, 22), z=.02, r=110)
    else:
        n = 14
        for i in range(n):
            a = w * i / n
            c.box(a, 0, a + w / n, h, col=_shade(f, rng.uniform(.86, 1.1)))
            c.box(a, 0, a + .010, h, col=_shade(f, .35), z=-.008)
        _grain(c, rng, 0, 0, w, h, 1.6)
        for y in (.72, 1.75, h - .28):
            c.box(.05, y, w - .05, y + .13, col=_shade(f, .82), z=.014)
            c.box(.05, y + .13, w - .05, y + .145, col=_shade(f, .3))
            for i in range(2, n - 1, 2):
                x = w * (i + .5) / n
                c.box(x - .012, y + .05, x + .012, y + .075, col=(48, 46, 44), z=.022, r=90)
        c.box(w / 2 - .01, 0, w / 2 + .01, h, col=(16, 13, 11), z=-.02)
    # it lies deep in the wall: dark under its arch and along its jambs
    H0, W0 = c.size[1], c.size[0]
    y, x = np.mgrid[0:H0, 0:W0] / c.k
    s = (.30 + .70 * np.clip(y / 1.15, 0, 1) ** .8) * (.55 + .45 * np.clip(x / .32, 0, 1)) * (.70 + .30 * np.clip((w - x) / .22, 0, 1))
    c.c = Image.fromarray(np.clip(np.asarray(c.c, float) * s[..., None], 0, 255).astype(np.uint8))
    return c


def paint(seed=22):
    """(colour, normal (DirectX, green down), roughness, light) as uint8 arrays of the whole sheet."""
    C = np.full((H, W, 3), 110, np.uint8)
    N = np.zeros((H, W, 3), np.uint8)
    N[:] = (128, 128, 255)
    Ro = np.full((H, W), 200, np.uint8)
    E = np.zeros((H, W, 3), np.uint8)
    lit = lit_rooms()
    for i, (name, kind, w, h, v) in enumerate(SPEC):
        rng = np.random.default_rng(seed * 100 + i)
        c = {"window": lambda: _window(rng, w, h, v, int(name.split("_")[-1]), lit), "shutter": lambda: _shutter(rng, w, h, v),
             "shop": lambda: _shop(rng, w, h, v), "door": lambda: _door(rng, w, h, v),
             "sdoor": lambda: _sdoor(rng, w, h, v), "gate": lambda: _gate(rng, w, h, v)}[kind]()
        x, y, pw, ph = CELLS[name]
        z = np.asarray(c.z.filter(ImageFilter.GaussianBlur(SS * .8)).resize((pw, ph), Image.BOX), float) / 2000 * PXM
        gy, gx = np.gradient(z)
        n = np.dstack([-gx * .5, -gy * .5, np.ones_like(z)])          # (image rows go down: green down is +row)
        n /= np.linalg.norm(n, axis=2, keepdims=True)
        maps = [(C, np.asarray(c.c.resize((pw, ph), Image.BOX))),
                (N, np.clip(n * 127.5 + 128, 0, 255).astype(np.uint8)),
                (Ro, np.asarray(c.r.resize((pw, ph), Image.BOX))), (E, np.asarray(c.e.resize((pw, ph), Image.BOX)))]
        for dst, src in maps:
            pad = ((GAP, GAP), (GAP, GAP)) + (((0, 0),) if src.ndim == 3 else ())
            dst[y - GAP:y + ph + GAP, x - GAP:x + pw + GAP] = np.pad(src, pad, mode="edge")
    return C, N, Ro, E
