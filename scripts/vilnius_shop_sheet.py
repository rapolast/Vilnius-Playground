"""The one picture sheet of the modelled shop interiors (vilnius_shop_rooms.py): walls, floors, filled shelves, boards.

Every cell is painted here. 8 x 8 cells of 2 x 2 m each; paint() gives (colours, glow at night).
"""
import math

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

N, C = 8, 512                   # cells a side, pixels a cell
S = C * N
NAMES = [
    "w_white", "w_brick", "w_metro", "w_wood", "w_dark", "w_leaf", "w_stripe", "w_old",
    "f_oak", "f_herring", "f_check", "f_stone", "f_terrazzo", "f_dark", "c_white", "c_beams",
    "s_books", "s_books2", "s_wine", "s_spirits", "s_jars", "s_bread", "s_shoes", "s_folded",
    "s_souvenir", "s_toys", "s_cosmetics", "s_pharmacy", "s_phones", "s_plants", "s_records", "s_bags",
    "s_glasses", "s_fridge", "s_ceramic", "s_linen", "s_tea", "s_grocery", "s_cheese", "s_amber",
    "b_chalk", "b_menu", "b_travel", "b_sale", "p_1", "p_2", "p_3", "p_4",
    "mirror", "screen", "coffee", "case_cake", "case_jewel", "case_deli", "cloth_check", "cloth_white",
    "wood_light", "wood_dark", "metal", "plain", "lamp", "flowers", "bottles_row", "leaves"]
AT = {n: (i % N, i // N) for i, n in enumerate(NAMES)}
GLOW = {"lamp": 1.0, "screen": .9, "s_spirits": .85, "s_fridge": .85, "b_menu": .9, "case_cake": .75, "case_jewel": .8, "case_deli": .75, "s_phones": .6,
        "c_white": .6}


def uv(name, a=0., b=0., c=1., d=1.):
    """(u0, v0, u1, v1) of a part of a cell: a..c across, b..d up."""
    x, y = AT[name]
    e = 3 / C
    f = lambda t: e + t * (1 - 2 * e)                                                                  # noqa: E731
    return (x + f(a)) / N, 1 - (y + 1 - f(b)) / N, (x + f(c)) / N, 1 - (y + 1 - f(d)) / N


def _noise(rng, k, amp):
    a = rng.standard_normal((max(2, C // k), max(2, C // k)))
    return np.asarray(Image.fromarray(a.astype(np.float32)).resize((C, C), Image.BICUBIC)) * amp


def _flat(rng, col, amp=5., k=40):
    a = np.ones((C, C, 3)) * col + _noise(rng, k, amp)[..., None] + _noise(rng, 2, amp * .5)[..., None]
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def _grain(rng, col, across=False, amp=14.):
    a = np.asarray(Image.fromarray(rng.standard_normal((10, C)).astype(np.float32)).resize((C, C), Image.BICUBIC)) * amp
    a = a * .6 + _noise(rng, 30, amp * .4)
    a = a.T if across else a
    return Image.fromarray(np.clip(np.ones((C, C, 3)) * col + a[..., None], 0, 255).astype(np.uint8))


def _c(c, f=1.):
    return tuple(int(min(255, max(0, v * f))) for v in c)


def _wall(rng, n):
    if n == "w_white":
        return _flat(rng, (228, 224, 214), 3)
    if n == "w_dark":
        return _flat(rng, (62, 66, 64), 4)
    if n == "w_old":
        im = _flat(rng, (206, 192, 168), 9, 90)
        d = ImageDraw.Draw(im)
        for r in range(24):                        # bare brick where the plaster is gone
            for c in range(11):
                x, y = c * 48 + (24 if r % 2 else 0) - 12, r * 21.4
                if math.sin(c * 1.3 + r * .21) + math.cos(r * .37 - c * .5) > 1.05:
                    d.rectangle((x, y, x + 45, y + 18), fill=_c((158, 92, 68), rng.uniform(.8, 1.1)))
        return im
    if n == "w_brick":
        im = _flat(rng, (150, 138, 126), 6)
        d = ImageDraw.Draw(im)
        for r in range(24):
            for c in range(-1, 9):
                x, y = c * 64 + (32 if r % 2 else 0), r * C / 24
                d.rectangle((x + 2, y + 2, x + 61, y + C / 24 - 3), fill=_c((160, 82, 60), rng.uniform(.72, 1.12)))
        return im
    if n == "w_metro":
        im = _flat(rng, (178, 178, 172), 2)
        d = ImageDraw.Draw(im)
        for r in range(16):
            for c in range(-1, 9):
                x, y = c * 64 + (32 if r % 2 else 0), r * 32
                q = rng.uniform(.94, 1.03)
                d.rectangle((x + 1, y + 1, x + 62, y + 30), fill=_c((226, 228, 224), q))
                d.line((x + 3, y + 4, x + 58, y + 4), fill=(250, 250, 248), width=2)
        return im
    if n == "w_wood":
        im = _grain(rng, (128, 84, 52))
        d = ImageDraw.Draw(im)
        for x in range(0, C, 64):
            d.line((x, 0, x, C), fill=(66, 40, 24), width=4)
            d.line((x + 4, 0, x + 4, C), fill=(158, 110, 72), width=2)
        return im
    if n == "w_leaf":
        im = _flat(rng, (38, 66, 58), 3)
        d = ImageDraw.Draw(im)
        for _ in range(150):
            x, y, a, l = rng.uniform(0, C), rng.uniform(0, C), rng.uniform(0, 6.28), rng.uniform(24, 60)
            col = _c((88, 128, 92), rng.uniform(.6, 1.2))
            for ox in (-C, 0, C):
                p = (x + ox + l * math.cos(a), y + l * math.sin(a))
                q = (l * .22 * math.sin(a), -l * .22 * math.cos(a))
                m = (x + ox + l * .5 * math.cos(a), y + l * .5 * math.sin(a))
                d.polygon([(x + ox, y), (m[0] + q[0], m[1] + q[1]), p, (m[0] - q[0], m[1] - q[1])], fill=col)
        return im
    im = _flat(rng, (196, 176, 146), 3)                # stripes
    d = ImageDraw.Draw(im)
    for x in range(0, C, 64):
        d.rectangle((x, 0, x + 30, C), fill=(152, 72, 66))
        d.line((x + 36, 0, x + 36, C), fill=(120, 58, 54), width=2)
    return im


def _floor(rng, n):
    if n in ("f_oak", "f_dark"):
        col = (168, 126, 84) if n == "f_oak" else (74, 54, 42)
        im = Image.new("RGB", (C, C))
        for r in range(8):
            b = _grain(rng, _c(col, rng.uniform(.86, 1.1)), True).crop((0, 0, C, 64))
            im.paste(b, (0, r * 64))
            d = ImageDraw.Draw(im)
            d.line((0, r * 64, C, r * 64), fill=_c(col, .5), width=2)
            x = int(rng.integers(40, C - 40))
            d.line((x, r * 64, x, r * 64 + 64), fill=_c(col, .5), width=2)
        return im
    if n == "f_herring":
        im = _flat(rng, (140, 98, 62), 5)
        d = ImageDraw.Draw(im)
        for r in range(-2, 18):
            for c in range(-1, 9):
                x, y, q = c * 64, r * 32, _c((166, 118, 76), rng.uniform(.78, 1.12))
                d.polygon([(x, y), (x + 32, y + 32), (x + 32, y + 62), (x, y + 30)], fill=q)
                d.polygon([(x + 64, y), (x + 32, y + 32), (x + 32, y + 62), (x + 64, y + 30)], fill=_c(q, .86))
        return im
    if n == "f_check":
        im = _flat(rng, (222, 216, 202), 5)
        d = ImageDraw.Draw(im)
        for r in range(8):
            for c in range(8):
                if (r + c) % 2:
                    d.rectangle((c * 64, r * 64, c * 64 + 63, r * 64 + 63), fill=_c((52, 50, 50), rng.uniform(.8, 1.2)))
        return im
    if n == "f_stone":
        im = _flat(rng, (150, 146, 138), 9)
        d = ImageDraw.Draw(im)
        for v in range(0, C, 128):
            d.line((0, v, C, v), fill=(96, 92, 86), width=3)
            d.line((v, 0, v, C), fill=(96, 92, 86), width=3)
        return im
    im = _flat(rng, (206, 200, 190), 4)
    d = ImageDraw.Draw(im)
    for _ in range(2600):
        x, y, r = rng.uniform(0, C), rng.uniform(0, C), rng.uniform(1, 5)
        d.ellipse((x - r, y - r * .7, x + r, y + r * .7), fill=[(150, 110, 90), (110, 112, 110), (232, 226, 214), (92, 80, 72)][int(rng.integers(4))])
    return im


def _shelf(rng, rows, item, back=(92, 74, 58), board=(150, 112, 78), light=False):
    """A filled shelf 2 m wide and high; item(d, rng, x, foot, room over it, row) draws one thing and gives its width."""
    im = _flat(rng, back, 4)
    a = np.asarray(im).astype(float)
    h = C / rows
    y = np.arange(C) % h / h
    a *= (np.clip(1.25 - .5 * y, 0, 1.3) if light else np.clip(.45 + .7 * y, 0, 1.05))[:, None, None]
    im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    for r in range(rows):
        x, foot = 14., (r + 1) * h - 9
        while x < C - 18:
            x += max(3., item(d, rng, x, foot, h - 20, r))
        d.rectangle((0, foot, C, foot + 9), fill=board)
        d.line((0, foot, C, foot), fill=_c(board, 1.3), width=2)
        d.line((0, foot + 10, C, foot + 10), fill=_c(back, .4), width=3)
    for x in (0, C // 2 - 5, C - 10):
        d.rectangle((x, 0, x + 10, C), fill=_c(board, .85))
    return im


BRIGHT = [(190, 52, 44), (38, 92, 140), (226, 178, 62), (58, 122, 84), (232, 226, 210), (120, 60, 110), (210, 112, 52), (46, 48, 56), (150, 188, 200)]
PASTEL = [(236, 214, 206), (206, 222, 224), (240, 232, 208), (212, 226, 204), (226, 208, 226), (250, 248, 244), (190, 160, 140)]


def _bottle(d, rng, x, f, h, col, w=17, label=None):
    hh = h * rng.uniform(.8, .92)
    d.rounded_rectangle((x, f - hh * .62, x + w, f), 3, fill=col)
    d.polygon([(x, f - hh * .6), (x + w * .33, f - hh * .74), (x + w * .67, f - hh * .74), (x + w, f - hh * .6)], fill=col)
    d.rectangle((x + w * .33, f - hh, x + w * .67, f - hh * .7), fill=col)
    d.rectangle((x + w * .3, f - hh, x + w * .7, f - hh * .92), fill=_c((150, 40, 36), rng.uniform(.5, 1.3)))
    d.rectangle((x + 1, f - hh * .45, x + w - 1, f - hh * .16), fill=label or (232, 224, 204))
    d.line((x + 3, f - hh * .58, x + 3, f - 3), fill=_c(col, 1.9), width=1)


def _pick(rng, L, f=(.85, 1.1)):
    return _c(L[int(rng.integers(len(L)))], rng.uniform(*f))


def _items(n):
    def books(d, rng, x, f, h, r):
        if rng.random() < .05:
            d.rectangle((x, f - 14, x + 52, f), fill=_pick(rng, BRIGHT))
            d.rectangle((x + 3, f - 27, x + 49, f - 15), fill=_pick(rng, BRIGHT))
            return 58
        w, hh, c = rng.uniform(7, 17), h * rng.uniform(.62, .95), _pick(rng, BRIGHT + PASTEL[:3], (.6, 1.05))
        d.rectangle((x, f - hh, x + w, f), fill=c)
        d.rectangle((x + 1, f - hh * .85, x + w - 1, f - hh * .76), fill=_c(c, 1.6))
        d.line((x + w, f - hh, x + w, f), fill=_c(c, .5), width=1)
        return w + 1

    def covers(d, rng, x, f, h, r):
        w, hh, c = h * .66, h * .92, _pick(rng, BRIGHT + PASTEL)
        d.rectangle((x, f - hh, x + w, f), fill=c)
        d.rectangle((x + 5, f - hh * .9, x + w - 5, f - hh * .72), fill=_pick(rng, PASTEL))
        d.ellipse((x + w * .2, f - hh * .62, x + w * .8, f - hh * .2), fill=_pick(rng, BRIGHT))
        return w + rng.uniform(5, 12)

    def wine(d, rng, x, f, h, r):
        _bottle(d, rng, x, f, h, _pick(rng, [(28, 44, 30), (40, 22, 24), (96, 104, 56), (150, 128, 70)]))
        return 22

    def spirits(d, rng, x, f, h, r):
        w = rng.uniform(15, 25)
        _bottle(d, rng, x, f, h, _pick(rng, [(196, 120, 40), (222, 226, 226), (70, 120, 84), (150, 60, 30), (64, 96, 150), (230, 190, 90)]), w,
                _pick(rng, BRIGHT + PASTEL))
        return w + 6

    def jars(d, rng, x, f, h, r):
        w, hh = rng.uniform(26, 40), h * rng.uniform(.5, .85)
        d.rounded_rectangle((x, f - hh, x + w, f), 5, fill=_pick(rng, [(170, 60, 36), (206, 150, 50), (96, 116, 60), (120, 74, 50), (222, 200, 150)]))
        d.rectangle((x, f - hh - 5, x + w, f - hh + 5), fill=_pick(rng, [(190, 170, 110), (60, 60, 60), (200, 60, 50)]))
        d.rectangle((x + 3, f - hh * .6, x + w - 3, f - hh * .22), fill=(240, 234, 216))
        return w + 6

    def bread(d, rng, x, f, h, r):
        w, hh, c = rng.uniform(44, 92), h * rng.uniform(.3, .5), _pick(rng, [(176, 112, 54), (206, 146, 78), (128, 76, 40)])
        d.ellipse((x, f - hh * 1.4, x + w, f + hh * .3), fill=c)
        d.rectangle((x, f, x + w, f + hh * .3), fill=(150, 112, 78))
        for k in range(3):
            q = x + w * (.25 + .22 * k)
            d.line((q, f - hh * 1.1, q + 9, f - hh * .5), fill=_c(c, 1.35), width=4)
        return w + 6

    def shoes(d, rng, x, f, h, r):
        c = _pick(rng, [(40, 34, 34), (122, 76, 46), (196, 178, 150), (150, 40, 44), (232, 230, 226), (62, 76, 104)])
        for o in (0, 30):
            d.polygon([(x + o, f - 36), (x + o + 16, f - 38), (x + o + 24, f - 20), (x + o + 56, f - 12), (x + o + 58, f), (x + o, f)], fill=_c(c, 1 - o * .008))
            d.rectangle((x + o, f - 4, x + o + 58, f), fill=_c(c, .5))
        return 102

    def folded(d, rng, x, f, h, r):
        w, y = 78, f
        for _ in range(int(rng.integers(3, 7))):
            t = rng.uniform(9, 14)
            d.rounded_rectangle((x, y - t, x + w, y), 4, fill=_pick(rng, [(46, 60, 88), (196, 188, 172), (128, 48, 48), (70, 84, 72), (226, 222, 214), (60, 58, 60), (182, 142, 96)]))
            y -= t + 1
        return w + 10

    def souvenir(d, rng, x, f, h, r):
        k, c = int(rng.integers(5)), _pick(rng, BRIGHT)
        if k == 0:                                 # a nesting doll
            d.ellipse((x, f - 46, x + 30, f), fill=c)
            d.ellipse((x + 5, f - 62, x + 25, f - 38), fill=c)
            d.ellipse((x + 9, f - 57, x + 21, f - 44), fill=(240, 212, 186))
            return 36
        if k == 1:                                 # a mug
            d.rectangle((x, f - 32, x + 26, f), fill=_pick(rng, PASTEL))
            d.arc((x + 20, f - 27, x + 38, f - 7), 270, 90, fill=(210, 206, 200), width=4)
            d.rectangle((x, f - 21, x + 26, f - 12), fill=c)
            return 44
        if k == 2:                                 # the flag's colours
            for i, q in enumerate([(226, 184, 44), (40, 110, 74), (178, 44, 48)]):
                d.rectangle((x, f - 48 + i * 11, x + 40, f - 37 + i * 11), fill=q)
            d.line((x, f - 50, x, f), fill=(180, 160, 120), width=3)
            return 48
        if k == 3:
            d.ellipse((x, f - 48, x + 46, f - 2), fill=_pick(rng, PASTEL))
            d.ellipse((x + 9, f - 39, x + 37, f - 11), fill=c)
            return 52
        d.rectangle((x, f - h * .8, x + 34, f), fill=(200, 164, 110))
        d.rectangle((x + 4, f - h * .72, x + 30, f - 6), fill=c)
        return 40

    def toys(d, rng, x, f, h, r):
        c = _pick(rng, BRIGHT)
        if rng.random() < .35:                     # a bear
            b = _pick(rng, [(150, 104, 62), (206, 176, 134), (226, 190, 196)])
            for e in ((x, f - 66, x + 14, f - 52), (x + 32, f - 66, x + 46, f - 52), (x + 5, f - 64, x + 41, f - 32), (x, f - 38, x + 46, f)):
                d.ellipse(e, fill=b)
            return 54
        w, hh = rng.uniform(34, 70), h * rng.uniform(.5, .9)
        d.rectangle((x, f - hh, x + w, f), fill=c)
        d.ellipse((x + w * .2, f - hh * .8, x + w * .8, f - hh * .25), fill=_pick(rng, BRIGHT + PASTEL))
        return w + 5

    def cosmetics(d, rng, x, f, h, r):
        w, hh, c = rng.uniform(12, 24), h * rng.uniform(.35, .85), _pick(rng, PASTEL + [(60, 60, 64), (190, 120, 130)])
        d.rounded_rectangle((x, f - hh, x + w, f), 3, fill=c)
        d.rectangle((x + w * .25, f - hh - 9, x + w * .75, f - hh), fill=_pick(rng, [(210, 180, 120), (40, 40, 42), (236, 236, 236)]))
        d.line((x + 3, f - hh * .5, x + w - 3, f - hh * .5), fill=_c(c, .6), width=2)
        return w + 5

    def pharmacy(d, rng, x, f, h, r):
        w, hh, c = rng.uniform(22, 44), h * rng.uniform(.4, .75), _pick(rng, [(244, 246, 244), (90, 170, 110), (80, 140, 190), (240, 240, 236), (226, 120, 90)])
        d.rectangle((x, f - hh, x + w, f), fill=c)
        d.rectangle((x, f - hh * .4, x + w, f - hh * .2), fill=_pick(rng, [(70, 150, 90), (60, 110, 170), (210, 80, 70)]))
        return w + 3

    def phones(d, rng, x, f, h, r):
        d.rounded_rectangle((x + 10, f - h * .75, x + 46, f - 7), 5, fill=(22, 22, 26))
        d.rounded_rectangle((x + 13, f - h * .72, x + 43, f - 11), 3, fill=_pick(rng, [(90, 170, 230), (240, 130, 90), (150, 100, 210), (90, 210, 170)], (.9, 1.2)))
        d.rectangle((x + 4, f - 7, x + 52, f), fill=(240, 240, 240))
        return 62

    def plants(d, rng, x, f, h, r):
        w = rng.uniform(34, 56)
        d.polygon([(x + 5, f - 26), (x + w - 5, f - 26), (x + w - 10, f), (x + 10, f)], fill=_pick(rng, [(176, 98, 66), (226, 222, 214), (70, 74, 78)]))
        for _ in range(16):
            a, l = rng.uniform(-2.7, -.4), rng.uniform(.3, .7) * h
            q = (x + w / 2 + l * math.cos(a) * .7, f - 26 + l * math.sin(a))
            d.line((x + w / 2, f - 26, *q), fill=_c((60, 128, 62), rng.uniform(.6, 1.3)), width=6)
            if rng.random() < .22:
                d.ellipse((q[0] - 7, q[1] - 7, q[0] + 7, q[1] + 7), fill=_pick(rng, [(232, 120, 140), (244, 214, 90), (250, 246, 240), (190, 90, 170)]))
        return w + 4

    def records(d, rng, x, f, h, r):
        w = h * .9
        d.rectangle((x, f - w, x + w, f), fill=_pick(rng, BRIGHT))
        d.ellipse((x + w * .15, f - w * .85, x + w * .85, f - w * .15), fill=_pick(rng, BRIGHT + PASTEL))
        d.ellipse((x + w * .4, f - w * .6, x + w * .6, f - w * .4), fill=(24, 24, 26))
        return w + 7

    def bags(d, rng, x, f, h, r):
        w, hh, c = rng.uniform(52, 80), h * rng.uniform(.4, .58), _pick(rng, [(120, 70, 42), (40, 36, 38), (170, 44, 48), (202, 170, 126), (54, 78, 90)])
        d.arc((x + w * .22, f - hh * 1.65, x + w * .78, f - hh * .5), 180, 360, fill=_c(c, .7), width=5)
        d.polygon([(x + 5, f - hh), (x + w - 5, f - hh), (x + w, f), (x, f)], fill=c)
        d.rectangle((x + w * .42, f - hh * .8, x + w * .58, f - hh * .6), fill=(214, 184, 110))
        return w + 12

    def specs(d, rng, x, f, h, r):
        c = _pick(rng, [(30, 28, 30), (120, 70, 40), (170, 40, 50), (70, 90, 130)])
        y = f - 18
        d.ellipse((x, y - 11, x + 25, y + 9), outline=c, width=4)
        d.ellipse((x + 31, y - 11, x + 56, y + 9), outline=c, width=4)
        d.line((x + 24, y - 3, x + 32, y - 3), fill=c, width=3)
        return 70

    def drinks(d, rng, x, f, h, r):
        w, c = 19, _pick(rng, BRIGHT, (1.0, 1.3))
        d.rounded_rectangle((x, f - h * .68, x + w, f), 4, fill=c)
        d.rectangle((x + 5, f - h * .86, x + w - 5, f - h * .66), fill=c)
        d.rectangle((x, f - h * .46, x + w, f - h * .22), fill=(246, 244, 238))
        return w + 4

    def ceramic(d, rng, x, f, h, r):
        c, k = _pick(rng, [(212, 200, 178), (92, 124, 140), (166, 100, 70), (228, 226, 220), (80, 96, 84)]), rng.random()
        if k < .4:
            w = rng.uniform(26, 40)
            d.ellipse((x, f - h * .55, x + w, f), fill=c)
            d.rectangle((x + w * .32, f - h * .8, x + w * .68, f - h * .4), fill=c)
            return w + 9
        w = rng.uniform(44, 66)
        if k < .7:
            d.pieslice((x, f - w * .62, x + w, f + w * .1), 0, 180, fill=c)
            d.ellipse((x, f - w * .34, x + w, f - w * .18), fill=_c(c, .7))
        else:
            d.ellipse((x, f - w, x + w, f), fill=c)
            d.ellipse((x + w * .2, f - w * .8, x + w * .8, f - w * .2), fill=_c(c, 1.12))
        return w + 7

    def linen(d, rng, x, f, h, r):
        w, y = 98, f
        for _ in range(int(rng.integers(3, 6))):
            t = rng.uniform(12, 19)
            c = _pick(rng, [(220, 208, 184), (196, 182, 156), (238, 232, 220), (150, 158, 150), (170, 122, 110), (112, 122, 138)])
            d.rounded_rectangle((x, y - t, x + w, y), 5, fill=c)
            d.line((x + 4, y - t * .5, x + w - 4, y - t * .5), fill=_c(c, .84), width=2)
            y -= t + 1
        return w + 9

    def tea(d, rng, x, f, h, r):
        w, hh = 36, h * .78
        d.rectangle((x, f - hh, x + w, f), fill=_pick(rng, [(34, 52, 46), (120, 36, 36), (206, 172, 96), (48, 48, 52)]))
        d.rectangle((x + 4, f - hh * .66, x + w - 4, f - hh * .25), fill=(236, 226, 200))
        d.rectangle((x, f - hh - 5, x + w, f - hh + 3), fill=(188, 160, 96))
        return w + 6

    def grocery(d, rng, x, f, h, r):
        q = _pick(rng, BRIGHT + PASTEL)
        w, hh = rng.uniform(20, 42), h * rng.uniform(.5, .95)
        for k in range(int(rng.integers(1, 4))):
            d.rectangle((x + k * w, f - hh, x + k * w + w - 2, f), fill=q)
            d.rectangle((x + k * w + 3, f - hh * .7, x + k * w + w - 5, f - hh * .35), fill=_c(q, 1.5))
        return (k + 1) * w + 3

    def cheese(d, rng, x, f, h, r):
        w, hh, c = rng.uniform(56, 96), h * rng.uniform(.25, .42), _pick(rng, [(230, 186, 90), (240, 218, 160), (196, 90, 50), (236, 228, 204)])
        for k in range(int(rng.integers(1, 3))):
            d.rounded_rectangle((x, f - hh * (k + 1), x + w, f - hh * k - 1), 7, fill=_c(c, 1 - .08 * k))
        d.rectangle((x + w * .3, f - hh * .7, x + w * .7, f - hh * .3), fill=(246, 242, 230))
        return w + 7

    def amber(d, rng, x, f, h, r):
        c = _pick(rng, [(222, 142, 36), (240, 184, 70), (166, 84, 24)])
        d.pieslice((x, f - 62, x + 44, f + 8), 180, 360, fill=(236, 232, 222))
        for a in np.linspace(.35, 2.8, 8):
            q = (x + 22 + 17 * math.cos(a), f - 42 + 22 * math.sin(a))
            d.ellipse((q[0] - 5, q[1] - 5, q[0] + 5, q[1] + 5), fill=c)
        return 54
    return {"s_books": (6, books, {}), "s_books2": (5, covers, {"back": (210, 204, 192), "board": (232, 228, 220)}), "s_wine": (5, wine, {"back": (54, 38, 28), "board": (110, 74, 46)}),
            "s_spirits": (4, spirits, {"back": (250, 206, 130), "board": (52, 40, 34), "light": True}), "s_jars": (5, jars, {}),
            "s_bread": (5, bread, {"back": (196, 160, 112)}), "s_shoes": (6, shoes, {"back": (216, 210, 200), "board": (240, 238, 234)}),
            "s_folded": (5, folded, {"back": (200, 194, 184), "board": (236, 232, 224)}), "s_souvenir": (6, souvenir, {"back": (120, 92, 66)}),
            "s_toys": (5, toys, {"back": (232, 226, 206), "board": (240, 200, 110)}), "s_cosmetics": (7, cosmetics, {"back": (244, 240, 238), "board": (250, 250, 250), "light": True}),
            "s_pharmacy": (7, pharmacy, {"back": (224, 234, 228), "board": (250, 252, 250), "light": True}), "s_phones": (5, phones, {"back": (222, 224, 228), "board": (248, 248, 250)}),
            "s_plants": (4, plants, {"back": (150, 146, 134)}), "s_records": (4, records, {"back": (60, 50, 46), "board": (150, 112, 78)}),
            "s_bags": (4, bags, {"back": (214, 202, 186), "board": (180, 140, 98)}), "s_glasses": (9, specs, {"back": (244, 244, 242), "board": (224, 232, 236), "light": True}),
            "s_fridge": (5, drinks, {"back": (210, 226, 234), "board": (238, 242, 244), "light": True}), "s_ceramic": (5, ceramic, {"back": (176, 160, 140)}),
            "s_linen": (5, linen, {"back": (186, 172, 150), "board": (206, 184, 150)}), "s_tea": (6, tea, {"back": (92, 66, 46)}),
            "s_grocery": (6, grocery, {"back": (190, 190, 186), "board": (238, 238, 234)}), "s_cheese": (5, cheese, {"back": (150, 118, 82)}),
            "s_amber": (5, amber, {"back": (74, 50, 40), "board": (170, 132, 92)})}[n]


def _board(rng, n):
    if n in ("b_chalk", "b_menu"):
        chalk = n == "b_chalk"
        im = _flat(rng, (40, 44, 42) if chalk else (250, 244, 226), 4)
        d = ImageDraw.Draw(im)
        ink = (226, 226, 216) if chalk else (60, 46, 40)
        d.rectangle((0, 0, C - 1, C - 1), outline=(140, 98, 62) if chalk else (40, 40, 42), width=16)
        for c in (40, 280):
            d.rectangle((c + 30, 40, c + 160, 62), fill=(236, 186, 90) if chalk else (178, 60, 46))
            for y in range(92, 470, 26):
                d.line((c, y, c + rng.uniform(70, 130), y), fill=ink, width=5)
                d.line((c + 164, y, c + 188, y), fill=ink, width=5)
        return im
    im = _flat(rng, (240, 240, 236), 2)
    d = ImageDraw.Draw(im)
    if n == "b_travel":                                # nine places to go
        for r in range(3):
            for c in range(3):
                x, y = c * 170 + 8, r * 170 + 8
                d.rectangle((x, y, x + 154, y + 154), fill=_pick(rng, [(110, 180, 226), (240, 170, 110), (150, 200, 220)]))
                d.ellipse((x + 96, y + 16, x + 134, y + 54), fill=(252, 230, 140))
                d.polygon([(x, y + 110), (x + 50, y + 60), (x + 96, y + 112), (x + 126, y + 82), (x + 154, y + 110), (x + 154, y + 154), (x, y + 154)],
                          fill=_pick(rng, [(56, 110, 76), (32, 96, 140), (206, 174, 110)]))
        return im
    d.rectangle((0, 0, C, C), fill=(196, 40, 44))      # a sale poster, no words
    d.ellipse((90, 90, 422, 422), fill=(250, 240, 220))
    d.line((180, 340, 340, 170), fill=(196, 40, 44), width=26)
    for x, y in ((190, 200), (322, 312)):
        d.ellipse((x - 34, y - 34, x + 34, y + 34), outline=(196, 40, 44), width=18)
    return im


def _painting(rng, k):
    im = _flat(rng, [(214, 186, 132), (120, 150, 170), (232, 226, 212), (70, 52, 60)][k], 6)
    d = ImageDraw.Draw(im)
    if k == 0:                                         # roofs and towers
        for _ in range(26):
            x, y, w = rng.uniform(0, C), rng.uniform(230, 440), rng.uniform(40, 90)
            d.rectangle((x, y, x + w, C), fill=_pick(rng, [(226, 200, 150), (206, 160, 130), (236, 226, 200)]))
            d.polygon([(x - 6, y), (x + w / 2, y - 40), (x + w + 6, y)], fill=_pick(rng, [(170, 76, 50), (140, 60, 44)]))
        for x in (130, 350):
            d.rectangle((x, 120, x + 36, 400), fill=(236, 230, 214))
            d.polygon([(x - 4, 120), (x + 18, 50), (x + 40, 120)], fill=(70, 110, 96))
    elif k == 1:
        for y in range(200, C, 9):
            d.line([(x, y + 7 * math.sin(x * .03 + y)) for x in range(0, C + 20, 20)], fill=_pick(rng, [(50, 90, 120), (90, 140, 160), (210, 220, 220)]), width=7)
        d.ellipse((330, 60, 410, 140), fill=(246, 214, 140))
    elif k == 2:
        for _ in range(12):
            x, y, r = rng.uniform(40, 460), rng.uniform(40, 460), rng.uniform(30, 110)
            c = _pick(rng, BRIGHT)
            d.rectangle((x - r, y - r * .5, x + r, y + r * .5), fill=c) if rng.random() < .5 else d.ellipse((x - r, y - r, x + r, y + r), fill=c)
    else:
        d.ellipse((150, 90, 362, 350), fill=(222, 178, 146))
        d.pieslice((140, 60, 372, 330), 180, 360, fill=(60, 36, 28))
        d.polygon([(60, C), (150, 350), (362, 350), (452, C)], fill=(150, 50, 60))
    d.rectangle((0, 0, C - 1, C - 1), outline=[(170, 130, 70), (240, 238, 232), (30, 30, 32), (150, 112, 60)][k], width=22)
    return im


def _rest(rng, n):
    if n == "c_white":
        im = _flat(rng, (222, 220, 212), 2)
        d = ImageDraw.Draw(im)
        for x in (128, 384):
            for y in (128, 384):
                d.ellipse((x - 26, y - 26, x + 26, y + 26), fill=(255, 250, 232))
        return im
    if n == "c_beams":
        im = _flat(rng, (206, 194, 172), 5)
        b = _grain(rng, (92, 62, 42)).crop((0, 0, 56, C))
        for x in (30, 200, 370):
            im.paste(b, (x, 0))
        return im
    if n == "mirror":
        a = np.linspace(0, 1, C)
        q = 150 + 60 * np.sin(a[None] * 5 + a[:, None] * 4)
        im = Image.fromarray(np.clip(np.stack([q * .92, q, q * 1.04], 2), 0, 255).astype(np.uint8))
        d = ImageDraw.Draw(im)
        d.rectangle((0, 0, C - 1, C - 1), outline=(196, 170, 120), width=20)
        return im
    if n == "screen":
        a = np.linspace(0, 1, C)
        im = Image.fromarray(np.clip(np.stack([40 + 150 * a[None] * np.ones((C, 1)), 90 + 110 * a[:, None] * np.ones((1, C)), 190 + 50 * a[None] * np.ones((C, 1))], 2), 0, 255).astype(np.uint8))
        d = ImageDraw.Draw(im)
        for k in range(4):
            d.rectangle((60 + 100 * k, 380 - 60 * k, 130 + 100 * k, 440), fill=(250, 240, 220))
        d.rectangle((0, 0, C - 1, C - 1), outline=(18, 18, 20), width=22)
        return im
    if n == "coffee":
        im = _flat(rng, (176, 178, 180), 5)
        d = ImageDraw.Draw(im)
        d.rectangle((0, 0, C, 130), fill=(206, 208, 210))
        d.rectangle((0, 130, C, 330), fill=(58, 58, 60))
        for x in (90, 250, 410):
            d.rectangle((x - 30, 130, x + 30, 196), fill=(200, 200, 204))
            d.rectangle((x - 9, 196, x + 9, 240), fill=(30, 30, 32))
            d.rectangle((x - 26, 280, x + 26, 330), fill=(240, 238, 232))
            d.ellipse((x - 16, 40, x + 16, 72), fill=(240, 240, 240), outline=(40, 40, 40), width=3)
        d.rectangle((0, 330, C, 360), fill=(120, 122, 124))
        return im
    if n.startswith("case_"):
        im = _flat(rng, (246, 236, 212) if n != "case_jewel" else (70, 40, 50), 3)
        d = ImageDraw.Draw(im)
        for r in range(3):
            f = 150 + r * 150
            for i in range(9):
                x = 20 + i * 54
                if n == "case_cake":
                    c = _pick(rng, [(120, 64, 44), (240, 214, 190), (226, 140, 150), (246, 240, 226), (200, 60, 66), (222, 172, 90)])
                    d.pieslice((x, f - 44, x + 46, f + 6), 180, 360, fill=c) if (i + r) % 2 else d.rectangle((x, f - 32, x + 44, f), fill=c)
                    d.ellipse((x + 16, f - 52, x + 28, f - 40), fill=(196, 40, 50))
                elif n == "case_deli":
                    d.rectangle((x, f - rng.uniform(20, 44), x + 48, f), fill=_pick(rng, [(190, 80, 70), (232, 196, 110), (214, 140, 120), (120, 150, 80), (240, 232, 208)]))
                else:
                    d.pieslice((x + 4, f - 48, x + 42, f + 10), 180, 360, fill=(236, 226, 214))
                    d.ellipse((x + 17, f - 26, x + 29, f - 14), fill=_pick(rng, [(236, 200, 110), (230, 236, 244), (120, 190, 220)]))
            d.rectangle((0, f, C, f + 8), fill=(206, 214, 216))
        d.rectangle((0, 0, C - 1, C - 1), outline=(150, 154, 156), width=10)
        return im
    if n == "cloth_check":
        im = _flat(rng, (240, 234, 224), 3)
        a = np.asarray(im).astype(float)
        s = (np.arange(C) // 32) % 2 == 0
        a[s] *= (.92, .52, .50)
        a[:, s] *= (.92, .52, .50)
        return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    if n == "cloth_white":
        return _flat(rng, (244, 242, 236), 3)
    if n == "wood_light":
        return _grain(rng, (190, 148, 102), True)
    if n == "wood_dark":
        return _grain(rng, (92, 60, 40), True)
    if n == "metal":
        return _flat(rng, (176, 178, 180), 6, 90)
    if n == "plain":
        return _flat(rng, (236, 236, 236), 3)
    if n == "lamp":
        return _flat(rng, (255, 240, 206), 1)
    if n in ("flowers", "leaves"):
        im = _flat(rng, (40, 70, 40), 5)
        d = ImageDraw.Draw(im)
        for _ in range(900):
            x, y, r = rng.uniform(0, C), rng.uniform(0, C), rng.uniform(8, 20)
            if n == "flowers" and rng.random() < .6:
                c = _pick(rng, [(226, 70, 90), (246, 210, 80), (250, 246, 240), (214, 120, 190), (240, 140, 70), (130, 90, 190)])
                for a in range(5):
                    q = (x + r * .7 * math.cos(a * 1.257), y + r * .7 * math.sin(a * 1.257))
                    d.ellipse((q[0] - r * .55, q[1] - r * .55, q[0] + r * .55, q[1] + r * .55), fill=c)
                d.ellipse((x - r * .3, y - r * .3, x + r * .3, y + r * .3), fill=(246, 214, 110))
            else:
                d.ellipse((x - r, y - r * .5, x + r, y + r * .5), fill=_c((66, 134, 64), rng.uniform(.6, 1.3)))
        return im
    im = _flat(rng, (70, 56, 48), 3)                   # bottles_row: things on a counter, only the lowest quarter is used
    d = ImageDraw.Draw(im)
    x = 6
    while x < C - 24:
        _bottle(d, rng, x, C - 2, 126, _pick(rng, [(196, 120, 40), (70, 120, 84), (222, 226, 226), (40, 22, 24)]))
        x += int(rng.integers(22, 34))
    return im


def paint(seed=31):
    """(colours, glow), both S x S x 3."""
    im, glow = Image.new("RGB", (S, S)), Image.new("RGB", (S, S))
    for i, n in enumerate(NAMES):
        rng = np.random.default_rng([seed, i])
        c = (_wall(rng, n) if n[:2] == "w_" and n not in ("w_ood",) else _floor(rng, n) if n[:2] == "f_" else _shelf(rng, *_items(n)[:2], **_items(n)[2]) if n[:2] == "s_"
             else _board(rng, n) if n[:2] == "b_" else _painting(rng, int(n[2]) - 1) if n[:2] == "p_" else _rest(rng, n))
        c = c.filter(ImageFilter.GaussianBlur(.6))
        x, y = AT[n]
        im.paste(c, (x * C, y * C))
        g = np.asarray(c).astype(float) * GLOW.get(n, .38) * (1, .90, .74)
        glow.paste(Image.fromarray(np.clip(g, 0, 255).astype(np.uint8)), (x * C, y * C))
    return np.asarray(im), np.asarray(glow)
