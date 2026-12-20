"""lt_props_trim.py: the one shared 2048x2048 PBR trim sheet of the Vilnius street furniture kit (tools/build_lt_props.py).

    albedo / normal (DirectX green) / roughness / metallic PNGs + trim_layout.json (cell map, swatch map)

The sheet is 8 x 8 cells of 256 px. Row 0 holds the flat-colour swatches (each cell 4 x 4 swatches of 64 px, so 128 colours
that the props point their UVs into the middle of: mip-safe), the other cells the textured trims (ribbed bins, timber,
aggregate, lockers, cabinets, stripes). Everything is drawn here with PIL/numpy: no photographs, no brand logos (generic
Lithuanian wording and the carriers' colour schemes only).
"""
import json
import math
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

N, CELL = 2048, 256
FONTS = ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
         "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf", "C:/Windows/Fonts/arialbd.ttf"]

# name: (rgb 0-255, roughness, metallic)
SWATCHES = {
    "black9004": ((30, 31, 33), 0.55, 0.25), "galv": ((152, 157, 160), 0.42, 0.85), "steel_dark": ((72, 76, 80), 0.5, 0.6),
    "bin_yellow": ((232, 190, 28), 0.55, 0.0), "bin_blue": ((30, 82, 162), 0.55, 0.0),
    "bin_green": ((40, 132, 72), 0.55, 0.0), "bin_grey": ((90, 94, 98), 0.6, 0.0), "lid_grey": ((62, 65, 68), 0.6, 0.0),
    "salt_yellow": ((214, 172, 30), 0.6, 0.0), "salt_green": ((46, 94, 66), 0.6, 0.0), "salt_dkgrey": ((72, 76, 78), 0.6, 0.0),
    "concrete": ((150, 148, 142), 0.9, 0.0), "concrete_dark": ((112, 110, 106), 0.9, 0.0), "white": ((226, 226, 221), 0.5, 0.0),
    "red": ((190, 32, 32), 0.45, 0.0), "orange": ((237, 112, 22), 0.5, 0.0), "lime": ((150, 212, 32), 0.45, 0.0),
    "lp_yellow": ((250, 202, 22), 0.5, 0.0), "dpd_red": ((200, 26, 42), 0.5, 0.0), "dark": ((22, 22, 25), 0.6, 0.0),
    "blue_header": ((22, 72, 152), 0.45, 0.0), "transit_red": ((200, 32, 42), 0.45, 0.0), "screen": ((18, 26, 36), 0.2, 0.0),
    "wood": ((150, 106, 62), 0.7, 0.0), "rubber": ((30, 30, 31), 0.9, 0.0), "reflect": ((236, 236, 236), 0.3, 0.0),
    "yellow_ind": ((250, 200, 0), 0.5, 0.0), "rust": ((128, 70, 40), 0.85, 0.2), "ad_light": ((240, 242, 236), 0.35, 0.0),
    "salt_dkgreen": ((34, 70, 50), 0.6, 0.0), "scoot_green": ((38, 150, 70), 0.45, 0.0), "scoot_black": ((26, 27, 29), 0.5, 0.2),
    # (2026-12-16, the Mapillary street props: appended, so the swatches above keep their places on the sheet)
    "hydrant_red": ((168, 26, 28), 0.5, 0.15), "hydrant_cap": ((150, 24, 26), 0.6, 0.2), "judu_blue": ((0, 88, 166), 0.4, 0.1),
    "anthracite": ((50, 53, 58), 0.45, 0.35), "solar": ((18, 26, 46), 0.12, 0.3), "iron": ((22, 22, 23), 0.65, 0.55),
    "brass": ((168, 128, 58), 0.35, 0.9), "sign_white": ((242, 242, 238), 0.3, 0.0),
    # (2026-12-17, the cafe terraces: appended; canvas = #EAE4D7 / #274234 / #5E242B / #34383E)
    "rattan": ((150, 108, 64), 0.8, 0.0), "marble": ((214, 208, 198), 0.3, 0.0),
    "canvas_cream": ((234, 228, 215), 0.9, 0.0), "canvas_green": ((39, 66, 52), 0.9, 0.0),
    "canvas_burgundy": ((94, 36, 43), 0.9, 0.0), "canvas_charcoal": ((52, 56, 62), 0.9, 0.0),
    "foliage": ((62, 98, 46), 0.85, 0.0), "soil": ((52, 40, 30), 0.95, 0.0),
}
SW_NAMES = list(SWATCHES)

# textured cells: name: (col, row)
CELLS = {
    "aggregate": (0, 1), "concrete_weathered": (1, 1), "galv_brushed": (2, 1), "black_wear": (3, 1), "timber_new": (4, 1),
    "timber_old": (5, 1), "rust_grime": (6, 1), "stripe_rw": (7, 1),
    "stripe_yb": (0, 2), "drum_ribbed": (1, 2), "flap_yellow": (2, 2), "flap_blue": (3, 2), "flap_green": (4, 2),
    "bin_ribs_yellow": (0, 3), "bin_ribs_blue": (1, 3), "bin_ribs_green": (2, 3), "bin_ribs_grey": (3, 3),
    "band_rw": (4, 3), "band_yb": (5, 3),
    "locker_a": (0, 4), "locker_b": (1, 4), "locker_c": (2, 4), "locker_side": (3, 4), "locker_screen": (4, 4),
    "cabinet_front": (0, 5), "cabinet_side": (1, 5), "ad_poster": (2, 5), "totem_header": (3, 5), "totem_pole": (4, 5),
    "scooter_deck": (5, 5), "bench_concrete": (6, 5), "salt_lid": (7, 5),
    "cabinet_front_b": (0, 6), "cabinet_front_c": (1, 6), "ad_poster_b": (2, 6), "ad_poster_c": (3, 6),
    "ad_poster_d": (4, 6), "salt_body_y": (5, 6), "salt_body_g": (6, 6), "salt_body_d": (7, 6),
    "salt_lid_g": (0, 7), "salt_lid_d": (1, 7),
    # (2026-12-16, the Mapillary street props)
    "judu_screen": (2, 7), "banner_flag": (3, 7), "banner_city": (4, 7), "banner_event": (5, 7), "sign_iron": (6, 7),
    "sign_lit": (7, 7),
}
STREET_CELLS = ("judu_screen", "banner_flag", "banner_city", "banner_event", "sign_iron", "sign_lit")
PAD = 6  # px: inset of a face's UVs inside its cell


def _font(size):
    for f in FONTS:
        if os.path.exists(f):
            return ImageFont.truetype(f, size)
    return ImageFont.load_default()


def swatch_uv(name):
    i = SW_NAMES.index(name)
    col, s = i // 16, i % 16
    px, py = col * CELL + (s % 4) * 64 + 32, (s // 4) * 64 + 32
    return px / N, 1.0 - py / N


def cell_rect(name):
    """(u0, v0, u1, v1) inside the cell (v up), inset by PAD px."""
    c, r = CELLS[name]
    return ((c * CELL + PAD) / N, 1.0 - ((r + 1) * CELL - PAD) / N, ((c + 1) * CELL - PAD) / N, 1.0 - (r * CELL + PAD) / N)


def _noise(rng, shape, scale):
    h, w = shape
    small = rng.random((max(2, h // scale), max(2, w // scale))).astype(np.float32)
    im = Image.fromarray((small * 255).astype(np.uint8)).resize((w, h), Image.BICUBIC)
    return np.asarray(im, np.float32) / 255.0


class Sheet:
    def __init__(self, seed=47):
        self.rng = np.random.default_rng(seed)
        self.alb = np.zeros((N, N, 3), np.float32)
        self.rough = np.full((N, N), 0.6, np.float32)
        self.metal = np.zeros((N, N), np.float32)
        self.h = np.zeros((N, N), np.float32)
        self.hstr = np.ones((N, N), np.float32)

    def box(self, name):
        c, r = CELLS[name]
        return c * CELL, r * CELL

    def fill(self, name, rgb, rough, metal, noise=0.05, grime=0.0):
        x, y = self.box(name)
        n = _noise(self.rng, (CELL, CELL), 8) - 0.5
        n2 = _noise(self.rng, (CELL, CELL), 32) - 0.5
        base = np.array(rgb, np.float32) / 255.0
        a = base[None, None, :] * (1 + noise * n[..., None] * 2 + noise * n2[..., None])
        if grime:
            g = np.clip(_noise(self.rng, (CELL, CELL), 24) * 1.6 - 0.5, 0, 1)
            yy = np.linspace(1, 0, CELL)[:, None]
            g = np.clip(g * (0.4 + yy), 0, 1)
            a = a * (1 - grime * g[..., None] * 0.7)
        self.alb[y:y + CELL, x:x + CELL] = np.clip(a, 0, 1)
        self.rough[y:y + CELL, x:x + CELL] = np.clip(rough + 0.15 * n, 0.05, 1)
        self.metal[y:y + CELL, x:x + CELL] = metal

    def img(self, name):
        x, y = self.box(name)
        return x, y, Image.fromarray((self.alb[y:y + CELL, x:x + CELL] * 255).astype(np.uint8))

    def put(self, name, im, hmap=None, hstr=1.0):
        x, y = self.box(name)
        self.alb[y:y + CELL, x:x + CELL] = np.asarray(im.convert("RGB"), np.float32) / 255.0
        if hmap is not None:
            self.h[y:y + CELL, x:x + CELL] = hmap
            self.hstr[y:y + CELL, x:x + CELL] = hstr

    def hmap(self, name):
        x, y = self.box(name)
        return self.h[y:y + CELL, x:x + CELL]

    def sethmap(self, name, hm):
        x, y = self.box(name)
        self.h[y:y + CELL, x:x + CELL] = hm


def _stripes(sz, a, b, diag=True, n=8):
    im = Image.new("RGB", (sz, sz), a)
    d = ImageDraw.Draw(im)
    step = sz // n
    if diag:
        for i in range(-n, 2 * n):
            d.polygon([(i * step, sz), (i * step + step // 2, sz), (i * step + step // 2 + sz, 0), (i * step + sz, 0)], fill=b)
    else:
        for i in range(0, n, 2):
            d.rectangle([0, i * step, sz, (i + 1) * step - 1], fill=b)
    return im


def build(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    S = Sheet()
    rng = S.rng
    # ---- row 0: swatches (cells 0..7, 16 swatches each)
    for i, nm in enumerate(SW_NAMES):
        rgb, ro, me = SWATCHES[nm]
        col, s = i // 16, i % 16
        x0, y0 = col * CELL + (s % 4) * 64, (s // 4) * 64
        S.alb[y0:y0 + 64, x0:x0 + 64] = np.array(rgb, np.float32) / 255.0
        S.rough[y0:y0 + 64, x0:x0 + 64] = ro
        S.metal[y0:y0 + 64, x0:x0 + 64] = me
    # unused swatch blocks: neutral grey
    used = set()
    for i in range(len(SW_NAMES)):
        used.add(i)
    for i in range(len(SW_NAMES), 128):
        col, s = i // 16, i % 16
        x0, y0 = col * CELL + (s % 4) * 64, (s // 4) * 64
        S.alb[y0:y0 + 64, x0:x0 + 64] = 0.5
    # ---- row 1: tileable-ish materials
    S.fill("aggregate", (150, 146, 138), 0.92, 0, 0.12)
    hm = (_noise(rng, (CELL, CELL), 3) * 0.8 + _noise(rng, (CELL, CELL), 6) * 0.5) * 1.0
    spots = (_noise(rng, (CELL, CELL), 3) > 0.62)
    x, y = S.box("aggregate")
    S.alb[y:y + CELL, x:x + CELL] *= np.where(spots, 0.7, 1.05)[..., None]
    S.sethmap("aggregate", hm * 0.9)
    S.fill("concrete_weathered", (146, 144, 138), 0.9, 0, 0.1, grime=0.6)
    S.sethmap("concrete_weathered", _noise(rng, (CELL, CELL), 4) * 0.35)
    S.fill("galv_brushed", (156, 160, 163), 0.42, 0.85, 0.04)
    st = rng.random((CELL, 1)).astype(np.float32)
    S.sethmap("galv_brushed", np.repeat(st, CELL, 1) * 0.15)
    x, y = S.box("galv_brushed")
    S.alb[y:y + CELL, x:x + CELL] *= (0.94 + 0.12 * np.repeat(st, CELL, 1))[..., None]
    S.fill("black_wear", (30, 31, 33), 0.55, 0.25, 0.06, grime=0.4)
    x, y = S.box("black_wear")
    edge = (_noise(rng, (CELL, CELL), 5) > 0.82)
    S.alb[y:y + CELL, x:x + CELL][edge] = np.array([90, 92, 96], np.float32) / 255.0
    S.metal[y:y + CELL, x:x + CELL][edge] = 0.8
    # timber: slats (planks 64 px high) with grain
    for nm, base, dark in (("timber_new", (176, 126, 74), 0.82), ("timber_old", (108, 82, 56), 0.72)):
        im = Image.new("RGB", (CELL, CELL), base)
        d = ImageDraw.Draw(im)
        hm = np.zeros((CELL, CELL), np.float32)
        for k in range(4):
            tone = rng.uniform(0.88, 1.08)
            d.rectangle([0, k * 64 + 2, CELL, k * 64 + 61], fill=tuple(int(c * tone) for c in base))
            for g in range(14):
                yy = k * 64 + int(rng.integers(3, 61))
                d.line([(0, yy), (CELL, yy + int(rng.integers(-2, 3)))], fill=tuple(int(c * dark) for c in base), width=1)
            d.rectangle([0, k * 64, CELL, k * 64 + 1], fill=(20, 16, 12))
            hm[k * 64:k * 64 + 3, :] = -1.0
        S.put(nm, im, hm * 0.8)
        S.rough[S.box(nm)[1]:S.box(nm)[1] + CELL, S.box(nm)[0]:S.box(nm)[0] + CELL] = 0.75
        S.metal[S.box(nm)[1]:S.box(nm)[1] + CELL, S.box(nm)[0]:S.box(nm)[0] + CELL] = 0.0
    S.fill("rust_grime", (96, 66, 48), 0.9, 0.2, 0.18, grime=0.8)
    S.put("stripe_rw", _stripes(CELL, (232, 232, 228), (200, 34, 34)))
    S.put("stripe_yb", _stripes(CELL, (250, 202, 0), (24, 24, 26)))
    # ---- ribbed bodies (horizontal ribs)
    def ribbed(nm, rgb, ribs=9, depth=0.8):
        S.fill(nm, rgb, 0.55, 0, 0.012, grime=0.0)
        hm = np.zeros((CELL, CELL), np.float32)
        yy = np.arange(CELL)
        hm[:] = (0.5 + 0.5 * np.sin(yy * 2 * math.pi * ribs / CELL))[:, None] * depth
        S.sethmap(nm, hm)
        x, y = S.box(nm)
        S.alb[y:y + CELL, x:x + CELL] *= (0.88 + 0.12 * hm / max(depth, 1e-6))[..., None]
    ribbed("bin_ribs_yellow", SWATCHES["bin_yellow"][0])
    ribbed("bin_ribs_blue", SWATCHES["bin_blue"][0])
    ribbed("bin_ribs_green", SWATCHES["bin_green"][0])
    ribbed("bin_ribs_grey", SWATCHES["bin_grey"][0])
    ribbed("drum_ribbed", (34, 36, 38), ribs=6, depth=0.6)
    # sorting flaps / stickers with an arrow
    for nm, col, word in (("flap_yellow", "bin_yellow", "PLASTIKAS"), ("flap_blue", "bin_blue", "POPIERIUS"),
                          ("flap_green", "bin_green", "STIKLAS")):
        im = Image.new("RGB", (CELL, CELL), SWATCHES[col][0])
        d = ImageDraw.Draw(im)
        d.rounded_rectangle([16, 16, 240, 240], 18, outline=(255, 255, 255), width=8)
        d.polygon([(128, 36), (178, 100), (150, 100), (150, 150), (106, 150), (106, 100), (78, 100)], fill=(255, 255, 255))
        f = _font(30)
        w = d.textlength(word, font=f)
        d.text(((CELL - w) / 2, 178), word, font=f, fill=(255, 255, 255))
        S.put(nm, im)
    S.put("band_rw", _stripes(CELL, (236, 236, 232), (206, 34, 36), diag=False, n=8))
    S.put("band_yb", _stripes(CELL, (250, 204, 0), (24, 24, 26), diag=False, n=8))
    # ---- parcel lockers (generic wording; carrier colour schemes only)
    def locker(nm, bg, fg, txt, txt2):
        im = Image.new("RGB", (CELL, CELL), bg)
        d = ImageDraw.Draw(im)
        hm = np.zeros((CELL, CELL), np.float32)
        d.rectangle([0, 0, CELL - 1, 44], fill=fg)
        f = _font(24)
        w = d.textlength(txt, font=f)
        d.text(((CELL - w) / 2, 8), txt, font=f, fill=bg if fg != (255, 255, 255) else (0, 0, 0))
        for r in range(3):
            for c in range(4):
                x0, y0 = 10 + c * 59, 56 + r * 64
                h = 60 if r == 1 else 56
                d.rectangle([x0, y0, x0 + 55, y0 + h - 4], fill=tuple(int(v * 0.88) for v in bg), outline=(20, 20, 20))
                d.rectangle([x0 + 40, y0 + 22, x0 + 49, y0 + 28], fill=(30, 30, 30))
                hm[y0 - 1:y0 + 1, x0:x0 + 56] = -1
                hm[y0:y0 + h - 3, x0 - 1:x0 + 1] = -1
        if txt2:
            f2 = _font(16)
            d.text((10, 238), txt2, font=f2, fill=fg if fg != (255, 255, 255) else bg)
        S.put(nm, im, hm * 0.6)
    locker("locker_a", (237, 112, 22), (255, 255, 255), "PAŠTOMATAS", "SIUNTOS 24/7")
    locker("locker_b", (250, 202, 22), (24, 24, 26), "SIUNTOS", "")
    locker("locker_c", (200, 26, 42), (255, 255, 255), "SIUNTŲ PUNKTAS", "ATSIĖMIMAS 24/7")
    S.fill("locker_side", (96, 100, 104), 0.5, 0.5, 0.05, grime=0.3)
    im = Image.new("RGB", (CELL, CELL), (44, 48, 54))
    d = ImageDraw.Draw(im)
    d.rectangle([20, 20, 236, 150], fill=(18, 40, 64), outline=(90, 96, 104), width=4)
    d.rectangle([34, 36, 222, 60], fill=(70, 160, 220))
    for i in range(3):
        d.rectangle([34, 74 + i * 22, 150, 88 + i * 22], fill=(40, 90, 130))
    for r in range(3):
        for c in range(3):
            d.rectangle([160 + c * 24, 170 + r * 20, 160 + c * 24 + 18, 170 + r * 20 + 14], fill=(150, 154, 160))
    d.rectangle([20, 176, 140, 228], fill=(30, 32, 36), outline=(90, 96, 104), width=3)
    S.put("locker_screen", im)
    # ---- cabinets: grey metal, stickered posters, base rust
    def cab(nm, front, seed=0):
        S.fill(nm, (126, 130, 132), 0.6, 0.35, 0.05, grime=0.7)
        x, y, im = S.img(nm)
        d = ImageDraw.Draw(im)
        if front:
            r2 = np.random.default_rng(100 + seed)
            for _ in range(5 + seed % 3):
                w, h = int(r2.integers(40, 100)), int(r2.integers(50, 120))
                px, py = int(r2.integers(8, CELL - w - 8)), int(r2.integers(8, CELL - h - 40))
                raw = r2.integers(60, 230, 3).astype(float)
                # faded and street-weathered: pulled hard toward the cabinet's grey, a little darker
                col = tuple(int(0.38 * c + 0.62 * g) for c, g in zip(raw, (138, 136, 128)))
                d.rectangle([px, py, px + w, py + h], fill=col)
                d.rectangle([px + 6, py + 8, px + w - 6, py + 22], fill=(206, 204, 196))
                for k in range(3):
                    d.line([(px + 8, py + 32 + k * 10), (px + w - 10, py + 32 + k * 10)], fill=(196, 194, 186), width=2)
                if r2.random() < 0.5:       # a torn corner
                    d.polygon([(px + w - 14, py), (px + w, py), (px + w, py + 18)], fill=(126, 130, 132))
            d.rectangle([CELL // 2 - 1, 0, CELL // 2 + 1, CELL], fill=(60, 62, 64))
            d.rectangle([CELL // 2 + 10, 110, CELL // 2 + 22, 150], fill=(40, 40, 40))
        arr = np.asarray(im, np.float32) / 255.0
        yy = np.linspace(0, 1, CELL)[:, None, None]
        rust = np.clip((yy - 0.82) / 0.18, 0, 1)
        arr = arr * (1 - rust * 0.6) + rust * np.array([0.45, 0.25, 0.14], np.float32) * 0.6
        if front:       # grime streaks over the posters
            g = np.clip(_noise(rng, (CELL, CELL), 16) * 1.5 - 0.55, 0, 1)[..., None]
            arr = arr * (1 - 0.35 * g)
        S.alb[y:y + CELL, x:x + CELL] = np.clip(arr, 0, 1)
    cab("cabinet_front", True, 0)
    cab("cabinet_front_b", True, 1)
    cab("cabinet_front_c", True, 2)
    cab("cabinet_side", False)
    # ---- bus shelter ad panel (generic) + stop totem header
    im = Image.new("RGB", (CELL, CELL), (242, 240, 232))
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, CELL, 150], fill=(32, 86, 150))
    d.ellipse([150, 30, 230, 110], fill=(255, 214, 102))
    f = _font(38)
    d.text((16, 160), "KAVA", font=f, fill=(30, 30, 34))
    d.text((16, 204), "KELYJE", font=_font(26), fill=(200, 40, 40))
    S.put("ad_poster", im)
    for nm, bg, top, big, small, sc in (
            ("ad_poster_b", (236, 238, 230), (46, 130, 96), "KELIONĖS", "NUO 49 €", (230, 160, 40)),
            ("ad_poster_c", (24, 26, 34), (110, 40, 130), "KONCERTAS", "ARENOJE 12.20", (250, 210, 60)),
            ("ad_poster_d", (244, 240, 228), (200, 40, 40), "-30%", "IŠPARDAVIMAS", (30, 30, 34))):
        im = Image.new("RGB", (CELL, CELL), bg)
        d = ImageDraw.Draw(im)
        d.rectangle([0, 0, CELL, 140], fill=top)
        d.ellipse([20, 24, 100, 104], fill=sc)
        d.text((16, 156), big, font=_font(34 if len(big) < 6 else 28), fill=(250, 250, 250) if bg[0] < 80 else (30, 30, 34))
        d.text((16, 206), small, font=_font(22), fill=sc if bg[0] < 80 else (200, 40, 40))
        S.put(nm, im)
    im = Image.new("RGB", (CELL, CELL), (22, 72, 152))
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, CELL, 18], fill=(200, 32, 42))
    d.rounded_rectangle([20, 50, 236, 206], 22, fill=(255, 255, 255))
    d.rectangle([40, 70, 216, 120], fill=(22, 72, 152))
    d.text((50, 82), "AUTOBUSAI", font=_font(24), fill=(255, 255, 255))
    d.text((46, 146), "STOTELĖ", font=_font(30), fill=(22, 72, 152))
    S.put("totem_header", im)
    S.fill("totem_pole", (60, 64, 68), 0.5, 0.6, 0.04, grime=0.3)
    # scooter deck, concrete bench legs, salt lid
    S.fill("scooter_deck", (30, 31, 33), 0.8, 0.0, 0.1, grime=0.3)
    x, y, im = S.img("scooter_deck")
    d = ImageDraw.Draw(im)
    for i in range(0, CELL, 16):
        d.line([(0, i), (CELL, i)], fill=(52, 54, 58), width=2)
    S.put("scooter_deck", im, np.asarray(im.convert("L"), np.float32) / 255.0 * -0.3)
    S.fill("bench_concrete", (138, 136, 130), 0.9, 0, 0.1, grime=0.55)
    S.sethmap("bench_concrete", _noise(rng, (CELL, CELL), 4) * 0.4)
    for nm, rgb in (("salt_body_y", (212, 170, 32)), ("salt_body_g", (44, 92, 64)), ("salt_body_d", (74, 78, 80))):
        S.fill(nm, rgb, 0.6, 0, 0.03, grime=0.2)
        x, y, im = S.img(nm)
        d = ImageDraw.Draw(im)
        d.rectangle([0, 0, CELL, 5], fill=tuple(int(c * 0.6) for c in rgb))
        arr = np.asarray(im, np.float32) / 255.0
        yy = np.linspace(0, 1, CELL)[:, None, None]
        arr = arr * (1 - 0.25 * np.clip((yy - 0.75) / 0.25, 0, 1))        # dirt at the foot
        S.alb[y:y + CELL, x:x + CELL] = arr
    for nm, rgb, txt in (("salt_lid", (210, 168, 30), True), ("salt_lid_g", (44, 92, 64), True),
                         ("salt_lid_d", (74, 78, 80), True)):
        S.fill(nm, rgb, 0.6, 0, 0.03, grime=0.15)
        x, y, im = S.img(nm)
        d = ImageDraw.Draw(im)
        d.text((26, 108), "SMĖLIS-DRUSKA", font=_font(22), fill=(30, 30, 30) if rgb[0] > 150 else (214, 214, 206))
        S.put(nm, im)
    paint_street_props(S)

    # ---- normal map (DirectX green)
    hm = S.h
    from PIL import ImageFilter
    hs = np.asarray(Image.fromarray(np.clip((hm + 2) * 63, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.8)),
                    np.float32) / 63.0 - 2
    dx = np.gradient(hs, axis=1)
    dy = np.gradient(hs, axis=0)
    k = 2.2
    nx, ny, nz = -dx * k, dy * k, np.ones_like(dx)
    ln = np.sqrt(nx * nx + ny * ny + nz * nz)
    nrm = np.stack([nx / ln, ny / ln, nz / ln], -1) * 0.5 + 0.5
    # outputs
    u8 = lambda a: Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8))
    paths = {"albedo": "lt_props_albedo.png", "normal": "lt_props_normal.png", "roughness": "lt_props_roughness.png",
             "metallic": "lt_props_metallic.png"}
    u8(S.alb).save(os.path.join(out_dir, paths["albedo"]), optimize=True)
    u8(nrm).save(os.path.join(out_dir, paths["normal"]), optimize=True)
    u8(S.rough).save(os.path.join(out_dir, paths["roughness"]), optimize=True)
    u8(S.metal).save(os.path.join(out_dir, paths["metallic"]), optimize=True)
    layout = {"size": N, "cell_px": CELL, "grid": "8x8, cell (col,row) from top-left; UV v is up",
              "swatches": {"row": 0, "per_cell": 16, "block_px": 64, "names": SW_NAMES},
              "cells": {k: list(v) for k, v in CELLS.items()}, "files": paths}
    with open(os.path.join(out_dir, "trim_layout.json"), "w", encoding="utf-8") as fh:
        json.dump(layout, fh, indent=1)
    # a labelled layout preview for the sign-off
    prev = u8(S.alb).copy()
    d = ImageDraw.Draw(prev)
    for i in range(0, N + 1, CELL):
        d.line([(i, 0), (i, N)], fill=(255, 0, 255), width=2)
        d.line([(0, i), (N, i)], fill=(255, 0, 255), width=2)
    f = _font(15)
    for nm, (c, r) in CELLS.items():
        d.rectangle([c * CELL + 3, r * CELL + 3, c * CELL + 3 + len(nm) * 9 + 6, r * CELL + 22], fill=(0, 0, 0))
        d.text((c * CELL + 6, r * CELL + 5), nm, font=f, fill=(255, 255, 0))
    for c in range(8):
        d.rectangle([c * CELL + 3, 3, c * CELL + 150, 22], fill=(0, 0, 0))
        d.text((c * CELL + 6, 5), f"swatches {c * 16}-{c * 16 + 15}", font=f, fill=(255, 255, 0))
    for r in range(8):
        pass
    prev.resize((1024, 1024), Image.LANCZOS).save(os.path.join(out_dir, "trim_layout_preview.png"))
    return paths


# ---- the Mapillary street props' cells (2026-12-16): drawn at the face's own aspect, then squeezed into the square cell
# (a face's UVs span its whole cell: build_lt_props._face_uv)
def _canvas(w_m, h_m, bg, px=420):
    k = px / max(w_m, h_m)
    return Image.new("RGB", (max(8, int(w_m * k)), max(8, int(h_m * k))), bg)


def _stacked(d, im, text, top, bottom, font_px, fill):
    """Letters stacked one over another, centred (a tall banner's lettering)."""
    n = len(text)
    step = (bottom - top) / max(n, 1)
    f = _font(int(min(font_px, step * 0.92)))
    for i, ch in enumerate(text):
        bb = d.textbbox((0, 0), ch, font=f)
        d.text(((im.width - (bb[2] - bb[0])) / 2 - bb[0], top + i * step + (step - (bb[3] - bb[1])) / 2 - bb[1]), ch,
               font=f, fill=fill)


def paint_street_props(S):
    sq = lambda im: im.resize((CELL, CELL), Image.LANCZOS)
    # JUDU-style pay station front (colour scheme only, no logo): blue head with a P, dark screen, keypad, card slot
    im = _canvas(0.24, 0.62, (50, 53, 58))
    d = ImageDraw.Draw(im)
    w, h = im.size
    d.rectangle([0, 0, w, int(h * 0.20)], fill=(0, 88, 166))
    d.rounded_rectangle([int(w * .30), int(h * .03), int(w * .70), int(h * .17)], 10, fill=(255, 255, 255))
    f = _font(int(h * .12))
    bb = d.textbbox((0, 0), "P", font=f)
    d.text(((w - (bb[2] - bb[0])) / 2 - bb[0], int(h * .10) - (bb[3] - bb[1]) / 2 - bb[1]), "P", font=f, fill=(0, 88, 166))
    d.rectangle([int(w * .12), int(h * .25), int(w * .88), int(h * .50)], fill=(14, 22, 30))
    d.rectangle([int(w * .16), int(h * .29), int(w * .84), int(h * .34)], fill=(40, 120, 190))
    d.text((int(w * .17), int(h * .38)), "APMOKĖTI", font=_font(int(h * .035)), fill=(200, 210, 220))
    for r in range(4):
        for c in range(3):
            x0, y0 = int(w * (.20 + c * .22)), int(h * (.55 + r * .055))
            d.rectangle([x0, y0, x0 + int(w * .16), y0 + int(h * .04)], fill=(150, 154, 160))
    d.rectangle([int(w * .25), int(h * .80), int(w * .75), int(h * .82)], fill=(10, 10, 12))
    d.rectangle([int(w * .30), int(h * .88), int(w * .70), int(h * .93)], fill=(36, 38, 42))
    S.put("judu_screen", sq(im))
    S.rough[S.box("judu_screen")[1]:S.box("judu_screen")[1] + CELL, S.box("judu_screen")[0]:S.box("judu_screen")[0] + CELL] = 0.3
    # lamp-post banners 0.55 x 1.60 m: the tricolour, the city's, an event's
    im = _canvas(0.55, 1.60, (253, 185, 19))
    d = ImageDraw.Draw(im)
    w, h = im.size
    d.rectangle([0, h // 3, w, 2 * h // 3], fill=(0, 106, 68))
    d.rectangle([0, 2 * h // 3, w, h], fill=(193, 39, 45))
    S.put("banner_flag", sq(im))
    im = _canvas(0.55, 1.60, (160, 28, 36))
    d = ImageDraw.Draw(im)
    w, h = im.size
    d.rectangle([int(w * .06), int(h * .02), int(w * .94), int(h * .98)], outline=(255, 255, 255), width=3)
    _stacked(d, im, "VILNIUS", int(h * .06), int(h * .80), int(w * .42), (255, 255, 255))
    d.rectangle([int(w * .2), int(h * .84), int(w * .8), int(h * .845)], fill=(253, 185, 19))
    d.text((int(w * .18), int(h * .88)), "1323", font=_font(int(w * .20)), fill=(253, 185, 19))
    S.put("banner_city", sq(im))
    im = _canvas(0.55, 1.60, (58, 30, 98))
    d = ImageDraw.Draw(im)
    w, h = im.size
    d.ellipse([int(-w * .3), int(h * .02), int(w * 1.3), int(h * .40)], fill=(232, 74, 120))
    d.ellipse([int(w * .15), int(h * .10), int(w * .85), int(h * .30)], fill=(250, 210, 60))
    _stacked(d, im, "FESTIVALIS", int(h * .41), int(h * .905), int(w * .40), (255, 255, 255))
    d.text((int(w * .14), int(h * .92)), "06.21", font=_font(int(w * .18)), fill=(250, 210, 60))
    S.put("banner_event", sq(im))
    # projecting shop signs 0.60 x 0.50 m: an Old Town wrought-iron plate (a cup, KAVINĖ), a backlit pharmacy box
    im = _canvas(0.60, 0.50, (24, 24, 26))
    d = ImageDraw.Draw(im)
    w, h = im.size
    gold = (196, 156, 72)
    d.rounded_rectangle([6, 6, w - 7, h - 7], 18, outline=gold, width=6)
    d.rounded_rectangle([18, 18, w - 19, h - 19], 12, outline=gold, width=2)
    cx, cy = w // 2, int(h * .40)
    d.rounded_rectangle([cx - 40, cy - 30, cx + 30, cy + 30], 14, fill=gold)
    d.ellipse([cx + 18, cy - 18, cx + 52, cy + 14], outline=gold, width=8)
    d.rectangle([cx - 56, cy + 34, cx + 46, cy + 40], fill=gold)
    for k in range(3):
        d.arc([cx - 30 + k * 22, cy - 72, cx - 12 + k * 22, cy - 36], 90, 270, fill=gold, width=4)
    f = _font(int(h * .14))
    bb = d.textbbox((0, 0), "KAVINĖ", font=f)
    d.text(((w - (bb[2] - bb[0])) / 2 - bb[0], int(h * .70)), "KAVINĖ", font=f, fill=gold)
    S.put("sign_iron", sq(im))
    x, y = S.box("sign_iron")
    a = S.alb[y:y + CELL, x:x + CELL]
    gilt = (a[..., 0] > 0.5)
    S.rough[y:y + CELL, x:x + CELL] = np.where(gilt, 0.35, 0.7)
    S.metal[y:y + CELL, x:x + CELL] = np.where(gilt, 0.9, 0.5)
    S.h[y:y + CELL, x:x + CELL] = np.where(gilt, 0.6, 0.0)
    im = _canvas(0.60, 0.50, (244, 246, 242))
    d = ImageDraw.Draw(im)
    w, h = im.size
    d.rectangle([0, 0, w, 10], fill=(60, 64, 68))
    d.rectangle([0, h - 10, w, h], fill=(60, 64, 68))
    g = (0, 150, 70)
    cx, cy, a_, b_ = w // 2, int(h * .40), int(h * .24), int(h * .085)
    d.rectangle([cx - b_, cy - a_, cx + b_, cy + a_], fill=g)
    d.rectangle([cx - a_, cy - b_, cx + a_, cy + b_], fill=g)
    f = _font(int(h * .13))
    bb = d.textbbox((0, 0), "VAISTINĖ", font=f)
    d.text(((w - (bb[2] - bb[0])) / 2 - bb[0], int(h * .72)), "VAISTINĖ", font=f, fill=g)
    S.put("sign_lit", sq(im))
    x, y = S.box("sign_lit")
    S.rough[y:y + CELL, x:x + CELL] = 0.25
    S.metal[y:y + CELL, x:x + CELL] = 0.0
    for nm in ("banner_flag", "banner_city", "banner_event"):
        x, y = S.box(nm)
        S.rough[y:y + CELL, x:x + CELL] = 0.85
        S.metal[y:y + CELL, x:x + CELL] = 0.0
        S.h[y:y + CELL, x:x + CELL] = _noise(S.rng, (CELL, CELL), 2) * 0.08     # (the fabric's weave)


def extend(out_dir):
    """Add the swatches and STREET_CELLS to the sheet ALREADY in out_dir (its other pixels are kept byte for byte: a
    rebuild on another machine draws the lettering with another font), and rewrite trim_layout.json."""
    S = Sheet(seed=1216)
    rd = lambda f: np.asarray(Image.open(os.path.join(out_dir, f)), np.float32) / 255.0
    S.alb = rd("lt_props_albedo.png")[..., :3].copy()
    nrm = rd("lt_props_normal.png")[..., :3].copy()
    S.rough = rd("lt_props_roughness.png").copy()
    S.metal = rd("lt_props_metallic.png").copy()
    if S.rough.ndim == 3:
        S.rough = S.rough[..., 0].copy()
    if S.metal.ndim == 3:
        S.metal = S.metal[..., 0].copy()
    with open(os.path.join(out_dir, "trim_layout.json"), encoding="utf-8") as fh:
        layout = json.load(fh)
    had = set(layout["swatches"]["names"])
    for i, nm in enumerate(SW_NAMES):
        if nm in had:                   # (the sheet's own swatches stay as they are)
            continue
        rgb, ro, me = SWATCHES[nm]
        col, s = i // 16, i % 16
        x0, y0 = col * CELL + (s % 4) * 64, (s // 4) * 64
        S.alb[y0:y0 + 64, x0:x0 + 64] = np.array(rgb, np.float32) / 255.0
        S.rough[y0:y0 + 64, x0:x0 + 64] = ro
        S.metal[y0:y0 + 64, x0:x0 + 64] = me
        nrm[y0:y0 + 64, x0:x0 + 64] = (0.5, 0.5, 1.0)
    paint_street_props(S)
    for nm in STREET_CELLS:             # (the normal map of the new cells only, as build()'s)
        x, y = S.box(nm)
        hs = S.h[y:y + CELL, x:x + CELL]
        dx, dy = np.gradient(hs, axis=1), np.gradient(hs, axis=0)
        nx, ny, nz = -dx * 2.2, dy * 2.2, np.ones_like(dx)
        ln = np.sqrt(nx * nx + ny * ny + nz * nz)
        nrm[y:y + CELL, x:x + CELL] = np.stack([nx / ln, ny / ln, nz / ln], -1) * 0.5 + 0.5
    u8 = lambda a: Image.fromarray((np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8))
    paths = {"albedo": "lt_props_albedo.png", "normal": "lt_props_normal.png", "roughness": "lt_props_roughness.png",
             "metallic": "lt_props_metallic.png"}
    u8(S.alb).save(os.path.join(out_dir, paths["albedo"]), optimize=True)
    u8(nrm).save(os.path.join(out_dir, paths["normal"]), optimize=True)
    u8(S.rough).save(os.path.join(out_dir, paths["roughness"]), optimize=True)
    u8(S.metal).save(os.path.join(out_dir, paths["metallic"]), optimize=True)
    layout["swatches"]["names"] = SW_NAMES
    layout["cells"] = {k: list(v) for k, v in CELLS.items()}
    with open(os.path.join(out_dir, "trim_layout.json"), "w", encoding="utf-8") as fh:
        json.dump(layout, fh, indent=1)
    return paths


if __name__ == "__main__":
    import sys
    build(sys.argv[1] if len(sys.argv) > 1 else ".")
