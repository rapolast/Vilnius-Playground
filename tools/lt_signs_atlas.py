"""lt_signs_atlas.py: the 4096 x 4096 PBR atlas pages of the Vilnius KET signs: page A (Pass 3, material bne_lt_signs)
and page B (round all-KET 2026-12-16, material bne_lt_signs_b, files lt_signs_b_*; layout in BANDS_B).

    python3 tools/lt_signs_atlas.py --svg-dir data/lithuania/city/ket_svg --out <lt_signs shapes dir>
                                    [--previews tmp/previews/lt_signs]

Writes lt_signs_albedo.png, lt_signs_normal.png (DirectX green), lt_signs_roughness.png, lt_signs_metallic.png and
lt_signs_layout.json (every cell's pixel rect, UV rect, the sign's physical size, text boxes for the QC margin gate).

Layout (px):
  y    0-2688  12 x 8 square cells, 320 px + 16 px gutter (pitch 336): the KET faces
  y 2688-2928  8 x 2 fingerpost blade bodies, 480 x 104 (pitch 496 x 120) (tips / ends: the 256 px band)
  y 3024-3376  12 x 2 sub-plate cells, 320 x 160 (pitch 336 x 176): 8xx plates, JUDU, long arrow / chevron plates
  y 3376-3552  6 board cells, 640 x 160 (pitch 656): boards, Old Town enamel plaques
  y 3552-3728  8 street-name plaque cells, 480 x 160 (pitch 496)
  y 3728-4096  256 px cells (pitch 272): 3 galvanised backs, 3 fluorescent frames, post / clamp swatches, 3 blade
               tips (with the blades' flat ends)
The faces are rendered from the Wikimedia Commons drawings (cairosvg; rsvg-convert / resvg if cairosvg is missing,
PIL drawing only for the generated plates). Each cell's empty corners are flooded with its edge colours (mip-safe).
"""
import argparse
import io
import json
import math
import os
import shutil
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lt_signs_catalog as C        # noqa: E402

N = 4096
SS = 3                                   # supersampling of the generated plates
BANDS = {  # band: (x0, y0, cell w, cell h, pitch x, pitch y, cols, rows)
    "sq": (32, 0, 320, 320, 336, 336, 12, 8),
    "blade": (64, 2688, 480, 104, 496, 120, 8, 2),
    "sub": (32, 3024, 320, 160, 336, 176, 12, 2),
    "board": (80, 3376, 640, 160, 656, 176, 6, 1),
    "plaque": (64, 3552, 480, 160, 496, 176, 8, 1),
    "aux": (8, 3728, 256, 256, 272, 272, 15, 1),
}
# page B (round "all KET", 2026-12-16): the remaining fixed-icon KET drawings, material bne_lt_signs_b
#   y    0-2880  14 x 10 square cells, 272 px (pitch 288)
#   y 2880-3336  14 x 3 sub-plate cells, 272 x 136 (pitch 288 x 152): 8xx plates, 2:1 boards
#   y 3336-3488  7 wide cells, 560 x 136 (pitch 576 x 152): town boards, chevron boards, crossbucks
#   y 3488-3760  256 px aux cells (pitch 272): the same backs / swatches as page A (one material per plate)
BANDS_B = {
    "sq": (32, 0, 272, 272, 288, 288, 14, 10),
    "sub": (32, 2880, 272, 136, 288, 152, 14, 3),
    "wide": (32, 3336, 560, 136, 576, 152, 7, 1),
    "aux": (8, 3488, 256, 256, 272, 272, 15, 1),
}
PAGE_PREFIX = {"a": "lt_signs", "b": "lt_signs_b"}
GUT = 8
FONT_BOLD = ["/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
             "/usr/share/fonts/liberation/LiberationSans-Bold.ttf", "C:/Windows/Fonts/arialbd.ttf",
             "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"]
FLUORO_RGB = (198, 232, 18)
SIGN_BLUE, SIGN_RED, SIGN_BROWN, SIGN_YELLOW = (0, 92, 185), (210, 16, 32), (120, 70, 40), (250, 204, 0)


def font(px):
    for f in FONT_BOLD:
        if os.path.exists(f):
            return ImageFont.truetype(f, int(px))
    return ImageFont.load_default()


# ---------------------------------------------------------------- SVG rendering
def render_svg(path, w, h):
    """The drawing fitted inside w x h (aspect kept), RGBA."""
    try:
        import cairosvg
        png = cairosvg.svg2png(url=path, output_width=w * 2)
        im = Image.open(io.BytesIO(png)).convert("RGBA")
    except ImportError:
        tool = shutil.which("rsvg-convert") or shutil.which("resvg")
        if not tool:
            raise SystemExit("no SVG renderer: pip install cairosvg (or put rsvg-convert / resvg on PATH)")
        tmp = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_svg_tmp.png")
        args = [tool, "-w", str(w * 2), "-o", tmp, path] if "rsvg" in tool else [tool, "-w", str(w * 2), path, tmp]
        subprocess.check_call(args)
        im = Image.open(tmp).convert("RGBA")
        os.remove(tmp)
    bb = im.getchannel("A").point(lambda a: 255 if a > 8 else 0).getbbox()
    if bb:
        im = im.crop(bb)
    s = min(w / im.width, h / im.height)
    return im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.LANCZOS)


# ---------------------------------------------------------------- generated plates (PIL, supersampled)
class Plate:
    def __init__(self, w, h, bg=(255, 255, 255, 255)):
        self.w, self.h = w, h
        self.im = Image.new("RGBA", (w * SS, h * SS), bg)
        self.d = ImageDraw.Draw(self.im)
        self.text_boxes = []

    def rrect(self, box, r, fill=None, outline=None, width=0):
        self.d.rounded_rectangle([v * SS for v in box], r * SS, fill=fill, outline=outline, width=int(width * SS))

    def text(self, s, box, fill=(0, 0, 0, 255), pad=8):
        """s fitted inside box (x0, y0, x1, y1, cell px) with pad px; the drawn box is kept for the margin gate."""
        x0, y0, x1, y1 = box
        bw, bh = (x1 - x0 - 2 * pad) * SS, (y1 - y0 - 2 * pad) * SS
        size = bh
        while size > 6:
            f = font(size)
            l, t, r, b = self.d.textbbox((0, 0), s, font=f)
            if r - l <= bw and b - t <= bh:
                break
            size *= 0.94
        cx, cy = (x0 + x1) / 2 * SS, (y0 + y1) / 2 * SS
        px, py = cx - (r - l) / 2 - l, cy - (b - t) / 2 - t
        self.d.text((px, py), s, font=f, fill=fill)
        self.text_boxes.append([(px + l) / SS, (py + t) / SS, (px + r) / SS, (py + b) / SS])

    def arrow(self, x0, y, x1, th, fill, both=False):
        """A horizontal arrow from x0 to x1 (head at x1, either direction; both: heads at both ends)."""
        S, sg = SS, (1 if x1 >= x0 else -1)
        hl, hw = th * 2.2, th * 1.6
        a, b = (x0 + sg * hl if both else x0), x1 - sg * hl
        lo, hi = min(a, b), max(a, b)
        self.d.rectangle([lo * S, (y - th / 2) * S, hi * S, (y + th / 2) * S], fill=fill)
        self.d.polygon([(b * S, (y - hw) * S), (x1 * S, y * S), (b * S, (y + hw) * S)], fill=fill)
        if both:
            self.d.polygon([(a * S, (y - hw) * S), (x0 * S, y * S), (a * S, (y + hw) * S)], fill=fill)

    def done(self):
        return self.im.resize((self.w, self.h), Image.LANCZOS)


def gen_speed(svg_dir, kmh, size):
    base = render_svg(os.path.join(svg_dir, "302__LT_road_sign_302.svg"), size, size)
    p = Plate(base.width, base.height, (0, 0, 0, 0))
    p.im.paste(base.resize((p.w * SS, p.h * SS), Image.LANCZOS))
    s = str(kmh)
    inner = base.width * 0.62
    c = base.width / 2
    # narrow the digits like the KET typeface: draw wide, squeeze horizontally
    f = font(base.width * 0.5 * SS)
    tw = p.d.textbbox((0, 0), s, font=f)
    lay = Image.new("RGBA", (tw[2] + 4, tw[3] + 4), (0, 0, 0, 0))
    ImageDraw.Draw(lay).text((2 - tw[0], 2 - tw[1]), s, font=f, fill=(0, 0, 0, 255))
    lay = lay.crop(lay.getbbox())
    sx = min(inner * SS / lay.width, 0.78 if len(s) < 3 else 0.62)
    lay = lay.resize((max(1, int(lay.width * sx)), lay.height), Image.LANCZOS)
    if lay.width > inner * SS:
        k = inner * SS / lay.width
        lay = lay.resize((int(lay.width * k), int(lay.height * k)), Image.LANCZOS)
    x, y = int(c * SS - lay.width / 2), int(c * SS - lay.height / 2)
    p.im.alpha_composite(lay, (x, y))
    p.text_boxes.append([x / SS, y / SS, (x + lay.width) / SS, (y + lay.height) / SS])
    return p


def gen_speed_end(kmh, size):
    """KET 330 with its own digits: white disc, thin black rim, grey squeezed digits, the five black diagonal bars."""
    p = Plate(size, size, (0, 0, 0, 0))
    c, r = size / 2, size / 2 - 1
    p.d.ellipse([(c - r) * SS, (c - r) * SS, (c + r) * SS, (c + r) * SS], fill=(255, 255, 255, 255))
    rim = size * 0.035
    p.d.ellipse([(c - r + rim * 0.6) * SS, (c - r + rim * 0.6) * SS, (c + r - rim * 0.6) * SS, (c + r - rim * 0.6) * SS],
                outline=(25, 25, 25, 255), width=int(rim * 0.55 * SS))
    s_ = str(kmh)
    inner = size * 0.62
    f = font(size * 0.5 * SS)
    tw = p.d.textbbox((0, 0), s_, font=f)
    lay = Image.new("RGBA", (tw[2] + 4, tw[3] + 4), (0, 0, 0, 0))
    ImageDraw.Draw(lay).text((2 - tw[0], 2 - tw[1]), s_, font=f, fill=(128, 128, 128, 255))
    lay = lay.crop(lay.getbbox())
    sx = min(inner * SS / lay.width, 0.78 if len(s_) < 3 else 0.62)
    lay = lay.resize((max(1, int(lay.width * sx)), lay.height), Image.LANCZOS)
    x, y = int(c * SS - lay.width / 2), int(c * SS - lay.height / 2)
    p.im.alpha_composite(lay, (x, y))
    p.text_boxes.append([x / SS, y / SS, (x + lay.width) / SS, (y + lay.height) / SS])
    bars = Image.new("L", p.im.size, 0)
    bd = ImageDraw.Draw(bars)
    for k in range(-2, 3):                      # five thin bars, lower left to upper right
        o = k * size * 0.055
        bd.line([((c - r * 0.75 + o) * SS, (c + r * 0.75 + o) * SS), ((c + r * 0.75 + o) * SS, (c - r * 0.75 + o) * SS)],
                fill=255, width=int(size * 0.018 * SS))
    disc = Image.new("L", p.im.size, 0)
    ImageDraw.Draw(disc).ellipse([(c - r + rim) * SS, (c - r + rim) * SS, (c + r - rim) * SS, (c + r - rim) * SS], fill=255)
    from PIL import ImageChops
    m = ImageChops.multiply(bars, disc)
    p.im.paste(Image.new("RGBA", p.im.size, (25, 25, 25, 255)), (0, 0), m)
    return p


def mask_bands(img, w_m, h_m, n=40):
    """A cut-out plate's outline from its drawing's alpha: n horizontal bands, each a list of convex trapezoids
    [xa0, xa1, xb0, xb1] (m, x right from the centre) between the band's bottom z0 and top z1 (m, z up from the centre)."""
    a = np.asarray(img.getchannel("A")) > 96
    H, W = a.shape
    out = []

    def runs(row):
        r = np.flatnonzero(np.diff(np.concatenate([[0], row.astype(np.int8), [0]])))
        return [(r[i], r[i + 1]) for i in range(0, len(r), 2)]
    for b in range(n):
        yt, yb = int(round(b * (H - 1) / n)), int(round((b + 1) * (H - 1) / n))      # image rows (top, bottom)
        ym = (yt + yb) // 2
        rt, rb, rm = runs(a[yt]), runs(a[yb]), runs(a[ym])
        z1, z0 = h_m / 2 - yt / (H - 1) * h_m, h_m / 2 - yb / (H - 1) * h_m
        sx = lambda px: (px / W - 0.5) * w_m
        if rt and len(rt) == len(rb) == len(rm):
            tr = [[sx(p0), sx(p1), sx(q0), sx(q1)] for (p0, p1), (q0, q1) in zip(rt, rb)]   # [top run, bottom run]
        else:
            tr = [[sx(p0), sx(p1), sx(p0), sx(p1)] for p0, p1 in rm]
        if tr:
            out.append([round(z0, 4), round(z1, 4), [[round(v, 4) for v in t] for t in tr]])
    return out


def gen_zone(kmh, ended, w, h):
    p = Plate(w, h)
    p.rrect([2, 2, w - 3, h - 3], 14, fill=(255, 255, 255, 255), outline=(20, 20, 20, 255), width=6)
    p.text("ZONA", (14, 10, w - 14, int(h * 0.27)), pad=6)
    cx, cy, r = w / 2, h * 0.62, min(w, h) * 0.30
    ring = (150, 150, 150, 255) if ended else (210, 16, 32, 255)
    p.d.ellipse([(cx - r) * SS, (cy - r) * SS, (cx + r) * SS, (cy + r) * SS], fill=(255, 255, 255, 255),
                outline=ring, width=int(r * 0.22 * SS))
    p.text(str(kmh), (cx - r * 0.62, cy - r * 0.55, cx + r * 0.62, cy + r * 0.55),
           fill=(120, 120, 120, 255) if ended else (0, 0, 0, 255), pad=2)
    if ended:
        for k in range(-3, 4):
            o = k * 9
            p.d.line([((w * 0.18 + o) * SS, (h * 0.92) * SS), ((w * 0.82 + o) * SS, (h * 0.12) * SS)],
                     fill=(60, 60, 60, 255), width=3 * SS)
    return p


def gen_text_plate(text, w, h):
    p = Plate(w, h)
    p.rrect([2, 2, w - 3, h - 3], 10, fill=(255, 255, 255, 255), outline=(20, 20, 20, 255), width=5)
    p.text(text, (12, 10, w - 12, h - 10))
    return p


def gen_arrows_lr(w, h):
    p = Plate(w, h)
    p.rrect([2, 2, w - 3, h - 3], 10, fill=(255, 255, 255, 255), outline=(20, 20, 20, 255), width=5)
    p.arrow(w * 0.12, h * 0.5, w * 0.88, h * 0.16, (0, 0, 0, 255), both=True)
    return p


def gen_judu(rgb, text, w, h):
    p = Plate(w, h)
    p.rrect([2, 2, w - 3, h - 3], 10, fill=(255, 255, 255, 255), outline=(20, 20, 20, 255), width=5)
    p.d.rectangle([8 * SS, 8 * SS, (w - 8) * SS, (h * 0.30) * SS], fill=rgb + (255,))
    p.text(text, (12, int(h * 0.34), w - 12, h - 8))
    return p


def gen_green_arrow(w, h):
    p = Plate(w, h, (18, 18, 18, 255))
    p.rrect([3, 3, w - 4, h - 4], 12, outline=(235, 235, 235, 255), width=4)
    p.arrow(w * 0.2, h * 0.5, w * 0.82, h * 0.13, (40, 200, 70, 255))
    return p


def gen_fluoro(svg_dir, src, size):
    p = Plate(size, size, (0, 0, 0, 0))
    p.rrect([1, 1, size - 2, size - 2], size * 0.06, fill=FLUORO_RGB + (255,))
    tri = render_svg(os.path.join(svg_dir, src), int(size * 0.86), int(size * 0.86))
    tri = tri.resize((tri.width * SS, tri.height * SS), Image.LANCZOS)
    p.im.alpha_composite(tri, ((p.im.width - tri.width) // 2, (p.im.height - tri.height) // 2))
    return p


def gen_board(colour, text, arrow, w, h):
    bg, fg, border = {"blue": (SIGN_BLUE, (255, 255, 255), (255, 255, 255)),
                      "white": ((250, 250, 250), (10, 10, 10), (10, 10, 10)),
                      "brown": (SIGN_BROWN, (255, 255, 255), (255, 255, 255)),
                      "yellow": (SIGN_YELLOW, (10, 10, 10), (10, 10, 10)),
                      "green": ((0, 122, 61), (255, 255, 255), (255, 255, 255))}[colour]
    p = Plate(w, h, (0, 0, 0, 0))
    p.rrect([1, 1, w - 2, h - 2], 14, fill=bg + (255,))
    p.rrect([8, 8, w - 9, h - 9], 10, outline=border + (255,), width=5)
    tx0, tx1 = 22, w - 22
    if arrow:
        ah = h * 0.5
        if arrow == "right":
            p.arrow(w - 22 - ah * 1.3, h / 2, w - 22, ah * 0.28, fg + (255,))
            tx1 = w - 32 - ah * 1.3
        elif arrow == "left":
            p.arrow(22 + ah * 1.3, h / 2, 22, ah * 0.28, fg + (255,))
            tx0 = 32 + ah * 1.3
        elif arrow == "down":
            x, t = w - 22 - ah * 0.5, ah * 0.28
            p.d.rectangle([(x - t / 2) * SS, (h * 0.20) * SS, (x + t / 2) * SS, (h * 0.58) * SS], fill=fg + (255,))
            p.d.polygon([((x - t * 1.6) * SS, (h * 0.56) * SS), (x * SS, (h * 0.82) * SS),
                         ((x + t * 1.6) * SS, (h * 0.56) * SS)], fill=fg + (255,))
            tx1 = w - 32 - ah
        else:  # up
            x, t = 22 + ah * 0.5, ah * 0.28
            p.d.rectangle([(x - t / 2) * SS, (h * 0.42) * SS, (x + t / 2) * SS, (h * 0.80) * SS], fill=fg + (255,))
            p.d.polygon([((x - t * 1.6) * SS, (h * 0.44) * SS), (x * SS, (h * 0.18) * SS),
                         ((x + t * 1.6) * SS, (h * 0.44) * SS)], fill=fg + (255,))
            tx0 = 32 + ah
    p.text(text, (tx0, 18, tx1, h - 18), fill=fg + (255,))
    return p


def gen_plaque(name, w, h):
    """Vilnius street-name plaque: #0D3B7A, bold white lettering, a thin white inner border."""
    p = Plate(w, h, (0, 0, 0, 0))
    p.rrect([1, 1, w - 2, h - 2], 10, fill=C.PLAQUE_BLUE + (255,))
    p.rrect([9, 9, w - 10, h - 10], 6, outline=(255, 255, 255, 255), width=3)
    p.text(name, (20, 20, w - 20, h - 20), fill=(255, 255, 255, 255))
    return p


def gen_enamel(name, sub, w, h):
    """Old Town enamel plaque: navy, a double white frame, corner rivets, the street over the district."""
    p = Plate(w, h, (0, 0, 0, 0))
    p.rrect([1, 1, w - 2, h - 2], 16, fill=(16, 42, 92, 255))
    p.rrect([8, 8, w - 9, h - 9], 12, outline=(245, 245, 240, 255), width=4)
    p.rrect([16, 16, w - 17, h - 17], 8, outline=(245, 245, 240, 255), width=2)
    for cx, cy in ((26, 26), (w - 26, 26), (26, h - 26), (w - 26, h - 26)):
        p.d.ellipse([(cx - 5) * SS, (cy - 5) * SS, (cx + 5) * SS, (cy + 5) * SS], fill=(200, 202, 205, 255))
    p.text(name, (34, 20, w - 34, int(h * 0.74)), fill=(255, 255, 255, 255), pad=2)
    p.text(sub, (70, int(h * 0.70), w - 70, h - 20), fill=(220, 225, 235, 255), pad=2)
    return p


# ---------------------------------------------------------------- fingerpost blades
BORDER_IN_M, BORDER_W_M = 0.0125, 0.0065          # the blades' white border: inset from the edge, line width


def icon(d, kind, cx, cy, sz, fill, hole=(0, 0, 0, 255)):
    """A white pictogram centred on (cx, cy) (supersampled px), sz its box."""
    s = sz / 2.0
    P = lambda pts: d.polygon([(cx + x * s, cy - y * s) for x, y in pts], fill=fill)
    R = lambda x0, y0, x1, y1: d.rectangle([cx + x0 * s, cy - y1 * s, cx + x1 * s, cy - y0 * s], fill=fill)
    E = lambda x0, y0, x1, y1: d.ellipse([cx + x0 * s, cy - y1 * s, cx + x1 * s, cy - y0 * s], fill=fill)
    Rh = lambda x0, y0, x1, y1: d.rectangle([cx + x0 * s, cy - y1 * s, cx + x1 * s, cy - y0 * s], fill=hole)
    Eh = lambda x0, y0, x1, y1: d.ellipse([cx + x0 * s, cy - y1 * s, cx + x1 * s, cy - y0 * s], fill=hole)
    L = lambda x0, y0, x1, y1, w: d.line([(cx + x0 * s, cy - y0 * s), (cx + x1 * s, cy - y1 * s)], fill=fill,
                                         width=max(1, int(w * s)))
    if kind == "castle":                      # Gediminas tower on its hill
        P([(-1, -1), (1, -1), (0.75, -0.62), (-0.75, -0.62)])
        R(-0.42, -0.65, 0.42, 0.55)
        for x in (-0.42, -0.14, 0.14):
            R(x, 0.55, x + 0.2, 0.8)
    elif kind == "temple":                    # the cathedral's portico
        P([(-0.95, 0.45), (0, 0.95), (0.95, 0.45)])
        R(-0.95, -0.95, 0.95, -0.78)
        for x in (-0.8, -0.45, -0.1, 0.25, 0.6):
            R(x, -0.78, x + 0.2, 0.4)
    elif kind == "monument":                  # a figure on a pedestal (the Užupis angel)
        R(-0.35, -0.95, 0.35, -0.35)
        R(-0.12, -0.35, 0.12, 0.45)
        E(-0.17, 0.45, 0.17, 0.79)
        P([(-0.12, 0.25), (-0.75, 0.6), (-0.6, 0.2), (-0.12, 0.05)])
        P([(0.12, 0.25), (0.75, 0.6), (0.6, 0.2), (0.12, 0.05)])
    elif kind == "gate":                      # a city gate with its arch
        R(-0.85, -0.95, 0.85, 0.35)
        R(-0.6, 0.35, 0.6, 0.62)
        P([(-0.75, 0.62), (0, 0.95), (0.75, 0.62)])
        Eh(-0.4, -0.35, 0.4, 0.2)
        Rh(-0.4, -0.95, 0.4, -0.08)
        Rh(-0.15, 0.4, 0.15, 0.56)
    elif kind == "townhall":                  # a hall with a central tower
        R(-0.95, -0.95, 0.95, 0.05)
        P([(-0.95, 0.05), (0, 0.32), (0.95, 0.05)])
        R(-0.2, 0.05, 0.2, 0.72)
        P([(-0.2, 0.72), (0, 0.98), (0.2, 0.72)])
        Eh(-0.11, 0.3, 0.11, 0.52)
        for x in (-0.75, -0.45, 0.25, 0.55):
            Rh(x, -0.6, x + 0.18, -0.2)
        Rh(-0.13, -0.95, 0.13, -0.45)
    elif kind == "palace":                    # a long palace front
        R(-0.98, -0.9, 0.98, 0.3)
        P([(-0.98, 0.3), (-0.75, 0.58), (0.75, 0.58), (0.98, 0.3)])
        for row in (-0.65, -0.1):
            for x in (-0.8, -0.5, -0.2, 0.1, 0.4, 0.7):
                Rh(x, row, x + 0.13, row + 0.3)
    elif kind == "tree":
        E(-0.75, -0.25, 0.75, 0.95)
        R(-0.1, -0.95, 0.1, -0.2)
    elif kind == "church":                    # a Gothic front with spires
        R(-0.6, -0.95, 0.6, 0.1)
        P([(-0.6, 0.1), (0, 0.98), (0.6, 0.1)])
        P([(-0.85, -0.95), (-0.6, -0.95), (-0.6, 0.55), (-0.72, 0.85), (-0.85, 0.55)])
        P([(0.6, -0.95), (0.85, -0.95), (0.85, 0.55), (0.72, 0.85), (0.6, 0.55)])
    elif kind == "crosses":                   # the Three Crosses
        for x, h in ((-0.6, 0.6), (0, 0.95), (0.6, 0.6)):
            R(x - 0.08, -0.95, x + 0.08, h)
            R(x - 0.3, h - 0.4, x + 0.3, h - 0.26)
    elif kind == "museum":
        P([(-0.95, 0.45), (0, 0.9), (0.95, 0.45)])
        R(-0.95, -0.95, 0.95, -0.8)
        for x in (-0.75, -0.3, 0.15, 0.6):
            R(x, -0.8, x + 0.18, 0.4)
    elif kind == "walk":                      # a walking person
        E(-0.15, 0.6, 0.15, 0.92)
        L(0.0, 0.52, -0.05, -0.1, 0.24)
        L(-0.05, -0.1, -0.45, -0.95, 0.22)
        L(-0.05, -0.1, 0.35, -0.95, 0.22)
        L(0.0, 0.4, -0.45, -0.05, 0.18)
        L(0.0, 0.4, 0.42, 0.0, 0.18)
    elif kind == "train":
        d.rounded_rectangle([cx - 0.62 * s, cy - 0.92 * s, cx + 0.62 * s, cy + 0.6 * s], int(0.25 * s), fill=fill)
        Rh(-0.45, 0.2, 0.45, 0.75)
        Eh(-0.45, -0.45, -0.17, -0.17)
        Eh(0.17, -0.45, 0.45, -0.17)
        L(-0.38, -0.6, -0.7, -0.98, 0.16)
        L(0.38, -0.6, 0.7, -0.98, 0.16)
    elif kind == "waves":
        for y in (0.45, -0.05, -0.55):
            pts = [(-0.95 + 0.1 * i, y + 0.16 * math.sin(i * 0.9)) for i in range(20)]
            d.line([(cx + x * s, cy - yy * s) for x, yy in pts], fill=fill, width=max(1, int(0.16 * s)))
    elif kind == "plane":
        P([(0.95, 0.08), (0.95, -0.08), (-0.8, -0.08), (-0.95, 0.0), (-0.8, 0.08)])
        P([(0.2, 0.05), (-0.25, 0.9), (-0.42, 0.9), (-0.15, 0.05)])
        P([(0.2, -0.05), (-0.25, -0.9), (-0.42, -0.9), (-0.15, -0.05)])
        P([(-0.62, 0.05), (-0.82, 0.42), (-0.92, 0.42), (-0.82, 0.05)])
        P([(-0.62, -0.05), (-0.82, -0.42), (-0.92, -0.42), (-0.82, -0.05)])


def gen_blade(colour, text, kind, w, h):
    """A blade's body: its colour, the border along top and bottom (the tip / end cells close it), the pictogram
    at the flat-end side and the name."""
    bg = C.BLADE_COLOURS[colour]
    p = Plate(w, h, bg + (255,))
    ppm = h / C.BLADE_H                           # px per metre (the body cell spans the blade's height)
    a, b = BORDER_IN_M * ppm, (BORDER_IN_M + BORDER_W_M) * ppm
    p.d.rectangle([0, a * SS, w * SS, b * SS], fill=(255, 255, 255, 255))
    p.d.rectangle([0, (h - b) * SS, w * SS, (h - a) * SS], fill=(255, 255, 255, 255))
    ib = h - 2 * b - 10
    icon(p.d, kind, (8 + ib / 2) * SS, h / 2 * SS, ib * SS, (255, 255, 255, 255), bg + (255,))
    p.text(text, (int(16 + ib), int(b + 4), w - 10, int(h - b - 4)), fill=(255, 255, 255, 255), pad=6)
    return p


def gen_tip(colour, size):
    """The 256 px tip cell: x 8-56 the flat end strip (BLADE_END m), x 64-250 the chevron tip (BLADE_TIP m),
    both spanning the blade's height; the white border drawn in metres so it meets the body's."""
    bg = C.BLADE_COLOURS[colour]
    p = Plate(size, size, bg + (255,))
    H = C.BLADE_H
    v = lambda z: (size - 8 - (z / H + 0.5) * (size - 16)) * SS            # z (m, centred) -> px y
    ue = lambda x: (8 + (x + C.BLADE_END) / C.BLADE_END * 48) * SS         # end strip: x -END..0 -> px 8..56
    ut = lambda x: (64 + x / C.BLADE_TIP * 186) * SS                       # tip: x 0..TIP -> px 64..250
    W = (255, 255, 255, 255)
    a, b = BORDER_IN_M, BORDER_IN_M + BORDER_W_M
    # end strip: top / bottom border and the closing vertical line
    for z0, z1 in ((H / 2 - b, H / 2 - a), (-H / 2 + a, -H / 2 + b)):
        p.d.rectangle([ue(-C.BLADE_END), v(z1), ue(0), v(z0)], fill=W)
    p.d.rectangle([ue(-C.BLADE_END + a), v(H / 2 - a), ue(-C.BLADE_END + b), v(-H / 2 + a)], fill=W)
    # tip: the border band parallel to the two slanted edges, (x, z) apex at (TIP, 0)
    L, h2 = C.BLADE_TIP, H / 2
    ln = math.hypot(L, h2)
    nx, nz = h2 / ln, L / ln                    # the upper edge's inward normal is (-nx, -nz)
    for sgn in (1, -1):
        def edge(off):
            # the upper (sgn 1) / lower edge moved inward by off: from x 0 to where it meets the axis
            p0 = (0 - off * nx * 0, sgn * h2 - sgn * off / nz)
            p1 = (L - off / nx, 0)
            return p0, p1
        (a0, a1), (b0, b1) = edge(a), edge(b)
        poly = [a0, a1, b1, b0]
        p.d.polygon([(ut(x), v(z)) for x, z in poly], fill=W)
    return p


# ---------------------------------------------------------------- the atlas
def cell_origin(band, i, bands=None):
    x0, y0, cw, ch, px, py, cols, rows = (bands or BANDS)[band]
    if i >= cols * rows:
        raise SystemExit("atlas band %s is full (%d cells)" % (band, cols * rows))
    return x0 + (i % cols) * px + GUT, y0 + (i // cols) * py + GUT, cw, ch


def _noise(rng, h, w, scale):
    small = rng.random((max(2, h // scale), max(2, w // scale)))
    return np.asarray(Image.fromarray((small * 255).astype(np.uint8)).resize((w, h), Image.BICUBIC), np.float32) / 255


def flood(rgba, iters):
    """Fill the transparent pixels with their opaque neighbours' mean colour, iters rings out (gutter bleed)."""
    a = rgba[..., 3:4] > 127
    col = rgba[..., :3].astype(np.float32) * a
    w = a.astype(np.float32)
    for _ in range(iters):
        if w.min() > 0:
            break
        cs = sum(np.roll(np.roll(col, dy, 0), dx, 1) for dy in (-1, 0, 1) for dx in (-1, 0, 1))
        ws = sum(np.roll(np.roll(w, dy, 0), dx, 1) for dy in (-1, 0, 1) for dx in (-1, 0, 1))
        new = (w == 0) & (ws > 0)
        col = np.where(new, cs / np.maximum(ws, 1e-6), col)
        w = np.where(new, 1.0, w)
    if w.min() == 0:                     # anything still empty: the cell's mean colour
        mean = col[w[..., 0] > 0].mean(axis=0) if (w > 0).any() else np.array([128.0, 128, 128])
        col = np.where(w > 0, col, mean)
    return np.clip(col, 0, 255).astype(np.uint8)


def build(svg_dir, out, previews=None, seed=49, page="a"):
    """One atlas page: page "a" (bne_lt_signs, the Pass 3 set, unchanged) or "b" (bne_lt_signs_b, round all-KET)."""
    rng = np.random.default_rng(seed)
    bands = BANDS if page == "a" else BANDS_B
    pre = PAGE_PREFIX[page]
    alb = np.zeros((N, N, 3), np.uint8)
    alb[:] = (128, 128, 128)
    rough = np.full((N, N), 0.5, np.float32)
    metal = np.zeros((N, N), np.float32)
    kind = np.zeros((N, N), np.uint8)        # 1 face, 2 back / galv, 3 black, 4 fluoro
    layout = {"size": N, "cells": {}}
    counters = {b: 0 for b in bands}
    lic = {}
    lp = os.path.join(svg_dir, "licences.json")
    if os.path.exists(lp):
        with open(lp, encoding="utf-8") as fh:
            lic = {r["file"]: r for r in json.load(fh)["files"] if r.get("file")}

    def place(key, img, band, meta, k=1, text_boxes=()):
        i = counters[band]
        counters[band] += 1
        cx, cy, cw, ch = cell_origin(band, i, bands)
        ox, oy = cx + (cw - img.width) // 2, cy + (ch - img.height) // 2
        cell = np.zeros((ch + 2 * GUT, cw + 2 * GUT, 4), np.uint8)
        cell[oy - cy + GUT:oy - cy + GUT + img.height, ox - cx + GUT:ox - cx + GUT + img.width] = np.asarray(img)
        rgb = flood(cell, 40)
        alb[cy - GUT:cy + ch + GUT, cx - GUT:cx + cw + GUT] = rgb
        kind[cy - GUT:cy + ch + GUT, cx - GUT:cx + cw + GUT] = k
        # inset the UV rect by half a pixel so bilinear sampling never reads past the drawing
        r = [ox + 0.5, oy + 0.5, ox + img.width - 0.5, oy + img.height - 0.5]
        meta.update(rect_px=[ox, oy, img.width, img.height], cell_px=[cx, cy, cw, ch],
                    uv=[r[0] / N, 1 - r[3] / N, r[2] / N, 1 - r[1] / N], band=band,
                    text_boxes=[[b[0] + ox, b[1] + oy, b[2] + ox, b[3] + oy] for b in text_boxes], page=page)
        layout["cells"][key] = meta

    for key, s in C.SIGNS.items():
        if s.get("page", "a") != page:
            continue
        band = s["band"]
        _, _, cw, ch, _, _, _, _ = bands[band]
        g = s["gen"]
        tb = ()
        if s["src"]:
            img = render_svg(os.path.join(svg_dir, s["src"]), cw, ch)
        elif g[0] == "speed":
            pl = gen_speed(svg_dir, g[1], cw)
            img, tb = pl.done(), pl.text_boxes
        elif g[0] == "speed_end":
            pl = gen_speed_end(g[1], cw)
            img, tb = pl.done(), pl.text_boxes
        elif g[0] == "zone":
            pl = gen_zone(g[1], g[2], int(ch * 0.66), ch)
            img, tb = pl.done(), pl.text_boxes
        elif g[0] == "text_plate":
            pl = gen_text_plate(g[1], cw, ch)
            img, tb = pl.done(), pl.text_boxes
        elif g[0] == "arrows_lr":
            img = gen_arrows_lr(cw, ch).done()
        elif g[0] == "judu":
            pl = gen_judu(g[1], g[2], cw, ch)
            img, tb = pl.done(), pl.text_boxes
        elif g[0] == "green_arrow":
            img = gen_green_arrow(cw, cw).done()
        elif g[0] == "fluoro":
            img = gen_fluoro(svg_dir, g[1], cw).done()
        elif g[0] == "board":
            pl = gen_board(g[1], g[2], g[3], cw, ch)
            img, tb = pl.done(), pl.text_boxes
        elif g[0] == "plaque":
            pl = gen_plaque(g[1], cw, ch)
            img, tb = pl.done(), pl.text_boxes
        elif g[0] == "enamel":
            pl = gen_enamel(g[1], g[2], int(ch * 3.2), ch)
            img, tb = pl.done(), pl.text_boxes
        elif g[0] == "blade":
            pl = gen_blade(g[1], g[2], g[3], cw, ch)
            img, tb = pl.done(), pl.text_boxes
        else:
            raise SystemExit("unknown generator %r" % (g,))
        src = s["src"] or (g[1] if g[0] == "fluoro" else None)
        meta = dict(code=s["code"], shape=s["shape"], role=s["role"], w_m=s["w"],
                    h_m=round(s["w"] * img.height / img.width, 4), mly=s["mly"], source=src,
                    generated=None if s["src"] else g[0])
        if s["shape"] == "mask":
            meta["mask"] = mask_bands(img, s["w"], meta["h_m"])
        if src and src in lic:
            meta["licence"] = {k: lic[src].get(k) for k in ("licence", "artist", "page")}
        place(key, img, band, meta, 1, tb)

    # galvanised backs, fluorescent frames, post swatches
    def tex(h, w, base, amp, grain):
        n = _noise(rng, h, w, grain) * 0.6 + _noise(rng, h, w, 2) * 0.4
        return np.clip(np.asarray(base, np.float32)[None, None, :] * (1 - amp / 2 + amp * n[..., None]), 0, 255)

    finish = {}
    for name in C.BACKS + C.FLUORO + C.SWATCHES + C.TIPS:
        i = counters["aux"]
        cx, cy, cw, ch = cell_origin("aux", i, bands)
        counters["aux"] += 1
        H, W = ch + 2 * GUT, cw + 2 * GUT
        if name.startswith("back"):
            streak = np.repeat(_noise(rng, H, 1, 1), W, 1) if False else _noise(rng, H, W, 1)
            px = tex(H, W, (150, 155, 158), 0.18, 24)
            brushed = np.repeat(rng.random((H, 1)), W, 1).astype(np.float32)
            px *= (0.94 + 0.08 * brushed)[..., None]
            if name == "back_clamp":       # two U-clamp shadow bands across the middle third
                for y in (int(H * 0.36), int(H * 0.64)):
                    px[y - 10:y + 10] *= 0.62
            if name == "back_grime":
                g = _noise(rng, H, W, 40)
                yy = np.linspace(0, 1, H)[:, None]
                px *= (1 - 0.35 * np.clip(g * 1.4 - 0.35, 0, 1) * (0.4 + 0.6 * yy))[..., None]
            k = 2
        elif name.startswith("fluoro"):
            fade = {"fluoro_a": 1.0, "fluoro_b": 0.9, "fluoro_c": 0.97}[name]
            px = tex(H, W, tuple(c * fade for c in FLUORO_RGB), 0.06, 32)
            if name == "fluoro_c":         # a white rim
                px[:14], px[-14:], px[:, :14], px[:, -14:] = 245, 245, 245, 245
            k = 4
        elif name.startswith("tip_"):
            tip = gen_tip(name[4:], cw).done()
            px = np.zeros((H, W, 3), np.float32)
            px[:] = C.BLADE_COLOURS[name[4:]]
            px[GUT:GUT + ch, GUT:GUT + cw] = np.asarray(tip)[..., :3]
            k = 1
        elif name == "post_galv":
            rgb, ro, me = C.FINISH["galv"]
            px = tex(H, W, rgb, 0.16, 16)
            k, finish[name] = 2, (ro, me)
        elif name == "post_black":
            rgb, ro, me = C.FINISH["black9004"]
            px = tex(H, W, rgb, 0.25, 12)
            k, finish[name] = 3, (ro, me)
        elif name == "board_back":
            px = tex(H, W, (128, 130, 132), 0.12, 24)
            k = 2
        else:  # clamp_steel
            rgb, ro, me = C.FINISH["steel_dark"]
            px = tex(H, W, rgb, 0.2, 6)
            k, finish[name] = 2, (ro, me)
        alb[cy - GUT:cy + ch + GUT, cx - GUT:cx + cw + GUT] = px.astype(np.uint8)
        kind[cy - GUT:cy + ch + GUT, cx - GUT:cx + cw + GUT] = k
        layout["cells"][name] = dict(role="aux", band="aux", page=page, px_per_cell=[cw, ch], cell_px=[cx, cy, cw, ch], rect_px=[cx, cy, cw, ch],
                                     uv=[(cx + 4) / N, 1 - (cy + ch - 4) / N, (cx + cw - 4) / N, 1 - (cy + 4) / N])

    # ---- roughness / metallic / normal from the cell kinds
    micro = _noise(rng, N, N, 3)
    rough[kind == 1] = 0.34
    rough[kind == 4] = 0.30
    rough[kind == 2] = 0.48
    rough[kind == 3] = 0.58
    rough += (micro - 0.5) * 0.06
    metal[kind == 2] = 0.85
    metal[kind == 3] = 0.25
    for name, (ro, me) in finish.items():       # the street furniture kit's exact finishes
        cx, cy, cw, ch = layout["cells"][name]["cell_px"]
        sl = (slice(cy - GUT, cy + ch + GUT), slice(cx - GUT, cx + cw + GUT))
        rough[sl] = ro + (micro[sl] - 0.5) * 0.06
        metal[sl] = me
    # retroreflective micro-prisms: a faint hexagonal ripple on faces and fluoro backings
    yy, xx = np.mgrid[0:N, 0:N].astype(np.float32)
    hexw = (np.cos(xx * 2.1) + np.cos(xx * 1.05 + yy * 1.82) + np.cos(xx * 1.05 - yy * 1.82)) / 3.0
    del yy, xx
    lum = alb.astype(np.float32).mean(axis=2) / 255.0
    height = lum * 0.6 + micro * 0.25
    face = (kind == 1) | (kind == 4)
    height = np.where(face, height + hexw * 0.08, height)
    gx = (np.roll(height, -1, 1) - np.roll(height, 1, 1)) * 0.5
    gy = (np.roll(height, -1, 0) - np.roll(height, 1, 0)) * 0.5
    strength = np.where(face, 0.9, 1.6)
    nx, ny = -gx * strength, gy * strength          # DirectX green (y down)
    nz = np.ones_like(nx)
    ln = np.sqrt(nx * nx + ny * ny + nz * nz)
    nrm = np.stack([nx / ln, ny / ln, nz / ln], -1)
    nrm_img = ((nrm * 0.5 + 0.5) * 255).astype(np.uint8)

    os.makedirs(out, exist_ok=True)
    Image.fromarray(alb).save(os.path.join(out, pre + "_albedo.png"), optimize=True)
    Image.fromarray(nrm_img).save(os.path.join(out, pre + "_normal.png"), optimize=True)
    Image.fromarray((np.clip(rough, 0, 1) * 255).astype(np.uint8)).save(os.path.join(out, pre + "_roughness.png"))
    Image.fromarray((np.clip(metal, 0, 1) * 255).astype(np.uint8)).save(os.path.join(out, pre + "_metallic.png"))
    with open(os.path.join(out, pre + "_layout.json"), "w", encoding="utf-8") as fh:
        json.dump(layout, fh, indent=1, ensure_ascii=False)
    if page == "a":
        write_credits(layout, lic, out)
    if previews:
        os.makedirs(previews, exist_ok=True)
        prev = Image.fromarray(alb).resize((2048, 2048), Image.LANCZOS)
        d = ImageDraw.Draw(prev)
        f = font(14)
        for key, c in layout["cells"].items():
            x, y, w, h = [v / 2 for v in c["cell_px"]]
            d.rectangle([x, y, x + w, y + h], outline=(255, 0, 255))
            d.text((x + 2, y + 1), key[1:] if key.startswith("k") else key, font=f, fill=(255, 0, 255))
        prev.save(os.path.join(previews, "sign_atlas_preview.png" if page == "a" else "sign_atlas_b_preview.png"))
    return layout, counters


def write_credits(layout, lic, out, extra=None):
    """lt_signs_CREDITS.md: author and licence of every Wikimedia drawing the atlas uses (CC BY / BY-SA need it)."""
    used = {}
    cells = dict(layout["cells"])
    for k, c in (extra or {}).get("cells", {}).items():
        cells["b:" + k] = c
    for key, c in cells.items():
        src = c.get("source")
        if src:
            used.setdefault(src, []).append(key)
    lines = ["# Vilnius KET sign atlas: drawing credits", "",
             "The sign faces in lt_signs_albedo.png are rendered from these Wikimedia Commons drawings (resized, "
             "composited onto the atlas; some on a fluorescent backing). Generated plates (speed digits, zone, JUDU, "
             "distance, boards, street names) are drawn by tools/lt_signs_atlas.py.", "",
             "| Drawing | Used for | Author | Licence | Source |", "|---|---|---|---|---|"]
    for src in sorted(used):
        r = lic.get(src, {})
        lines.append("| %s | %s | %s | %s | %s |" % (r.get("title", src).replace("File:", ""),
                     ", ".join(k.replace("b:", "").lstrip("k") for k in used[src]), (r.get("artist") or "unknown").replace("|", "/"),
                     r.get("licence") or "unknown", r.get("page", "")))
    with open(os.path.join(out, "lt_signs_CREDITS.md"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--svg-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--previews")
    ap.add_argument("--page", default="b", choices=("a", "b", "all"),
                    help="a: the Pass 3 page (bne_lt_signs); b: the all-KET page (bne_lt_signs_b, default); all: both")
    a = ap.parse_args(argv)
    for page in ("a", "b") if a.page == "all" else (a.page,):
        layout, counters = build(a.svg_dir, a.out, a.previews, page=page)
        print("[lt signs atlas] page %s: %d cells: %s -> %s" % (page, len(layout["cells"]), counters, a.out))
    # the credits cover both pages' drawings
    la = json.load(open(os.path.join(a.out, "lt_signs_layout.json"), encoding="utf-8"))
    pb = os.path.join(a.out, "lt_signs_b_layout.json")
    lb = json.load(open(pb, encoding="utf-8")) if os.path.exists(pb) else None
    lic = {}
    lp = os.path.join(a.svg_dir, "licences.json")
    if os.path.exists(lp):
        with open(lp, encoding="utf-8") as fh:
            lic = {r["file"]: r for r in json.load(fh)["files"] if r.get("file")}
    write_credits(la, lic, a.out, lb)


if __name__ == "__main__":
    main()
