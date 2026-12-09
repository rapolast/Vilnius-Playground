"""build_vilnius_ads.py: Vilnius's advertising boards, pylons and city info boards (Rapolas 2026-12-08: the city's
advertising register, server/vilniusads.py, placed where the register says they stand). The stock maps only have
West Coast USA's 12 m drag-strip board, much bigger than most of Vilnius's boards.

    python3 tools/build_vilnius_ads.py

Writes mod/.../art/shapes/beamngEarth/vilnius_ads/: the models (bne_lt_*.dae), their two poster sheets and the info
board's face (made-up posters: no real brands), vilnius_ads.materials.json. Each model stands on the ground at its
origin, Z up, its front towards -Y; boards with two faces carry another poster on +Y. Each model comes in VARIANTS
spellings that differ only in which posters they show (trees.pick picks one by the row's rank).

  bne_lt_ad_large   large-format board on one column (register TIPAS 1100), 12 x 4.5 m, 14 m tall
  bne_lt_ad_medium  medium board on two legs (1300), 6 x 3 m, 6 m tall
  bne_lt_ad_city    two-sided city-light stand (1420), 1.3 x 2.6 m
  bne_lt_ad_triple  three-sided column (1410), 3.6 m
  bne_lt_pylon_l    large advertising pylon (1510), 2.1 x 6 m
  bne_lt_pylon_s    small pylon (1520), 1.0 x 2 m
  bne_lt_info       Vilnius info and wayfinding board on two posts (1600), 4 m
"""
import json
import math
import os
import random
import sys
import uuid

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_rail_crossing_props as rr      # noqa: E402  (Mesh, write_dae, _font)
from PIL import Image, ImageDraw, ImageFilter  # noqa: E402

OUT = os.path.join(rr.OUT, "vilnius_ads")
TEX_DIR = rr.TEX_DIR + "/vilnius_ads"
VARIANTS = 4

# poster sheets: (sheet px, cell px, columns, rows)
H_SHEET = ((2048, 2048), (1024, 512), 2, 4)        # landscape posters (2:1)
V_SHEET = ((2048, 1792), (512, 896), 4, 2)          # portrait posters (4:7)
INFO_SHEET = ((1024, 1024), (1024, 512), 1, 2)      # the info boards' faces

# (model, height m, poster sheet, two faces): the heights are the catalog's (trees.lua)
MODELS = {
    "bne_lt_ad_large": 14.0, "bne_lt_ad_medium": 6.0, "bne_lt_ad_city": 2.6, "bne_lt_ad_triple": 3.6,
    "bne_lt_pylon_l": 6.0, "bne_lt_pylon_s": 2.0, "bne_lt_info": 4.0,
}

COLOURS = {
    "bne_ad_steel": ((0.45, 0.47, 0.48), 0.7, 0.45),
    "bne_ad_frame": ((0.13, 0.14, 0.15), 0.3, 0.5),
    "bne_ad_white": ((0.82, 0.82, 0.80), 0.1, 0.5),
    "bne_ad_concrete": ((0.52, 0.51, 0.48), 0.0, 0.85),
}
TEXTURED = {"bne_ad_poster_h": "bne_ad_posters_h.png", "bne_ad_poster_v": "bne_ad_posters_v.png",
            "bne_ad_info": "bne_ad_info.png"}


def cell_uv(sheet, k):
    """(u0, v0, u1, v1) of cell k (row-major from the top left) of a sheet (v up from the image's bottom)."""
    (w, h), (cw, ch), cols, _rows = sheet
    c, r = k % cols, k // cols
    return c * cw / w, 1.0 - (r + 1) * ch / h, (c + 1) * cw / w, 1.0 - r * ch / h


def panel(m, mat, sheet, k, x0, x1, z0, z1, y, front=True):
    """A poster in the XZ plane at y, facing -Y (front) or +Y, showing cell k."""
    u0, v0, u1, v1 = cell_uv(sheet, k)
    if front:
        m.face(mat, [(x0, y, z0), (x1, y, z0), (x1, y, z1), (x0, y, z1)], [(u0, v0), (u1, v0), (u1, v1), (u0, v1)])
    else:           # seen from +Y its left is +x
        m.face(mat, [(x1, y, z0), (x0, y, z0), (x0, y, z1), (x1, y, z1)], [(u0, v0), (u1, v0), (u1, v1), (u0, v1)])


def board(m, w, h, d, zc, mat, sheet, kf, kb, rim=0.1):
    """A framed board w x h, d deep, centred at (0, 0, zc), posters on both faces."""
    m.box("bne_ad_frame", (0, 0, zc), (w / 2 + rim, d / 2, h / 2 + rim))
    panel(m, mat, sheet, kf, -w / 2, w / 2, zc - h / 2, zc + h / 2, -d / 2 - 0.01)
    panel(m, mat, sheet, kb, -w / 2, w / 2, zc - h / 2, zc + h / 2, d / 2 + 0.01, front=False)


def large(segs, v):
    m = rr.Mesh(segs)
    m.cylinder("bne_ad_steel", 0, 0, 0, 9.6, 0.35)
    m.box("bne_ad_steel", (0, 0, 9.45), (1.2, 0.2, 0.15))
    board(m, 12.0, 4.5, 0.5, 11.75, "bne_ad_poster_h", H_SHEET, 2 * v, 2 * v + 1, rim=0.12)
    return m


def medium(segs, v):
    m = rr.Mesh(segs)
    for x in (-1.8, 1.8):
        m.box("bne_ad_steel", (x, 0, 1.55), (0.1, 0.1, 1.55))
    board(m, 6.0, 2.8, 0.3, 4.5, "bne_ad_poster_h", H_SHEET, 2 * v, 2 * v + 1)
    return m


def city(segs, v):
    m = rr.Mesh(segs)
    for x in (-0.45, 0.45):
        m.box("bne_ad_frame", (x, 0, 0.25), (0.06, 0.1, 0.25))
    board(m, 1.18, 1.75, 0.22, 1.5, "bne_ad_poster_v", V_SHEET, 2 * v, 2 * v + 1, rim=0.06)
    m.box("bne_ad_frame", (0, 0, 2.5), (0.68, 0.13, 0.1))
    return m


def triple(segs, v):
    """A three-sided column: an upright prism (side s), a poster on each side, a plinth and a cap."""
    m = rr.Mesh(segs)
    s, z0, z1 = 1.35, 0.45, 3.3
    r = s / math.sqrt(3.0)
    pts = [(r * math.cos(math.radians(a)), r * math.sin(math.radians(a))) for a in (-30, 90, 210)]   # one side faces -Y
    for i in range(3):
        (ax, ay), (bx, by) = pts[i - 1], pts[i]
        k = (3 * v + i) % 8
        u0, v0, u1, v1 = cell_uv(V_SHEET, k)
        m.face("bne_ad_poster_v", [(ax, ay, z0), (bx, by, z0), (bx, by, z1), (ax, ay, z1)],
               [(u0, v0), (u1, v0), (u1, v1), (u0, v1)])
    for zz0, zz1, rr_, mat in ((0.0, z0, r * 1.12, "bne_ad_concrete"), (z1, 3.6, r * 1.1, "bne_ad_frame")):
        ring = [(rr_ * math.cos(math.radians(a)), rr_ * math.sin(math.radians(a))) for a in (-30, 90, 210)]
        for i in range(3):
            (ax, ay), (bx, by) = ring[i - 1], ring[i]
            m.face(mat, [(ax, ay, zz0), (bx, by, zz0), (bx, by, zz1), (ax, ay, zz1)])
        m.face(mat, [(x, y, zz1) for x, y in ring])
        m.face(mat, [(x, y, zz0) for x, y in reversed(ring)])
    return m


def pylon(segs, v, w, h, d):
    m = rr.Mesh(segs)
    m.box("bne_ad_frame", (0, 0, h / 2), (w / 2, d / 2, h / 2))
    m.box("bne_ad_white", (0, 0, h - 0.06), (w / 2 + 0.03, d / 2 + 0.03, 0.06))
    pw, ph = w - 0.16, h - 0.5
    panel(m, "bne_ad_poster_v", V_SHEET, 2 * v, -pw / 2, pw / 2, 0.3, 0.3 + ph, -d / 2 - 0.01)
    panel(m, "bne_ad_poster_v", V_SHEET, 2 * v + 1, -pw / 2, pw / 2, 0.3, 0.3 + ph, d / 2 + 0.01, front=False)
    return m


def info(segs, v):
    m = rr.Mesh(segs)
    for x in (-0.8, 0.8):
        m.box("bne_ad_frame", (x, 0, 2.0), (0.05, 0.05, 2.0))
    board(m, 1.6, 0.8, 0.12, 3.3, "bne_ad_info", INFO_SHEET, v % 2, (v + 1) % 2, rim=0.04)
    return m


def build(name, segs, v):
    return {"bne_lt_ad_large": large, "bne_lt_ad_medium": medium, "bne_lt_ad_city": city,
            "bne_lt_ad_triple": triple, "bne_lt_info": info,
            "bne_lt_pylon_l": lambda s, k: pylon(s, k, 2.1, 6.0, 0.5),
            "bne_lt_pylon_s": lambda s, k: pylon(s, k, 1.0, 2.0, 0.25)}[name](segs, v)


def collision(name):
    m = rr.Mesh(4)
    if name == "bne_lt_ad_large":
        m.box("bne_ad_steel", (0, 0, 4.8), (0.35, 0.35, 4.8))
    elif name == "bne_lt_ad_medium":
        for x in (-1.8, 1.8):
            m.box("bne_ad_steel", (x, 0, 1.55), (0.1, 0.1, 1.55))
    elif name == "bne_lt_ad_city":
        m.box("bne_ad_frame", (0, 0, 1.3), (0.65, 0.12, 1.3))
    elif name == "bne_lt_ad_triple":
        m.box("bne_ad_frame", (0, 0, 1.8), (0.6, 0.55, 1.8))
    elif name == "bne_lt_pylon_l":
        m.box("bne_ad_frame", (0, 0, 3.0), (1.05, 0.25, 3.0))
    elif name == "bne_lt_pylon_s":
        m.box("bne_ad_frame", (0, 0, 1.0), (0.5, 0.125, 1.0))
    else:
        for x in (-0.8, 0.8):
            m.box("bne_ad_frame", (x, 0, 2.0), (0.05, 0.05, 2.0))
    return m


# ---- the posters (made up: colours, shapes and generic words, no brands) ----
WORDS = [("VASAROS", "IŠPARDAVIMAS", "-30%"), ("NAUJAS", "SKONIS", ""), ("KONCERTAS", "ARENOJE", "12.20"),
         ("PARODA", "MENO GALERIJA", ""), ("KAVA", "KELYJE", "nuo 1,99 €"), ("BŪSTAS", "MIESTO CENTRE", "nuo 89 000 €"),
         ("SAUGIAI", "PRIE VAIRO", ""), ("ŽIEMOS", "NUOLAIDOS", "-50%"), ("FESTIVALIS", "SENAMIESTYJE", "08.15"),
         ("MOBILUSIS", "INTERNETAS", "5G"), ("SKANU", "KASDIEN", ""), ("TEATRAS", "PREMJERA", "10.03"),
         ("SPORTAS", "VISIEMS", ""), ("AUTOMOBILIAI", "LIZINGAS", "0 %"), ("KNYGŲ", "MUGĖ", "02.22"),
         ("ATOSTOGOS", "PRIE JŪROS", "")]
PALETTES = [((233, 76, 61), (255, 214, 102)), ((32, 78, 145), (120, 200, 230)), ((24, 24, 28), (250, 200, 40)),
            ((0, 122, 94), (210, 240, 200)), ((120, 40, 140), (255, 150, 190)), ((240, 240, 236), (220, 30, 40)),
            ((250, 140, 20), (40, 40, 60)), ((20, 120, 200), (255, 255, 255))]


def _fit(d, text, maxw, size):
    while size > 12:
        f = rr._font(size)
        l, t, r, b = d.textbbox((0, 0), text, font=f)
        if r - l <= maxw:
            return f, (l, t, r, b)
        size = int(size * 0.9)
    f = rr._font(size)
    return f, d.textbbox((0, 0), text, font=f)


def poster(w, h, k):
    rnd = random.Random(1000 + k)
    bg, fg = PALETTES[k % len(PALETTES)]
    im = Image.new("RGB", (w, h), bg)
    d = ImageDraw.Draw(im)
    for _ in range(rnd.randint(2, 5)):            # big soft shapes
        r = rnd.uniform(0.25, 0.7) * min(w, h)
        cx, cy = rnd.uniform(0, w), rnd.uniform(0, h)
        col = tuple(int(a * 0.6 + b * 0.4) for a, b in zip(fg, bg))
        (d.ellipse if rnd.random() < 0.6 else d.rectangle)((cx - r, cy - r, cx + r, cy + r), fill=col)
    im = im.filter(ImageFilter.GaussianBlur(min(w, h) * 0.01))
    d = ImageDraw.Draw(im)
    a, b, c = WORDS[k % len(WORDS)]
    ink = (255, 255, 255) if sum(bg) < 360 else (20, 20, 24)
    land = w > h
    x0 = int(w * 0.07)
    f, (l, t, r, bb) = _fit(d, a, w * (0.52 if land else 0.86), int(h * (0.22 if land else 0.12)))
    y = int(h * (0.18 if land else 0.12))
    d.text((x0 - l, y - t), a, font=f, fill=ink)
    y += bb - t + int(h * 0.03)
    f2, (l, t, r, bb) = _fit(d, b, w * (0.52 if land else 0.86), int(h * (0.12 if land else 0.07)))
    d.text((x0 - l, y - t), b, font=f2, fill=fg if sum(fg) > 200 else ink)
    if c:
        f3, (l, t, r, bb) = _fit(d, c, w * (0.26 if land else 0.6), int(h * (0.24 if land else 0.11)))
        cx, cy = (w * 0.82, h * 0.58) if land else (w * 0.5, h * 0.7)
        rad = max(r - l, bb - t) * 0.75
        d.ellipse((cx - rad, cy - rad, cx + rad, cy + rad), fill=fg)
        d.text((cx - (r - l) / 2 - l, cy - (bb - t) / 2 - t), c, font=f3, fill=bg if sum(bg) != sum(fg) else ink)
    d.rectangle((0, h - int(h * 0.06), w, h), fill=fg)       # a strip along the bottom
    return im


def sheet(spec, k0, path):
    (w, h), (cw, ch), cols, rows = spec
    im = Image.new("RGB", (w, h), (0, 0, 0))
    for k in range(cols * rows):
        im.paste(poster(cw, ch, k0 + k), ((k % cols) * cw, (k // cols) * ch))
    im.save(path)


def info_sheet(path):
    """The city's info boards (dark grey, a white header, a street-map sketch and arrows), two faces."""
    (w, h), (cw, ch), _c, rows = INFO_SHEET
    im = Image.new("RGB", (w, h), (52, 56, 60))
    for k in range(rows):
        rnd = random.Random(77 + k)
        y0 = k * ch
        d = ImageDraw.Draw(im)
        d.rectangle((0, y0, cw, y0 + int(ch * 0.2)), fill=(236, 236, 232))
        f, (l, t, r, b) = _fit(d, "VILNIUS", cw * 0.5, int(ch * 0.15))
        d.text((int(cw * 0.05) - l, y0 + int(ch * 0.1) - (b - t) // 2 - t), "VILNIUS", font=f, fill=(150, 20, 40))
        mx0, my0, mx1, my1 = int(cw * 0.05), y0 + int(ch * 0.27), int(cw * 0.6), y0 + int(ch * 0.93)
        d.rectangle((mx0, my0, mx1, my1), fill=(230, 226, 214))
        for _ in range(14):           # streets
            if rnd.random() < 0.5:
                yy = rnd.randint(my0, my1)
                d.line((mx0, yy, mx1, yy + rnd.randint(-40, 40)), fill=(255, 255, 255), width=rnd.choice((4, 7, 10)))
            else:
                xx = rnd.randint(mx0, mx1)
                d.line((xx, my0, xx + rnd.randint(-40, 40), my1), fill=(255, 255, 255), width=rnd.choice((4, 7, 10)))
        d.ellipse((mx0 + 60, my0 + 40, mx0 + 160, my0 + 120), fill=(170, 210, 160))         # a park
        d.line((mx0 + 20, my1 - 30, mx1 - 10, my0 + 60), fill=(120, 170, 220), width=16)      # the river
        cx, cy = (mx0 + mx1) // 2, (my0 + my1) // 2
        d.ellipse((cx - 12, cy - 12, cx + 12, cy + 12), fill=(220, 30, 40))                    # you are here
        f2 = rr._font(int(ch * 0.075))
        for i, label in enumerate(("Senamiestis", "Katedra", "Gedimino pr.", "Stotis", "Užupis")[k:k + 4]):
            yy = y0 + int(ch * (0.3 + 0.16 * i))
            d.polygon([(int(cw * 0.65), yy + 18), (int(cw * 0.7), yy), (int(cw * 0.7), yy + 36)], fill=(236, 236, 232))
            d.text((int(cw * 0.72), yy), label, font=f2, fill=(236, 236, 232))
    im.save(path)


def materials():
    pid = lambda n: str(uuid.uuid5(uuid.NAMESPACE_URL, "beamng-earth/" + n))
    out = {}
    for k, (col, met, rough) in COLOURS.items():
        out[k] = {"name": k, "mapTo": k, "class": "Material", "version": 1.5, "persistentId": pid(k),
                  "Stages": [{"baseColorFactor": [*col, 1.0], "metallicFactor": met, "roughnessFactor": rough},
                             {}, {}, {}]}
    for k, png in TEXTURED.items():
        out[k] = {"name": k, "mapTo": k, "class": "Material", "version": 1.5, "persistentId": pid(k),
                  "Stages": [{"baseColorMap": f"{TEX_DIR}/{png}", "metallicFactor": 0, "roughnessFactor": 0.35},
                             {}, {}, {}]}
    with open(os.path.join(OUT, "vilnius_ads.materials.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)


def main():
    os.makedirs(OUT, exist_ok=True)
    sheet(H_SHEET, 0, os.path.join(OUT, TEXTURED["bne_ad_poster_h"]))
    sheet(V_SHEET, 8, os.path.join(OUT, TEXTURED["bne_ad_poster_v"]))
    info_sheet(os.path.join(OUT, TEXTURED["bne_ad_info"]))
    materials()
    for name in MODELS:
        for v in range(VARIANTS):
            spell = f"{name}_{'abcd'[v]}"
            path = os.path.join(OUT, spell + ".dae")
            rr.write_dae(path, spell, [(64, build(name, 12, v)), (8, build(name, 6, v))], collision(name))
            print(path, os.path.getsize(path), "bytes",
                  sum(len(t) for t in build(name, 12, v).tri.values()), "triangles")


if __name__ == "__main__":
    main()
