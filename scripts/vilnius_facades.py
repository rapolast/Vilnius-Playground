"""Full-height modelled facades and roofs for the photo buildings (2026-12-22, test: four Old Town chunks).

The chunks' photo atlases hold ~0.25 m a texel: walls and roofs are smeared from a car. This lays modelled ones over the
photo building's own walls and roofs: ground floor (vilnius_ground_floor.py), the floors above it with set-back windows,
sills, frames and a cornice, and clay / sheet-metal / flat roofs with eaves. Shops, bars and offices
on the ground floor have modelled rooms (vilnius_shop_rooms.py). Everything shares nine materials.

  measured:  walls, eaves, roof slopes (the LoD2 model); the number of floors (eaves height); window axes and roof
             colours (the photo model); wall colours (OSM building:colour, the photo model's sunlit walls and, when
             vilnius_street_colours.json is there, street photos); arches stay open; cafes (OSM).
  street photos: fronts listed in vilnius_facade_recipes.json have their real window axes, floors, openings, balconies
             and colours.
  also off the street photos (read_vilnius_fronts.py): a ground floor in another paint, the colour of the window surrounds.
  invented:  door steps, columns at entrances, chimneys, roof windows, rain pipes, painted corners; the paint of houses the photo model shows only in the shade and OSM has no colour for (PAINTS); on the other
             fronts which opening is a window or a door, the frames, shutters and balconies.

Churches, palaces, museums, the university and the town hall keep their photo, and so do flat-roofed blocks and offices of
the 20th century (modern(): plaster, small panes and a cornice would be wrong on them). Of the chunks only
the walls behind shop windows are opened (the uncut chunks are kept in data\\lithuania\\lod2_uncut): the
shapes are their own, in vilnius_lod2\\ground_floor, listed in landmarks_manifest.json, without collision.
Run again after a chunk is baked again, or after new pictures in data\\lithuania\\facade_textures.

    python scripts/vilnius_facades.py                    # build and install the four test chunks
    python scripts/vilnius_facades.py --chunks 0_-3,1_-3 # these instead (the installed set is replaced)
    python scripts/vilnius_facades.py --tier1            # Senamiestis, Uzupis and Naujamiestis
    python scripts/vilnius_facades.py --textures         # only paint / convert the shared textures again
    python scripts/vilnius_facades.py --out DIR          # build only, into DIR
    python scripts/vilnius_facades.py --check            # are the installed files whole?
    python scripts/vilnius_facades.py --uninstall
"""
import argparse
import json
import math
import os
import sys
import zlib

import numpy as np

import vilnius_ground_floor as gf
from vilnius_ground_floor import (D_COURSE, D_FRAME, D_OPEN, D_WALL, M_BRICK, M_CLAY, M_FLAT, M_GLASS, M_METAL, M_OPEN, M_PLASTER, M_ROOM,
                                  M_STONE, MATS, REF, SCALE, STEP, SUBDIR, VFS, Mesh, Wall, vpt)
import vilnius_facade_textures as tex
import vilnius_ground_floor_sheet as sheet
import vilnius_shop_rooms as shop_rooms
import vilnius_shop_sheet as shop_sheet

LOD_PX = 700                   # full detail while a shape is taller than this on screen (nearer than ~180 m), else plain faces
VERTS = 50000                  # a shape bigger than this is halved (loads in smaller steps; 16-bit indices)
CELL_M = 125                   # m a side of a shape
FLOOR_H = 3.25                 # m an upper floor
D_CORNICE = 0.45
AO, AO_M = 0.36, 0.45           # how much darker the wall is right under the eaves, and from how far below (m)
ROOF_LIFT = 0.17               # m the new roof lies over the photo's
EAVE, VERGE = 0.51, 0.29       # m of overhang
FASCIA = 0.16
TIER1 = ("old_town", "uzupis_rasos", "naujamiestis")          # zones of chunks_manifest.json
TIER1_MORE = ("L-1_-4",)       # the station's quarter, filed under the ring road
PAINTS = ((.87, .80, .63), (.90, .83, .70), (.85, .72, .50), (.88, .84, .76), (.82, .66, .58), (.72, .74, .63), (.76, .75, .72),
          (.89, .78, .58))      # the city's usual facade paints: creams, ochres, old pink, grey-green, grey
PLAIN_KINDS = {"garage", "garages", "shed", "roof", "industrial", "warehouse", "service", "greenhouse", "construction",
               "carport", "hangar", "parking", "supermarket", "kiosk", "transformer_tower", "train_station", "ruins"}
LUM = np.array((0.299, 0.587, 0.114))
ABOVE_MIN = 2.6                 # m of wall over a lower roof (or a lower wall) in front that still gets its floors
ABOVE_BAND = 0.45               # m of plain wall there under the first floor
MAX_LIFT = 0.6                  # m a front stands off the model's wall at most (the wall's own unevenness)


# --- colours ---------------------------------------------------------------------------------------------------------
NAMED = {"white": "#f2f2ee", "beige": "#e8dcc0", "yellow": "#e8cf8a", "red": "#a8483a", "brown": "#8a6248",
         "grey": "#a9a9a9", "gray": "#a9a9a9", "pink": "#e6bfb0", "green": "#a9bd9a", "blue": "#9fb4c4",
         "cream": "#f0e6cc", "orange": "#dfa878", "wheat": "#f5deb3"}
GENERIC = {"#f5deb3": .25, "#f8e6bd": .4, "#ffe9cd": .4, "#9f390c": .2, "#a9a9a9": .5, "#696969": .5, "#808080": .5,
           "#ffffff": .3, "#f2f2ee": .3}        # (an editor's stock colours, set on many houses: a hint only)


def hexcol(v):
    v = NAMED.get((v or "").strip().lower(), (v or "").strip().lower())
    if len(v) == 4 and v[0] == "#":
        v = "#" + "".join(c * 2 for c in v[1:])
    try:
        return np.array([int(v[i:i + 2], 16) for i in (1, 3, 5)]) / 255.0, GENERIC.get(v, .75)
    except ValueError:
        return None, 0.0


class Buildings:
    """The OSM outlines: which building a wall or a roof belongs to, and its tagged colours."""

    def __init__(self):
        city = os.path.join(os.path.dirname(vpt.data_dir()), "city")
        self.B = []
        p = os.path.join(city, "vilnius_osm_facades.json")
        if os.path.isfile(p):
            with open(p, encoding="utf-8") as f:
                self.B = json.load(f)["buildings"]
        for b in self.B:
            b["xy"] = np.array([vpt.to_local(*ll) for ll in b["ring"]])
        self.lo = np.array([b["xy"].min(0) for b in self.B]).reshape(-1, 2)
        self.hi = np.array([b["xy"].max(0) for b in self.B]).reshape(-1, 2)
        p = os.path.join(city, "vilnius_street_colours.json")
        self.street = gf._json(p).get("buildings", {}) if os.path.isfile(p) else {}

    def at(self, p):
        """The number of the building at a point, -1 when none."""
        for i in np.flatnonzero(((self.lo <= p) & (self.hi >= p)).all(1)) if len(self.B) else ():
            if gf.inside(p, self.B[i]["xy"]):
                return int(i)
        return -1


def recipes():
    """Read by hand first, then by read_vilnius_fronts.py off the city photos."""
    city, out = os.path.join(os.path.dirname(vpt.data_dir()), "city"), []
    for n in ("vilnius_facade_recipes.json", "vilnius_facade_recipes_photos.json"):
        p = os.path.join(city, n)
        out += gf._json(p)["fronts"] if os.path.isfile(p) else []
    return out


def recipe_for(r, recs):
    """The recipe read off this very front, its places scaled to it (None when there is none)."""
    mid, L = r["org"] + r["tan"] * (r["s0"] + r["s1"]) / 2, r["s1"] - r["s0"]
    for q in recs:
        if np.dot(q["n"], r["n"]) > .99 and np.hypot(*(np.array(q["mid"]) - mid)) < 1.0 and abs(q["length"] - L) < 1.0:
            k = L / q["length"]
            q = dict(q, axes=[v * k for v in q["axes"]], pilasters=[(x * k, w) for x, w in q.get("pilasters", [])])
            q["width"] = min(q.get("width", 1.1) + .2, 1.5)               # (measured on the glass, without its frame)
            q["rows"] = [(z0 - .1, z1 + .1) for z0, z1 in q.get("rows", [])]
            q["stairs"] = [(r["s0"] + x * k, n) for x, n in q.get("stairs", [])]
            q["ground"] = [(g[0], r["s0"] + g[1] * k, g[2] if len(g) > 2 else None, g[3] if len(g) > 3 else None) for g in q["ground"]] if "ground" in q else None
            return q
    return None


def refit(style, q):
    """A building's finish with what its photo shows."""
    st = dict(style)
    paint = lambda h, m=M_PLASTER, f=1.0: np.clip(hexcol(h)[0] / REF[m] * f, 0, 1)                    # noqa: E731
    st["mat"] = M_BRICK if q.get("brick") else M_PLASTER
    st["wall"] = st["ground"] = paint(q["wall"], st["mat"])
    st["shutters"], st["balcony"] = None, False
    st["corner"] = st["apron"] = st["pil"] = False
    st["portal"] = bool(q.get("portal"))
    st["ground"] = st["wall"]
    k = q.get("frame", 4 if q.get("brick") else 0)            # (old brick houses have dark timber, never white)
    st["k"] = k
    st["win"] = st["win0"] = "win_" + "abcde"[k]
    st["arch"], st["arch0"], st["arch_rows"] = q.get("arch"), q.get("ground_arch"), q.get("arch_rows")
    st["band"] = not (q.get("brick") or q.get("modern") or q.get("pilasters")) and q.get("surround", "none") != "none"
    su = q.get("surround", "none")
    st["framed"], st["hood"] = su != "none", su if su in ("ledge", "pediment") else None
    l = float(hexcol(q["wall"])[0] @ LUM)
    st["trim"] = paint(q["trim"]) if "trim" in q else np.array((.98, .965, .92)) if su != "none" else np.clip(
        st["wall"] * (1.08 if l < .7 else .97), 0, 1) if not q.get("brick") else np.array((.72, .66, .58))
    if q.get("modern"):                            # the 1980s infill: bare concrete, dark balconies
        st.update(trim=st["wall"] * .9, framed=False, band=False, arch=None, arch0=None, hood=None, win="win_b", win0="win_b", k=1)
    st["ground_mat"] = M_BRICK if q.get("brick") or q.get("ground_brick") else M_PLASTER
    if q.get("ground_brick"):
        st["ground"] = paint("#a35d46", M_BRICK)
    elif "ground_colour" in q:
        st["ground"] = paint(q["ground_colour"])
    st["pilaster"] = paint(q["pilaster_colour"]) if "pilaster_colour" in q else st["trim"]
    return st


def daylight(c, sunlit):
    """A photo colour as in even daylight: shade is bluish and dark."""
    c = np.array(c, float)
    if not sunlit:
        c *= (1.05, 1.0, .90)
    if c[2] > c[0]:                               # (sky in the shade, hardly ever paint)
        c[2] = c[0] + .3 * (c[2] - c[0])
    return c


def wall_colour(seen, tag, street):
    """One building's plaster from [(length, photo colour, sun 0..1)], its OSM tag and street photos: (rgb, sources)."""
    parts, src = [], []
    if seen:
        L = np.array([s[0] for s in seen])
        C = np.array([s[1] for s in seen])
        l = C @ LUM
        cut = np.sort(l)[::-1][min(len(l) - 1, max(0, int(np.searchsorted(np.cumsum(L[np.argsort(-l)]), L.sum() * .4))))]
        m = l >= cut                              # the brightest two fifths of its walls: those in the sun
        c = np.average(C[m], axis=0, weights=L[m])
        lum = float(c @ LUM)
        parts.append((daylight(c, lum > .5), .6 if lum > .5 else .35))
        src.append("sun" if lum > .5 else "shade")
    c, w = hexcol(tag)
    if c is not None:
        parts.append((c, w))
        src.append("osm" if w > .5 else "osm-generic")
    if street:
        parts.append((np.array(street["rgb"]) / 255.0, 1.6 * street.get("weight", 1.0)))
        src.append("street")
    if not parts:
        return np.array((.80, .74, .62)), ["none"]
    # hue and lightness apart: a dark photo must not grey the tagged paint
    W = np.array([w for _, w in parts])
    ch = np.average([p / max(p @ LUM, .05) for p, _ in parts], axis=0, weights=W)
    l = float(np.average([p @ LUM for p, _ in parts], weights=W))
    l = float(np.clip(.66 + .55 * (l - .62), .42, .80))
    g = ch / (ch @ LUM) if ch @ LUM > .2 else np.ones(3)       # (a black photo tells nothing)
    g = 1 + (g - 1) * .95
    return np.clip(g * l, 0, .93), src


# --- geometry helpers ------------------------------------------------------------------------------------------------
def clip(q, axis, v, keep_above):
    """A convex polygon cut by one coordinate."""
    out, n = [], len(q)
    sg = 1 if keep_above else -1
    for i in range(n):
        a, b = q[i], q[(i + 1) % n]
        da, db = sg * (a[axis] - v), sg * (b[axis] - v)
        if da >= 0:
            out.append(a)
        if (da > 0) != (db > 0) and abs(da - db) > 1e-12 and da * db < 0:
            out.append(a + (b - a) * (da / (da - db)))
    return np.array(out)


def clip_box(q, s0, s1, z0, z1):
    for ax, v, up in ((0, s0, True), (0, s1, False), (1, z0, True), (1, z1, False)):
        if v is not None and len(q) >= 3:
            q = clip(q, ax, v, up)
    if len(q) < 3:
        return None
    a = np.roll(q, -1, 0)
    return q if .5 * np.sum(q[:, 0] * a[:, 1] - a[:, 0] * q[:, 1]) > 2e-3 else None


class Group:
    """One flat wall of the model: its triangles in (s, z), and what a 0.2 m lattice over it says."""

    def __init__(self, P, vid, T, UV, TM, atlas, tris, nrm, ground, solid):
        t = P[T[tris]]
        self.n, self.tan = nrm, np.array([-nrm[1], nrm[0]])
        self.org = t.reshape(-1, 3)[0, :2].copy()
        s = (t[:, :, :2] - self.org) @ self.tan
        self.q = np.dstack([s, t[:, :, 2]])
        self.s0, self.s1 = float(s.min()), float(s.max())
        self.z0, self.z1 = float(t[:, :, 2].min()), float(t[:, :, 2].max())
        self.dev = max(0.0, float(((t.reshape(-1, 3)[:, :2] - self.org) @ nrm).max()))
        ns, nz = max(1, int(round((self.s1 - self.s0) / STEP))), int((self.z1 - self.z0) / STEP) + 2
        self.dx = (self.s1 - self.s0) / ns
        self.sc = self.s0 + (np.arange(ns) + .5) * self.dx
        self.cov = np.zeros((nz, ns), bool)
        self.rgb = np.full((nz, ns, 3), np.nan)
        self.zz = self.z0 + (np.arange(nz)) * STEP
        ah, aw = atlas.shape[:2]
        for k, ti in enumerate(tris):
            got = gf.fill_tri(self.cov.shape, *np.c_[(s[k] - self.sc[0]) / self.dx, (t[k, :, 2] - self.z0) / STEP])
            if got is None:
                continue
            r, c, *w = got
            self.cov[r, c] = True
            if TM[ti] == 0:
                uv = sum(w[j][:, None] * UV[T[ti, j]] for j in range(3))
                self.rgb[r, c] = atlas[np.clip(((1 - uv[:, 1]) * ah).astype(int), 0, ah - 1),
                                       np.clip((uv[:, 0] * aw).astype(int), 0, aw - 1)] / 255.0
        # exact tops from the triangles' edges
        self.top = np.full(ns, -1e9)
        for a, b in ((0, 1), (1, 2), (2, 0)):
            for (sa, za), (sb, zb) in zip(self.q[:, a], self.q[:, b]):
                if sa > sb:
                    sa, za, sb, zb = sb, zb, sa, za
                i0, i1 = np.searchsorted(self.sc, (sa, sb))
                if i1 > i0:
                    self.top[i0:i1] = np.maximum(self.top[i0:i1], za + (zb - za) * (self.sc[i0:i1] - sa) / (sb - sa))
        pts = self.org + self.sc[:, None] * self.tan
        self.zg = ground(*(pts + nrm * .6).T)
        self.front = np.maximum(solid(*(pts + nrm * .9).T), solid(*(pts + nrm * .6).T))
        # edges on the wall's outline (holes included)
        e = {}
        for k, ti in enumerate(tris):
            v = vid[T[ti]]
            for a, b in ((0, 1), (1, 2), (2, 0)):
                e.setdefault((min(v[a], v[b]), max(v[a], v[b])), []).append((self.q[k, a], self.q[k, b]))
        self.rim = [v[0] for v in e.values() if len(v) == 1]
        self.turn = [None, None]

    def pt(self, s, z, d):
        """A point d out of the wall; at the wall's ends the layers run on to the corner."""
        if self.turn[0] is not None and s < self.s0 + 1e-3:
            s -= self.turn[0] * d
        elif self.turn[1] is not None and s > self.s1 - 1e-3:
            s += self.turn[1] * d
        q = self.org + self.tan * s + self.n * d
        return (q[0], q[1], z)


def turns(groups):
    """Outer corners of the walls: how far the layers go on past each end so that they meet."""
    ends = {}
    for i, g in enumerate(groups):
        for k in (0, 1):
            p = g.org + g.tan * (g.s1 if k else g.s0)
            ends.setdefault(tuple(np.floor(p / .5).astype(int)), []).append((i, k, p))
    for cell in list(ends):
        near = [e for dx in (-1, 0, 1) for dy in (-1, 0, 1) for e in ends.get((cell[0] + dx, cell[1] + dy), ())]
        for i, k, p in ends[cell]:
            a, best, flush = groups[i], None, False
            for j, q, p2 in near:
                b = groups[j]
                if j == i or q == k or np.hypot(*(p - p2)) > .12 or min(a.z1, b.z1) - max(a.z0, b.z0) < .3:
                    continue
                left, right = (b, a) if k == 0 else (a, b)
                ang = math.atan2(left.tan[0] * right.tan[1] - left.tan[1] * right.tan[0], float(left.tan @ right.tan))
                if abs(ang) <= .02:
                    flush = True
                elif .02 < ang < 2.4 and (best is None or b.z1 > best[1]):
                    best = (ang, b.z1)
            if best and not flush:
                a.turn[k] = math.tan(best[0] / 2)


def overlaps(groups):
    """For a stretch of wall: how far others stand in front of it (gf.in_front over all walls at once)."""
    num = {id(g): k for k, g in enumerate(groups)}
    N, O = np.array([g.n for g in groups]), np.array([g.org + g.n * g.dev for g in groups])
    E = np.array([(g.s0, g.s1, g.z0, g.z1) for g in groups])
    Tn = np.c_[-N[:, 1], N[:, 0]]

    def far(g, s0, s1, zg):
        m = (N @ g.n > .95) & (E[:, 2] < zg + 3.5) & (E[:, 3] > zg + 1.0)
        if id(g) in num:                           # (not the wall itself: an uneven one hid its own front, 2026-12-23)
            m[num[id(g)]] = False
        c = ((O - g.org) @ g.tan)
        m &= (np.abs(c + (E[:, 0] + E[:, 1]) / 2 * (Tn @ g.tan)) < (E[:, 1] - E[:, 0]) / 2 + (s1 - s0) + abs(s0 + s1))
        i = np.flatnonzero(m)
        if not len(i):
            return 0.0
        a, b = c[i] + E[i, 0] * (Tn[i] @ g.tan), c[i] + E[i, 1] * (Tn[i] @ g.tan)
        lo, hi = np.maximum(np.minimum(a, b), s0), np.minimum(np.maximum(a, b), s1)
        d = np.maximum(*[((O[i] - (g.org + g.tan * v[:, None])) * N[i]).sum(1) for v in (lo, hi)])
        d = d[(hi - lo > .3) & (d < .8)]
        return max(0.0, float(d.max())) if len(d) else 0.0
    return far


def modern(bl, i, flat, area, height, old):
    """A flat-roofed block, office, hall or shed of the 20th century: it keeps its photo."""
    b = bl.B[i]
    kind = b["tags"].get("building", "yes")
    if b["osm"] in bl.street or height is None:
        return False
    if kind in PLAIN_KINDS or height > 26:
        return True
    return flat > .6 and (area > 700 if old else area > 60)


def touching(a, b, reach=.6, least=2.0):
    """Do two outlines share at least `least` metres of wall (within reach)?"""
    q = np.concatenate([p + (r_ - p) * np.linspace(0, 1, max(2, int(np.hypot(*(r_ - p)) / .5) + 1))[:-1, None]
                        for p, r_ in zip(a, np.roll(a, -1, 0))])
    e0, d = b, np.roll(b, -1, 0) - b
    t = np.clip(((q[:, None] - e0) * d).sum(2) / np.maximum((d ** 2).sum(1), 1e-9), 0, 1)
    near = np.hypot(*(q[:, None] - (e0 + t[..., None] * d)).transpose(2, 0, 1)).min(1) < reach
    return near.sum() * .5 >= least


# --- one wall --------------------------------------------------------------------------------------------------------
def split(g, ok, *vals):
    """Stretches of columns where ok, cut where one of vals jumps by more than half a metre."""
    out = []
    for a, b in gf._spans(ok):
        c = [a]
        for i in range(a + 1, b):
            if any(abs(v[i] - v[i - 1]) > .5 for v in vals):
                c.append(i)
        out += list(zip(c, c[1:] + [b]))
    return out


def ends(g, a, b):
    """The stretch's true ends: the wall's own where it reaches them."""
    return (g.s0 if a == 0 else g.s0 + a * g.dx), (g.s1 if b == len(g.sc) else g.s0 + b * g.dx)


def plan(g, owner):
    """Which stretches of a wall are facades (the rest is plain): [dict]."""
    whole = lambda lo, hi: ~((g.zz[:, None] > lo) & (g.zz[:, None] < hi) & ~g.cov).any(0)            # noqa: E731
    free = g.front < g.zg + 1.0
    up = whole(np.minimum(g.zg + 4.9, g.top - .5), g.top - .25) & (g.top - g.zg >= gf.MIN_TOP) & (g.z0 < g.zg + 1.5)
    # over a lower roof in front, or a wall that only begins higher up: the floors above it, no ground floor
    foot = np.where(free, np.maximum(g.zg, g.z0), np.maximum(g.front, g.z0))
    over = ~(free & up) & (~free | (g.z0 >= g.zg + 1.5)) & (g.top - foot >= ABOVE_MIN) & (g.front < 1e8)
    over &= whole(foot + .3, g.top - .25)
    low = whole(g.zg + .3, np.minimum(g.zg + gf.TOP_RANGE[0], g.top - .25))
    ids = np.array([owner(g.org + g.tan * s - g.n * .9) for s in g.sc[::3]])
    ids = np.repeat(ids, 3)[:len(g.sc)].astype(float)
    if len(ids) > 15:                              # (an outline a metre off is not another building)
        cut = [0] + [i for i in range(1, len(ids)) if ids[i] != ids[i - 1]] + [len(ids)]
        for a, b in zip(cut[:-1], cut[1:]):
            if b - a < 12 and a > 0:
                ids[a:b] = ids[a - 1]
    out = []
    for ok, foot_, above in ((free & up, g.zg, False), (over, foot, True)):
        for a, b in split(g, ok, g.top, ids * 10, *([foot] if above else [])):
            s0, s1 = ends(g, a, b)
            if s1 - s0 < gf.MIN_RUN:
                continue
            r = {"g": g, "a": a, "b": b, "s0": s0, "s1": s1, "org": g.org, "tan": g.tan, "n": g.n, "sc": g.sc[a:b],
                 "zg": foot_[a:b], "top": g.top[a:b], "z0": g.z0, "rgb": g.rgb[:, a:b], "end0": a == 0,
                 "end1": b == len(g.sc), "bid": int(np.median(ids[a:b])), "low": low[a:b] & (not above), "above": above}
            out.append(r)
    return out


def plain(m, g, s0, s1, z0, z1, col, rim=True):
    """The wall's own surface between these bounds, pushed out as bare plaster; holes get their depth."""
    ku, kv = SCALE[M_PLASTER]
    for t in g.q:
        if t[:, 0].max() < s0 or t[:, 0].min() > s1 or t[:, 1].max() < z0 or (z1 is not None and t[:, 1].min() > z1):
            continue
        q = clip_box(t, s0, s1, z0, z1)
        if q is not None:
            m.quad([g.pt(s, z, D_WALL) for s, z in q], q / (ku, kv), col, M_PLASTER, True)
    if not rim:
        return
    for a, b in g.rim:
        lo, hi = max(min(a[0], b[0]), s0), min(max(a[0], b[0]), s1)
        if hi < lo - 1e-6 or max(a[1], b[1]) < z0 or (z1 is not None and min(a[1], b[1]) > z1):
            continue
        if abs(b[0] - a[0]) > .02:
            f = lambda s: a[1] + (b[1] - a[1]) * (s - a[0]) / (b[0] - a[0])                      # noqa: E731
            sa, sb = (lo, hi) if b[0] > a[0] else (hi, lo)
            a, b = np.array((sa, f(sa))), np.array((sb, f(sb)))
            if b[0] < a[0]:                        # an upper edge: the roof covers it
                continue
        else:
            k = 0 if a[0] < g.s0 + .01 else 1 if a[0] > g.s1 - .01 else None
            if k is not None and g.turn[k] is not None:
                continue                           # (the next wall meets it there)
            top = z1 if z1 is not None else 1e9
            a, b = np.array((a[0], np.clip(a[1], z0, top))), np.array((b[0], np.clip(b[1], z0, top)))
        if np.hypot(*(b - a)) < .05:
            continue
        p = [g.pt(a[0], a[1], 0), g.pt(b[0], b[1], 0), g.pt(b[0], b[1], D_WALL), g.pt(a[0], a[1], D_WALL)]
        L = float(np.hypot(*(b - a)))
        m.quad(p, [(0, 0), (L / ku, 0), (L / ku, D_WALL / kv), (0, D_WALL / kv)], col * .75, M_PLASTER)


def upper(m, r, bases, style, rng, count):
    """The floors over the ground floor: bases [(from, to, z)] along the stretch. Returns nothing left out."""
    g, w, court = r["g"], Wall(m, r), r["court"]
    pl, trim = style["wall"], style["trim"]
    zE = float(r["top"].min()) - .02
    F = max(z for *_, z in bases if z < zE) if any(z < zE for *_, z in bases) else None
    level = r["top"].max() - r["top"].min() < .3
    t0, t1 = g.turn[0] if r["end0"] else None, g.turn[1] if r["end1"] else None
    lo = lambda d: r["s0"] - (t0 or 0) * d                                                       # noqa: E731
    hi = lambda d: r["s1"] + (t1 or 0) * d                                                       # noqa: E731
    if F is None:
        plain(m, g, r["s0"], r["s1"], min(z for *_, z in bases), None, pl)
        return
    corn = .42 if level and not court and zE - F > 2.2 else 0
    H = zE - F
    n = max(1, int(round(H / FLOOR_H))) if H > 2.1 else 0
    fh = H / max(n, 1)
    kw, kh = sheet.SIZE[style["win"] + "_0"]
    rec = r.get("rec") or {}
    kw = rec.get("width", kw)
    rows = []
    for k in range(n):
        z0 = F + k * fh + min(.95, .30 * fh)
        h = min(kh, fh - min(.95, .30 * fh) - .34, zE - corn - .16 - z0)
        h *= style["tall"][0] if k == 0 else style["tall"][1] if k == n - 1 else 1.0      # (n = 1: the main floor)
        h = min(h, zE - corn - .16 - z0, fh - .60)
        if h > .75:
            rows.append((z0, z0 + h))
    if rec.get("rows"):                            # (heights over the ground, off the street photo)
        zm, last = r["zm"], F
        rows = []
        for z0, z1 in rec["rows"]:
            z0, z1 = max(zm + z0, last + .3), min(zm + z1, zE - .12)
            if z1 - z0 > .7:
                rows.append((z0, z1))
                last = z1
        corn = min(corn, max(0, zE - (rows[-1][1] if rows else F) - .12))
        corn = corn if corn > .2 else 0
    cur = lo(D_WALL)
    for i, (a, b, zb) in enumerate(bases):
        end = hi(D_WALL) if i == len(bases) - 1 else b
        mine = list(rows)
        if rows and zb < F - 2.6:                  # (the street has fallen by a floor)
            z0, z1 = rows[0]
            while z0 - fh > zb + .5:
                z0, z1 = z0 - fh, z1 - fh
                mine.insert(0, (z0, z1))
        mine = [q for q in mine if q[0] > zb + (.2 if rec else .35)]
        edge = .85 if not rec else kw / 2 + .2
        ax = [x for x in r["ax"] if a - .01 <= x < b and r["s0"] + edge < x < r["s1"] - edge] if mine else []
        side = .25 if not rec else .1
        for x in ax:
            x0, x1 = x - kw / 2, x + kw / 2
            if x0 < cur + side or x1 > end - side:
                continue
            k = int(np.argmin(np.abs(np.array(r["ax"]) - x)))
            wall_strip(w, cur, x0, zb, zE, pl, court, zE - corn)
            z = zb
            for f, (z0, z1) in enumerate(mine):
                wall_strip(w, x0, x1, z, z0, pl, court, zE - corn)
                window(w, x0, x1, z0, z1, style, rng, court, f + len(rows) - len(mine), count,
                       [k, len(mine) - 1 - f] in rec.get("balconies", []) if rec else None)
                z = z1
            wall_strip(w, x0, x1, z, zE, pl, court, zE - corn)
            cur = x1
        wall_strip(w, cur, end, zb, zE, pl, court, zE - corn)
        cur = end
    if style.get("band") and not court:            # a thin band between the floors
        for (_, za), (zc, _) in zip(rows[:-1], rows[1:]):
            if zc - za < (1.05 if style.get("hood") == "pediment" else .75) or zc - za > 3:
                continue
            z, d = zc - .07 - max(.12, .22 * (zc - za)), D_WALL + .05
            s0, s1 = lo(d), hi(d)
            w.face(s0, s1, z - .11, z - .11, z, d, trim, M_PLASTER)
            w.flat(s0, s1, z, z, D_WALL, d, trim, M_PLASTER, True)
            w.flat(s0, s1, z - .11, z - .11, D_WALL, d, trim * .5, M_PLASTER, False)
            for t, s, right in ((t0, r["s0"], False), (t1, r["s1"], True)):
                if t is None:
                    w.side(s, z - .11, z, D_WALL, d, trim * .85, M_PLASTER, right)
            count["band"] = count.get("band", 0) + 1
    for t, s, right in ((t0, r["s0"], False), (t1, r["s1"], True)):
        if t is None:
            w.side(s, min(z for *_, z in bases), zE, 0, D_WALL, pl * .85, M_PLASTER, right)
    if not level:
        plain(m, g, r["s0"], r["s1"], zE, None, pl, False)
    details(w, r, style, rec, rows, bases, zE, corn, kw, count)
    if corn:
        z = zE + .02
        for a, b, d, din in ((z - corn, z - corn * .5, D_COURSE, D_WALL), (z - corn * .5, z, D_CORNICE, D_COURSE)):
            s0, s1 = lo(d), hi(d)
            w.face(s0, s1, a, a, b, d, trim, M_PLASTER)
            w.flat(s0, s1, a, a, din, d, trim * .55, M_PLASTER, False)
            for t, s, right in ((t0, r["s0"], False), (t1, r["s1"], True)):
                if t is None:
                    w.side(s, a, b, D_WALL, d, trim * .85, M_PLASTER, right)


def details(w, r, style, rec, rows, bases, zE, corn, kw, count):
    """Pilasters, painted corners, fields under the windows, an attic window in a gable, the rain pipe."""
    if r["court"]:
        return
    g, L, trim = r["g"], r["s1"] - r["s0"], style["trim"]
    z0, z1 = max(z for *_, z in bases) + .02, zE - corn
    ax = sorted(float(x) for x in r["ax"] if r["s0"] < x < r["s1"])
    pil = [(x, wd) for x, wd in rec.get("pilasters", [])]
    if style.get("pil") and len(ax) >= 4 and z1 - z0 > 4.2:                 # between the windows and at both ends
        gaps = [(p + q) / 2 for p, q in zip(ax[:-1], ax[1:]) if 1.0 < q - p - kw < 3.2]
        pil = [(x - r["s0"], .36) for x in gaps[::1 if len(gaps) < 5 else 2]]
        pil += [(.30, .40), (L - .30, .40)] if ax[0] - r["s0"] > kw / 2 + .7 and r["s1"] - ax[-1] > kw / 2 + .7 else []
    d = D_WALL + .06
    for x, wd in pil:
        a, b = r["s0"] + x - wd / 2, r["s0"] + x + wd / 2
        if a < r["s0"] + .06 or b > r["s1"] - .06 or z1 - z0 < 1.5:
            continue
        c = style["pilaster"]
        w.face(a, b, z0, z0, z1, d, c, M_PLASTER)
        for s, right in ((a, False), (b, True)):
            w.side(s, z0, z1, D_WALL, d, c * .85, M_PLASTER, right)
        w.box(a - .05, b + .05, z0, z0 + .24, D_WALL, d + .04, c, M_PLASTER, bottom=False)
        w.box(a - .06, b + .06, z1 - .30, z1 - .12, D_WALL, d + .05, c, M_PLASTER)
        count["pilaster"] = count.get("pilaster", 0) + 1
    if style.get("corner") and not pil:                                        # the house's corners in the trim's paint
        for k, s, sg in ((0, r["s0"], 1), (1, r["s1"], -1)):
            room = min([abs(x - s) for x in ax] + [9]) - kw / 2
            if not r[f"end{k}"] or room < .62 or z1 - z0 < 2:
                continue
            e = D_WALL + .035
            far = s - sg * (g.turn[k] or 0) * e
            a, b = sorted((far, s + sg * .42))
            w.face(a, b, z0, z0, z1, e, trim, M_PLASTER)
            w.side(s + sg * .42, z0, z1, D_WALL, e, trim * .85, M_PLASTER, sg > 0)
            if g.turn[k] is None:
                w.side(s, z0, z1, D_WALL, e, trim * .85, M_PLASTER, sg < 0)
            count["corner"] = count.get("corner", 0) + 1
    if style.get("apron") and not style.get("shutters"):
        for lo, _ in rows:
            for x in ax:
                a, b = x - kw / 2, x + kw / 2
                base = max([z for p, q, z in bases if p - .01 <= x <= q + .01] or [z0])
                if a < r["s0"] + .25 or b > r["s1"] - .25 or lo - .07 - .5 < base + .12:
                    continue
                w.face(a, b, lo - .55, lo - .55, lo - .09, D_WALL + .02, (style["wall"] + trim) / 2, M_PLASTER, far=False)
    hi = r["top"]
    if hi.max() - zE > 2.3 and not pil:                                        # a gable: its attic window
        x, c0, c1 = float(r["sc"][int(np.argmax(hi))]), zE + .55, zE + 1.45
        near = hi[(r["sc"] > x - .75) & (r["sc"] < x + .75)]
        if len(near) and near.min() > c1 + .30 and r["s0"] + .8 < x < r["s1"] - .8:
            w.face(x - .32, x + .32, c0, c0, c1, D_WALL + .015, (1, 1, 1), M_OPEN, sheet.uv(style["win"] + "_0"))
            f = D_WALL + .07
            for a, b, p, q in ((x - .42, x - .32, c0 - .1, c1 + .1), (x + .32, x + .42, c0 - .1, c1 + .1),
                               (x - .32, x + .32, c1, c1 + .1), (x - .32, x + .32, c0 - .1, c0)):
                w.box(a, b, p, q, D_WALL, f, trim, M_PLASTER)
            count["attic window"] = count.get("attic window", 0) + 1
    if L > 6.5:                                                                # a rain pipe at one end, clear of every opening
        busy = [(x - kw / 2 - .1, x + kw / 2 + .1) for x in ax] + [(a - .34, b + .34) for a, b in r.get("opens", [])]
        for s in (r["s1"] - .62, r["s0"] + .62, r["s1"] - .30, r["s0"] + .30):
            foot = r["low"][(r["sc"] > s - .35) & (r["sc"] < s + .35)]
            if any(a < s + .08 and b > s - .08 for a, b in busy) or not len(foot) or not foot.all():      # (nor over a passage)
                continue
            zg, c, e = float(np.interp(s, r["sc"], r["zg"])), style["pipe"], D_COURSE + .03
            w.face(s - .05, s + .05, zg, zg, z1, e + .09, c, M_METAL)
            w.side(s - .05, zg, z1, e, e + .09, c * .8, M_METAL, False)
            w.side(s + .05, zg, z1, e, e + .09, c * .8, M_METAL, True)
            count["pipe"] = count.get("pipe", 0) + 1
            break


def wall_strip(w, a, b, z0, z1, pl, court, eave):
    """Plaster of the upper floors, in the shade of the eaves or the cornice over it (from AO_M under it on)."""
    if b - a < .01 or z1 - z0 < .01:
        return
    if court:
        w.face(a, b, z0, z0, z1, D_WALL, pl, M_PLASTER)
        return
    f = lambda z: pl * (1 - AO * min(1, max(0, (z - eave + AO_M) / AO_M)))                             # noqa: E731
    zs = [z0] + [z for z in (eave - AO_M, eave) if z0 + .01 < z < z1 - .01] + [z1]
    for p, q in zip(zs[:-1], zs[1:]):
        w.face(a, b, p, p, q, D_WALL, [f(p), f(p), f(q), f(q)], M_PLASTER, far=len(zs) == 2)
    if len(zs) > 2:
        w.face(a, b, z0, z0, z1, D_WALL, pl * (.97 if z1 - z0 > 1 else .85), M_PLASTER, far=gf.FAR)


def window(w, x0, x1, z0, z1, style, rng, court, row, count, balcony=None):
    pl, trim, first = style["wall"], style["trim"], row == 0
    rise = (style.get("arch") or 0) * (x1 - x0) if style.get("arch_rows") is None or row in style["arch_rows"] else 0
    if balcony is None:
        balcony = first and not court and style["balcony"] and rng.random() < .4
    if balcony:
        z0 -= .55
    gf.hole(w, x0, x1, z0, z1, rise, f"{style['win']}_{gf.room(w.r, rng)}", pl)
    count["window"] = count.get("window", 0) + 1
    if court:
        return
    if balcony:
        rail(w, x0 - .35, x1 + .35, z0 - .02)
        w.flat(x0, x1, z0, z0, D_OPEN, D_WALL, trim * .8, M_PLASTER, True)
        count["balcony"] = count.get("balcony", 0) + 1
    else:
        a, b, h = x0 - .07, x1 + .07, .07
        w.face(a, b, z0 - h, z0 - h, z0, D_COURSE, trim, M_PLASTER, far=False)
        w.flat(a, b, z0, z0, D_OPEN, D_COURSE, trim, M_PLASTER, True)
        w.flat(a, b, z0 - h, z0 - h, D_WALL, D_COURSE, trim * .55, M_PLASTER, False)
    if style["shutters"]:
        sw = sheet.SIZE["shutter_a"][0]
        for a, b in ((x0 - sw - .02, x0 - .02), (x1 + .02, x1 + sw + .02)):
            w.face(a, b, z0, z0, z1, D_FRAME, (1, 1, 1), M_OPEN, sheet.uv(style["shutters"]), far=False)
            for s, right in ((a, False), (b, True)):
                w.side(s, z0, z1, D_WALL, D_FRAME, trim * .4, M_PLASTER, right)
    elif style["framed"]:
        gf.surround(w, x0, x1, z0, z1, rise, trim, sides=False)
        if style.get("hood"):
            hood(w, x0, x1, z1 + .11, trim, style["hood"] == "pediment" and first)


def hood(w, x0, x1, z, col, gable):
    """A ledge over the window, on some with a low gable."""
    a, b, d = x0 - .2, x1 + .2, D_COURSE + .04
    w.face(a, b, z, z, z + .10, d, col, M_PLASTER)
    w.flat(a, b, z, z, D_WALL, d, col * .5, M_PLASTER, False)
    w.side(a, z, z + .10, D_WALL, d, col * .85, M_PLASTER, False)
    w.side(b, z, z + .10, D_WALL, d, col * .85, M_PLASTER, True)
    if not gable:
        w.flat(a, b, z + .10, z + .10, D_WALL, d, col, M_PLASTER, True)
        return
    c, zt = (a + b) / 2, z + .10 + (b - a) * .24
    ku, kv = SCALE[M_PLASTER]
    w.m.quad([w.p(a, z + .1, d), w.p(b, z + .1, d), w.p(c, zt, d)], [(0, 0), ((b - a) / ku, 0), ((b - a) / 2 / ku, .1)],
             col * .93, M_PLASTER, True)
    for p, q in (((c, zt), (a, z + .1)), ((b, z + .1), (c, zt))):
        w.m.quad([w.p(*q, D_WALL), w.p(*q, d), w.p(*p, d), w.p(*p, D_WALL)][::-1],
                 [(0, 0), (.03, 0), (.03, .2), (0, .2)], col, M_PLASTER)


def rail(w, a, b, z):
    """A small balcony: a stone slab and a flat-bar railing."""
    d0, d1, h, iron = D_WALL, .78, .95, np.array((.16, .16, .17))
    st = np.array((.8, .78, .74))
    w.flat(a, b, z, z, d0, d1, st, M_STONE, True)
    w.flat(a, b, z - .12, z - .12, d0, d1, st * .6, M_STONE, False)
    w.face(a, b, z - .12, z - .12, z, d1, st, M_STONE)
    w.side(a, z - .12, z, d0, d1, st * .85, M_STONE, False)
    w.side(b, z - .12, z, d0, d1, st * .85, M_STONE, True)
    n = max(4, int((b - a) / .16))
    d = d1 - .05
    for zz in (z + .08, z + h):
        w.face(a, b, zz - .035, zz - .035, zz, d, iron, M_METAL)
        w.flat(a, b, zz, zz, d - .04, d, iron, M_METAL, True)
    for x in np.linspace(a, b - .02, n):
        w.face(x, x + .02, z + .08, z + .08, z + h, d, iron, M_METAL, far=False)
    for s, right in ((a, False), (b, True)):
        for zz in (z + .08, z + h):
            for rt in (right, not right):
                w.side(s, zz - .035, zz, d0, d, iron, M_METAL, rt)
        for t in np.linspace(d0 + .1, d - .1, 4):
            for rt in (right, not right):
                w.side(s, z + .08, z + h, t, t + .02, iron, M_METAL, rt)


# --- roofs -----------------------------------------------------------------------------------------------------------
class Roofs:
    """The model's roof faces of one chunk, by plane, with their photo colours."""

    def __init__(self, P, vid, T, UV, TM, atlas, solid, skip):
        t = P[T]
        n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        A = np.linalg.norm(n, axis=1)
        n /= np.maximum(A[:, None], 1e-12)
        c = t.mean(1)
        ids = [i for i in np.flatnonzero((n[:, 2] > .05) & (A > 1e-3)) if not skip(c[i])]
        self.t, self.n, self.A, self.c, self.ids = t, n, A / 2, c, ids
        self.T, self.vid, self.solid = T, vid, solid
        ah, aw = atlas.shape[:2]
        rng = np.random.default_rng(3)
        self.rgb = {}
        for i in ids:
            if TM[i]:
                continue
            k = int(np.clip(A[i] * 4, 6, 400))
            w = rng.dirichlet((1, 1, 1), k) @ UV[T[i]]
            self.rgb[i] = atlas[np.clip(((1 - w[:, 1]) * ah).astype(int), 0, ah - 1),
                                np.clip((w[:, 0] * aw).astype(int), 0, aw - 1)] / 255.0
        # planes
        e = {}
        for i in ids:
            v = vid[T[i]]
            for a, b in ((0, 1), (1, 2), (2, 0)):
                e.setdefault((min(v[a], v[b]), max(v[a], v[b])), []).append((i, a, b))
        self.edges = e
        par = {i: i for i in ids}

        def find(i):
            while par[i] != i:
                par[i] = par[par[i]]
                i = par[i]
            return i
        blk = dict(par)

        def find2(i):
            while blk[i] != i:
                blk[i] = blk[blk[i]]
                i = blk[i]
            return i
        for v in e.values():
            for x in v[1:]:
                blk[find2(v[0][0])] = find2(x[0])
                if n[v[0][0]] @ n[x[0]] > .9995:
                    par[find(v[0][0])] = find(x[0])
        self.plane = {i: find(i) for i in ids}
        self.block = {i: find2(i) for i in ids}


def roof_look(px, tag, pitched, rng):
    """(material, tint) from the roof's photo colour and its OSM tag."""
    c = np.array((.5, .42, .38))
    if px is not None and len(px):
        l = px @ LUM
        c = np.median(px[(l >= np.percentile(l, 35)) & (l <= np.percentile(l, 90))], 0)
    t, w = hexcol(tag)
    red = c[0] / max(c[2], .05)
    if t is not None:
        red = red * (1 - w * .6) + w * .6 * t[0] / max(t[2], .05) if w > .4 else red + (.12 if t[0] > 1.5 * t[2] else 0)
    if not pitched:
        mat, l = M_FLAT, np.clip(.45 + .5 * (c @ LUM - .45), .3, .62)
        g = 1 + (c / max(c @ LUM, .05) - 1) * .5
    elif red > 1.22:
        mat, l = M_CLAY, np.clip(.42 + .5 * (c @ LUM - .42), .33, .52)
        base = np.array(((1.42, .88, .66), (1.55, .84, .56), (1.30, .92, .74), (1.48, .82, .70))[rng.choice(4, p=(.4, .25, .2, .15))])
        g = .5 * base + .5 * (1 + (c / max(c @ LUM, .05) - 1) * 1.3)       # (weathered, newer, mossy and dark red Vilnius clay)
        l *= rng.uniform(.90, 1.10)
        g /= g @ LUM
    else:
        mat, l = M_METAL, np.clip(.46 + .6 * (c @ LUM - .46), .3, .68)
        g = 1 + (daylight(c, False) / max(daylight(c, False) @ LUM, .05) - 1) * .8
    return mat, np.clip(g * l, 0, .95) / REF[mat]


def roofs(R, bl, mesh_at, trim_of, pipe_of, stat):
    """Lay the new roofs over the model's."""
    who, look = {}, {}
    seed = lambda key, k=0: np.random.default_rng([zlib.crc32(repr(key[0]).encode()), 21 + k])          # noqa: E731
    for i in R.ids:                                # every plane belongs to the building under its middle
        who.setdefault(R.plane[i], []).append(i)
    owner, px = {}, {}
    for k, tris in who.items():
        a = R.A[tris]
        big = R.c[tris[int(np.argmax(a))]]
        b = bl.at(big[:2])
        flat = R.n[tris[0]][2] > .985
        key = (b if b >= 0 else ("block", R.block[tris[0]]), flat)
        owner[k] = key
        px.setdefault(key, []).extend(R.rgb[i] for i in tris if i in R.rgb)
    for key, v in px.items():
        b = key[0]
        tag = bl.B[b]["tags"].get("roof:colour") if isinstance(b, int) else None
        look[key] = roof_look(np.vstack(v) if v else None, tag, not key[1], seed(key))
    # overhangs: free edges with a wall under them
    out = {}                                       # vertex id -> [(outward normal, reach)]
    free = {}
    for ek, v in R.edges.items():
        if len(v) != 1:
            continue
        i, a, b = v[0]
        p, q = R.t[i, a], R.t[i, b]
        d = q[:2] - p[:2]
        L = float(np.hypot(*d))
        if L < .05:
            continue
        nn = np.array((d[1], -d[0])) / L           # outward: the face is on the left of p -> q
        mid = (p + q) / 2
        m = mid[:2] + nn * .7
        level = abs(p[2] - q[2]) < .12 * L
        clear = float(R.solid(*m)) < min(p[2], q[2]) - .45
        reach = 0.02
        if clear:
            reach = min(EAVE if level else VERGE, L * .25 + .06) if R.n[i][2] < .985 else .2
        elif float(R.solid(*m)) < min(p[2], q[2]) - .05:
            reach = D_WALL + .02
        under = [float(R.solid(*(p[:2] + (q[:2] - p[:2]) * f - nn * .5))) > p[2] + (q[2] - p[2]) * f + .8 for f in (.2, .5, .8)]
        if sum(under) >= 2:                        # (a higher building stands over this roof: nothing may stick out of its wall)
            reach, stat["buried edges"] = 0.0, stat.get("buried edges", 0) + 1
        free[ek] = (i, a, b, nn, reach, L)
        for x in (a, b):
            out.setdefault((R.vid[R.T[i][x]]), []).append((nn, reach))

    def corner(vx, p, i, nn, reach):
        """Where a roof corner goes: out along every free edge that meets there."""
        es = out.get(vx, [])
        other = next(((n2, r2) for n2, r2 in es if abs(n2 @ nn) < .985), None)
        if other is None:
            d = nn * reach
        else:
            A = np.array([nn, other[0]])
            d = np.linalg.solve(A, np.array((reach, other[1])))
            if np.hypot(*d) > 3 * max(reach, other[1], .05):
                d = nn * reach
        n = R.n[i]
        return np.array((p[0] + d[0], p[1] + d[1], p[2] - max(-.6, min(.6, (n[0] * d[0] + n[1] * d[1]) / max(n[2], .2)))))
    up = np.array((0, 0, ROOF_LIFT))
    for k, tris in who.items():
        mat, tint = look[owner[k]]
        i0 = max(tris, key=lambda i: R.A[i])
        n, o = R.n[i0], R.t[i0, 0]
        hx = np.array((-n[1], n[0], 0.0))
        hx = hx / np.hypot(*hx[:2]) if np.hypot(*hx[:2]) > .02 else np.array((1.0, 0, 0))
        hy = np.cross(n, hx)
        ku, kv = SCALE[mat]
        uv = lambda p, hx=hx, hy=hy, o=o: ((p - o) @ hx / ku, (p - o) @ hy / kv)                   # noqa: E731, B023
        m = mesh_at(R.c[i0][:2])
        stat[mat] = stat.get(mat, 0) + float(R.A[tris].sum())
        trim = trim_of(owner[k][0])
        zlo, zhi = R.t[tris][:, :, 2].min(), R.t[tris][:, :, 2].max()
        tint = tint * (1 + .05 * math.sin(7.3 * n[0] + 4.1 * n[1]))            # (each side of a roof has weathered its own way)
        old = lambda p, tint=tint: tint * (.88 + .12 * min(1, (p[2] - zlo) / max(zhi - zlo, .5)) if zhi - zlo > 1 else 1)  # noqa: E731, B023
        for i in tris:
            m.quad(R.t[i] + up, [uv(p) for p in R.t[i]], [old(p) for p in R.t[i]], mat, True)
            for a, b in ((0, 1), (1, 2), (2, 0)):
                v = R.vid[R.T[i]]
                f = free.get((min(v[a], v[b]), max(v[a], v[b])))
                if not f or f[0] != i:
                    continue
                *_, nn, reach, L = f
                p, q = R.t[i, a], R.t[i, b]
                p1, q1 = corner(v[a], p, i, nn, reach), corner(v[b], q, i, nn, reach)
                if reach > .03:
                    m.quad([p + up, p1 + up, q1 + up, q + up], [uv(x) for x in (p, p1, q1, q)], [old(x) for x in (p, p1, q1, q)], mat, True)
                if reach > .3 and L > 1.2 and abs(p[2] - q[2]) < .06 * L:      # the gutter
                    o1, o2 = np.r_[nn * .13, -.02], np.r_[nn * .13, -.13]
                    c = pipe_of(owner[k][0])
                    ug = [(0, 0), (L / 2.4, 0), (L / 2.4, .06), (0, .06)]
                    m.quad([p1 + up + o2, q1 + up + o2, q1 + up + o1, p1 + up + o1], ug, c, M_METAL)
                    m.quad([p1 + up - (0, 0, .13), q1 + up - (0, 0, .13), q1 + up + o2, p1 + up + o2], ug, c * .6, M_METAL)
                    m.quad([p1 + up - (0, 0, .06), p1 + up + o1 - (0, 0, .04), q1 + up + o1 - (0, 0, .04), q1 + up - (0, 0, .06)], ug, c * .45, M_METAL)
                    stat["gutters"] = stat.get("gutters", 0) + L
                dn = np.array((0, 0, -(ROOF_LIFT + (FASCIA - .1 if reach > .03 else .02))))
                edge = tint * .55 if mat != M_CLAY else trim * .55
                em = mat if mat != M_CLAY else M_PLASTER
                m.quad([p1 + up + dn, q1 + up + dn, q1 + up, p1 + up], [(0, 0), (L / 4, 0), (L / 4, .05), (0, .05)], edge,
                       em, True)
                if reach > .1:
                    m.quad([p + up + dn, q + up + dn, q1 + up + dn, p1 + up + dn],
                           [(0, 0), (L / 4, 0), (L / 4, .1), (0, .1)], trim * .5, M_PLASTER)


    ridges(R, owner, look, who, mesh_at, seed, stat)


def block(m, c, ex, hx, hy, z0, z1, col, mat, lid=True):
    """An upright block round c, its long side along ex."""
    ey = np.array((-ex[1], ex[0]))
    k = [c + ex * a * hx + ey * b * hy for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    ku, kv = SCALE[mat]
    for i in range(4):
        a, b, l = k[i], k[(i + 1) % 4], 2 * (hy if i % 2 else hx)
        m.quad([(*a, z0), (*b, z0), (*b, z1), (*a, z1)], [(0, z0 / kv), (l / ku, z0 / kv), (l / ku, z1 / kv), (0, z1 / kv)], col * (.86 if i % 2 else 1), mat)
    if lid:
        m.quad([(*p, z1) for p in k], [(0, 0), (hx / ku, 0), (hx / ku, hy / kv), (0, hy / kv)], col, mat)


def ridges(R, owner, look, who, mesh_at, seed, stat):
    """What stands on the pitched roofs: ridge tiles, chimneys, roof windows."""
    tops, area = {}, {}
    for k, tris in who.items():
        area[owner[k]] = area.get(owner[k], 0) + float(R.A[tris].sum())
    for v in R.edges.values():
        if len(v) != 2 or R.plane[v[0][0]] == R.plane[v[1][0]]:
            continue
        i, j = v[0][0], v[1][0]
        p, q = R.t[i, v[0][1]], R.t[i, v[0][2]]
        L = float(np.linalg.norm(q - p))
        if L < .4 or max(R.n[i][2], R.n[j][2]) > .985 or (R.c[j] - p) @ R.n[i] > -.02 * L:
            continue
        key = owner[R.plane[i]]
        mat, tint = look[key]
        e, m = (q - p) / L, mesh_at(((p + q) / 2)[:2])
        if mat not in (M_CLAY, M_METAL):
            continue
        for f in (i, j):                           # a row of ridge tiles (or a seam) over both sides
            t = np.cross(R.n[f], e)
            t = t if (R.c[f] - p) @ t > 0 else -t
            hi, lo = np.array((0, 0, ROOF_LIFT + .07)), t * .17 + (0, 0, ROOF_LIFT + .03)
            quad = [p + hi, q + hi, q + lo, p + lo]
            if np.cross(quad[1] - quad[0], quad[2] - quad[0])[2] < 0:
                quad = quad[::-1]
            m.quad(quad, [(0, 0), (L / 2.4, 0), (L / 2.4, .08), (0, .08)], tint * .86, mat)
        stat["ridges"] = stat.get("ridges", 0) + L
        if abs(p[2] - q[2]) < .08 * L and L > 1.8:
            tops.setdefault(key, []).append((L, p, q))
    for key, es in tops.items():
        rng = seed(key, 1)
        es.sort(key=lambda x: (-round(x[0], 1), *np.round(x[1][:2], 1)))
        brick, n, put = rng.random() < .6, int(np.clip(round(area[key] / 110), 1, 5)), []
        for t in range(n * 3):
            L, p, q = es[t % len(es)]
            c = p + (q - p) * rng.uniform(.12, .88)
            e = (q - p)[:2] / max(np.hypot(*(q - p)[:2]), 1e-6)
            c = c[:2] + np.array((-e[1], e[0])) * rng.choice((-1, 1)) * rng.uniform(0, .55)
            if len(put) >= n:
                break
            zr = float(min(p[2], q[2]))
            if any(np.hypot(*(c - o)) < 3.2 for o in put) or not zr - 1.2 < float(R.solid(*c)) < zr + .25:
                continue
            put.append(c)
            m, hx, z = mesh_at(c), float(rng.choice((.30, .45, .62))), zr + float(rng.uniform(.75, 1.25)) + ROOF_LIFT
            col, mat = (np.array((.92, .62, .50)) * rng.uniform(.8, 1.05), M_BRICK) if brick else (np.array((.80, .77, .70)), M_PLASTER)
            block(m, c, e, hx, .26, zr - 1.1, z, col, mat, False)
            block(m, c, e, hx + .06, .32, z, z + .09, np.array((.62, .60, .57)), M_PLASTER)
            m.quad([(*(c + a * e * hx + b * np.array((-e[1], e[0])) * .26), z) for a, b in ((-1, 1), (1, 1), (1, -1), (-1, -1))],
                   [(0, 0), (.1, 0), (.1, .1), (0, .1)], np.array((.35, .34, .32)), M_PLASTER)
            for u in np.linspace(-1, 1, max(1, int(hx / .15)))if hx > .3 else (0,):
                block(m, c + e * u * (hx - .16), e, .09, .09, z + .09, z + .30, np.array((.75, .45, .33)), M_CLAY)
            stat["chimneys"] = stat.get("chimneys", 0) + 1
    for k, tris in who.items():                    # roof windows, on three houses out of ten
        key, n = owner[k], R.n[max(who[k], key=lambda i: R.A[i])]
        if look[key][0] not in (M_CLAY, M_METAL) or seed(key, 2).random() > .3 or not .5 < n[2] < .94 or R.A[tris].sum() < 28:
            continue
        o, hx = R.t[tris[0], 0], np.array((-n[1], n[0], 0.0)) / np.hypot(n[0], n[1])
        hy = np.cross(n, hx)
        hy = hy if hy[2] > 0 else -hy
        P = np.array([[(x - o) @ hx, (x - o) @ hy] for x in R.t[tris].reshape(-1, 3)]).reshape(-1, 3, 2)
        (u0, v0), (u1, v1) = P.reshape(-1, 2).min(0), P.reshape(-1, 2).max(0)
        if v1 - v0 < 3.2 or u1 - u0 < 4:
            continue
        rng = np.random.default_rng([int(abs(o[0]) * 10), int(abs(o[1]) * 10), 5])
        step, vm, done = rng.uniform(2.6, 4.2), v0 + (v1 - v0) * .42, 0
        for u in np.arange(u0 + step * .5, u1 - .8, step):
            if done == 4 or not all(any(gf.inside(np.array((u + a, vm + b)), t) for t in P) for a in (-.6, .6) for b in (-.8, .8)):
                continue
            at = lambda a, b, h: o + hx * (u + a) + hy * (vm + b) + n * h + (0, 0, ROOF_LIFT)      # noqa: E731, B023
            if float(R.solid(*at(0, 0, 0)[:2])) > at(0, 0, 0)[2] + .3:
                continue
            m, grey, flip = mesh_at(at(0, 0, 0)[:2]), np.array((.26, .26, .27)), np.cross(hx, hy) @ n < 0
            r4 = [(-.39, -.59), (.39, -.59), (.39, .59), (-.39, .59)][::-1 if flip else 1]
            uvq = [(0, 0), (.3, 0), (.3, .5), (0, .5)]
            m.quad([at(a, b, .10) for a, b in r4], uvq, grey, M_METAL)
            m.quad([at(a * .84, b * .88, .112) for a, b in r4], uvq, np.array((.30, .38, .48)), M_METAL)
            for (a, b), (c, d) in zip(r4, r4[1:] + r4[:1]):
                m.quad([at(a, b, 0), at(c, d, 0), at(c, d, .10), at(a, b, .10)], uvq, grey * .8, M_METAL)
            done += 1
        stat["roof windows"] = stat.get("roof windows", 0) + done


# --- building --------------------------------------------------------------------------------------------------------
def styles(key, col):
    """How one building is finished: the same on all its walls."""
    seed = key if isinstance(key, int) else int(np.abs(np.sum(np.array(key[1]) * (73, 151)))) & 0x7FFFFFFF
    rng = np.random.default_rng([seed & 0x7FFFFFFF, 11])
    k = int(rng.choice(4, p=(.42, .24, .24, .10)))         # white, brown, cream, dark window frames
    arch = rng.random() < .16
    l = float(col @ LUM)
    pale = np.array(((.95, .94, .90), (.93, .89, .80), (.90, .88, .84))[int(rng.integers(0, 3))])
    trim = pale if l < .74 or rng.random() < .3 else col * .93
    trim = trim * min(1, (l + .26) / (trim @ LUM))
    stone = np.array(((.60, .585, .555), (.52, .51, .50), (.63, .58, .50))[int(rng.integers(0, 3))])
    arch0 = arch or rng.random() < .15
    more = np.random.default_rng([seed & 0x7FFFFFFF, 12])
    x = np.random.default_rng([seed & 0x7FFFFFFF, 14])
    framed, wall, pick = rng.random() < .6, np.clip(col / REF[M_PLASTER], 0, 1), x.random()
    # the ground floor in a second paint: a deeper tone of the wall's, warm grey, or pale
    low = (wall * (.80, .76, .72) if pick < .24 else np.array((.66, .63, .58)) if pick < .36 else
           .5 * wall + .5 * np.array((.95, .93, .87)) if pick < .46 else wall)
    pil = framed and x.random() < .14
    return {"ground": low, "steps": int(x.choice(4, p=(.22, .50, .22, .06))), "portal": framed and x.random() < .60,
            "pil": pil, "pilaster": np.clip(trim / REF[M_PLASTER] * .92, 0, 1), "corner": not pil and x.random() < (.42 if framed else .15),
            "apron": framed and not pil and x.random() < .30, "pipe": np.array(((.42, .43, .44), (.34, .22, .17), (.62, .61, .58))[int(x.integers(0, 3))]),
            "k": k, "win": "win_" + "abcd"[k], "win0": "win_" + "abcd"[k],
            "arch": float(more.choice((.16, .22, .5))) if arch else None, "arch0": .18 if arch0 else None,
            "tall": (float(more.uniform(1.0, 1.16)), float(more.uniform(.70, .90))),        # the main and the top floor
            "band": bool(more.random() < .7), "hood": (None, "ledge", "pediment")[int(more.choice(3, p=(.38, .5, .12)))],
            "wall": np.clip(col / REF[M_PLASTER], 0, 1), "trim": np.clip(trim / REF[M_PLASTER] * .92, 0, 1),
            "stone": stone / REF[M_STONE], "framed": framed,
            "shutters": "shutter_" + "ab"[int(rng.integers(0, 2))] if rng.random() < .07 and not arch else None,
            "balcony": rng.random() < .09}


def build(chunks, log=print):
    """{shape id: Mesh}, the facades, and what was counted."""
    lod2 = gf.lod2_dir()
    zones = gf.chunk_list(lod2)
    bx = [gf.chunk_box(c) for c in chunks]
    x0, y0 = min(b[0] for b in bx) - 60, min(b[1] for b in bx) - 60
    x1, y1 = max(b[0] + b[2] for b in bx) + 60, max(b[1] + b[2] for b in bx) + 60
    box = np.array((x0, y0, x1, y1), float)
    ground, solid, data = gf.Ground(*box), gf.Solid(*box), {}
    for c in zones:
        a, b, size = gf.chunk_box(c)
        p = gf.chunk_path(lod2, c) if a < x1 and a + size > x0 and b < y1 and b + size > y0 else None
        if p:
            got = vpt.chunk_read(p)
            solid.add(got[0], got[4])
            if c in chunks:
                data[c] = got
    missing = [c for c in chunks if c not in data]
    if missing:
        raise SystemExit(f"[facades] no such chunk: {', '.join(missing)}")
    log(f"[facades] {len(chunks)} chunks read")
    street, kept, cafes, bl = gf.streets(box), gf.kept_rings(box), gf.venues(), Buildings()
    klo, khi = (np.array([f(r) for _, r in kept]).reshape(-1, 2) for f in (lambda r: r.min(0), lambda r: r.max(0)))

    def keep(p):
        return next((kept[i][0] for i in np.flatnonzero(((klo <= p) & (khi >= p)).all(1)) if gf.inside(p, kept[i][1])),
                    None)
    around = np.array(((0, 0), (1.3, 0), (-1.3, 0), (0, 1.3), (0, -1.3)))      # (outlines and model differ a little)
    groups, left, roof = [], {}, {}
    plainb, flats = {}, {}                         # OSM building -> stays photo?, (its roofs' area, flat area, height)
    for c in chunks:
        P, T = data[c][0], data[c][4]
        t = P[T]
        n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        A = np.linalg.norm(n, axis=1)
        k = n[:, 2] > .05 * np.maximum(A, 1e-9)
        mid, nz, A, hz = t[k].mean(1), n[k, 2] / A[k], A[k] / 2, t[k][:, :, 2].max(1)
        sums = {}
        for i, a in enumerate([bl.at(m[:2]) for m in mid]):
            if a >= 0:
                s = sums.setdefault(a, [0.0, 0.0, 0.0])
                s[0] += A[i]
                s[1] += A[i] * (nz[i] > .985)
                s[2] = max(s[2], hz[i] - float(ground(*mid[i, :2])))
        for i, (a, f, h) in sums.items():
            was = flats.get(i, (0.0, 0.0, 0.0))
            flats[i] = (was[0] + a, was[1] + f, max(was[2], h))
            plainb[i] = plainb.get(i, False) or modern(bl, i, f / a, a, h, zones[c] == "old_town")

    # a flat-roofed piece against such a block is part of it (a stair tower, a wing with an outline of its own): both keep
    # their photo (2026-12-23, Mindaugo g.: an old town front on the stair tower of a 1960s block)
    for i in [i for i, (a, f, h) in flats.items() if not plainb.get(i) and f / a > .6 and bl.B[i]["osm"] not in bl.street]:
        for j in np.flatnonzero(((bl.lo <= bl.hi[i] + .6) & (bl.hi >= bl.lo[i] - .6)).all(1)):
            if j != i and plainb.get(int(j)) and flats.get(int(j), (0,))[0] > flats[i][0] and touching(bl.B[i]["xy"], bl.B[j]["xy"]):
                plainb[i] = True
                break

    def stays(p):
        return plainb.get(bl.at(p), False)
    for c in chunks:
        P, _N, UV, _C, T, TM, _names = data[c]
        atlas = gf.read_dds(os.path.join(lod2, "textures", "baked", gf.chunk_stem(c, "baked") + ".color.dds"))
        _, vid = np.unique(np.rint(P * 100).astype(np.int64), axis=0, return_inverse=True)
        vid = vid.reshape(-1)
        for tris, nrm in gf.walls(P, T):
            g = Group(P, vid, T, UV, TM, atlas, tris, nrm, ground, solid)
            g.chunk = c
            mid = g.org + g.tan * (g.s0 + g.s1) / 2
            nm = keep(mid - nrm * .4) or keep(mid - nrm * 1.5) or keep(mid - nrm * 3)
            if nm:
                left[nm] = left.get(nm, 0) + 1
            g.kept = bool(nm) or stays(mid - nrm * .9)
            groups.append(g)
        roof[c] = Roofs(P, vid, T, UV, TM, atlas, solid, lambda p: any(keep(p[:2] + d) for d in around) or stays(p[:2]))
    turns(groups)
    far = overlaps(groups) if groups else None
    log(f"[facades] {len(groups)} walls")
    # facades, then one colour a building
    runs, seen, recs = [], {}, recipes()
    for g in groups:
        g.runs = [] if g.kept else plan(g, bl.at)
        for r in list(g.runs):
            d = far(g, r["s0"], r["s1"], float(np.median(r["zg"])))
            if d >= .3:                            # (behind another wall)
                g.runs.remove(r)
                continue
            r["lift"] = min(max(d, g.dev), MAX_LIFT)     # (walls are not quite flat, some outlines overlap: stand clear of it)
            gf.measure(r)
            if r["above"]:
                r["h"] = ABOVE_BAND
            r["court"] = not faces_street(r, street, solid)
            r["zm"] = float(np.interp((r["s0"] + r["s1"]) / 2, r["sc"], r["zg"]))
            r["rec"] = None if r["court"] or r["above"] else recipe_for(r, recs)
            if r["rec"]:
                r["ax"], r["given"] = np.array(r["rec"]["axes"]) + r["s0"], r["rec"].get("ground")
                r["stairs"] = r["rec"]["stairs"]
                if r["rec"].get("rows"):           # (the string course under the first real windows)
                    r["h"] = float(np.clip(min(r["h"], r["rec"]["rows"][0][0] - .3), 2.7, 4.6))
            r["key"] = r["bid"] if r["bid"] >= 0 else ("at", tuple(np.rint((g.org + g.tan * r["s0"]) / 12).astype(int)))
            if r["photo"] is not None:
                seen.setdefault(r["key"], []).append((r["s1"] - r["s0"], r["photo"]))
            runs.append(r)
    look, used, src = {}, {}, {}
    told = {}                                      # a building whose photographed fronts agree: its other walls as well
    for r in runs:
        if r["rec"] and not r["rec"].get("brick"):
            told.setdefault(r["key"], []).append((r["s1"] - r["s0"], hexcol(r["rec"]["wall"])[0]))
    for k, v in told.items():
        c = np.array([q[1] for q in v])
        if np.ptp(c, axis=0).max() < .16 and isinstance(k, int):
            bl.street.setdefault(bl.B[k]["osm"], {"rgb": list(np.average(c, axis=0, weights=[q[0] for q in v]) * 255), "weight": 3})
    for key in {r["key"] for r in runs}:
        b = bl.B[key] if isinstance(key, int) else None
        col, s = wall_colour(seen.get(key, []), b and b["tags"].get("building:colour"), b and bl.street.get(b["osm"]))
        if not set(s) - {"shade", "none"}:         # (seen only in the shade: its paint is a guess, a common Vilnius one)
            c = np.array(PAINTS[int(np.random.default_rng([zlib.crc32(repr(key).encode()), 13]).integers(len(PAINTS)))])
            col = .4 * col + .6 * c * (.5 + .5 * float(col @ LUM) / float(c @ LUM))
        look[key] = styles(key, col)
        look[key]["col"] = col
        src[key] = s
        for v in s:
            used[v] = used.get(v, 0) + 1
    fallback = styles(0, np.array((.76, .71, .62)))
    shapes, count, stat = {}, {}, {}
    inside = shop_rooms.Inside(os.path.join(os.path.dirname(vpt.data_dir()), "city"), vpt.to_local, solid, ground, (M_ROOM,))

    def mesh_at(p, chunk=None):
        a, b, size = gf.chunk_box(chunk or cur)
        q = np.clip(((p - (a, b)) / CELL_M).astype(int), 0, size // CELL_M - 1)
        return shapes.setdefault(f"{gf.ID_PREFIX}{chunk or cur}_{q[0]}{q[1]}", Mesh())
    for g in groups:
        if g.kept:
            continue
        g.org = g.org + g.n * (max(r["lift"] for r in g.runs) if g.runs else min(g.dev, MAX_LIFT))
        for r in g.runs:
            r["org"], r["lift"], r["inside"] = g.org, max(q["lift"] for q in g.runs), inside
        mid = g.org + g.tan * (g.s0 + g.s1) / 2
        m = mesh_at(mid, g.chunk)
        todo = np.ones(len(g.sc), bool)
        for r in g.runs:
            facade(m, r, refit(look[r["key"]], r["rec"]) if r["rec"] else look[r["key"]], cafes, count)
            todo[r["a"]:r["b"]] = False
        # the rest: bare walls where they show
        base = np.where(g.front > g.zg + 1.0, g.front - .35, g.zg - .5)
        near = g.runs[0]["key"] if g.runs else bl.at(mid - g.n * .9)
        st = look.get(near) or fallback
        for a, b in split(g, todo & (g.top > base + .3), base):
            s0, s1 = ends(g, a, b)
            plain(m, g, s0, s1, float(base[a:b].min()), None, st["wall"] * .97)
    for c in chunks:
        cur = c
        roofs(roof[c], bl, mesh_at, lambda b: (look.get(b) or fallback)["trim"],
              lambda b: (look.get(b) or fallback)["pipe"], stat)
    st = [r for r in runs if not r["court"]]
    log(f"[facades] {len(st)} street fronts ({sum(r['s1'] - r['s0'] for r in st):.0f} m), {len(runs) - len(st)} courtyard "
        f"fronts ({sum(r['s1'] - r['s0'] for r in runs if r['court']):.0f} m); openings {count}")
    log(f"[facades] {inside.told()}")
    log(f"[facades] {sum(bool(r['rec']) for r in runs)} fronts after their street photos")
    log(f"[facades] wall colours of {len(look)} buildings from {used}")
    log("[facades] roofs, m2, gutters and ridges m: " + ", ".join(f"{k.split('_')[-1]} {v:.0f}" for k, v in stat.items()))
    log(f"[facades] left as photo: {sum(plainb.values())} modern blocks; {', '.join(sorted(left)) or 'none'}")
    return halve(shapes), runs, {"look": look, "src": src, "bl": bl, "seen": seen, "cuts": inside.cuts}


def faces_street(r, street, solid):
    """A street in front of the stretch, nothing standing between."""
    for i in {0, len(r["sc"]) // 2, len(r["sc"]) - 1}:
        p = r["org"] + r["sc"][i] * r["tan"]
        d = street - p
        L = np.hypot(*d.T)
        for j in np.flatnonzero((L < gf.STREET_M) & (d @ r["n"] > .35 * L)):
            q = p + (d[j] / max(L[j], 1e-6)) * np.arange(1.0, L[j], .5)[:, None]
            if (solid(*q.T) < r["zg"][i] + 1.0).all():
                return True
    return False


def facade(m, r, style, cafes, count):
    """One stretch from the ground to its eaves."""
    g, court, rng = r["g"], r["court"], gf._rng(r)
    mid = r["org"] + r["tan"] * (r["s0"] + r["s1"]) / 2
    shop = False
    if not court and not r["above"]:
        near = len(cafes) and np.min(np.hypot(*(cafes - mid + r["n"] * 3).T)) < max(9.0, (r["s1"] - r["s0"]) / 2 + 3)
        shop = bool(near) or r["inside"].mapped(r) or rng.random() < .30
        r["food"] = bool(near)
    r["opens"] = []
    bases, at = [], r["s0"]
    lows = [(a, b) for a, b in gf._spans(r["low"]) if (b - a) * g.dx >= gf.MIN_RUN]
    for a, b in lows:                              # ground floors, between the arches
        s0 = r["s0"] if a == 0 else g.s0 + (r["a"] + a) * g.dx
        s1 = r["s1"] if b == len(r["sc"]) else g.s0 + (r["a"] + b) * g.dx
        q = dict(r, s0=s0, s1=s1, sc=r["sc"][a:b], zg=r["zg"][a:b], top=r["top"][a:b],
                 ax=np.array([x for x in r["ax"] if s0 < x < s1]),
                 turn0=g.turn[0] if a == 0 and r["end0"] else None,
                 turn1=g.turn[1] if b == len(r["sc"]) and r["end1"] else None)
        i0 = len(m.P)
        n, tops = gf.strip(m, q, rng, shop, style)
        rebrick(m, i0, style.get("ground_mat"), style.get("ground"))
        for k, v in n.items():
            count[k] = count.get(k, 0) + v
        if s0 > at + .01:
            bases.append([at, s0, None])
        bases += [list(t) for t in tops]
        at = s1
    if at < r["s1"] - .01:
        bases.append([at, r["s1"], None])
    known = [b[2] for b in bases if b[2] is not None]
    for b in bases:                                # over an arch: its own wall up to where it closes
        if b[2] is not None:
            continue
        k = (r["sc"] >= b[0]) & (r["sc"] <= b[1])
        hole = g.zz[(~g.cov[:, r["a"]:r["b"]][:, k]).any(1) & (g.zz > r["zg"][k].min() + .5) & (g.zz < r["top"][k].min() - .4)]
        z = max(known) if known else float(np.percentile(r["zg"], 85)) + r["h"]
        b[2] = max(z, float(hole.max()) + STEP + .1 if len(hole) else z)
        plain(m, g, b[0], b[1], float(r["zg"][k].min()) - .5, b[2], style["wall"])
    i0 = len(m.P)
    upper(m, r, bases, style, rng, count)
    rebrick(m, i0, style.get("mat"), style["wall"])


def rebrick(m, i0, mat, col):
    """The wall's own pieces (told from its trim by their hue) from i0 on in brick instead of plaster."""
    if mat != M_BRICK:
        return
    h = col / np.linalg.norm(col)
    for i in range(i0, len(m.M)):
        c = m.C[i][-1]
        if m.M[i] == MATS.index(M_PLASTER) and np.dot(c, h) > .9965 * np.linalg.norm(c):
            m.M[i] = MATS.index(M_BRICK)


def halve(shapes):
    """Shapes under 16-bit indices: the big ones cut in two until they are."""
    out = {}
    for sid, m in shapes.items():
        todo = [(sid, m)]
        while todo:
            s, m = todo.pop()
            if sum(len(p) for p in m.P) <= VERTS:
                out[s] = m
                continue
            c = np.array([p[:, :2].mean(0) for p in m.P])
            ax = int(np.argmax(np.ptp(c, axis=0)))
            hi = c[:, ax] > np.median(c[:, ax])
            for tag, k in (("a", ~hi), ("b", hi)):
                q = Mesh()
                for name in ("P", "UV", "C", "M", "F"):
                    setattr(q, name, [v for v, y in zip(getattr(m, name), k) if y])
                todo.append((s + tag, q))
    return out


def encode(m):
    import cdae
    a, b = m.arrays(), m.arrays(True)
    names = [MATS[i] for i in np.unique(np.r_[a["tri_materials"], b["tri_materials"]])]
    for v in (a, b):
        v["tri_materials"] = np.array([names.index(MATS[i]) for i in v["tri_materials"]], np.int64)
    return cdae.encode(a["positions"], a["tris"], uvs=a["uvs"], colors=a["colors"], material=names,
                       tri_materials=a["tri_materials"], object_name="facades", lods=[(LOD_PX, b)], packed=False)


def _linear_dds(img):
    """A normal / roughness map as BC7 with mips, no colour space."""
    import bc7
    from PIL import Image
    chain, (h, w), im = [], img.shape[:2], Image.fromarray(img)
    while True:
        a = np.asarray(im.resize((w, h), Image.BOX))
        chain.append(np.ascontiguousarray(np.pad(a, ((0, -h % 4), (0, -w % 4), (0, 0)), mode="edge")))
        if w == h == 1:
            break
        w, h = max(1, w // 2), max(1, h // 2)
    return bc7.header(img.shape[1], img.shape[0], len(chain), bc7.DXGI_BC7_UNORM) + b"".join(bytes(bc7.encode(c)) for c in chain)


def textures(out, log=print):
    """The openings sheet and the five tiles, as BC7 with mips."""
    import bc7
    from vilnius_facade_progress import Progress
    os.makedirs(out, exist_ok=True)
    three = lambda r: np.repeat(r[..., None], 3, 2)                                                # noqa: E731
    how = {}
    with Progress(2 + len(tex.TILES)) as bar:
        bar.start("windows, doors and rooms")
        C, N, R, E = sheet.paint()
        gf._write(os.path.join(out, "gf_openings.color.dds"), bc7.dds(C))
        gf._write(os.path.join(out, "gf_openings_e.dds"), bc7.dds(E[::2, ::2]))
        gf._write(os.path.join(out, "gf_openings.normal.dds"), _linear_dds(N))
        gf._write(os.path.join(out, "gf_openings_r.data.dds"), _linear_dds(three(R)))
        bar.done("windows, doors and rooms saved")
        bar.start("shop interiors")
        C, E = shop_sheet.paint()
        gf._write(os.path.join(out, "gf_rooms.color.dds"), bc7.dds(C))
        gf._write(os.path.join(out, "gf_rooms_e.dds"), bc7.dds(E[::2, ::2]))
        bar.done("shop interiors saved")
        for s in tex.TILES:
            bar.start(s)
            C, N, R, how[s] = tex.tile(s)
            gf._write(os.path.join(out, f"gf_{s}.color.dds"), bc7.dds(C))
            gf._write(os.path.join(out, f"gf_{s}.normal.dds"), _linear_dds(N))
            gf._write(os.path.join(out, f"gf_{s}_r.data.dds"), _linear_dds(three(R)))
            bar.done(f"{s} saved ({how[s]})")
    log("[facades] textures: " + ", ".join(f"{k} {v}" for k, v in how.items()))


def batches(chunks):
    """Chunks to build together: neighbours, up to 2 x 2 small ones or one large one."""
    out = {}
    for c in chunks:
        a, b, size = gf.chunk_box(c)
        out.setdefault((a // 500, b // 500, size), []).append(c)
    return [out[k] for k in sorted(out)]


def wall_lines(runs):
    """[(lat, lon, lat, lon)] of the modelled fronts' faces, the street on the right of the line: for the server's cafes and
    shop signs."""
    out = []
    for r in runs:
        if r["above"]:
            continue
        o = r["org"] + r["n"] * gf.FACE
        out.append([round(v, 7) for k in ("s0", "s1") for v in vpt.from_local(*(o + r["tan"] * r[k]))])
    return out


def front_list(runs):
    """The street fronts for read_vilnius_fronts.py: [org, tan, n, s0, s1, ground, eave over the ground]."""
    out = []
    for r in runs:
        if not r["court"] and not r["above"] and r["s1"] - r["s0"] >= 3.5:
            out.append([round(float(v), 4) for v in (*r["org"], *r["tan"], *r["n"], r["s0"], r["s1"], r["zm"], np.median(r["top"]) - r["zm"])])
    return out


def one_batch(job):
    chunks, out = job
    note = os.path.join(out, "gf_batch_" + "+".join(chunks) + ".json")
    if os.path.isfile(note):                       # (done before a break)
        return note
    lines = []
    shapes, runs, more = build(chunks, lines.append)
    entries = write_shapes(shapes, out, lines.append)
    gf._dump(note, {"entries": entries, "walls": wall_lines(runs), "fronts": front_list(runs), "cuts": more["cuts"], "log": lines})
    return note


def build_many(chunks, out, jobs):
    """Every chunk in batches of neighbours over several processes; goes on where a broken run stopped."""
    from multiprocessing import Pool
    from vilnius_facade_progress import Progress
    os.makedirs(out, exist_ok=True)
    todo, entries, lines, cuts, size = batches(chunks), [], [], [], 0
    print(f"[facades] {len(chunks)} chunks in {len(todo)} batches, {jobs} at once", flush=True)
    with Pool(jobs, maxtasksperchild=1) as pool, Progress(len(todo), parallel=True) as bar:
        bar.start("building the houses")
        for note in pool.imap_unordered(one_batch, [(b, out) for b in todo]):
            d = gf._json(note)
            entries += d["entries"]
            lines += d["walls"]
            cuts += d.get("cuts", [])
            size += sum(os.path.getsize(os.path.join(out, os.path.basename(e["file"]))) for e in d["entries"])
            bar.done(f"batches of houses done, {len(entries)} shapes, {size / 1e6:.0f} MB")
    return sorted(entries, key=lambda e: e["id"]), sorted(lines), sorted(cuts)


def save_walls(lines):
    """The fronts' lines for the server (vilniuswalls.py: cafe terraces and shop signs stand off them)."""
    p = os.path.join(os.path.dirname(vpt.data_dir()), "city", "vilnius_facade_walls.json")
    gf._write(p, json.dumps({"walls": lines}, separators=(",", ":")).encode())


def open_chunks(cuts, jobs):
    """Opens the photo buildings' walls for the shop rooms; a chunk that has no room any more gets its old walls back."""
    from multiprocessing import Pool
    from vilnius_facade_progress import Progress
    lod2, store, todo = gf.lod2_dir(), gf.uncut_dir(), []
    at = np.array([[c[0] + c[2] * (c[6] + c[7]) / 2, c[1] + c[3] * (c[6] + c[7]) / 2] for c in cuts]).reshape(-1, 2)
    for c in gf.chunk_list(lod2):
        a, b, size = gf.chunk_box(c)
        k = np.flatnonzero((at[:, 0] > a - 90) & (at[:, 0] < a + size + 90) & (at[:, 1] > b - 90) & (at[:, 1] < b + size + 90))
        if len(k) or os.path.isfile(os.path.join(store, gf.chunk_stem(c) + ".json")):
            p = gf.chunk_path(lod2, c, whole=False)
            if p:
                todo.append((p, store, [cuts[i] for i in k]))
    if not todo:
        return
    done, n = [], 0
    with Pool(max(1, min(jobs, len(todo))), maxtasksperchild=4) as pool, Progress(len(todo), parallel=True) as bar:
        bar.start("opening the walls behind the shop windows")
        for name, k in pool.imap_unordered(shop_rooms.cut_chunk, todo):
            done.append(name)
            n += k
            bar.done(f"chunks opened, {n} pieces of wall cut")
    for t in vpt._temp_dirs():                     # (the engine's own copy of an older chunk would be shown instead)
        for name in done:
            for q in (name, os.path.splitext(name)[0] + ".cdae"):
                q = os.path.join(t, q)
                if os.path.isfile(q):
                    os.replace(q, q + ".old")


def materials():
    T = f"{VFS}/{SUBDIR}/"

    def stage(stem, **more):
        return {"baseColorMap": f"{T}{stem}.color.dds", "normalMap": f"{T}{stem}.normal.dds",
                "roughnessMap": f"{T}{stem}_r.data.dds", "metallicFactor": 0.0, "useAnisotropic": True, **more}
    st = {m: stage("gf_" + s, vertColor=True) for m, s in gf.SLOT.items()}
    st[M_OPEN] = stage("gf_openings", emissiveMap=T + "gf_openings_e.dds", emissiveFactor=[0, 0, 0])
    st[M_ROOM] = {"baseColorMap": T + "gf_rooms.color.dds", "roughnessFactor": 0.7, "metallicFactor": 0.0, "vertColor": True, "useAnisotropic": True,
                  "emissiveMap": T + "gf_rooms_e.dds", "emissiveFactor": [0, 0, 0]}
    st[M_GLASS] = {"baseColorFactor": [0.55, 0.62, 0.64, 1.0], "opacityFactor": 0.12, "roughnessFactor": 0.05, "metallicFactor": 0.0}
    more = {M_GLASS: {"translucent": True, "translucentBlendOp": "LerpAlpha", "translucentZWrite": False, "castShadows": False}}
    return {n: {"name": n, "mapTo": n, "class": "Material", "persistentId": "vilnius-" + n, "version": 1.5, **more.get(n, {}),
                "Stages": [s, {}, {}, {}]} for n, s in st.items()}


def write_shapes(shapes, out, log=print):
    os.makedirs(out, exist_ok=True)
    entries, tot = [], [0, 0, 0]
    for sid in sorted(shapes):
        m = shapes[sid]
        P = np.vstack(m.P)
        lo, hi = P[:, :2].min(0), P[:, :2].max(0)
        data = encode(m)
        gf._write(os.path.join(out, sid + ".cdae"), data)
        entries.append({"id": sid, "file": f"{SUBDIR}/{sid}.cdae", "origin_m": [round(float(v), 2) for v in lo],
                        "size_m": round(float((hi - lo).max()), 2), "collide": False, "radius_m": gf.SHOW_M, "version": 2})
        for i, v in enumerate((m.ntris(), m.ntris(True), len(data))):
            tot[i] += v
    log(f"[facades] {len(shapes)} shapes: {tot[0]} triangles ({tot[1]} from afar), {tot[2] / 1e6:.1f} MB")
    return entries


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--chunks", default=",".join(gf.TEST_CHUNKS), help="chunks as X_Y, comma separated")
    ap.add_argument("--tier1", action="store_true", help="all of Senamiestis, Uzupis and Naujamiestis")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1), help="processes at once")
    ap.add_argument("--resume", action="store_true", help="keep the batches a broken run has finished")
    ap.add_argument("--out", help="write the shapes and textures here and install nothing")
    ap.add_argument("--textures", action="store_true", help="only make the shared textures again")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--uninstall", action="store_true")
    a = ap.parse_args()
    out = a.out or os.path.join(gf.lod2_dir(), SUBDIR)
    if a.check:
        sys.exit(0 if gf.check() else 1)
    if a.uninstall:
        gf.set_installed([], {})
        open_chunks([], a.jobs)
        print("[facades] taken out of the game's lists (the files in vilnius_lod2\\ground_floor may be deleted)")
        return
    if a.textures:
        textures(out)
        return
    chunks = [c.strip() for c in a.chunks.split(",") if c.strip()]
    if a.tier1:
        zones = gf.chunk_list(gf.lod2_dir())
        chunks = [c for c, z in zones.items() if z in TIER1 or c in TIER1_MORE]
    if not a.resume and os.path.isdir(out):
        for f in os.listdir(out):
            if f.startswith("gf_batch_"):
                os.replace(os.path.join(out, f), os.path.join(out, "old_" + f))
    entries, lines, cuts = build_many(chunks, out, a.jobs)
    textures(out)
    if not a.out:
        gf.set_installed(entries, materials())
        open_chunks(cuts, a.jobs)
        save_walls(lines)
        gf.check()


if __name__ == "__main__":
    main()
