"""Modelled rooms behind the shop windows of the Vilnius facades (vilnius_facades.py).

Neighbouring shop windows and shop doors of one front share a room, up to a wide shop. What is in it comes from
OpenStreetMap where a shop, restaurant, bar or office is mapped behind the front (data\\lithuania\\city\\vilnius_osm_shops.json,
(c) OpenStreetMap contributors, ODbL), else from the dice. The layouts follow the city's own shop windows in the street photos:
mannequins under coloured light, souvenir shelves at the glass, checked tablecloths, spirits on a lit wall.

A room is only built where the house is deep enough. The photo building's wall in front of it is cut open by cut_chunks():
the uncut chunk is kept in data\\lithuania\\lod2_uncut and every builder goes on reading that one (whole_chunk()).
"""
import functools
import hashlib
import json
import math
import os

import numpy as np

import vilnius_shop_sheet as sheet

DEPTHS = (6.4, 5.4, 4.6, 3.8, 3.0, 2.3, 1.7)       # m a room may be deep, the deepest that fits
MERGE = 1.35                                       # m of wall between two windows of one shop
WIDE = 15.0                                        # m the widest shop
WALLS = "w_white w_brick w_metro w_wood w_dark w_leaf w_stripe w_old".split()

# what OpenStreetMap calls it -> the rooms it may get
KINDS = {
    "restaurant": "dining dining trattoria bistro asian", "cafe": "cafe cafe bakery teahouse", "bar": "bar cocktail", "pub": "pub pub bar",
    "nightclub": "cocktail", "casino": "cocktail", "fast_food": "fastfood fastfood asian", "food_court": "fastfood", "ice_cream": "icecream",
    "bakery": "bakery", "pastry": "bakery", "confectionery": "bakery", "coffee": "cafe", "tea": "tea", "alcohol": "wine", "wine": "wine", "beverages": "wine",
    "deli": "deli", "cheese": "deli", "butcher": "deli", "health_food": "deli", "seafood": "deli", "supermarket": "grocery", "convenience": "grocery",
    "kiosk": "grocery", "variety_store": "grocery", "books": "books", "stationery": "books", "library": "books", "copyshop": "office", "gift": "souvenir",
    "craft": "ceramics souvenir", "pottery": "ceramics", "art": "gallery", "gallery": "gallery", "frame": "gallery", "antiques": "ceramics gallery",
    "jewelry": "jewel amber", "watches": "jewel", "pawnbroker": "jewel", "clothes": "clothes clothes boutique", "boutique": "boutique", "fashion": "boutique",
    "second_hand": "clothes", "tailor": "clothes", "sewing": "linen", "fabric": "linen", "leather": "bags", "bag": "bags", "shoes": "shoes",
    "shoemaker": "shoes", "sports": "shoes", "outdoor": "clothes", "florist": "florist", "garden_centre": "florist", "hairdresser": "salon salon barber",
    "barber": "barber", "beauty": "beauty", "massage": "beauty", "tattoo": "barber", "cosmetics": "cosmetics", "perfumery": "cosmetics", "chemist": "cosmetics",
    "pharmacy": "pharmacy", "nutrition_supplements": "pharmacy", "medical_supply": "pharmacy", "optician": "optician", "mobile_phone": "phones",
    "electronics": "phones", "computer": "phones", "electronics_repair": "phones", "photo": "phones", "camera": "phones", "toys": "toys", "games": "toys",
    "baby_goods": "toys", "music": "records", "musical_instrument": "records", "furniture": "furniture", "interior_decoration": "furniture ceramics",
    "houseware": "ceramics", "bed": "furniture", "curtain": "linen", "bank": "bank", "bureau_de_change": "bank", "post_office": "bank",
    "travel_agency": "travel", "ticket": "travel", "information": "travel", "hotel": "lobby", "hostel": "lobby", "office": "office", "estate_agent": "office",
    "dentist": "clinic", "clinic": "clinic", "doctors": "clinic", "veterinary": "clinic", "driving_school": "office", "dry_cleaning": "clothes", "laundry": "clothes",
    "e-cigarette": "wine", "tobacco": "wine", "fitness_centre": "lobby"}
DICE = ("dining trattoria bistro asian cafe cafe teahouse bar cocktail pub fastfood icecream bakery tea wine deli grocery books souvenir souvenir ceramics gallery "
        "jewel amber clothes clothes boutique boutique linen bags shoes florist salon barber beauty cosmetics pharmacy optician phones toys records furniture "
        "travel office").split()
FOOD = set("dining trattoria bistro asian cafe teahouse bar cocktail pub fastfood icecream bakery".split())

RED, NAVY, MOSS, SAND, INK, CREAM, WINE, TEAL, MUST, ROSE, WOODY = (np.array(c) for c in (
    (.72, .16, .14), (.16, .22, .36), (.28, .38, .26), (.82, .72, .56), (.12, .12, .13), (.95, .91, .82), (.42, .10, .14), (.16, .42, .42), (.86, .62, .16),
    (.86, .60, .60), (.55, .36, .22)))
CLOTHES = (RED, NAVY, MOSS, SAND, INK, CREAM, WINE, TEAL, MUST, ROSE)
W1 = np.ones(3)
FRAMES = [np.array(c) / .8 for c in ((.12, .12, .13), (.12, .12, .13), (.30, .20, .13), (.42, .28, .17), (.80, .79, .75), (.16, .28, .22), (.36, .09, .10), (.14, .20, .30))]


class Room:
    """Pieces in (u along the front, v into the house, z up from the floor); only what can be seen from the street."""

    def __init__(self, wall, material, s0, s1, floor, high, deep, front, rng):
        self.w, self.mat, self.s0, self.z0, self.W, self.H, self.D, self.front, self.rng = wall, material, s0, floor, s1 - s0, high, deep, front, rng

    def quad(self, q, cell, col=W1, part=(0, 0, 1, 1), lit=False):
        """q: lower left, lower right, upper right, upper left as seen."""
        u0, v0, u1, v1 = sheet.uv(cell, *part)
        c = [np.asarray(col) * (1 if lit else (.66 + .34 * min(1, max(0, z / self.H))) * (1 - .25 * min(1, v / 7))) for _u, v, z in q]
        self.w.m.quad([self.w.p(self.s0 + u, self.z0 + z, self.front - v) for u, v, z in q], [(u0, v0), (u1, v0), (u1, v1), (u0, v1)], np.array(c), self.mat)

    def pick(self, L):
        return L[int(self.rng.integers(len(L)))]

    def grid(self, at, a, b, cell, col=W1, size=2.0):
        """A surface a x b metres covered with a cell's picture; at(x, y) -> (u, v, z)."""
        x = 0.
        while x < a - 1e-3:
            w, y = min(size, a - x), 0.
            while y < b - 1e-3:
                h = min(size, b - y)
                self.quad([at(x, y), at(x + w, y), at(x + w, y + h), at(x, y + h)], cell, col, (0, 0, w / size, h / size))
                y += h
            x += w

    def shell(self, wall, floor, ceil, side=None, col=W1):
        W, D, H = self.W, self.D, self.H
        side = side or wall
        self.grid(lambda x, y: (x, D, y), W, H, wall, col)
        self.grid(lambda x, y: (0, x, y), D, H, side, col * .92)
        self.grid(lambda x, y: (W, D - x, y), D, H, side, col * .92)
        self.grid(lambda x, y: (x, y, 0), W, D, floor)
        self.grid(lambda x, y: (x, D - y, H), W, D, ceil)

    def box(self, u0, u1, v0, v1, z0, z1, cell="plain", col=W1, top=None, part=(0, 0, 1, 1), lit=False, ends=True):
        c = np.asarray(col)
        self.quad([(u0, v0, z0), (u1, v0, z0), (u1, v0, z1), (u0, v0, z1)], cell, c, part, lit)
        if ends:
            k = (0, 0, min(1, (v1 - v0) / 2), min(1, (z1 - z0) / 2))
            self.quad([(u0, v1, z0), (u0, v0, z0), (u0, v0, z1), (u0, v1, z1)], "plain" if cell[1] == "_" or cell[:4] == "case" else cell, c * .8, k)
            self.quad([(u1, v0, z0), (u1, v1, z0), (u1, v1, z1), (u1, v0, z1)], "plain" if cell[1] == "_" or cell[:4] == "case" else cell, c * .8, k)
        if top is not None and z1 < 1.6:
            self.quad([(u0, v0, z1), (u1, v0, z1), (u1, v1, z1), (u0, v1, z1)], top, W1 if top != "plain" else c, (0, 0, min(1, (u1 - u0) / 2), min(1, (v1 - v0) / 2)))

    def lathe(self, u, v, rings, cell="plain", col=W1, n=5, flat=1., lit=False):
        """The street-side half of a turned shape; rings [(height, radius)] from below, flat < 1 thins it front to back."""
        t = np.linspace(0, math.pi, n + 1)
        for (z0, r0), (z1, r1) in zip(rings[:-1], rings[1:]):
            for a, b in zip(t[:-1], t[1:]):
                f = lambda k, r, z: (u - math.cos(k) * r, v - math.sin(k) * r * flat, z)                 # noqa: E731
                self.quad([f(a, r0, z0), f(b, r0, z0), f(b, r1, z1), f(a, r1, z1)], cell, np.asarray(col) * (.74 + .26 * math.sin((a + b) / 2)),
                          (a / math.pi * .5, 0, b / math.pi * .5, min(1., max(.02, math.hypot(z1 - z0, r1 - r0) / 2))), lit)

    def disc(self, u, v, z, r, cell="wood_light", col=W1):
        t = np.linspace(0, math.pi, 4)
        for a, b in zip(t[:-1], t[1:]):                # (half circles front and back as strips)
            p, q = (math.cos(math.pi - a), math.sin(a)), (math.cos(math.pi - b), math.sin(b))
            self.quad([(u + p[0] * r, v - p[1] * r, z), (u + q[0] * r, v - q[1] * r, z), (u + q[0] * r, v + q[1] * r, z), (u + p[0] * r, v + p[1] * r, z)], cell, col,
                      ((p[0] + 1) / 4, 0, (q[0] + 1) / 4, .5))

    # --- furniture
    def shelves(self, side, a, b, cell, h=2.2, deep=.38, wood="wood_light", base=.0):
        """A filled shelf along the back or a side wall from a to b, each 2 m of it another part of the picture."""
        h, x, col = min(h, self.H - .15), a, W1
        while x < b - .3:
            w = min(2., b - x)
            o = 0. if w > 1.9 else float(self.rng.uniform(0, 1 - w / 2))
            part = (o, 0, o + w / 2, min(1, (h - base) / 2.2))
            if side == "back":
                self.quad([(x, self.D - deep, base), (x + w, self.D - deep, base), (x + w, self.D - deep, h), (x, self.D - deep, h)], cell, W1, part)
            elif side == "left":
                self.quad([(deep, x, base), (deep, x + w, base), (deep, x + w, h), (deep, x, h)], cell, col * .95, part)
            else:
                u = self.W - deep
                self.quad([(u, x + w, base), (u, x, base), (u, x, h), (u, x + w, h)], cell, col * .95, part)
            x += w
        if side == "left":
            self.quad([(0, a, 0), (deep, a, 0), (deep, a, h), (0, a, h)], wood, W1, (0, 0, .2, 1))
        elif side == "right":
            self.quad([(self.W - deep, a, 0), (self.W, a, 0), (self.W, a, h), (self.W - deep, a, h)], wood, W1, (0, 0, .2, 1))

    def picture(self, side, x, z, w, h, cell, lit=False):
        e = .03
        q = {"back": [(x, self.D - e, z), (x + w, self.D - e, z), (x + w, self.D - e, z + h), (x, self.D - e, z + h)],
             "left": [(e, x, z), (e, x + w, z), (e, x + w, z + h), (e, x, z + h)],
             "right": [(self.W - e, x + w, z), (self.W - e, x, z), (self.W - e, x, z + h), (self.W - e, x + w, z + h)]}[side]
        self.quad(q, cell, W1, lit=lit)

    def pictures(self, cells, z=1.25, p=.8):
        for side, a, b in (("back", .6, self.W - .6), ("left", 1.2, self.D - .6), ("right", 1.2, self.D - .6)):
            x = a
            while x < b - 1.:
                w = float(self.rng.uniform(.7, 1.3))
                if self.rng.random() < p and x + w < b:
                    self.picture(side, x, z, w, min(w * self.rng.uniform(.8, 1.2), self.H - z - .3), self.pick(cells))
                x += w + self.rng.uniform(.4, 1.1)

    def counter(self, u0, u1, v, front="wood_dark", top="wood_light", h=1.05, col=W1, deep=.6, case=None):
        x = u0
        while x < u1 - .1:
            w = min(2., u1 - x)
            self.box(x, x + w, v, v + deep, 0, h, case or front, col if case is None else W1, top, (0, 0, w / 2, .5 if case is None else 1), ends=x == u0 or x + w >= u1 - .1)
            x += w

    def table(self, u, v, w=.8, d=.75, top="wood_light", h=.75, cloth=None, col=W1):
        if cloth:                                      # hangs down a little
            self.box(u - w / 2, u + w / 2, v - d / 2, v + d / 2, h - .24, h, cloth, col, cloth, (0, 0, w / 2, .12))
        else:
            self.box(u - w / 2, u + w / 2, v - d / 2, v + d / 2, h - .05, h, top, col, top, (0, 0, w / 2, .03))
        self.box(u - .05, u + .05, v - .05, v + .05, 0, h - .04, "plain", INK, ends=False)

    def round_table(self, u, v, r=.36, h=.75, top="wood_light", col=W1):
        self.disc(u, v, h, r, top, col)
        self.box(u - .035, u + .035, v - .035, v + .035, 0, h, "plain", INK, ends=False)

    def set_table(self, u, v, h=.76):
        """Something on it: a plant, a candle, glasses."""
        k = self.rng.random()
        if k < .4:
            self.box(u - .05, u + .05, v - .05, v + .05, h, h + .09, "plain", CREAM)
            self.box(u - .09, u + .09, v - .02, v + .02, h + .09, h + .24, self.pick(("flowers", "leaves")), part=(0, 0, .1, .1), ends=False)
        elif k < .75:
            self.box(u - .025, u + .025, v - .02, v + .02, h, h + .12, "lamp", lit=True, ends=False)

    def chair(self, u, v, turn, col=WOODY, seat=.46, cell="plain"):
        """turn: the way it looks, 1 right, -1 left, 2 into the room, -2 to the street."""
        s = .20
        self.box(u - s, u + s, v - s, v + s, seat - .05, seat, cell, col, "plain")
        a, b = {1: ((u - s, v + s), (u - s, v - s)), -1: ((u + s, v - s), (u + s, v + s)), 2: ((u - s, v - s), (u + s, v - s)), -2: ((u - s, v + s), (u + s, v + s))}[turn]
        q = [(*a, seat), (*b, seat), (*b, seat + .42), (*a, seat + .42)]
        self.quad(q, cell, col * .9)
        if turn != -2:
            self.quad([q[1], q[0], q[3], q[2]], cell, col * .8)
        for x in (u - s + .02, u + s - .02):
            self.box(x - .018, x + .018, v - s, v - s, 0, seat, "plain", col * .8, ends=False)

    def stool(self, u, v, h=.74, col=INK):
        self.lathe(u, v, [(h - .06, .17), (h, .18)], col=col, n=3)
        self.disc(u, v, h, .18, "plain", col)
        self.box(u - .025, u + .025, v, v, 0, h - .05, "metal", ends=False)

    def sofa(self, u0, u1, v, col):
        self.box(u0, u1, v, v + .8, .1, .44, "plain", col, "plain")
        self.box(u0, u1, v + .62, v + .85, .44, .86, "plain", col * .92, "plain")
        for x in (u0 - .14, u1):
            self.box(x, x + .14, v, v + .85, .08, .62, "plain", col * .85, "plain")

    def lamp(self, u, v, z, kind, col=INK):
        """A lamp on a cord: 0 cone, 1 ball, 2 bare bulb, 3 drum."""
        self.box(u - .008, u + .008, v, v, z + .1, self.H, "plain", INK, ends=False)
        if kind == 0:
            self.lathe(u, v, [(z, .20), (z + .06, .17), (z + .22, .04)], col=col, n=4)
            self.lathe(u, v, [(z - .05, .05), (z + .01, .09)], "lamp", n=3, lit=True)
        elif kind == 1:
            self.lathe(u, v, [(z - .02, .04), (z + .06, .14), (z + .16, .14), (z + .24, .04)], "lamp", n=4, lit=True)
        elif kind == 2:
            self.lathe(u, v, [(z, .02), (z + .05, .05), (z + .11, .02)], "lamp", n=3, lit=True)
        else:
            self.lathe(u, v, [(z, .26), (z + .24, .26)], "lamp", np.array((1, .9, .75)), n=5, lit=True)

    def lamps(self, z=None, kind=None, step=1.9, v=None):
        kind, z = int(self.rng.integers(0, 4)) if kind is None else kind, z or self.H - .85
        col = self.pick((INK, INK, RED, TEAL, MUST, CREAM))
        n = max(1, min(6, int(self.W / step)))
        for i in range(n):
            self.lamp(self.W * (i + .5) / n, v or min(1.3, self.D * .4), z, kind, col)

    def plant(self, u, v, h=1.5):
        self.lathe(u, v, [(0, .15), (.34, .20)], col=self.pick((CREAM, INK, np.array((.7, .4, .28)))), n=4)
        self.lathe(u, v, [(.34, .05), (h * .5, .30), (h * .78, .26), (h, .04)], "leaves", n=4)

    def mannequin(self, u, v, base=0., col=None, skirt=None):
        skin = self.pick((CREAM * .98, np.array((.9, .87, .84)), np.array((.22, .21, .21))))
        col = self.pick(CLOTHES) if col is None else col
        low = self.pick(CLOTHES) if self.rng.random() < .7 else col
        z = base
        self.lathe(u, v, [(z, .16), (z + .02, .15)], "metal", n=3)
        if self.rng.random() < .55 if skirt is None else skirt:
            self.lathe(u, v, [(z + .62, .25), (z + 1.0, .15)], col=low, flat=.7)
            legs = .62
        else:
            for x in (-.085, .085):
                self.lathe(u + x, v, [(z + .06, .05), (z + .5, .065), (z + .98, .09)], col=low, n=3)
            legs = .06
        if legs > .1:
            for x in (-.07, .07):
                self.lathe(u + x, v, [(z + .02, .035), (z + legs, .055)], col=skin, n=3)
        self.lathe(u, v, [(z + .92, .16), (z + 1.12, .125), (z + 1.32, .17), (z + 1.44, .19), (z + 1.5, .07)], col=col, flat=.62)
        for x in (-1, 1):
            self.lathe(u + x * .215, v, [(z + .92, .035), (z + 1.42, .05)], col=col * .92, n=2)
        self.lathe(u, v, [(z + 1.49, .045), (z + 1.56, .045), (z + 1.63, .085), (z + 1.72, .09), (z + 1.80, .04)], col=skin, n=4)

    def rail(self, u0, u1, v, z=1.55):
        """Clothes on a rail."""
        self.box(u0, u1, v, v, z + .08, z + .105, "metal", ends=False)
        for x in (u0, u1 - .03):
            self.box(x, x + .03, v, v, 0, z + .1, "metal", ends=False)
        L, u = [self.pick(CLOTHES) for _ in range(4)], u0 + .08
        while u < u1 - .12:
            w, h = float(self.rng.uniform(.06, .13)), float(self.rng.uniform(.65, 1.1))
            c = self.pick(L) * self.rng.uniform(.8, 1.1)
            self.quad([(u, v - .02, z - h), (u + w, v - .06, z - h), (u + w, v - .06, z + .02), (u, v - .02, z + .02)], "plain", c)
            u += w + .015

    def display(self, cells, z, wood):
        """The window of a shop of shelves: low racks of its goods behind the glass, small wares between them."""
        u = .2
        while u < self.W - .5:
            w = min(float(self.rng.uniform(.6, 1.3)), self.W - .2 - u)
            k = self.rng.random()
            if k < .42 and w > .5:                     # a rack: some rows of the picture
                n, o = int(self.rng.integers(2, 5)), float(self.rng.uniform(0, 1 - w / 2))
                self.box(u, u + w, .5, .8, z, z + n * .26, self.pick(cells), W1, wood, (o, 0, o + w / 2, n * .13))
                if self.rng.random() < .5:
                    self.goods(u, u + w, .55, z + n * .26, .15)
            elif k < .62 and w > .6:                   # steps
                c = self.pick((CREAM, INK, SAND, WINE))
                for i in range(3):
                    self.box(u, u + w, .35 + i * .17, .52 + i * .17, z, z + .1 + i * .13, "plain", c, "plain")
                    self.goods(u, u + w, .36 + i * .17, z + .1 + i * .13, .11)
            else:
                self.goods(u, u + w, .4, z, .17)
                self.goods(u, u + w, .66, z, .24)
            u += w + float(self.rng.uniform(.06, .3))

    def goods(self, u0, u1, v, z, big=.22):
        """Small wares standing on something."""
        big = min(big, .24)
        u, L = u0 + .05, [self.pick(CLOTHES) for _ in range(4)]
        while u < u1 - .1:
            w, h, k = float(self.rng.uniform(.06, big)), float(self.rng.uniform(.08, big * 1.2)), self.rng.random()
            if k < .22:                                # a bottle or a vase, a bowl, a box, a picture
                self.lathe(u + w / 2, v + .08, [(z, w * .3), (z + h * .6, w * .36), (z + h, w * .12), (z + h * 1.35, w * .13)], col=self.pick(L), n=3)
            elif k < .45:
                self.lathe(u + w / 2, v + .08, [(z, w * .2), (z + h * .3, w * .45), (z + h * .5, w * .5)], col=self.pick(L), n=3)
            elif k < .62:
                self.quad([(u, v + .05, z), (u + w, v + .05, z), (u + w, v + .12, z + h * 1.2), (u, v + .12, z + h * 1.2)], self.pick(("p_1", "p_2", "p_3", "b_travel")))
            else:
                self.box(u, u + w, v, v + .16, z, z + h, "plain", self.pick(L), "plain")
            u += w + float(self.rng.uniform(.05, .16))

    def podium(self, h=.35, cell="wood_light", col=W1, v0=.28, v1=.85):
        self.box(.12, self.W - .12, v0, v1, 0, h, cell, col, cell if cell[:4] == "wood" else "plain")
        return h

    def till(self, u, v, col=INK):
        self.box(u - .16, u + .16, v + .1, v + .3, 1.05, 1.36, "plain", col)

    def side_counter(self, cell="wood_light", col=W1, h=1.0):
        """The counter by a side wall, away from the door."""
        a = .5 if self.rng.random() < .5 else max(.5, self.W - 2.1)
        self.counter(a, a + min(1.6, self.W * .45), max(1.3, self.D - 1.7), cell, "wood_light", h, col)
        self.till(a + .5, max(1.3, self.D - 1.7))

    # --- whole rooms
    def tables(self, cloth=None, wood="wood_light", chair=WOODY, start=.95, stop=None, square=.8, cell="plain"):
        stop = self.D - .8 if stop is None else stop
        v, row = start, 0
        while v < stop + .01 and row < 3:
            n = max(1, int((self.W - .5) / 2.05))
            for i in range(n):
                u = self.W * (i + .5) / n + float(self.rng.uniform(-.1, .1))
                if self.rng.random() < .08:
                    continue
                self.table(u, v, square, .75, wood, cloth=cloth)
                self.set_table(u, v)
                for t in (1, -1):
                    if self.rng.random() < .93:
                        self.chair(u - t * (square / 2 + .22), v, t, chair, cell=cell)
            v, row = v + 1.55, row + 1

    def bar_back(self, cell="s_spirits", stools=INK, front="wood_dark"):
        self.shelves("back", .25, self.W - .25, cell, 2.3, base=.95, wood="wood_dark")
        v = self.D - 1.35
        if v > .9:
            self.counter(.3, self.W - .3, v, front, "wood_dark", 1.1, deep=.5)
            if self.rng.random() < .6:
                self.goods(.6, min(1.8, self.W - .4), v + .15, 1.1, .12)
            for i in range(max(2, min(8, int(self.W / .75)))):
                self.stool(.55 + i * .75, v - .35, .76, stools) if .55 + i * .75 < self.W - .4 else None
        return v

    def dining(self):
        self.shell(self.pick(("w_brick", "w_old", "w_dark", "w_leaf", "w_white", "w_wood")), self.pick(("f_oak", "f_herring", "f_dark", "f_stone")), self.pick(("c_beams", "c_white")))
        v = self.bar_back() if self.D > 3.6 and self.rng.random() < .55 else self.D
        if v == self.D:
            self.pictures(("p_1", "p_2", "p_3", "p_4", "mirror"))
        self.tables("cloth_white" if self.rng.random() < .45 else None, self.pick(("wood_light", "wood_dark")), self.pick((WOODY, INK, MOSS, NAVY, WINE)), stop=v - 1.2)
        self.lamps()

    def trattoria(self):
        self.shell(self.pick(("w_old", "w_brick", "w_stripe")), self.pick(("f_stone", "f_check", "f_oak")), "c_beams")
        self.shelves("back", .3, self.W - .3, "s_wine", 2.1, wood="wood_dark")
        self.tables("cloth_check", chair=self.pick((WOODY, SAND)), stop=self.D - 1.3)
        self.lamps(kind=self.pick((0, 2)))

    def bistro(self):
        self.shell(self.pick(("w_metro", "w_leaf", "w_dark")), self.pick(("f_check", "f_terrazzo", "f_herring")), "c_white", self.pick(("w_white", "w_dark", None)))
        self.picture("back", self.W / 2 - .7, 1.1, 1.4, 1.2, "b_chalk")
        col = self.pick((TEAL, WINE, MOSS, MUST, NAVY))
        if self.D > 2.6:                               # a bench along the back wall
            self.box(.2, self.W - .2, self.D - .55, self.D, 0, .45, "plain", col, "plain")
            self.box(.2, self.W - .2, self.D - .12, self.D, .45, 1.0, "plain", col * .9)
            for i in range(max(1, int(self.W / 1.5))):
                self.round_table((i + .5) * self.W / max(1, int(self.W / 1.5)), self.D - .95, .34, top="cloth_white")
        self.tables(None, "wood_dark", col, stop=self.D - 2.0, square=.7)
        self.lamps(kind=1)
        self.plant(.4, .6)

    def asian(self):
        self.shell(self.pick(("w_dark", "w_wood")), self.pick(("f_dark", "f_stone")), "c_white")
        for i in range(max(1, int(self.W / 1.1))):     # paper lanterns
            u = (i + .5) * self.W / max(1, int(self.W / 1.1))
            self.lathe(u, 1.0, [(self.H - .75, .06), (self.H - .62, .17), (self.H - .42, .17), (self.H - .3, .06)], "lamp", np.array((1, .42, .30)), n=4, lit=True)
        v = self.bar_back(self.pick(("s_ceramic", "s_tea", "s_spirits")), RED, "wood_light") if self.D > 3.2 else self.D
        self.tables(None, "wood_dark", self.pick((INK, RED)), stop=v - 1.2)

    def cafe(self):
        self.shell(self.pick(("w_white", "w_brick", "w_metro", "w_leaf", "w_old")), self.pick(("f_oak", "f_herring", "f_terrazzo", "f_check")), self.pick(("c_white", "c_beams")))
        v = max(1.7, self.D - 1.5)
        k = self.W * .62
        self.counter(self.W - k, self.W - .2, v, self.pick(("wood_light", "wood_dark", "w_metro")), "wood_light", 1.05, case=self.pick((None, "case_cake")))
        self.box(self.W - k + .2, self.W - k + 1.1, v + .1, v + .5, 1.05, 1.5, "coffee", part=(0, .3, 1, 1))
        self.shelves("back", self.W - k, self.W - .3, self.pick(("s_jars", "s_tea", "s_ceramic")), 2.3, base=1.2)
        self.picture("back", .2, 1.15, min(1.3, self.W * .3), 1.2, self.pick(("b_chalk", "b_menu", "p_3")))
        n, col = max(1, int(self.W / 1.6)), self.pick((WOODY, INK, TEAL, MUST, CREAM))
        for i in range(n):
            u = (i + .5) * self.W / n
            self.round_table(u, .85, .32, top=self.pick(("wood_light", "cloth_white")))
            self.set_table(u, .85)
            for t in (1, -1):
                self.chair(u - t * .5, .85, t, col)
        self.lamps()

    def teahouse(self):
        self.shell("w_leaf", "f_dark", "c_beams", "w_wood")
        self.shelves("back", .3, self.W - .3, "s_tea", 2.2, wood="wood_dark")
        for i in range(max(1, int(self.W / 2.4))):
            u = (i + .5) * self.W / max(1, int(self.W / 2.4))
            self.sofa(u - .6, u + .6, min(1.9, self.D - 1.4), self.pick((MOSS, WINE, MUST, TEAL)))
            self.round_table(u, 1.0, .4, .5, "wood_dark")
            self.set_table(u, 1.0, .5)
        self.lamps(kind=3)

    def bar(self):
        self.shell(self.pick(("w_brick", "w_dark", "w_wood")), self.pick(("f_dark", "f_stone", "f_check")), "c_beams")
        self.bar_back()
        for i in range(max(1, int(self.W / 1.8))):     # high tables at the window
            u = (i + .5) * self.W / max(1, int(self.W / 1.8))
            self.round_table(u, .8, .3, 1.08, "wood_dark")
            self.set_table(u, .8, 1.09)
            for t in (-.48, .48):
                self.stool(u + t, .85, .76, self.pick((INK, WINE, WOODY)))
        self.lamps(kind=self.pick((0, 2)), v=max(1.2, self.D - 1.7))
        if self.rng.random() < .5:
            self.picture("left", max(.8, self.D * .3), 1.5, 1.0, .65, "screen", True)

    def cocktail(self):
        self.shell("w_dark", "f_check", "c_white", self.pick(("w_leaf", "w_dark")), np.array((.8, .7, .9)))
        self.bar_back(stools=self.pick((WINE, TEAL, MUST)), front=self.pick(("w_metro", "metal", "wood_dark")))
        self.sofa(.4, min(2.0, self.W - .4), .9, self.pick((WINE, TEAL, NAVY)))
        if self.W > 4.5:
            self.sofa(self.W - 2.0, self.W - .4, .9, self.pick((WINE, TEAL, NAVY)))
        self.lamps(kind=1, step=1.0)

    def pub(self):
        self.shell("w_wood", "f_dark", "c_beams", self.pick(("w_brick", "w_wood")))
        self.bar_back()
        n = max(1, int(self.W / 2.3))
        for i in range(n):
            u = (i + .5) * self.W / n
            if self.rng.random() < .5:                 # a barrel for a table
                self.lathe(u, 1.0, [(0, .26), (.25, .32), (.6, .32), (.95, .26)], "wood_light", n=5)
                self.disc(u, 1.0, .96, .30, "wood_dark")
                for t in (-.6, .6):
                    self.stool(u + t, 1.05, .74, WOODY)
            else:
                self.table(u, 1.0, 1.3, .7, "wood_dark")
                for v in (.5, 1.5):
                    self.box(u - .6, u + .6, v - .13, v + .13, .38, .45, "wood_dark", W1, "wood_dark")
        self.pictures(("p_1", "p_4", "b_chalk", "mirror"), 1.4, .5)
        self.lamps(kind=0)

    def fastfood(self):
        a = self.pick((RED, MUST, MOSS))
        self.shell(self.pick(("w_metro", "w_white")), self.pick(("f_check", "f_terrazzo")), "c_white")
        v = max(1.6, self.D - 1.3)
        self.counter(.4, self.W - .4, v, "plain", "metal", 1.05, a)
        for i in range(max(1, int(self.W / 1.4))):
            self.quad([(.4 + i * 1.3, v + .5, 1.95), (1.6 + i * 1.3, v + .5, 1.95), (1.6 + i * 1.3, v + .4, 2.6), (.4 + i * 1.3, v + .4, 2.6)], self.pick(("b_menu", "b_menu", "b_chalk")), lit=True) \
                if 1.6 + i * 1.3 < self.W - .1 else None
        self.tables(None, "cloth_white", a, stop=v - 1.0, square=.7)

    def icecream(self):
        self.shell(self.pick(("w_white", "w_metro", "w_stripe")), "f_check", "c_white", col=np.array((1, .93, .92)))
        self.counter(.4, self.W - .4, 1.3, h=1.2, top="metal", case="case_cake")
        self.picture("back", self.W / 2 - .8, 1.2, 1.6, 1.1, "b_menu", True)
        self.lathe(.7, .7, [(0, .02), (.7, .16)], "wood_light")           # a big cone at the window
        for z, c in ((.7, ROSE), (.92, CREAM), (1.12, np.array((.6, .8, .7)))):
            self.lathe(.7, .7, [(z, .15), (z + .1, .18), (z + .2, .12), (z + .26, .02)], col=c, n=4)
        self.lamps(kind=1, step=1.1)

    def bakery(self):
        self.shell(self.pick(("w_metro", "w_white", "w_old", "w_brick")), self.pick(("f_stone", "f_oak", "f_check")), "c_beams")
        v = max(1.2, min(1.7, self.D - 1.2))
        self.counter(.3, self.W - .3, v, top="wood_light", h=1.2, case="case_cake")
        self.shelves("back", .3, self.W - .3, "s_bread", 2.3, base=.6)
        for i in range(max(1, int(self.W / .8))):      # baskets at the window
            u = .5 + i * .8
            if u < self.W - .4:
                self.box(u - .28, u + .28, .35, .7, .5, .72, "wood_light", np.array((.9, .7, .5)), "s_bread")
                self.box(u - .24, u + .24, .4, .66, 0, .5, "wood_dark")
        self.lamps(kind=0)

    def tea(self):
        self.stock(("s_tea", "s_jars"), ("w_wood", "w_leaf"), ("f_dark", "f_oak"), "wood_dark")

    def wine(self):
        self.stock(("s_wine", "s_wine", "s_spirits"), ("w_brick", "w_old", "w_dark"), ("f_stone", "f_dark"), "wood_dark")
        for u in (.5, self.W - .5):                    # a barrel with bottles
            self.lathe(u, .7, [(0, .24), (.3, .30), (.7, .30), (.9, .25)], "wood_light", n=5)
            self.goods(u - .2, u + .2, .6, .9, .12)

    def deli(self):
        self.shell(self.pick(("w_metro", "w_white", "w_old")), self.pick(("f_check", "f_stone")), "c_white")
        self.counter(.3, self.W - .3, max(1.3, self.D - 1.9), top="metal", h=1.2, case="case_deli")
        self.shelves("back", .3, self.W - .3, "s_cheese", 2.2, base=.4)
        self.shelves("left", .8, max(1.2, self.D - 2.2), "s_jars")
        self.shelves("right", .8, max(1.2, self.D - 2.2), self.pick(("s_wine", "s_jars")))
        h = self.podium(.55)
        self.goods(.3, self.W - .3, .45, h, .3)
        self.lamps(kind=0)

    def stock(self, cells, walls, floors, wood="wood_light", ceil="c_white", isle=True, window=True):
        """A shop of shelves: along the walls, on islands in the middle, wares at the glass."""
        self.shell(self.pick(walls), self.pick(floors), ceil)
        self.shelves("back", .2, self.W - .2, self.pick(cells), 2.3, wood=wood)
        for side in ("left", "right"):
            if self.rng.random() < .85:
                self.shelves(side, 1.0, self.D - .45, self.pick(cells), 2.2, wood=wood)
        if isle and self.D > 3:
            n = max(1, int((self.W - 1.6) / 1.9))
            for i in range(n):
                u = .8 + (self.W - 1.6) * (i + .5) / n
                if self.rng.random() < .5:
                    self.box(u - .55, u + .55, 1.75, 2.35, 0, 1.25, self.pick(cells), W1, wood, (0, .2, .55, .8))
                else:
                    self.table(u, 2.0, 1.2, .7, wood, .8)
                    self.goods(u - .55, u + .55, 1.75, .8)
        self.side_counter(wood)
        if window:
            self.display(cells, self.podium(float(self.rng.uniform(.25, .5)), wood), wood)
        self.lamps(z=self.H - .55, kind=self.pick((0, 1, 2)), step=2.4)

    def grocery(self):
        self.shell("w_white", self.pick(("f_terrazzo", "f_stone")), "c_white")
        self.shelves("back", .1, self.W - .1, "s_fridge", 2.2)
        self.shelves("left", .9, self.D - .4, "s_grocery")
        self.shelves("right", .9, self.D - .4, self.pick(("s_grocery", "s_bread", "s_jars")))
        n = max(1, int((self.W - 1.8) / 1.7))
        for i in range(n):                             # aisles, seen end on
            u = .9 + (self.W - 1.8) * (i + .5) / n
            self.box(u - .4, u + .4, 1.7, max(2.2, self.D - 1.4), 0, 1.6, "s_grocery", W1, None, (.1, 0, .5, .8), ends=False)
            for x, a, b in ((u - .4, self.D - 1.4, 1.7), (u + .4, 1.7, self.D - 1.4)):
                if self.D > 3.6:
                    self.quad([(x, a, 0), (x, b, 0), (x, b, 1.6), (x, a, 1.6)], "s_grocery", W1 * .9, (0, 0, 1, .8))
        self.counter(.4, min(1.8, self.W - .3), .9, "plain", "metal", .9, self.pick((RED, MOSS, NAVY)), .5)
        self.till(.9, .85)

    def books(self):
        self.stock(("s_books", "s_books", "s_books2"), ("w_white", "w_wood", "w_leaf"), ("f_oak", "f_herring", "f_dark"), self.pick(("wood_light", "wood_dark")))

    def souvenir(self):
        self.stock(("s_souvenir", "s_souvenir", "s_ceramic", "s_amber", "s_linen"), ("w_old", "w_white", "w_wood"), ("f_oak", "f_stone"))
        self.box(.25, min(1.6, self.W - .3), .3, .5, .35, 1.75, "s_souvenir", part=(0, 0, .6, .65))

    def ceramics(self):
        self.stock(("s_ceramic", "s_ceramic", "s_plants"), ("w_white", "w_old"), ("f_stone", "f_oak"))

    def linen(self):
        self.stock(("s_linen", "s_folded"), ("w_white", "w_old"), ("f_oak", "f_herring"), "wood_light")
        self.mannequin(min(1.0, self.W * .3), .6, .3, self.pick((SAND, CREAM)), True)

    def amber(self):
        self.stock(("s_amber", "s_amber", "s_souvenir"), ("w_dark", "w_wood"), ("f_dark", "f_herring"), "wood_dark")

    def bags(self):
        self.stock(("s_bags",), ("w_white", "w_wood"), ("f_oak", "f_stone"))

    def shoes(self):
        self.stock(("s_shoes",), ("w_white", "w_dark"), ("f_oak", "f_terrazzo"))
        self.box(self.W / 2 - .6, self.W / 2 + .6, 1.3, 1.65, .3, .45, "plain", self.pick((TEAL, MUST, RED)), "plain")

    def toys(self):
        self.stock(("s_toys", "s_toys", "s_books2"), ("w_white", "w_stripe"), ("f_oak",))

    def records(self):
        self.stock(("s_records",), ("w_brick", "w_dark"), ("f_dark", "f_oak"), "wood_dark")

    def cosmetics(self):
        self.stock(("s_cosmetics",), ("w_white", "w_dark"), ("f_terrazzo", "f_check"))
        self.picture("back", self.W / 2 - .5, 1.5, 1.0, .8, "mirror")

    def pharmacy(self):
        self.stock(("s_pharmacy", "s_pharmacy", "s_cosmetics"), ("w_white",), ("f_terrazzo", "f_stone"), isle=self.W > 4)
        self.box(self.W / 2 - .09, self.W / 2 + .09, 1.0, 1.05, 2.0, 2.56, "plain", np.array((.2, .8, .4)), lit=True, ends=False)
        self.box(self.W / 2 - .28, self.W / 2 + .28, .99, 1.05, 2.19, 2.37, "plain", np.array((.2, .8, .4)), lit=True, ends=False)

    def optician(self):
        self.stock(("s_glasses",), ("w_white", "w_wood"), ("f_oak", "f_terrazzo"), isle=False)
        self.table(self.W / 2, max(1.5, self.D * .5), 1.2, .6, "cloth_white")
        self.chair(self.W / 2 - .3, max(1.5, self.D * .5) - .6, 2, TEAL)

    def phones(self):
        self.stock(("s_phones",), ("w_white", "w_dark"), ("f_terrazzo", "f_stone"))
        self.picture("left", 1.2, 1.0, 1.2, .8, "screen", True)

    def florist(self):
        self.shell(self.pick(("w_white", "w_metro", "w_old", "w_leaf")), self.pick(("f_stone", "f_terrazzo")), "c_beams")
        self.shelves("back", .2, self.W - .2, "s_plants", 2.2)
        self.shelves("left", 1.1, self.D - .4, "s_plants")
        for v, z in ((.4, .25), (.85, .45), (1.3, .65)):   # buckets in steps
            for i in range(int((self.W - .5) / .46)):
                u = .4 + i * .46 + float(self.rng.uniform(-.05, .05))
                self.lathe(u, v, [(0, .12), (z, .16)], "metal", n=3)
                c = np.array((1., .9, .9)) * self.rng.uniform(.8, 1.1, 3)
                self.lathe(u, v, [(z, .13), (z + .16, .23), (z + .28, .18), (z + .34, .03)], self.pick(("flowers", "flowers", "leaves")), c, n=4)
        self.side_counter("wood_light")
        self.lamps(kind=2)

    def clothes(self):
        self.shell(self.pick(("w_white", "w_brick", "w_dark", "w_old")), self.pick(("f_oak", "f_herring", "f_terrazzo", "f_dark")), "c_white")
        self.shelves("back", .3, self.W * .5, "s_folded", 2.1)
        self.rail(self.W * .55, self.W - .3, self.D - .5)
        n = max(1, int((self.W - .6) / 1.9))
        for i in range(n):
            u = .3 + (self.W - .6) * (i + .5) / n
            if self.D > 2.8 and self.rng.random() < .7:
                self.rail(u - .75, u + .75, min(2.3, self.D - 1.1))
            elif self.D > 2.8:
                self.box(u - .6, u + .6, 1.9, 2.5, 0, .85, "wood_light", W1, "s_folded")
        self.window_people()
        self.side_counter("plain", self.pick((INK, CREAM)))
        self.picture("right", max(1., self.D * .4), .3, .7, 1.7, "mirror")

    def window_people(self, h=None):
        h = self.podium(float(self.rng.uniform(.08, .35)) if h is None else h, "plain", self.pick((CREAM, INK, SAND)))
        n = max(1, min(7, int(self.W / self.rng.uniform(.85, 1.5))))
        for i in range(n):
            self.mannequin(self.W * (i + .5) / n + float(self.rng.uniform(-.12, .12)), .58, h)

    def boutique(self):
        """One colour from floor to ceiling behind a few figures, as in the big brands' windows."""
        c = self.pick((MUST, ROSE, TEAL, RED, SAND, CREAM, np.array((.95, .55, .25))))
        self.shell("w_white", self.pick(("f_terrazzo", "f_stone", "f_oak")), "c_white")
        if self.rng.random() < .6:
            for a in np.arange(.3, self.W - .5, 2.6):  # coloured panels behind the window
                self.box(a, min(a + 1.5, self.W - .2), 1.15, 1.2, 0, self.H - .3, "plain", c, lit=True)
        h = self.podium(.2, "plain", c * .8 + .15)
        for i in range(max(2, min(8, int(self.W / 1.1)))):
            self.mannequin((i + .5) * self.W / max(2, min(8, int(self.W / 1.1))), .6, h, c * float(self.rng.uniform(.75, 1.05)) if self.rng.random() < .6 else None)
        self.rail(.4, self.W - .4, self.D - .5)
        self.shelves("left", 1.4, self.D - .4, self.pick(("s_bags", "s_shoes", "s_folded")))

    def jewel(self):
        self.shell(self.pick(("w_dark", "w_white", "w_wood")), self.pick(("f_dark", "f_herring", "f_check")), "c_white")
        self.counter(.4, self.W - .4, max(1.4, self.D - 1.6), top="cloth_white", h=1.0, case="case_jewel")
        self.shelves("back", .5, self.W - .5, "s_amber", 2.0, base=1.0, wood="wood_dark")
        h = self.podium(.75, self.pick(("wood_dark", "plain")), INK if self.rng.random() < .5 else CREAM)
        for u in np.arange(.45, self.W - .3, .5):      # busts with a necklace
            self.lathe(u, .55, [(h, .09), (h + .05, .12), (h + .2, .10), (h + .28, .045), (h + .36, .04)], col=INK if self.rng.random() < .5 else CREAM, n=4, flat=.7)
            self.box(u - .05, u + .05, .44, .45, h + .16, h + .19, "plain", MUST, lit=True, ends=False)
        self.lamps(kind=1, step=1.4)

    def gallery(self):
        self.shell("w_white", self.pick(("f_stone", "f_oak", "f_terrazzo")), "c_white")
        self.pictures(("p_1", "p_2", "p_3", "p_4"), .95, 1.)
        for i in range(max(1, int(self.W / 2.2))):
            u = (i + .5) * self.W / max(1, int(self.W / 2.2))
            self.box(u - .2, u + .2, 1.1, 1.5, 0, .95, "plain", W1, "plain")
            c = self.pick((INK, MUST, RED, TEAL, SAND))
            r = [(.95, .05)] + [(.95 + .12 * k, float(self.rng.uniform(.05, .19))) for k in range(1, 5)] + [(1.52, .02)]
            self.lathe(u, 1.3, r, col=c)

    def salon(self, dark=False):
        self.shell("w_dark" if dark else self.pick(("w_white", "w_leaf", "w_metro")), self.pick(("f_check", "f_oak", "f_terrazzo")), "c_white", "w_brick" if dark else None)
        col = self.pick((INK, WINE, TEAL, ROSE, SAND))
        for i in range(max(1, int(self.W / 1.35))):
            u = (i + .5) * self.W / max(1, int(self.W / 1.35))
            self.picture("back", u - .35, .95, .7, 1.2, "mirror")
            self.box(u - .4, u + .4, self.D - .35, self.D, .75, .8, "wood_light", W1, "wood_light")
            self.goods(u - .35, u + .35, self.D - .3, .8, .1)
            v = max(1.1, self.D - 1.2)
            self.lathe(u, v, [(0, .24), (.05, .05), (.45, .05)], "metal", n=4)
            self.box(u - .28, u + .28, v - .28, v + .25, .45, .6, "plain", col, "plain")
            self.box(u - .26, u + .26, v - .3, v - .2, .6, 1.12, "plain", col)
            for x in (u - .34, u + .28):
                self.box(x, x + .06, v - .2, v + .2, .6, .78, "plain", INK, "plain")
        self.shelves("left", .9, min(self.D - .4, 2.5), "s_cosmetics", 1.9)
        self.sofa(max(.4, self.W - 1.9), self.W - .3, .5, col) if self.W > 3.2 else self.plant(.4, .5)
        self.lamps(kind=1)

    def barber(self):
        self.salon(True)

    def beauty(self):
        self.shell(self.pick(("w_white", "w_leaf")), "f_oak", "c_white", col=np.array((1, .95, .95)))
        self.counter(self.W * .3, self.W - .4, max(1.5, self.D - 1.5), "plain", "cloth_white", 1.05, self.pick((ROSE, CREAM, SAND)))
        self.shelves("back", .4, self.W - .4, "s_cosmetics", 2.1, base=.8)
        self.sofa(.4, min(1.8, self.W - .4), .8, self.pick((ROSE, TEAL, SAND)))
        self.plant(self.W - .4, .6)
        self.lamps(kind=3)

    def furniture(self):
        self.shell(self.pick(("w_white", "w_dark", "w_leaf")), self.pick(("f_oak", "f_herring")), "c_white")
        self.pictures(("p_1", "p_2", "p_3", "mirror"), 1.2)
        n = max(1, int(self.W / 2.6))
        for i in range(n):
            u = (i + .5) * self.W / n
            self.sofa(u - .85, u + .85, min(1.7, self.D - 1.2), self.pick(CLOTHES[:9]))
            self.round_table(u, 1.0, .42, .42, self.pick(("wood_light", "wood_dark")))
            self.lathe(u + 1.15, 1.6, [(0, .14), (.03, .015), (1.35, .015)], "metal", n=3)
            self.lathe(u + 1.15, 1.6, [(1.3, .2), (1.6, .15)], "lamp", n=4, lit=True)
        self.lamps()

    def desks(self, col=WOODY):
        n = max(1, int(self.W / 2.0))
        for v in ([1.2, 2.9] if self.D > 4 else [1.2]):
            for i in range(n):
                u = (i + .5) * self.W / n
                self.table(u, v, 1.4, .7, "wood_light", .74)
                self.box(u - .28, u + .28, v, v + .03, .84, 1.2, "plain", INK, ends=False)
                self.chair(u, v + .6, -2, self.pick((INK, TEAL, NAVY)))
                self.chair(u + .3, v - .75, 2, col)

    def office(self):
        self.shell(self.pick(("w_white", "w_brick", "w_leaf")), self.pick(("f_stone", "f_oak", "f_terrazzo")), "c_white")
        self.shelves("back", .3, min(2.6, self.W * .5), "s_books", 1.9)
        self.desks()
        self.plant(self.W - .4, .5)
        self.pictures(("p_2", "p_3", "screen"), 1.3, .4)

    def travel(self):
        self.shell("w_white", self.pick(("f_oak", "f_stone")), "c_white", col=np.array((.92, .97, 1)))
        self.desks(TEAL)
        for u in np.arange(.4, self.W - 1.4, 1.9):
            self.picture("back", u, .9, 1.4, 1.4, "b_travel")
        self.box(.3, min(1.5, self.W - .3), .4, .5, .5, 1.6, self.pick(("b_travel", "s_books2")), part=(0, 0, .9, .9))

    def bank(self):
        c = self.pick((MOSS, MUST, WINE, NAVY))
        self.shell("w_white", "f_stone", "c_white")
        self.counter(.5, self.W - .5, max(1.8, self.D - 1.6), "plain", "wood_light", 1.05, c)
        self.box(0, self.W, self.D - .06, self.D, 1.6, 2.5, "plain", c, ends=False)
        for i in range(max(1, int(self.W / 1.5))):
            self.box(.9 + i * 1.5, 1.4 + i * 1.5, max(1.8, self.D - 1.6) + .3, max(1.8, self.D - 1.6) + .33, 1.1, 1.45, "screen", lit=True, ends=False) if 1.4 + i * 1.5 < self.W else None
        self.box(.3, .95, .5, 1.0, 0, 1.7, "plain", c, None)      # a cash machine
        self.box(.42, .83, .48, .5, 1.0, 1.35, "screen", lit=True, ends=False)
        self.sofa(max(1.3, self.W - 2.0), self.W - .4, .7, c)

    def lobby(self):
        self.shell(self.pick(("w_wood", "w_old", "w_leaf", "w_dark")), self.pick(("f_check", "f_stone", "f_herring")), "c_beams")
        self.counter(self.W * .25, self.W * .75, max(1.8, self.D - 1.5), "wood_dark", "wood_light", 1.1)
        self.pictures(("p_1", "p_2", "mirror"), 1.3)
        for u in (.35, self.W - 1.75) if self.W > 4.2 else (.35,):
            self.sofa(u, u + 1.4, .7, self.pick((WINE, NAVY, MOSS, SAND)))
        self.plant(self.W / 2, .6)
        self.lamps(kind=3, step=2.6)

    def clinic(self):
        self.shell("w_white", "f_terrazzo", "c_white", col=np.array((.92, 1, .98)))
        self.counter(self.W * .3, self.W - .3, max(1.6, self.D - 1.4), "plain", "cloth_white", 1.1, self.pick((TEAL, CREAM)))
        for i in range(max(2, min(6, int(self.W / .75)))):
            if .5 + i * .6 < self.W - .3:
                self.chair(.5 + i * .6, .75, -2, TEAL)
        self.plant(self.W - .35, .5)
        self.picture("back", .4, 1.2, .9, .9, "p_2")


ROOMS = [k for k in dict.fromkeys(DICE + " ".join(KINDS.values()).split())]


class Inside:
    """All rooms of one build: where they go, what they are, and which openings the photo building's walls need for them."""

    def __init__(self, city, to_local, solid, ground, materials):
        self.solid, self.ground, self.mats, self.taken, self.cuts, self.n = solid, ground, materials, [], [], {}
        self.paint = {}
        p = os.path.join(city, "vilnius_osm_shops.json")
        self.at, self.kind = np.zeros((0, 2)), []
        if os.path.isfile(p):
            with open(p, encoding="utf-8") as f:
                d = [e for e in json.load(f)["kinds"] if e[2] in KINDS]
            self.at = np.array([to_local(la, lo) for la, lo, _ in d]).reshape(-1, 2)
            self.kind = [k for *_, k in d]

    def mapped(self, r):
        """Is a shop, bar or office mapped right behind this front?"""
        d = self.at - r["org"]
        s, v = d @ r["tan"], -(d @ r["n"])
        return bool(((s > r["s0"]) & (s < r["s1"]) & (v > -2) & (v < 9)).any())

    def frame(self, r, k):
        """The paint of a shop front's frame: one a shop."""
        return self.paint[(id(r), k)]

    def told(self):
        n = {k: v for k, v in self.n.items() if k not in ("real", "too shallow")}
        return (f"{sum(n.values())} shop rooms, {self.n.get('real', 0)} after OpenStreetMap ({self.n.get('too shallow', 0)} too shallow, still a picture): "
                + ", ".join(f"{v} {k}" for k, v in sorted(n.items(), key=lambda q: -q[1])))

    def groups(self, w, ops, kinds):
        """[(numbers of the openings of one shop, its OpenStreetMap kind or None)]."""
        i = [k for k, o in enumerate(ops) if kinds[k] in ("shop", "sdoor")]
        if not i:
            return []
        r, runs = w.r, []
        for k in i:
            if runs and k == runs[-1][-1] + 1 and ops[k][1] - ops[runs[-1][-1]][2] <= MERGE:
                runs[-1].append(k)
            else:
                runs.append([k])
        out = []
        for run in runs:
            a, b = ops[run[0]][1], ops[run[-1]][2]
            d = self.at - r["org"]
            s, v = d @ r["tan"], -(d @ r["n"])
            near = [(s[j], self.kind[j]) for j in np.flatnonzero((s > a - 1.5) & (s < b + 1.5) & (v > -2.5) & (v < 11))]
            mids = [(ops[k][1] + ops[k][2]) / 2 for k in run]
            who = [min(range(len(near)), key=lambda j: abs(near[j][0] - m)) if near else -1 for m in mids]
            cur = [run[0]]
            for k, x, y in zip(run[1:], who[:-1], who[1:]):
                if x != y or ops[k][2] - ops[cur[0]][1] > WIDE:
                    out.append((cur, near[x][1] if near else None))
                    cur = []
                cur.append(k)
            out.append((cur, near[who[-1]][1] if near else None))
        return out

    def fit(self, r, s0, s1, floor, high):
        """How deep a room can be here."""
        for D in DEPTHS:
            s, v = np.meshgrid(np.linspace(s0, s1, max(3, int(s1 - s0) + 2)), np.arange(.7, D + .31, .6))
            p = r["org"] + s.reshape(-1, 1) * r["tan"] - v.reshape(-1, 1) * r["n"]
            if (self.solid(*p.T) < floor + high + .25).any() or (self.ground(*p.T) > floor + .02).any():
                continue
            c = r["org"] + r["tan"] * (s0 + s1) / 2 - r["n"] * D / 2
            me = (c, r["tan"], r["n"], (s1 - s0) / 2, D / 2)
            if any(_meet(me, o) for o in self.taken if abs(o[0] - c).max() < 24):
                continue
            return D, me
        return None, None

    def furnish(self, w, ops, kinds, zat, food, seg):
        """Builds the rooms behind one stretch's shop windows; returns the numbers of the openings that now have one."""
        r, done = w.r, set()
        for run, kind in self.groups(w, ops, kinds):
            s0, s1 = max(ops[run[0]][1] - .3, seg[0] + .3), min(ops[run[-1]][2] + .3, seg[1] - .3)
            s0, s1 = min(s0, ops[run[0]][1] - .02), max(s1, ops[run[-1]][2] + .02)
            doors = [ops[k][3] for k in run if kinds[k] == "sdoor"]
            low = min(ops[k][3] for k in run)
            floor = min(doors) if doors else max(zat(s0), zat(s1)) + .17
            floor = min(floor, low + .05)
            if not doors and low - floor > .75:
                floor = low - .75
            high = min(max(ops[k][4] for k in run) + .22 - floor, 3.6)
            if high < 1.9:
                continue
            D, me = self.fit(r, s0, s1, floor, high)
            if D is None:
                self.n["too shallow"] = self.n.get("too shallow", 0) + 1
                continue
            mid = r["org"] + r["tan"] * (s0 + s1) / 2
            rng = np.random.default_rng([int(abs(mid[0]) * 10), int(abs(mid[1]) * 10), 17])
            what = KINDS[kind].split() if kind else [k for k in DICE if (k in FOOD) == food] if rng.random() < .8 else DICE
            what = what[int(rng.integers(len(what)))]
            self.taken.append(me)
            room = Room(w, self.mats[0], s0, s1, floor, high, D, .0, rng)
            getattr(room, what)()
            self.n[what] = self.n.get(what, 0) + 1
            self.n["real"] = self.n.get("real", 0) + bool(kind)
            lift = r["lift"]
            for k in run:
                _c, a, b, z0, z1, *_ = ops[k]
                self.cuts.append([*map(float, (*r["org"], *r["tan"], *r["n"], a, b, z0 - .02, z1 + .02, -lift - .35, .06, D + .15))])
            self.cuts.append([*map(float, (*r["org"], *r["tan"], *r["n"], s0 - .05, s1 + .05, floor - .15, floor + high + .1, -D - .1, -lift - .35, 0))])
            done.update(run)
            col = FRAMES[int(rng.integers(len(FRAMES)))]
            self.paint.update({(id(r), k): col for k in run})
        return done


def _meet(a, b):
    """Do two rooms' ground plans overlap (separating axes)?"""
    d = b[0] - a[0]
    for ax in (a[1], a[2], b[1], b[2]):
        if abs(d @ ax) > sum(o[3] * abs(o[1] @ ax) + o[4] * abs(o[2] @ ax) for o in (a, b)) + .05:
            return False
    return True


def front(w, s0, s1, z0, z1, rise, col, door, metal, glass, top):
    """The frame and the glass of a shop window or door, seen through into its room; top: the opening's head [(s, z)]."""
    d0, d1, f = .02, .09, .055
    bar = lambda a, b, p, q, d=d1: w.box(a, b, p, q, d0, d, col, metal)                                # noqa: E731
    head = top[0][1]
    bar(s0, s0 + f, z0, head)
    bar(s1 - f, s1, z0, head)
    foot = .22 if door else .30
    w.box(s0 + f, s1 - f, z0, z0 + foot, d0, d1 - .01, col * .9, metal, bottom=False)
    if rise < .03:
        bar(s0 + f, s1 - f, z1 - f, z1)
        tr = z0 + 2.12 if door else z1 - max(.42, (z1 - z0) * .22)
        if z1 - tr > .3:
            bar(s0 + f, s1 - f, tr, tr + .05)
    n = max(1, int(round((s1 - s0) / 1.35)))
    for i in range(1, n):
        x = s0 + (s1 - s0) * i / n
        bar(x - .022, x + .022, z0 + foot, z1 - f - rise * .3)
    if door:
        w.box(s1 - .20, s1 - .17, z0 + .85, z0 + 1.35, d1, d1 + .05, np.array((.75, .75, .74)), metal)
    q = [(s0 + f, z0 + foot), (s1 - f, z0 + foot)] + [(min(max(s, s0 + f), s1 - f), z - .01) for s, z in top[::-1]]
    w.m.quad([w.p(s, z, .055) for s, z in q], [(s, z) for s, z in q], W1, glass)


# --- the photo building's walls ---------------------------------------------------------------------------------------
def _md5(p):
    with open(p, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


@functools.lru_cache(None)
def _cut_of(p, _stamp):
    return _md5(p)


def whole_chunk(p, store):
    """The chunk without openings for rooms: the kept one while the installed file is the one cut_chunk() wrote, else p itself
    (baked or changed since)."""
    note = os.path.join(store, os.path.splitext(os.path.basename(p))[0])
    if not os.path.isfile(note + ".json"):
        return p
    with open(note + ".json", encoding="utf-8") as f:
        d = json.load(f)
    st = os.stat(p)
    return os.path.join(store, d["whole"]) if _cut_of(p, (st.st_mtime_ns, st.st_size)) == d["cut"] else p


def open_walls(P, N, UV, C, T, TM, cuts, split):
    """The chunk with every box of cuts emptied; a window's own piece of wall is set back behind its room, so that from afar
    (where the modelled front is not shown) the photo is still there."""
    cols = [P, N, UV] + ([C.astype(np.float64)] if C is not None else [])
    V = np.hstack(cols)
    tri, TM = V[T], np.asarray(TM)
    drop, add, addm, n_cut = np.zeros(len(tri), bool), [], [], 0
    lo, hi = tri[:, :, :3].min(1), tri[:, :, :3].max(1)
    pool, pm = [tri], [TM]
    for c in cuts:
        org, tan, n = np.array([*c[:2], 0.]), np.array([*c[2:4], 0.]), np.array([*c[4:6], 0.])
        a, b, z0, z1, d0, d1, back = c[6:]
        up = np.array((0., 0., 1.))
        planes = [(tan, tan @ org + b), (-tan, -(tan @ org) - a), (up, z1), (-up, -z0), (n, n @ org + d1), (-n, -(n @ org) - d0)]
        k = [org + tan * s + n * d for s in (a, b) for d in (d0, d1)]
        bl, bh = np.min(k, 0), np.max(k, 0)
        bl[2], bh[2] = z0, z1
        for part in range(len(pool)):
            t, m = pool[part], pm[part]
            if part == 0:
                i = np.flatnonzero(~drop & (lo <= bh).all(1) & (hi >= bl).all(1))
            else:
                i = np.arange(len(t))
                i = i[(t[:, :, :3].min(1) <= bh).all(1) & (t[:, :, :3].max(1) >= bl).all(1)] if len(i) else i
            i = np.array([j for j in i if all((t[j, :, :3] @ nr - q < -1e-9).any() for nr, q in planes)], int)
            if not len(i):
                continue
            keep, km = [], []
            hit = np.zeros(len(t), bool)
            for j in i:
                inside, outs = t[j], []
                for nr, q in planes:
                    inside, o = split(inside, nr, q)
                    if o is not None:
                        outs.append(o)
                    if inside is None:
                        break
                if inside is None:
                    continue
                hit[j] = True
                n_cut += 1
                fn = np.cross(inside[1, :3] - inside[0, :3], inside[2, :3] - inside[0, :3])
                if back and fn @ n > .9 * np.linalg.norm(fn):
                    inside = inside.copy()
                    inside[:, :3] -= n * (back + d1)
                    outs.append(("far", inside))
                for o in outs:
                    far = isinstance(o, tuple)
                    o = o[1] if far else o
                    f = [o[[0, x, x + 1]] for x in range(1, len(o) - 1)]
                    (add if far else keep).extend(f)
                    (addm if far else km).extend([m[j]] * len(f))
            if part == 0:
                drop |= hit
            else:
                pool[part], pm[part] = t[~hit], m[~hit]
            if keep:
                if len(pool) == 1:
                    pool.append(np.zeros((0, 3, V.shape[1])))
                    pm.append(np.zeros(0, TM.dtype))
                pool[1], pm[1] = np.concatenate([pool[1], np.array(keep)]), np.concatenate([pm[1], np.array(km, TM.dtype)])
    new = [np.array(x) for x in (add,) if len(x)]
    nt = np.concatenate([*pool[1:], *new]) if len(pool) > 1 or new else np.zeros((0, 3, V.shape[1]))
    nm = np.concatenate([*pm[1:], np.array(addm, TM.dtype)]) if len(pm) > 1 or addm else np.zeros(0, TM.dtype)
    T0 = np.asarray(T)[~drop]
    V2, T2 = np.vstack([V, nt.reshape(-1, V.shape[1])]), np.vstack([T0, np.arange(len(nt) * 3).reshape(-1, 3) + len(V)])
    used, T2 = np.unique(T2, return_inverse=True)
    V2, T2 = V2[used], T2.reshape(-1, 3)
    C2 = np.clip(np.rint(V2[:, 8:12]), 0, 255).astype(np.uint8) if C is not None else None
    return V2[:, :3], V2[:, 3:6], V2[:, 6:8], C2, T2, np.concatenate([TM[~drop], nm]), n_cut


def cut_chunk(job):
    """Opens one installed chunk for its rooms: (file, pieces cut)."""
    p, store, cuts = job
    import cdae
    import vilnius_passages as vpass
    import vilnius_passthroughs as vpt
    src, stem, n = whole_chunk(p, store), os.path.splitext(os.path.basename(p))[0], 0
    if cuts:
        P, N, UV, C, T, TM, names = vpt.chunk_read(src)
        P, N, UV, C, T, TM, n = open_walls(P, N, UV, C, T, TM, cuts, vpass._split)
    if not n and src == p:                             # (nothing to open and nothing to give back)
        return os.path.basename(p), 0
    if p.lower().endswith(".dae"):
        # (cdae bytes under a .dae name are a building square the game cannot load: Gediminas' lower castle, 2026-12-23)
        raise ValueError(os.path.basename(p) + " is a .dae: run compile_vilnius_lod2_cdae.py first, then this again")
    os.makedirs(store, exist_ok=True)
    kept = os.path.join(store, os.path.basename(p))
    if src == p:                                       # (first time, or the chunk was made anew)
        with open(p, "rb") as f, open(kept + ".tmp", "wb") as g:
            g.write(f.read())
        os.replace(kept + ".tmp", kept)
        src = kept
    if not n:
        with open(src, "rb") as f:
            raw = f.read()
    else:
        raw = cdae.encode(P.astype(np.float32), T.astype(np.int32), normals=N.astype(np.float32), uvs=UV.astype(np.float32), material=names,
                          tri_materials=TM.astype(np.int32), colors=C, close=False, split_drawn=len(P) > cdae.VERTS_MAX)
    with open(p + ".tmp", "wb") as f:
        f.write(raw)
    note = os.path.join(store, stem + ".json")
    with open(note + ".tmp", "w", encoding="utf-8") as f:
        json.dump({"whole": os.path.basename(src), "cut": hashlib.md5(raw).hexdigest(), "rooms": len(cuts)}, f)
    os.replace(note + ".tmp", note)                    # (the note first: a chunk without its note would look like a new bake)
    os.replace(p + ".tmp", p)
    return os.path.basename(p), n
