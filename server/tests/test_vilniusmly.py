"""vilniusmly.py: the Mapillary street props' placement rules (no data file needed: points are given in frame metres)."""
import math
import os
import sys
import unittest
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import roadwear  # noqa: E402
import vilniusmly as M  # noqa: E402
import vilniusprops as vp  # noqa: E402

BOX = (-100.0, -100.0, 100.0, 100.0)


def road(width=8.0, urban=True):
    spec = SimpleNamespace(width=width, cls="residential", kind="paved", urban=urban, tunnel=False)
    return ("r1", spec, np.array([[-200.0, 0.0, 10.0], [200.0, 0.0, 10.0]]))      # along +x, edges at y = +-4


def place(pts, rows=(), rings=()):
    rd = vp.Roads([road()])
    out = vp.Out(BOX)
    rows = [list(r) for r in rows]
    st = M.props(pts, rd, list(rings), out, rows, lambda x, y: "heritage")
    return out.items, rows, st


class TestProps(unittest.TestCase):
    def test_hydrant_on_the_road_goes_to_the_kerb_and_dedups(self):
        items, _, _ = place({M.HYDRANT: [(0.0, 3.0, 1, 5), (10.0, 6.0, 2, 4), (60.0, -9.0, 3, 1)]})
        hy = [i for i in items if i[0] == "hydrant"]
        self.assertEqual(len(hy), 2)                                  # 10 m apart: one of the first two
        for _, x, y, yaw, _ in hy:
            self.assertGreaterEqual(abs(y) - 4.0, M.KERB_MIN_M - 1e-6)
        x, y, yaw = hy[0][1], hy[0][2], hy[0][3]
        front = math.radians(yaw - 90.0)                              # local -Y after the row's yaw
        self.assertLess(math.sin(front) * y, 0)                       # outlet toward the road

    def test_stock_hydrant_gives_way(self):
        _, rows, st = place({M.HYDRANT: [(0.0, 6.0, 1, 5)]}, rows=[["hydrant", 5.0, 6.0, 0, 0, 1, 1.5, 0],
                                                                  ["hydrant", 80.0, 6.0, 0, 0, 1, 1.5, 0]])
        self.assertEqual([r[1] for r in rows], [80.0])
        self.assertEqual(st["stock_hydrants_dropped"], 1)

    def test_meter_screen_faces_the_sidewalk(self):
        items, _, _ = place({M.METER: [(0.0, -5.0, 7, 1)]})
        (m,) = [i for i in items if i[0] == "judu_meter"]
        front = math.radians(m[3] - 90.0)
        self.assertLess(math.sin(front), 0)                           # south side: the screen looks further south

    def test_banner_needs_a_tall_post(self):
        posts = [["eu_lamp_steel", 20.0, 5.0, 0, 0, 1.0, 9.0, 0], ["streetlight_pedestrian", 50.0, 5.0, 0, 0, 1.0, 3.5, 0]]
        items, _, st = place({M.BANNER: [(21.0, 5.5, 1, 1), (50.5, 5.0, 2, 1), (80.0, 5.0, 3, 1)]}, rows=posts)
        b = [i for i in items if i[0].startswith("lamp_banner")]
        self.assertEqual(len(b), 1)
        self.assertEqual((b[0][1], b[0][2]), (20.0, 5.0))             # on the post's axis
        self.assertAlmostEqual(math.sin(math.radians(b[0][3])), 1.0, 3)     # out toward the sidewalk (+y)
        self.assertEqual(st["banner_no_pole"], 2)

    def test_lit_utility_pole_takes_a_banner(self):
        rows = [["pole", 20.0, 5.0, 0, 0, 1.0, 9.0, 0], ["polelamp", 20.0, 5.0, 7, 0, 1.0, 1.1, 0]]
        items, _, _ = place({M.BANNER: [(20.5, 5.0, 1, 1)]}, rows=rows)
        self.assertEqual(len([i for i in items if i[0].startswith("lamp_banner")]), 1)

    def test_shop_sign_square_to_the_facade(self):
        ring = np.array([[-30.0, 8.0], [30.0, 8.0], [30.0, 20.0], [-30.0, 20.0]])
        found = []
        for fid in range(40):                                         # (a share of the signs project)
            items, _, _ = place({M.STORE_SIGN: [(fid * 1.4 - 28.0, 9.0, fid, 1)]}, rings=[ring])
            found += [i for i in items if i[0].startswith("shop_sign")]
        self.assertTrue(found)
        for _, x, y, yaw, _ in found:
            self.assertAlmostEqual(y, 7.98, 2)                        # on the wall, out of it
            self.assertAlmostEqual(math.sin(math.radians(yaw)), -1.0, 3)


class TestSpots(unittest.TestCase):
    def test_manholes_inside_and_grates_at_the_kerb(self):
        r = road()
        rr = [(r[0], r[1], r[2], None)]
        spots = {"manhole": [(0.0, 1.0, 1), (5.0, 3.8, 2), (10.0, 6.0, 3), (250.0, 0.0, 4)],
                 "catch_basin": [(20.0, 4.5, 5), (30.0, -2.5, 6), (40.0, 9.0, 7)]}
        ch, st = roadwear.mapped_spots([], rr, BOX, spots, 2)
        self.assertEqual((st["manhole"], st["grate"]), (1, 2))
        q = np.asarray(ch[0]["poly"]).reshape(-1, 4, 3)
        ctr = q[:, :, :2].mean(1)
        self.assertTrue(np.allclose(q[:, :, 2], 10.0))                # on the road's own height
        grates = ctr[1:]
        self.assertTrue(np.allclose(np.abs(grates[:, 1]), 4.0 - roadwear.MAPPED_GRATE_IN_M))

    def test_native_manholes_near_mapped_give_way(self):
        r = road()
        native = {"m": "bne_spot_manhole", "p": 8, "layer": "spot", "wear": 1, "w": 0.0, "tl": 1.0, "n": [], "quads": 1,
                  "poly": [[0, 0, 10]] * 4 + [[90, 0, 10]] * 4, "uvq": [[0, 0]] * 8}
        ch, st = roadwear.mapped_spots([native], [(r[0], r[1], r[2], None)], BOX, {"manhole": [(5.0, 0.0, 1)]}, 2)
        self.assertEqual(st["native_dropped"], 1)
        self.assertEqual(len(ch[0]["poly"]), 8)                       # the far native one and the mapped one

    def test_off_below_tier_2(self):
        r = road()
        ch, st = roadwear.mapped_spots([], [(r[0], r[1], r[2], None)], BOX, {"manhole": [(0.0, 0.0, 1)]}, 1)
        self.assertEqual(ch, [])


if __name__ == "__main__":
    unittest.main()
