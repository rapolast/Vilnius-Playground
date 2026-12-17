"""Tests for server/vilniusprops.py (pure parts: no game, no map data)."""
import math
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import vilniusprops as vp


class Spec:
    def __init__(self, cls="residential", width=6.0):
        self.cls, self.width = cls, width


def road(y=0.0, cls="residential"):
    return (1, Spec(cls), np.array([[-200.0, y, 0.0], [200.0, y, 0.0]]), 0)


def pt(k, i, x, y, **t):
    return {"k": k, "id": f"n{i}", "x": x, "y": y, "la": 54.7, "lo": 25.2, "t": t}


BOX = (-100.0, -100.0, 100.0, 100.0)
SOV = lambda x, y: "soviet"


class Place(unittest.TestCase):
    def run_place(self, pts, rings=(), stock=None, cyc=()):
        return vp.place(pts, list(cyc), vp.Roads([road()]), list(rings), BOX, stock or {}, SOV)

    def test_deterministic(self):
        pts = [pt("recycling", i, 10.0 + 20 * i, 8.0) for i in range(4)] + [pt("bench", 9, 5.0, 9.0)]
        self.assertEqual(self.run_place(pts), self.run_place(pts))

    def test_recycling_cluster_2_to_5_bins_off_the_carriageway(self):
        for i in range(30):
            items = self.run_place([pt("recycling", i, 3.0, 9.0)])
            n = len(items)
            self.assertTrue(2 <= n <= 5, n)
            for m, x, y, yaw, lift in items:
                self.assertTrue(m.startswith("eurobin_"))
                self.assertGreater(abs(y), 3.0 + 0.5)               # beyond the kerb (half width 3)

    def test_recycling_cluster_not_in_a_building(self):
        ring = np.array([[-5.0, 6.0], [20.0, 6.0], [20.0, 20.0], [-5.0, 20.0]])
        self.assertEqual(self.run_place([pt("recycling", 1, 3.0, 12.0)], rings=[ring]), [])

    def test_bench_on_carriageway_is_moved_out(self):
        items = self.run_place([pt("bench", 1, 0.0, 0.5)])
        bench = [i for i in items if i[0].startswith("bench_")][0]
        self.assertGreater(abs(bench[2]), 3.5)

    def test_stock_bench_gives_way(self):
        items = self.run_place([pt("bench", 1, 10.0, 8.0)], stock={"bench": [(10.5, 8.0)]})
        self.assertFalse([i for i in items if i[0].startswith("bench_")])

    def test_owner_tile_only(self):
        items = self.run_place([pt("recycling", 1, 500.0, 9.0)])
        self.assertEqual(items, [])

    def test_locker_brand_and_facing(self):
        for op, want in (("Omniva", "locker_orange"), ("DPD", "locker_red"), ("LP Express", "locker_yellow")):
            items = self.run_place([pt("parcel_locker", 1, 20.0, 12.0, operator=op)])
            self.assertEqual(items[0][0], want)
        # south wall of a building at y 12..: front looks away from it
        ring = np.array([[10.0, 12.0], [40.0, 12.0], [40.0, 30.0], [10.0, 30.0]])
        items = self.run_place([pt("parcel_locker", 1, 20.0, 11.0, operator="Omniva")], rings=[ring])
        self.assertAlmostEqual(vp.front_yaw(270.0) % 360.0, items[0][3] % 360.0, places=3)     # -Y: toward the road

    def test_no_collision_items_are_the_light_ones(self):
        import json
        p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "mod", "beamng_earth", "levels", "beamng_earth",
                         "art", "shapes", "beamngEarth", "lt_props", "props_manifest.json")
        if not os.path.isfile(p):
            self.skipTest("no manifest")
        man = json.load(open(p))
        for m, v in man.items():
            # (light ones, and the overhead ones hung on a post or a wall: a lamp banner, a projecting shop sign)
            self.assertEqual(v["collision"], not m.startswith(("delineator", "scooter", "cone", "lamp_banner", "shop_sign")),
                             m)
            self.assertIn(m, vp.MODELS)
            self.assertAlmostEqual(vp.MODELS[m][0], v["height_m"], delta=0.011)


class Localize(unittest.TestCase):
    def test_swaps(self):
        rows = [["bench", 1.0, 2.0, 5.0, 80.0, 1.0, 0.9, 0.1], ["bin", 3.0, 4.0, 5.0, 10.0, 1.0, 1.1, 0.0],
                ["recyclebin", 5.0, 6.0, 5.0, 0.0, 1.0, 1.48, 0.0], ["busshelter_it", 7.0, 8.0, 5.0, 100.0, 1.0, 3.1, 0.0],
                ["hydrant", 9.0, 9.0, 5.0, 0.0, 1.0, 1.5, 0.0]]
        out, stock = vp.localize(rows, SOV)
        groups = [r[0] for r in out]
        self.assertEqual(groups[0], "ltp_bench_soviet")
        self.assertEqual(groups[1], "ltp_litter_aggregate")
        self.assertTrue(groups[2].startswith("ltp_shelter"))
        self.assertEqual(groups[3], "hydrant")
        self.assertEqual(len(out), 4)                       # the recycling bin row is gone
        self.assertAlmostEqual(out[2][4], (100.0 + 270.0) % 360.0)
        self.assertEqual(stock["recyclebin"], [(5.0, 6.0)])
        out2, _ = vp.localize(rows, lambda x, y: "heritage")
        self.assertEqual(out2[0][0], "ltp_bench_modern")
        self.assertEqual(out2[1][0], "ltp_litter_black")

    def test_districts(self):
        self.assertEqual(vp.district(54.6785, 25.2855), "heritage")      # Old Town
        self.assertEqual(vp.district(54.696, 25.277), "central")
        self.assertEqual(vp.district(54.70749, 25.21548), "soviet")      # Justiniškės


if __name__ == "__main__":
    unittest.main()
