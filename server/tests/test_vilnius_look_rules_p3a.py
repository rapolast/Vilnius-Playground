"""P3-A Step 3 (2026-12-12): look rule 7 (per-facade miss) and the Old Town exemption in vilnius_look_rules."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "scripts"))
import vilnius_look_rules as vlr  # noqa: E402

# metrics that hit no size rule outside the Old Town either (big, tall: rule 5 photo)
BIG = {"A": 1600.0, "H": 18.0, "R": 0.9, "T": 1, "V": 40, "pitched": True}
SHED = {"A": 40.0, "H": 4.0, "R": 0.95, "T": 0, "V": 16, "pitched": False}
HOUSE = {"A": 180.0, "H": 9.0, "R": 0.95, "T": 1, "V": 30, "pitched": True}      # rule 3 outside the Old Town
SLAB = {"A": 700.0, "H": 15.0, "R": 0.9, "T": 1, "V": 60, "pitched": False}      # rule 4 outside the Old Town


class FacadeKey(unittest.TestCase):
    def test_parallel_walls_split_and_one_wall_holds(self):
        nx, ny = np.array([1.0, 1.0, -1.0, 0.0]), np.array([0.0, 0.0, 0.0, 1.0])
        px, py = np.array([10.0, 10.2, 10.0, 0.0]), np.array([0.0, 5.0, 0.0, 20.0])
        sec, off = vlr.facade_key(nx, ny, px, py)
        self.assertEqual((sec[0], off[0]), (sec[1], off[1]))      # same wall, 20 cm apart
        self.assertNotEqual(sec[0], sec[2])                       # back to back: other direction
        self.assertNotEqual(sec[0], sec[3])
        sec2, off2 = vlr.facade_key(np.array([1.0]), np.array([0.0]), np.array([16.0]), np.array([0.0]))
        self.assertEqual(sec2[0], sec[0])
        self.assertNotEqual(off2[0], off[0])                      # parallel wall 6 m further: other facade

    def test_sector_wraps(self):
        a = np.radians([359.0, 1.0])
        sec, _ = vlr.facade_key(np.cos(a), np.sin(a), np.zeros(2), np.zeros(2))
        self.assertEqual(sec[0], sec[1])


class FacadeVerdict(unittest.TestCase):
    def test_missed_wall(self):
        v = vlr.facade_verdict({(0, 1): [250.0, 0.78 * 250], (3, 1): [400.0, 5.0], (6, 1): [250.0, 10.0]})
        self.assertTrue(v["missed"])
        self.assertAlmostEqual(v["worst"], 0.78)
        self.assertEqual(v["missed_m2"], 250.0)
        self.assertIsInstance(v["missed"], bool)                  # (plain types: the look_gen json)

    def test_threshold(self):
        f = {(0, 1): [250.0, (vlr.FACADE_MISS - 0.02) * 250], (3, 1): [400.0, 0.0]}
        self.assertFalse(vlr.facade_verdict(f)["missed"])

    def test_small_or_minor_facades_do_not_count(self):
        self.assertFalse(vlr.facade_verdict({(0, 1): [15.0, 15.0], (3, 1): [100.0, 0.0]})["missed"])   # < 20 m2
        self.assertFalse(vlr.facade_verdict({(0, 1): [30.0, 30.0], (3, 1): [400.0, 0.0]})["missed"])   # < 10 %

    def test_numpy_input(self):
        v = vlr.facade_verdict({(0, 1): [np.float64(100.0), np.float64(95.0)]})
        self.assertIs(v["missed"], True)
        self.assertIsInstance(v["worst"], float)


class Choose(unittest.TestCase):
    MISSED = {"missed": True, "worst": 0.8, "missed_m2": 250.0, "wall_m2": 900.0, "n": 4}
    OK = {"missed": False, "worst": 0.2, "missed_m2": 0.0, "wall_m2": 900.0, "n": 4}

    def test_rule7_sends_to_generator(self):
        self.assertEqual(vlr.choose(dict(BIG), "senamiestis", hit=0.9, facade=self.MISSED), ("gen", 7))
        self.assertEqual(vlr.choose(dict(BIG), "naujamiestis", hit=0.9, facade=self.MISSED), ("gen", 7))
        self.assertEqual(vlr.choose(dict(BIG, facade=self.MISSED), "naujamiestis", hit=0.9), ("gen", 7))
        self.assertEqual(vlr.choose(dict(BIG), "naujamiestis", hit=0.9, facade=self.OK), ("photo", 5))

    def test_gate_wins_over_rule7(self):
        gate = ("photo", 11, "OSM building=church")
        self.assertEqual(vlr.choose(dict(BIG), "senamiestis", gate=gate, facade=self.MISSED), ("photo", 11))

    def test_old_town_keeps_photo(self):
        self.assertEqual(vlr.choose(dict(HOUSE), "senamiestis", hit=0.9)[0], "mid")       # rule 3 off
        self.assertEqual(vlr.choose(dict(SLAB), "senamiestis", hit=0.9)[0], "mid")        # rule 4 off
        self.assertEqual(vlr.choose(dict(BIG), "senamiestis", hit=0.10), ("photo", 5))    # rule 2 off
        self.assertEqual(vlr.choose(dict(SHED), "senamiestis", hit=0.9), ("gen", 3))      # courtyard shed

    def test_shed_limits(self):
        self.assertEqual(vlr.choose(dict(SHED, A=60.0), "senamiestis", hit=0.9)[0], "mid")
        self.assertEqual(vlr.choose(dict(SHED, H=6.0), "senamiestis", hit=0.9)[0], "mid")

    def test_outside_old_town_unchanged(self):
        self.assertEqual(vlr.choose(dict(HOUSE), "naujamiestis", hit=0.9), ("gen", 3))
        self.assertEqual(vlr.choose(dict(SLAB), "naujamiestis", hit=0.9), ("gen", 4))
        self.assertEqual(vlr.choose(dict(BIG), "naujamiestis", hit=0.10), ("gen", 2))
        self.assertEqual(vlr.choose(dict(BIG), "uzupis", hit=0.50), ("gen", 2))          # (only senamiestis exempt)


if __name__ == "__main__":
    unittest.main()
