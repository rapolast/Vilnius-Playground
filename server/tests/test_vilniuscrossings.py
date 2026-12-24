"""Vilnius: the real pedestrian crossings in place of the guessed ones (vilniuscrossings.py, 2026-12-23)."""
import os
import sys
import types
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import geodesy  # noqa: E402
import vilniuscrossings as X  # noqa: E402


def road(fid, pts, width=8.0, oneway=False, way=0):
    spec = types.SimpleNamespace(kind="paved", cls="secondary", width=width, kmh=50.0, oneway=oneway, dir=way)
    return fid, spec, np.array([[x, y, 0.0] for x, y in pts], np.float64), 25.28


CROSS = [road("w", [(-100, 0), (0, 0)]), road("e", [(0, 0), (100, 0)]), road("s", [(0, -100), (0, 0)])]


@unittest.skipUnless(X.on() and X.path(), "off, or no data file")
class Crossings(unittest.TestCase):
    def tile(self, roads, zebras=(), signals=()):
        real, X.near = X.near, lambda frame, box: (list(zebras), list(signals))
        try:
            return X.tile(None, roads, (-128, -128, 128, 128))
        finally:
            X.near = real

    def test_guesses_stay_where_the_file_has_no_cells(self):
        box = (-128, -128, 128, 128)
        self.assertIsNone(X.near(geodesy.EnuFrame(55.9, 23.3), box))
        zebras, signals = X.near(geodesy.EnuFrame(54.72239, 25.31903), box)
        self.assertTrue(any(np.hypot(*p) < 2.0 for p in zebras))

    def test_zebra_between_junctions_kerb_to_kerb(self):
        walks, ramps, stops = self.tile(CROSS, zebras=[(-60, 0.5)])
        self.assertEqual((len(walks), len(stops)), (1, 0))
        self.assertAlmostEqual(float(np.hypot(*(walks[0]["a"] - walks[0]["b"])[:2])), 8.0)
        self.assertEqual(set(ramps), {("w", 1), ("w", -1)})

    def test_signal_crossing_two_rows_and_the_stop_line_on_the_right(self):
        walks, _r, stops = self.tile(CROSS, signals=[(20, 0)])
        self.assertFalse(walks[0]["paint"])
        xs = {round(float(p[0]), 2) for p, _q in X.rows(walks[0])}
        self.assertEqual(xs, {18.5, 21.5})
        self.assertEqual(len(stops), 1)                     # traffic comes from the east, on the north side
        self.assertGreater(stops[0]["a"][0], 21.5)
        self.assertAlmostEqual(max(stops[0]["a"][1], stops[0]["b"][1]), 4.0)
        self.assertAlmostEqual(min(stops[0]["a"][1], stops[0]["b"][1]), 0.0)

    def test_one_way_out_of_the_junction_has_no_stop_line(self):
        for way, count in ((1, 0), (-1, 1)):
            roads = [CROSS[0], road("e", [(0, 0), (100, 0)], oneway=True, way=way), CROSS[2]]
            self.assertEqual(len(self.tile(roads, signals=[(20, 0)])[2]), count)

    def test_one_crossing_mapped_twice_is_drawn_once(self):
        self.assertEqual(len(self.tile(CROSS, zebras=[(40, 0)], signals=[(43, 0)])[0]), 1)


if __name__ == "__main__":
    unittest.main()
