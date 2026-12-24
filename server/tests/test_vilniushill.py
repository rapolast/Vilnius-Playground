"""Gediminas Hill's ground paint and its bare slopes (surface.paint_hill, vilniusveg.keep, vilniuscity.hill)."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import surface  # noqa: E402
import vilniuscity  # noqa: E402
import vilniusveg  # noqa: E402

LA0, LO0, KY = 54.6868, 25.2912, 111320.0
KX = KY * np.cos(np.radians(LA0))


def square(x0, y0, x1, y1):
    return np.array([[LO0 + x / KX, LA0 + y / KY] for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))])


class TestHill(unittest.TestCase):
    def setUp(self):
        self.old = vilniuscity._HILL
        vilniuscity._HILL = {"bare": [square(-100, -100, 100, 100)], "grass": [square(-100, -100, 100, 100)],
                             "loose": [square(50, 50, 80, 80)], "pavers": [square(-100, -4, 100, 4)],
                             "cobble": [square(-60, 40, -20, 80)], "lawn": [square(-50, 50, -30, 70)]}
        y, x = np.mgrid[-256:256, -256:256].astype(float)
        self.x, self.y, self.lat, self.lon = x, y, LA0 + y / KY, LO0 + x / KX

    def tearDown(self):
        vilniuscity._HILL = self.old

    def box(self, x0, y0, x1, y1, edge=2):
        return ((self.x > x0 + edge) & (self.x < x1 - edge) & (self.y > y0 + edge) & (self.y < y1 - edge))

    def test_ground(self):
        idx = np.full(self.x.shape, surface.ROCK, np.uint8)
        idx[self.box(20, -80, 40, -60, 0)] = surface.ASPHALT
        out = surface.paint_hill(idx, self.lat, self.lon)
        self.assertEqual(int((idx == surface.GRASS).sum()), 0)                      # (the input is left alone)
        self.assertTrue((out[self.box(-95, -95, 15, -10)] == surface.GRASS).all())
        self.assertTrue((out[self.box(20, -80, 40, -60)] == surface.ASPHALT).all())    # a mapped street stays
        self.assertTrue((out[self.box(50, 50, 80, 80)] == surface.LOOSE).all())
        self.assertTrue((out[self.box(-90, -4, 90, 4)] == surface.PAVERS).all())
        self.assertTrue((out[self.box(-60, 40, -50, 80)] == surface.COBBLE).all())
        self.assertTrue((out[self.box(-50, 50, -30, 70)] == surface.GRASS).all())
        self.assertTrue((out[(np.abs(self.x) > 102) | (np.abs(self.y) > 102)] == surface.ROCK).all())

    def test_far_away_nothing_changes(self):
        idx = np.full(self.x.shape, surface.ROCK, np.uint8)
        self.assertIs(surface.paint_hill(idx, self.lat + 1.0, self.lon), idx)

    def test_no_tree_on_the_slopes(self):
        x, y = np.array([0.0, 99.0, 101.0, -150.0]), np.array([0.0, -99.0, 0.0, 0.0])
        got = vilniusveg.keep(LA0 + y / KY, LO0 + x / KX, np.zeros(4, int), (), None, [])
        self.assertEqual(got.tolist(), [False, False, True, True])

    def test_the_installed_file(self):
        vilniuscity._HILL = None
        if not os.path.isfile(vilniuscity.hill_path()):
            self.skipTest("no " + vilniuscity.HILL_FILE)
        zones = vilniuscity.hill()
        self.assertTrue(all(zones[k] for k in ("bare", "grass", "loose", "pavers", "cobble", "lawn")))
        tower = vilniusveg._on_bare_hill(np.array([54.68676]), np.array([25.29068]))
        self.assertTrue(tower.all())


if __name__ == "__main__":
    unittest.main()
